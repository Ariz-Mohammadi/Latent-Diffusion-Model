# -*- coding: utf-8 -*-
"""
train_vqvae_resume.py
Resume or fresh-start VQ-VAE training with optional resume from checkpoints.

Usage examples:
  # fresh start
  python tools/train_vqvae_resume.py \
      --config config/VinDr_cls_con.yaml

  # resume from epoch 100
  python tools/train_vqvae_resume.py \
      --config config/VinDr_cls_con.yaml \
      --model-checkpoint /path/to/vqvae_ckpt_epoch_100.pth \
      --disc-checkpoint  /path/to/vqvae_ckpt_epoch_100_disc.pth \
      --start-epoch      100
"""
import os
import sys
# add project root so local imports work when run as script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import yaml
import argparse
import random
import time
import gc
import numpy as np
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torch.optim import Adam
from torchvision.utils import make_grid
import torchvision

from models.vqvae import VQVAE
from models.lpips import LPIPS
from models.discriminator import Discriminator
from dataset.mnist_dataset import MnistDataset
from dataset.celeb_dataset import CelebDataset
from dataset.mammography_clmk_dataset import MammographyClsconDataset


def repeat_to_three_channels(x: torch.Tensor) -> torch.Tensor:
    """Convert 1-channel batch to 3-channel for LPIPS."""
    if x.size(1) == 3:
        return x
    return x.repeat(1, 3, 1, 1)


def save_latents_per_image(model, dataset, latent_dir, device):
    os.makedirs(latent_dir, exist_ok=True)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model.eval()
    with torch.no_grad():
        for idx, (img, *_ ) in enumerate(loader):
            z, _ = model.encode(img.to(device))
            torch.save(z.cpu(), os.path.join(latent_dir, f"latent_{idx}.pt"))
    print(f"Saved {len(dataset)} latents to {latent_dir}")


def train(args):
    # load config
    cfg = yaml.safe_load(open(args.config_path, 'r'))
    d_cfg = cfg['dataset_config']
    ae_cfg = cfg['autoencoder_params']
    t_cfg  = cfg['train_params']

    # reproducibility
    seed = t_cfg.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # models
    model = VQVAE(im_channels=d_cfg['im_channels'], model_config=ae_cfg).to(device)
    disc  = Discriminator(im_channels=d_cfg['im_channels']).to(device)
    lpips = LPIPS().eval().to(device)

    # optionally resume weights
    if args.model_checkpoint:
        model.load_state_dict(torch.load(args.model_checkpoint, map_location=device))
        print(f"Resumed VQ-VAE generator from {args.model_checkpoint}")
    if args.disc_checkpoint:
        disc.load_state_dict(torch.load(args.disc_checkpoint, map_location=device))
        print(f"Resumed discriminator from {args.disc_checkpoint}")

    # dataset factory
    ds_map = {
        'mnist':   MnistDataset,
        'celebhq': CelebDataset,
        'Breast':  MammographyClsconDataset,
        'VinDr':   MammographyClsconDataset,
    }
    DS = ds_map[d_cfg['name']]
    full_ds = DS(
        split='train',
        im_path=d_cfg['im_path'],
        im_size=d_cfg['im_size'],
        im_channels=d_cfg['im_channels']
    )

    # train/val split
    val_ratio = d_cfg.get('val_split', 0.0)
    if val_ratio > 0:
        idxs = list(range(len(full_ds)))
        labs = [full_ds.labels[i] for i in idxs]
        tr_idx, va_idx = train_test_split(idxs, test_size=val_ratio,
                                          stratify=labs, random_state=seed)
        train_ds = Subset(full_ds, tr_idx)
        val_ds   = Subset(full_ds, va_idx)
    else:
        train_ds, val_ds = full_ds, None

    tr_loader = DataLoader(train_ds,
                           batch_size=t_cfg['autoencoder_batch_size'],
                           shuffle=True,
                           num_workers=4)
    val_loader = None
    if val_ds:
        val_loader = DataLoader(val_ds,
                                batch_size=t_cfg['autoencoder_batch_size'],
                                shuffle=False,
                                num_workers=4)

    # optimizers
    optim_g = Adam(model.parameters(), lr=float(t_cfg['autoencoder_lr']), betas=(0.5, 0.999))
    optim_d = Adam(disc.parameters(),  lr=float(t_cfg['autoencoder_lr']), betas=(0.5, 0.999))

    mse_loss = torch.nn.MSELoss()
    adv_loss = torch.nn.MSELoss()

    disc_start = t_cfg.get('disc_start', 0)
    acc_steps  = t_cfg.get('autoencoder_acc_steps', 1)
    epochs     = t_cfg['autoencoder_epochs']
    start_ep   = args.start_epoch

    global_step = start_ep * len(tr_loader)
    img_save_idx = global_step // t_cfg['autoencoder_img_save_steps'] + 1
    best_val    = float('inf')
    os.makedirs(t_cfg['task_name'], exist_ok=True)

    # resume best-val if exists
    best_val_file = os.path.join(t_cfg['task_name'], 'best_val_loss.txt')
    if start_ep > 0 and os.path.exists(best_val_file):
        best_val = float(open(best_val_file).read().strip())
        print(f"Resumed best validation loss: {best_val:.4f}")

    # training loop
    for ep in range(start_ep, epochs):
        t0 = time.time()
        model.train(); disc.train()
        losses = {'recon':[], 'code':[], 'perc':[], 'gen':[], 'disc':[]}

        for imgs, *_ in tqdm(tr_loader, desc=f"Epoch {ep+1}/{epochs}"):
            global_step += 1
            imgs = imgs.float().to(device)

            out, _, ql = model(imgs)
            recon = mse_loss(out, imgs) / acc_steps
            code  = t_cfg['codebook_weight'] * ql['codebook_loss'] / acc_steps
            comm  = t_cfg['commitment_beta'] * ql['commitment_loss'] / acc_steps
            percep = t_cfg['perceptual_weight'] * lpips(
                repeat_to_three_channels(out),
                repeat_to_three_channels(imgs)
            ).mean() / acc_steps

            g_loss = recon + code + comm + percep
            losses['recon'].append(recon.item())
            losses['code'].append(code.item())
            losses['perc'].append(percep.item())

            if global_step > disc_start:
                gen_adv = t_cfg['disc_weight'] * adv_loss(disc(out), torch.ones_like(disc(out))) / acc_steps
                g_loss += gen_adv; losses['gen'].append(gen_adv.item())

            g_loss.backward()

            if global_step > disc_start:
                fake = disc(out.detach()); real = disc(imgs)
                d_loss = t_cfg['disc_weight'] * (
                    adv_loss(fake, torch.zeros_like(fake)) +
                    adv_loss(real, torch.ones_like(real))
                ) / (2 * acc_steps)
                d_loss.backward(); losses['disc'].append(d_loss.item())

            if global_step % acc_steps == 0:
                optim_g.step(); optim_g.zero_grad()
                if global_step > disc_start:
                    optim_d.step(); optim_d.zero_grad()

            # save sample images periodically
            if global_step % t_cfg['autoencoder_img_save_steps'] == 0 or global_step == 1:
                n = min(8, imgs.size(0))
                grid = make_grid(torch.cat([imgs[:n], out[:n]]), nrow=n,
                                 normalize=True, value_range=(-1, 1))
                sample_dir = os.path.join(t_cfg['task_name'], 'vqvae_samples')
                os.makedirs(sample_dir, exist_ok=True)
                torchvision.transforms.ToPILImage()(grid.cpu()).save(
                    os.path.join(sample_dir, f'sample_{img_save_idx}.png')
                )
                img_save_idx += 1

        print(f"Epoch {ep+1}: recon {np.mean(losses['recon']):.4f}  code {np.mean(losses['code']):.4f}  perc {np.mean(losses['perc']):.4f}  gen {np.mean(losses['gen']) if losses['gen'] else 0:.4f}  disc {np.mean(losses['disc']) if losses['disc'] else 0:.4f}  time {time.time()-t0:.1f}s")

        # validation
        if val_loader:
            model.eval()
            vloss=[]
            with torch.no_grad():
                for imgs, *_ in val_loader:
                    imgs = imgs.float().to(device)
                    out, _, _ = model(imgs)
                    r = mse_loss(out, imgs)
                    p = lpips(
                        repeat_to_three_channels(out),
                        repeat_to_three_channels(imgs)
                    ).mean()
                    vloss.append((r + t_cfg['perceptual_weight'] * p).item())
            avg_v = np.mean(vloss)
            print(f"  validation loss: {avg_v:.4f}")
            if avg_v < best_val:
                best_val = avg_v
                torch.save(model.state_dict(), os.path.join(t_cfg['task_name'], 'vqvae_best_ckpt.pth'))
                open(best_val_file, 'w').write(str(best_val))
                print("  New best model saved.")

        # checkpoint every 5 epochs
        if (ep+1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(t_cfg['task_name'], f'vqvae_ckpt_epoch_{ep+1}.pth'))
            torch.save(disc.state_dict(),  os.path.join(t_cfg['task_name'], f'vqvae_ckpt_epoch_{ep+1}_disc.pth'))

        gc.collect(); torch.cuda.empty_cache()

    # final save
    torch.save(model.state_dict(), os.path.join(t_cfg['task_name'], 'vqvae_final_ckpt.pth'))
    torch.save(disc.state_dict(),  os.path.join(t_cfg['task_name'], 'vqvae_disc_final_ckpt.pth'))
    if t_cfg.get('save_latents', False):
        save_latents_per_image(model, full_ds, t_cfg['vqvae_latent_dir_name'], device)
    print('VQ-VAE training complete.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Resume/fresh VQ-VAE training')
    parser.add_argument('--config',             dest='config_path',   required=True)
    parser.add_argument('--model-checkpoint',   type=str, default=None)
    parser.add_argument('--disc-checkpoint',    type=str, default=None)
    parser.add_argument('--start-epoch',        type=int, default=0)
    args = parser.parse_args()
    train(args)
