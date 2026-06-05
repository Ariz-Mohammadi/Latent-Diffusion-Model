# tools/train_vqvae_clscon_1ch.py
# ================================================================
# Train a 1‐channel VQ‐VAE (512→64 latent) on VinDr mammography
# using MammographyInpaintRawDataset (image + mask pairs),
# with:
#   • 80/20 train/val split
#   • LPIPS perceptual + adversarial loss (Discriminator)
#   • Gradient‐accumulation, checkpointing, and per‐batch tqdm bars
# ================================================================

import os
import time
import yaml
import random
import torch
import torchvision
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torch import nn, optim

from models.vqvae import VQVAE
from models.lpips import LPIPS
from models.discriminator import Discriminator
from torch.optim import Adam
from torchvision.utils import make_grid
import torchvision.transforms as T

from dataset.mammography_inpaint_raw_dataset import MammographyInpaintRawDataset

# ---------------------------
# Helper: replicate gray → RGB
# ---------------------------
def _to_three_channels(x: torch.Tensor) -> torch.Tensor:
    """Repeat a B×1×H×W tensor into B×3×H×W for LPIPS (expects RGB)."""
    if x.dim() != 4:
        raise ValueError("Expected 4-D tensor (B,C,H,W)")
    if x.size(1) == 3:
        return x
    if x.size(1) != 1:
        raise ValueError(f"Unhandled channel count {x.size(1)}; only 1 or 3 supported")
    return x.repeat(1, 3, 1, 1)

# -------------------------
# Device setup
# -------------------------
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
print("PyTorch CUDA version:", torch.version.cuda)
print("Is CUDA available:", torch.cuda.is_available())

# -------------------------
# Train function
# -------------------------
def train(args):
    # 1) Read YAML config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    print(config)

    dataset_cfg = config['dataset_config']
    ae_cfg      = config['autoencoder_params']
    train_cfg   = config['train_params']

    # 2) Reproducibility
    seed = train_cfg.get('seed', 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 3) Instantiate models
    vqvae = VQVAE(
        im_channels = dataset_cfg['im_channels'],
        model_config= ae_cfg
    ).to(device)
    lpips_model = LPIPS().eval().to(device)
    discriminator = Discriminator(im_channels=dataset_cfg['im_channels']).to(device)

    # 4) Build dataset (image + mask folders)
    full_dataset = MammographyInpaintRawDataset(
        image_dir = dataset_cfg['im_path'],
        mask_dir  = dataset_cfg['tumormask_dir'],
        im_size   = dataset_cfg['im_size']
    )

    # 5) Random train/val split (no stratify, as there are no labels)
    all_indices = list(range(len(full_dataset)))
    val_ratio   = dataset_cfg.get('val_split', 0.10)

    if val_ratio > 0:
        train_idxs, val_idxs = train_test_split(
            all_indices,
            test_size    = val_ratio,
            random_state = seed,
            shuffle      = True
        )
        train_dataset = Subset(full_dataset, train_idxs)
        val_dataset   = Subset(full_dataset, val_idxs)
    else:
        train_dataset, val_dataset = full_dataset, None

    # 6) DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size = train_cfg['autoencoder_batch_size'],
        shuffle    = True,
        num_workers= 4,
        pin_memory = True
    )
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size = train_cfg['autoencoder_batch_size'],
            shuffle    = False,
            num_workers= 4,
            pin_memory = True
        )

    print(f"Total images: {len(full_dataset)} | Train: {len(train_dataset)} | Val: {len(val_dataset) if val_dataset else 0}")

    # 7) Optimizers
    optim_g = Adam(vqvae.parameters(), lr=float(train_cfg['autoencoder_lr']), betas=(0.5, 0.999))
    optim_d = Adam(discriminator.parameters(), lr=float(train_cfg['autoencoder_lr']), betas=(0.5, 0.999))

    # 8) Losses
    recon_crit = nn.MSELoss()
    disc_crit  = nn.MSELoss()

    # 9) Training parameters
    os.makedirs(train_cfg['task_name'], exist_ok=True)
    disc_start       = train_cfg['disc_start']
    acc_steps        = train_cfg['autoencoder_acc_steps']
    img_save_steps   = train_cfg['autoencoder_img_save_steps']
    num_epochs       = train_cfg['autoencoder_epochs']
    best_val_loss    = float('inf')
    global_step      = 0
    img_save_counter = 0

    # 10) Epoch loop
    for epoch in range(num_epochs):
        print(f"\n=== Starting epoch {epoch+1}/{num_epochs} ===")
        t0 = time.time()

        vqvae.train()
        discriminator.train()
        optim_g.zero_grad()
        optim_d.zero_grad()

        epoch_losses = {'recon': [], 'codebook': [], 'perceptual': [], 'gen': [], 'disc': []}

        # 10a) Training loop (with tqdm)
        train_bar = tqdm(train_loader, desc="Training", leave=False)
        for batch in train_bar:
            global_step += 1
            imgs, masks = batch  # NEW: masks is [B,1,H,W] (unused unless you want masked loss)
            imgs = imgs.to(device).float()

            # Encode → decode
            outputs, _, q_losses = vqvae(imgs)

            # Reconstruction + codebook + commitment (averaged over acc_steps)
            recon_loss    = recon_crit(outputs, imgs) / acc_steps
            codebook_loss = (train_cfg['codebook_weight'] * q_losses['codebook_loss']) / acc_steps
            commit_loss   = (train_cfg['commitment_beta'] * q_losses['commitment_loss']) / acc_steps

            # LPIPS perceptual (convert to 3 channels)
            lpips_in  = _to_three_channels(outputs)
            lpips_gt  = _to_three_channels(imgs)
            lpips_val = lpips_model(lpips_in, lpips_gt).mean() / acc_steps
            lpips_loss= train_cfg['perceptual_weight'] * lpips_val

            g_loss = recon_loss + codebook_loss + commit_loss + lpips_loss

            epoch_losses['recon'].append(recon_loss.item())
            epoch_losses['codebook'].append(codebook_loss.item())
            epoch_losses['perceptual'].append(lpips_loss.item())

            # Generator adversarial loss (after warmup)
            if global_step > disc_start:
                pred_fake = discriminator(outputs)
                gen_adv   = train_cfg['disc_weight'] * disc_crit(pred_fake, torch.ones_like(pred_fake)) / acc_steps
                g_loss   += gen_adv
                epoch_losses['gen'].append(gen_adv.item())

            # Backprop G
            g_loss.backward()

            # Discriminator update (after warmup)
            if global_step > disc_start:
                pred_fake = discriminator(outputs.detach())
                pred_real = discriminator(imgs)
                d_loss = train_cfg['disc_weight'] * (
                    disc_crit(pred_fake, torch.zeros_like(pred_fake)) +
                    disc_crit(pred_real, torch.ones_like(pred_real))
                ) / (2 * acc_steps)
                d_loss.backward()
                epoch_losses['disc'].append(d_loss.item())

            # Step optimizers every acc_steps
            if global_step % acc_steps == 0:
                optim_g.step()
                optim_g.zero_grad()
                if global_step > disc_start:
                    optim_d.step()
                    optim_d.zero_grad()

            # Save sample images every img_save_steps
            if global_step % img_save_steps == 0 or global_step == 1:
                sample_n = min(8, imgs.size(0))
                grid = make_grid(
                    torch.cat([imgs[:sample_n], outputs[:sample_n]], dim=0),
                    nrow = sample_n,
                    normalize    = True,
                    value_range  = (-1, 1)
                )
                sample_dir = os.path.join(train_cfg['task_name'], 'vqvae_samples')
                os.makedirs(sample_dir, exist_ok=True)
                torchvision.transforms.ToPILImage()(grid.cpu()).save(
                    os.path.join(sample_dir, f'sample_{img_save_counter}.png')
                )
                img_save_counter += 1

            # Update tqdm with current losses
            train_bar.set_postfix({
                'Recon':   f"{recon_loss.item():.4f}",
                'CodeBk':  f"{codebook_loss.item():.4f}",
                'Percep':  f"{lpips_loss.item():.4f}"
            })

        # 10b) End of era summary
        avg_recon    = np.mean(epoch_losses['recon'])
        avg_codebook = np.mean(epoch_losses['codebook'])
        avg_percep   = np.mean(epoch_losses['perceptual'])
        avg_gen      = np.mean(epoch_losses['gen']) if epoch_losses['gen'] else 0.0
        avg_disc     = np.mean(epoch_losses['disc']) if epoch_losses['disc'] else 0.0

        print(f"Epoch {epoch+1} | Recon {avg_recon:.4f} | Percep {avg_percep:.4f} | "
              f"Codebook {avg_codebook:.4f} | Gen {avg_gen:.4f} | Disc {avg_disc:.4f} | "
              f"Time {(time.time() - t0):.1f}s")

        # 10c) Validation (if provided)
        if val_dataset:
            vqvae.eval()
            val_losses = []
            with torch.no_grad():
                val_bar = tqdm(val_loader, desc="Validation", leave=False)
                for batch in val_bar:
                    imgs, masks = batch
                    imgs = imgs.to(device).float()

                    outputs, _, _ = vqvae(imgs)
                    recon_v = recon_crit(outputs, imgs)
                    lpips_in_v = _to_three_channels(outputs)
                    lpips_gt_v = _to_three_channels(imgs)
                    percep_v    = lpips_model(lpips_in_v, lpips_gt_v).mean()
                    val_losses.append((recon_v + train_cfg['perceptual_weight'] * percep_v).item())

                    val_bar.set_postfix({'ValLoss': f"{np.mean(val_losses):.4f}"})

            avg_val_loss = float(np.mean(val_losses))
            print(f"  → Val loss: {avg_val_loss:.4f}")

            # Checkpoint if best
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_path = os.path.join(train_cfg['task_name'], 'vqvae_best_ckpt.pth')
                torch.save(vqvae.state_dict(), best_path)
                print(f"  * New best model saved to {best_path}")
            vqvae.train()

        # 10d) Periodic checkpoint every 5 epochs
        if (epoch+1) % 5 == 0:
            ckpt_prefix = os.path.join(train_cfg['task_name'], f'vqvae_ckpt_epoch_{epoch+1}')
            torch.save(vqvae.state_dict(),        ckpt_prefix + '.pth')
            torch.save(discriminator.state_dict(), ckpt_prefix + '_disc.pth')

    # 11) Final checkpoint and optional latent saving
    torch.save(vqvae.state_dict(), os.path.join(train_cfg['task_name'], 'vqvae_final_ckpt.pth'))
    torch.save(discriminator.state_dict(), os.path.join(train_cfg['task_name'], 'vqvae_disc_final_ckpt.pth'))

    if train_cfg.get('save_latents', False):
        # Re‐compute latents for each image in full_dataset
        latent_dir = train_cfg['vqvae_latent_dir_name']
        os.makedirs(latent_dir, exist_ok=True)
        vqvae.eval()
        with torch.no_grad():
            loader = DataLoader(full_dataset, batch_size=1, shuffle=False)
            for idx, (img, mask) in enumerate(loader):
                latent, _ = vqvae.encode(img.to(device))
                torch.save(latent.cpu(), os.path.join(latent_dir, f'latent_{idx}.pt'))
        print(f"Saved latents for {len(full_dataset)} images to {latent_dir}")

    print("VQ-VAE training complete.")

# -------------------------
# Main entry
# -------------------------
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Train VQ-VAE on VinDr mammography (image+mask pairs)')
    parser.add_argument(
        '--config', dest='config', required=True,
        help="Path to YAML config, e.g. config/Breast_inpaint_VinDr.yaml"
    )
    args = parser.parse_args()
    train(args)
