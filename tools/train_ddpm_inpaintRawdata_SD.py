#!/usr/bin/env python
import os
import sys
import yaml
import argparse
import time
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import Adam
from tqdm import tqdm
import torch.nn.functional as F
from torchvision.utils import save_image

from dataset.mammography_inpaint_raw_dataset import MammographyInpaintRawDataset
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from models.unet_cond_base import Unet
from models.vqvae import VQVAE

def train(args):
    # Load config
    cfg = yaml.safe_load(open(args.config_path, 'r'))
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    tr_cfg   = cfg['train_params']

    cond_drop = ldm_cfg['condition_config']['image_condition_config']['cond_drop_prob']
    region_weight = tr_cfg.get('region_weight', 1.0)
    guidance_scale = tr_cfg.get('cf_guidance_scale', 1.0)

    random.seed(tr_cfg['seed'])
    np.random.seed(tr_cfg['seed'])
    torch.manual_seed(tr_cfg['seed'])

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    task_dir    = tr_cfg['task_name']
    samples_dir = os.path.join(task_dir, 'samples')
    debug_dir   = os.path.join(task_dir, 'debug')
    os.makedirs(task_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(debug_dir, exist_ok=True)

    # Dataset and split
    full_ds = MammographyInpaintRawDataset(
        image_dir=ds_cfg['im_path'],
        mask_dir = ds_cfg['tumormask_dir'],
        im_size  = ds_cfg['im_size']
    )
    val_split = ds_cfg.get('val_split', 0.0)
    if val_split > 0.0:
        val_n = int(len(full_ds) * val_split)
        train_n = len(full_ds) - val_n
        train_ds, val_ds = random_split(
            full_ds, [train_n, val_n],
            generator=torch.Generator().manual_seed(tr_cfg['seed'])
        )
    else:
        train_ds, val_ds = full_ds, None

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr_cfg['ldm_batch_size']),
        shuffle=True,
        num_workers=4
    )
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(
            val_ds,
            batch_size=int(tr_cfg['ldm_batch_size']),
            shuffle=False,
            num_workers=4
        )

    # Load VQ-VAE for encoding/decoding
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg).to(device)
    vae.eval()
    if os.path.exists(tr_cfg['vqvae_autoencoder_ckpt_name']):
        vae.load_state_dict(torch.load(
            tr_cfg['vqvae_autoencoder_ckpt_name'], map_location=device
        ))

    # Initialize U-Net DDPM
    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.train()

    # Noise scheduler
    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    optimizer = Adam(unet.parameters(), lr=float(tr_cfg['ldm_lr']))
    # criterion = torch.nn.MSELoss()   #we L1 bcz its prefered over mse in medical imaging
    criterion = torch.nn.L1Loss()

    best_val_loss = float('inf')
    total_start = time.time()
    debug_saved = False  # flag to save debug grid only once

    print(f"Using cond_drop={cond_drop}, region_weight={region_weight}, guidance_scale={guidance_scale}")


    ########################################### We added this section to resume training
    resume_ckpt = os.path.join(task_dir, 'inpaint_epoch_600.pth')  # Change as needed
    start_epoch = 1
    if os.path.exists(resume_ckpt):
        print(f"Resuming training from {resume_ckpt}")
        unet.load_state_dict(torch.load(resume_ckpt, map_location=device))
        start_epoch = 601  # Continue from next epoch after the checkpoint
    else:
        print("No checkpoint found. Training from scratch.")
    ########################################### End of resume training
    # Training loop === if it is training from scratch instead of start_epoch we write 1.
    for epoch in range(start_epoch, int(tr_cfg['ldm_epochs']) + 1):
        epoch_start = time.time()
        train_losses = []
        unet.train()

        # ----- Training -----
        for img, mask in tqdm(train_loader, desc=f"Epoch {epoch} (Train)"):
            img, mask = img.to(device), mask.to(device)
            with torch.no_grad():
                z, _ = vae.encode(img)
            mask_lat = F.interpolate(mask, size=z.shape[-2:], mode='nearest')
            # classifier-free mask dropout
            if random.random() < cond_drop:
                cond_mask = torch.zeros_like(mask_lat)
            else:
                cond_mask = mask_lat
            # build masked latent (for conditioning, NOT noised)
            z_masked = z * (1 - mask_lat)
            # noise is added to the ORIGINAL latent, not masked!
            noise = torch.randn_like(z)
            t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
            z_noisy = scheduler.add_noise(z, noise, t)
            # pass both to unet (noisy input, masked latent as cond)
            pred = unet(z_noisy, t, cond_input={'image': z_masked})
            # region-weighted MSE
            #mse_map = (pred - noise).pow(2)
            #masked_loss = (mse_map * mask_lat).mean()
            #unmasked_loss = (mse_map * (1 - mask_lat)).mean()
            #loss = region_weight * masked_loss + unmasked_loss
            #######if you want to use L1 loss instead of MSE, uncomment below
            #in standard stable diffusion, and polyp inpainting there is no reiogn weighting so we dont use it
            loss=F.l1_loss(pred, noise)  # L1 loss
            # l1_map = (pred - noise).abs()
            # masked_loss = (l1_map * mask_lat).mean()
            # unmasked_loss = (l1_map * (1 - mask_lat)).mean()
            # loss = region_weight * masked_loss + unmasked_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)
        epoch_time = time.time() - epoch_start

        # ----- Validation -----
        if val_loader:
            unet.eval()
            val_losses = []
            with torch.no_grad():
                for img, mask in tqdm(val_loader, desc=f"Epoch {epoch} (Val)"):
                    img, mask = img.to(device), mask.to(device)
                    z, _ = vae.encode(img)
                    mask_lat = F.interpolate(mask, size=z.shape[-2:], mode='nearest')
                    z_masked = z * (1 - mask_lat)
                    noise = torch.randn_like(z)
                    t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
                    z_noisy = scheduler.add_noise(z, noise, t)
                    pred = unet(z_noisy, t, cond_input={'image': z_masked})
                    mse_map = (pred - noise).pow(2)
                    masked_loss = (mse_map * mask_lat).mean()
                    unmasked_loss = (mse_map * (1 - mask_lat)).mean()
                    val_losses.append((region_weight * masked_loss + unmasked_loss).item())
            avg_val_loss = np.mean(val_losses)
            print(f"Epoch {epoch} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | Time: {epoch_time:.1f}s")
        else:
            avg_val_loss = avg_train_loss
            print(f"Epoch {epoch} | Train: {avg_train_loss:.4f} | Time: {epoch_time:.1f}s")

        # ----- Save best model -----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(unet.state_dict(), os.path.join(task_dir, 'best_inpaint.pth'))
            print(f"New best model saved at epoch {epoch}: {best_val_loss:.4f}")

        # ----- Checkpoint & sample & debug every 2 epochs -----
        if epoch % 2 == 0:
            torch.save(unet.state_dict(), os.path.join(task_dir, f"inpaint_epoch_{epoch}.pth"))
            # sample one batch for visualization
            unet.eval()
            with torch.no_grad():
                img0, mask0 = next(iter(val_loader or train_loader))
                img0, mask0 = img0.to(device), mask0.to(device)
                z0, _ = vae.encode(img0)
                mask0_lat = F.interpolate(mask0, size=z0.shape[-2:], mode='nearest')
                z0_masked = z0 * (1 - mask0_lat)
                # Start with the *original* latent, not masked!
                z_curr = scheduler.add_noise(
                    z0,
                    torch.randn_like(z0),
                    torch.full((z0.size(0),), diff_cfg['num_timesteps'] - 1, device=device)
                )
                print(f"Sampling with guidance_scale={guidance_scale}")
                for t in reversed(range(diff_cfg['num_timesteps'])):
                    t_b = torch.full((z_curr.size(0),), t, device=device, dtype=torch.long)
                    eps = unet(z_curr, t_b, cond_input={'image': z0_masked})
                    z_curr, _ = scheduler.sample_prev_timestep(z_curr, eps, t)
                    z_curr = z_curr * mask0_lat + z0 * (1 - mask0_lat)
                out = vae.decode(z_curr)
                out_disp = (out + 1) * 0.5
                save_image(out_disp[0:1], os.path.join(samples_dir, f"sample_epoch_{epoch}.png"), normalize=False)
                if not debug_saved:
                    orig_disp  = (img0 + 1) * 0.5
                    mask_disp  = mask0
                    hole_pix   = orig_disp * (1 - mask_disp)
                    tumor_pix  = orig_disp * mask_disp
                    grid = torch.cat([orig_disp, mask_disp, hole_pix, tumor_pix], dim=0)
                    save_image(grid, os.path.join(debug_dir, f"debug_epoch_{epoch}.png"), nrow=4, normalize=False)
                    debug_saved = True
            unet.train()

    torch.save(unet.state_dict(), os.path.join(task_dir, 'final_inpaint.pth'))
    total_time = time.time() - total_start
    mins, secs = divmod(total_time, 60)
    print(f"Training complete ({int(mins)}m {int(secs)}s). Best Val Loss: {best_val_loss:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DDPM for tumor inpainting on raw data')
    parser.add_argument('--config_path', required=True, help='Path to YAML config')
    args = parser.parse_args()
    train(args)

"""
nohup python -m tools.train_ddpm_AdvinpaintRawdata_SD --config_path config/Breast_inpaint_VinDr.yaml > logs/inpaint_ddpm.log 2>&1 &
"""