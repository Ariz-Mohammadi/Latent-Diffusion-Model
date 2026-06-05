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

# --------------------------
# Helpers for self-supervised masking
# --------------------------

def compute_silhouette_mask(img_tensor: torch.Tensor, thresh: float = -0.98) -> torch.Tensor:
    """
    Compute breast silhouette from image in [-1, 1].
    Returns a binary mask with the same shape as img_tensor: [B,1,H,W], values in {0,1}.
    """
    return (img_tensor > thresh).float()

def healthy_zone_mask(silhouette: torch.Tensor, tumor_mask: torch.Tensor) -> torch.Tensor:
    """
    healthy = silhouette - tumor, clamped to [0,1]
    Inputs: [B,1,H,W] each
    """
    return (silhouette - tumor_mask).clamp(min=0.0, max=1.0)

def extract_tumor_crop(mask_2d: torch.Tensor):
    """
    mask_2d: [H,W] binary {0,1}
    Return cropped tumor shape [h,w] binary tensor or None if empty.
    """
    ys, xs = torch.where(mask_2d > 0.5)
    if ys.numel() == 0:
        return None
    y0, y1 = ys.min().item(), ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    crop = mask_2d[y0:y1+1, x0:x1+1].clone()
    return (crop > 0.5).float()

def place_shape_in_healthy_zone(shape: torch.Tensor, healthy_zone: torch.Tensor, max_tries: int = 80):
    """
    shape: [h,w] binary {0,1}
    healthy_zone: [H,W] binary {0,1}
    Try to place the shape fully inside the healthy zone. Returns [H,W] mask or None.
    """
    H, W = healthy_zone.shape
    h, w = shape.shape
    if h > H or w > W:
        return None

    for _ in range(max_tries):
        y0 = random.randint(0, H - h)
        x0 = random.randint(0, W - w)
        region = healthy_zone[y0:y0+h, x0:x0+w]
        if torch.all(region[shape.bool()] == 1):
            placed = torch.zeros_like(healthy_zone)
            placed[y0:y0+h, x0:x0+w][shape.bool()] = 1.0
            return placed
    return None

def resize_mask_to_latent(mask_pix: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """
    mask_pix: [B,1,H,W] float {0,1}
    z: latent [B,C,h,w]
    Returns [B,1,h,w] nearest-resized mask.
    """
    return F.interpolate(mask_pix, size=z.shape[-2:], mode='nearest')

def make_masked_image(img: torch.Tensor, mask_pix: torch.Tensor) -> torch.Tensor:
    """
    Apply binary mask in pixel space: img * (1 - mask)
    img, mask_pix: [B,1,H,W]
    """
    return img * (1.0 - mask_pix)


def train(args):
    # Load config
    cfg = yaml.safe_load(open(args.config_path, 'r'))
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    tr_cfg   = cfg['train_params']

    cond_drop = ldm_cfg['condition_config']['image_condition_config']['cond_drop_prob']
    region_weight = tr_cfg.get('region_weight', 1.0)  # kept for logging/backward-compat; not used in loss anymore
    guidance_scale = tr_cfg.get('cf_guidance_scale', 1.0)

    # ---- Override: no condition dropout for inpainting ----
    cond_drop = 0.0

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

    # Dataset and split (same)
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

    # VQ-VAE (same)
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg).to(device)
    vae.eval()
    if os.path.exists(tr_cfg['vqvae_autoencoder_ckpt_name']):
        vae.load_state_dict(torch.load(
            tr_cfg['vqvae_autoencoder_ckpt_name'], map_location=device
        ))

    # U-Net and scheduler (same)
    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.train()
    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    # ---- Optimizer: AdamW + Cosine decay; Grad clipping applied per step ----
    optimizer = torch.optim.AdamW(unet.parameters(), lr=float(tr_cfg['ldm_lr']), weight_decay=1e-2)
    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler_lr = CosineAnnealingLR(optimizer, T_max=int(tr_cfg['ldm_epochs']))

    criterion = torch.nn.L1Loss()  # unused directly now; we compute masked L1 manually

    best_val_loss = float('inf')
    total_start = time.time()
    debug_saved = False

    print(f"Using cond_drop={cond_drop}, region_weight(unused)={region_weight}, guidance_scale={guidance_scale}")

    # ---- Optional resume (kept from your code) ----
    resume_ckpt = os.path.join(task_dir, 'Advinpaint_epoch_90.pth')
    start_epoch = 1
    if os.path.exists(resume_ckpt):
        print(f"Resuming training from {resume_ckpt}")
        unet.load_state_dict(torch.load(resume_ckpt, map_location=device))
        start_epoch = 91
    else:
        print("No checkpoint found. Training from scratch.")

    # -----------------
    # Training loop
    # -----------------
    for epoch in range(start_epoch, int(tr_cfg['ldm_epochs']) + 1):
        epoch_start = time.time()
        train_losses = []
        unet.train()

        for img, tumor_mask in tqdm(train_loader, desc=f"Epoch {epoch} (Train)"):
            img, tumor_mask = img.to(device), tumor_mask.to(device)  # img [-1,1], masks {0,1}

            # 1) Build healthy zone = silhouette - tumor
            silhouette = compute_silhouette_mask(img)                      # [B,1,H,W]
            healthy_zone = healthy_zone_mask(silhouette, tumor_mask)       # [B,1,H,W]

            # 2) For each sample, move tumor shape into healthy zone to create training mask
            placed_masks = []
            keep_idx = []
            B = img.size(0)
            for b in range(B):
                shape = extract_tumor_crop(tumor_mask[b, 0])  # [h,w] or None
                if shape is None:
                    continue
                placed = place_shape_in_healthy_zone(shape, healthy_zone[b, 0])
                if placed is None:
                    # skip this sample if it cannot fit (as requested)
                    continue

                # ---- Area clamp: keep masks within [2%, 25%] of the image ----
                Hm, Wm = placed.shape
                area = placed.sum().item()
                if area < 0.02 * Hm * Wm or area > 0.25 * Hm * Wm:
                    continue

                placed_masks.append(placed.unsqueeze(0).unsqueeze(0))  # [1,1,H,W]
                keep_idx.append(b)

            if not placed_masks:
                continue  # nothing valid in this batch

            # Subsample batch to valid entries
            img = img[keep_idx]                         # [Bv,1,H,W]
            tumor_mask = tumor_mask[keep_idx]           # [Bv,1,H,W]
            placed_masks = torch.cat(placed_masks, dim=0).to(device)  # [Bv,1,H,W]

            # 3) Encode full image latent (target) and masked-image latent (conditioning)
            with torch.no_grad():
                z, _ = vae.encode(img)                                 # [Bv,C,h,w]
                masked_img = make_masked_image(img, placed_masks)      # pixel-space masking
                z_cond, _ = vae.encode(masked_img)                     # encode masked image

            # 4) Prepare mask in latent resolution
            mask_lat = resize_mask_to_latent(placed_masks, z)          # [Bv,1,h,w]

            # (CFG cond-drop disabled above; keep interface)
            if random.random() < cond_drop:
                z_cond = torch.zeros_like(z_cond)

            # 5) Add noise to the ORIGINAL latent (not masked)
            noise = torch.randn_like(z)
            t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
            z_noisy = scheduler.add_noise(z, noise, t)

            # 6) Forward UNet with SD-inpainting style conditioning
            pred = unet(z_noisy, t, cond_input={'image': z_cond})  # concatenation happens inside your Unet

            # 7) Loss ONLY inside the training mask (masked L1 on noise prediction)
            l1_map = (pred - noise).abs()
            denom = mask_lat.sum() + 1e-8
            loss = (l1_map * mask_lat).sum() / denom

            optimizer.zero_grad()
            loss.backward()
            # ---- Grad clipping for stability ----
            torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
            optimizer.step()
            # ---- Cosine LR decay step ----
            scheduler_lr.step()

            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses) if train_losses else 0.0
        epoch_time = time.time() - epoch_start

        # -----------------
        # Validation (self-supervised style, same as training)
        # -----------------
        if val_loader:
            unet.eval()
            val_losses = []
            with torch.no_grad():
                for img, tumor_mask in tqdm(val_loader, desc=f"Epoch {epoch} (Val)"):
                    img, tumor_mask = img.to(device), tumor_mask.to(device)

                    silhouette = compute_silhouette_mask(img)
                    healthy_zone = healthy_zone_mask(silhouette, tumor_mask)

                    placed_masks = []
                    keep_idx = []
                    B = img.size(0)
                    for b in range(B):
                        shape = extract_tumor_crop(tumor_mask[b, 0])
                        if shape is None:
                            continue
                        placed = place_shape_in_healthy_zone(shape, healthy_zone[b, 0])
                        if placed is None:
                            continue

                        # ---- Area clamp in validation too ----
                        Hm, Wm = placed.shape
                        area = placed.sum().item()
                        if area < 0.02 * Hm * Wm or area > 0.25 * Hm * Wm:
                            continue

                        placed_masks.append(placed.unsqueeze(0).unsqueeze(0))
                        keep_idx.append(b)

                    if not placed_masks:
                        continue

                    img = img[keep_idx]
                    placed_masks = torch.cat(placed_masks, dim=0).to(device)

                    z, _ = vae.encode(img)
                    masked_img = make_masked_image(img, placed_masks)
                    z_cond, _ = vae.encode(masked_img)
                    mask_lat = resize_mask_to_latent(placed_masks, z)

                    noise = torch.randn_like(z)
                    t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
                    z_noisy = scheduler.add_noise(z, noise, t)

                    pred = unet(z_noisy, t, cond_input={'image': z_cond})
                    l1_map = (pred - noise).abs()
                    denom = mask_lat.sum() + 1e-8
                    val_loss = (l1_map * mask_lat).sum() / denom
                    val_losses.append(val_loss.item())

            avg_val_loss = np.mean(val_losses) if len(val_losses) > 0 else avg_train_loss
            print(f"Epoch {epoch} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | Time: {epoch_time:.1f}s")
        else:
            avg_val_loss = avg_train_loss
            print(f"Epoch {epoch} | Train: {avg_train_loss:.4f} | Time: {epoch_time:.1f}s")

        # Save best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(unet.state_dict(), os.path.join(task_dir, 'best_Advinpaint.pth'))
            print(f"New best model saved at epoch {epoch}: {best_val_loss:.4f}")

        # -----------------
        # Sampling / save originals-once + output every 2 epochs
        # -----------------
        # -----------------
        # Sampling / save originals-once + output every 2 epochs
        # -----------------
        if epoch % 2 == 0:
            torch.save(unet.state_dict(), os.path.join(task_dir, f"Advinpaint_epoch_{epoch}.pth"))
            unet.eval()
            with torch.no_grad():
                img0, mask0 = next(iter(val_loader or train_loader))
                img0, mask0 = img0.to(device), mask0.to(device)

                # --- save originals ONCE: orig, tumor mask, masked image in healthy area ---
                orig_path = os.path.join(samples_dir, "orig.png")
                if not os.path.exists(orig_path):
                    # build masked image in HEALTHY area (move tumor shape into healthy zone)
                    silhouette0 = compute_silhouette_mask(img0)
                    healthy0 = healthy_zone_mask(silhouette0, mask0)

                    shape0 = extract_tumor_crop(mask0[0, 0])
                    if shape0 is not None:
                        placed0 = place_shape_in_healthy_zone(shape0, healthy0[0, 0])
                    else:
                        placed0 = None

                    if placed0 is not None:
                        placed0 = placed0.unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]
                        masked_healthy0 = make_masked_image(img0[0:1], placed0[0:1])
                        save_image((masked_healthy0 + 1) * 0.5, os.path.join(samples_dir, "masked_healthy.png"), normalize=False)

                    # original image & tumor mask (saved regardless)
                    save_image((img0[0:1] + 1) * 0.5, orig_path, normalize=False)
                    save_image(mask0[0:1], os.path.join(samples_dir, "mask_tumor.png"), normalize=False)

                # Encode full image latent
                z0, _ = vae.encode(img0)

                # Build conditioning latent from pixel-space masked image using the REAL tumor mask
                masked_img0 = make_masked_image(img0, mask0)
                z0_cond, _ = vae.encode(masked_img0)  # <-- key change vs original latent-masking

                # Mask for blending at each denoise step (latent resolution)
                mask0_lat = resize_mask_to_latent(mask0, z0)

                # DDPM sampling (start from noisy original latent) -- FIXED NOISE for comparability
                # Save RNG state
                cpu_state = torch.get_rng_state()
                cuda_state = torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None
                # Set fixed seed and draw noise
                torch.manual_seed(1234)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(1234)
                noise_fixed = torch.randn_like(z0)
                # Restore RNG state so training randomness is unaffected
                torch.set_rng_state(cpu_state)
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state(cuda_state, device=device)

                z_curr = scheduler.add_noise(
                    z0,
                    noise_fixed,
                    torch.full((z0.size(0),), diff_cfg['num_timesteps'] - 1, device=device)
                )
                print(f"Sampling with guidance_scale={guidance_scale}")
                for t in reversed(range(diff_cfg['num_timesteps'])):
                    t_b = torch.full((z_curr.size(0),), t, device=device, dtype=torch.long)
                    eps = unet(z_curr, t_b, cond_input={'image': z0_cond})
                    z_curr, _ = scheduler.sample_prev_timestep(z_curr, eps, t)
                    # standard inpaint blend step
                    z_curr = z_curr * mask0_lat + z0 * (1 - mask0_lat)

                out = vae.decode(z_curr)
                out_disp = (out + 1) * 0.5
                save_image(out_disp[0:1], os.path.join(samples_dir, f"sample_epoch_{epoch}.png"), normalize=False)

            unet.train()


    torch.save(unet.state_dict(), os.path.join(task_dir, 'final_Advinpaint.pth'))
    total_time = time.time() - total_start
    mins, secs = divmod(total_time, 60)
    print(f"Training complete ({int(mins)}m {int(secs)}s). Best Val Loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DDPM for tumor inpainting on raw data')
    parser.add_argument('--config_path', required=True, help='Path to YAML config')
    args = parser.parse_args()
    train(args)


"""
nohup python -m tools.train_ddpm_AdvinpaintRawdata_SD --config_path config/Breast_Advinpaint_VinDr.yaml > logs/new_Advinpaint_ddpm.log 2>&1 &
"""
