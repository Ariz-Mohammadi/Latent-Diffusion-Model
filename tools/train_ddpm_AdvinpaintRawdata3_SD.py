#!/usr/bin/env python
"""
Train DDPM for tumor inpainting with explicit train/val/test splits
and *soft-rim* weighting to suppress halos at the seam.

This version wires in:
  • Pixel-space conditioning latent: z_cond = VAE.encode(img * (1 - mask_pix))
  • Soft weight map W (latent grid) built from the pixel mask via grow→shrink→blur
  • Loss = inside(W) + λ_ctx * outside(1-W)
  • Sampling uses *soft* blend z = W * z_pred + (1-W) * z_orig each step

YAML additions under train_params (with defaults shown):
  rim_r_out: 2        # dilation radius on latent grid (pixels)
  rim_r_in: 1         # erosion radius on latent grid (pixels)
  rim_sigma_lat: 1.0  # Gaussian blur sigma for the rim
  keep_core: 0.95     # strength of the hole center (keeps W≈1 in center)
  lambda_ctx: 0.15    # small context penalty weight

Dataset split keys under dataset_config (must exist):
  im_path_train, tumormask_dir_train
  im_path_val,   tumormask_dir_val    # optional but recommended
  im_path_test,  tumormask_dir_test   # optional
"""

import os
import yaml
import argparse
import time
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm
import torch.nn.functional as F
from torchvision.utils import save_image

from dataset.mammography_inpaint_raw_dataset2 import MammographyInpaintRawDataset


from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from models.unet_cond_base import Unet
from models.vqvae import VQVAE

# --------------------------
# Soft-rim helpers (anti-halo)
# --------------------------

def gaussian_kernel1d(sigma: float, radius: int) -> torch.Tensor:
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(sigma, 1e-6)) ** 2)
    k /= k.sum()
    return k

def blur_gaussian_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    r = int(3 * sigma)
    if r == 0:
        return x
    k1 = gaussian_kernel1d(sigma, r).to(x.device)
    kx = k1.view(1, 1, 1, -1)
    ky = k1.view(1, 1, -1, 1)
    y = F.conv2d(x, kx, padding=(0, r))
    y = F.conv2d(y, ky, padding=(r, 0))
    return y

def erode_maxpool(x: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return x
    return 1.0 - F.max_pool2d(1.0 - x, kernel_size=2*r+1, stride=1, padding=r)

def dilate_maxpool(x: torch.Tensor, r: int) -> torch.Tensor:
    if r <= 0:
        return x
    return F.max_pool2d(x, kernel_size=2*r+1, stride=1, padding=r)

def build_soft_weight_map(mask_pix: torch.Tensor, z: torch.Tensor,
                          r_out: int, r_in: int, sigma_lat: float, keep_core: float) -> torch.Tensor:
    # A) Downsample to latent with *area* (fractional coverage)
    M_lat = F.interpolate(mask_pix, size=z.shape[-2:], mode='area')
    # B) Two-sided rim around the seam
    D = dilate_maxpool(M_lat, r_out)
    E = erode_maxpool(M_lat,  r_in)
    R = torch.clamp(D - E, 0.0, 1.0)
    # C) Feather the rim
    Rb = torch.clamp(blur_gaussian_2d(R, sigma_lat), 0.0, 1.0)
    # D) Preserve a strong core
    W = torch.maximum(keep_core * M_lat, Rb)
    return torch.clamp(W, 0.0, 1.0)

# --------------------------
# Core utilities
# --------------------------

def make_masked_image(img: torch.Tensor, mask_pix: torch.Tensor) -> torch.Tensor:
    return img * (1.0 - mask_pix)


def _exists_dir(p: str) -> bool:
    return isinstance(p, str) and len(p) > 0 and os.path.isdir(p)


def _build_loader(img_dir: str, mask_dir: str, im_size: int, batch_size: int, shuffle: bool) -> DataLoader:
    ds = MammographyInpaintRawDataset(
        image_dir=img_dir,
        mask_dir=mask_dir,
        im_size=im_size,
        allow_missing=False,
        return_paths=False,
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True)

# --------------------------
# Train
# --------------------------

def train(args):
    cfg = yaml.safe_load(open(args.config_path, 'r'))
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    tr_cfg   = cfg['train_params']

    cond_drop      = ldm_cfg['condition_config']['image_condition_config']['cond_drop_prob']
    guidance_scale = tr_cfg.get('cf_guidance_scale', 1.0)

    # Soft rim hyperparams
    r_out      = int(tr_cfg.get('rim_r_out', 2))
    r_in       = int(tr_cfg.get('rim_r_in', 1))
    sigma_lat  = float(tr_cfg.get('rim_sigma_lat', 1.0))
    keep_core  = float(tr_cfg.get('keep_core', 0.95))
    lambda_ctx = float(tr_cfg.get('lambda_ctx', 0.15))

    random.seed(tr_cfg['seed'])
    np.random.seed(tr_cfg['seed'])
    torch.manual_seed(tr_cfg['seed'])

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    task_dir    = tr_cfg['task_name']
    samples_dir = os.path.join(task_dir, 'samples')
    os.makedirs(task_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)    # Dataloaders (backward-compatible with old, new, and NESTED YAML)
    # Supports any of these:
    #  • Nested keys (your current YAML):
    #      dataset_config.train.im_path_train / tumormask_dir_train
    #      dataset_config.val.im_path_val     / tumormask_dir_val
    #      dataset_config.test.im_path_test   / tumormask_dir_test
    #  • New flat keys at dataset_config level:
    #      im_path_train / tumormask_dir_train / ..._val / ..._test
    #  • Old single-folder keys (im_path, tumormask_dir) + optional val_split
    def _get(ds, key, fallback=None):
        return ds.get(key, fallback)

    def _nested(ds, split: str, keys):
        d = ds.get(split)
        d = d if isinstance(d, dict) else {}
        for k in keys:
            v = d.get(k)
            if isinstance(v, str) and len(v) > 0:
                return v
        return ''

    has_nested = any(isinstance(ds_cfg.get(s), dict) for s in ['train','val','test'])
    has_new = all(k in ds_cfg for k in ['im_path_train','tumormask_dir_train'])

    if has_nested:
        train_img_dir = _nested(ds_cfg, 'train', ['im_path_train','im_path','images','image_dir'])
        train_msk_dir = _nested(ds_cfg, 'train', ['tumormask_dir_train','tumormask_dir','masks','mask_dir'])
        val_img_dir   = _nested(ds_cfg, 'val',   ['im_path_val','im_path','images','image_dir'])
        val_msk_dir   = _nested(ds_cfg, 'val',   ['tumormask_dir_val','tumormask_dir','masks','mask_dir'])
        test_img_dir  = _nested(ds_cfg, 'test',  ['im_path_test','im_path','images','image_dir'])
        test_msk_dir  = _nested(ds_cfg, 'test',  ['tumormask_dir_test','tumormask_dir','masks','mask_dir'])

        if not (_exists_dir(train_img_dir) and _exists_dir(train_msk_dir)):
            raise RuntimeError("Train split folders are missing or invalid (nested schema). Check dataset_config.train.* paths.")

        train_loader = _build_loader(train_img_dir, train_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), True)
        val_loader = _build_loader(val_img_dir, val_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), False) if _exists_dir(val_img_dir) and _exists_dir(val_msk_dir) else None
        test_loader = _build_loader(test_img_dir, test_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), False) if _exists_dir(test_img_dir) and _exists_dir(test_msk_dir) else None

    elif has_new:
        train_img_dir = ds_cfg['im_path_train']
        train_msk_dir = ds_cfg['tumormask_dir_train']
        val_img_dir   = _get(ds_cfg, 'im_path_val', '')
        val_msk_dir   = _get(ds_cfg, 'tumormask_dir_val', '')
        test_img_dir  = _get(ds_cfg, 'im_path_test', '')
        test_msk_dir  = _get(ds_cfg, 'tumormask_dir_test', '')

        train_loader = _build_loader(train_img_dir, train_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), True)
        val_loader = _build_loader(val_img_dir, val_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), False) if _exists_dir(val_img_dir) and _exists_dir(val_msk_dir) else None
        test_loader = _build_loader(test_img_dir, test_msk_dir, ds_cfg['im_size'], int(tr_cfg['ldm_batch_size']), False) if _exists_dir(test_img_dir) and _exists_dir(test_msk_dir) else None

    else:
        # Old single-folder schema with optional random split
        full_ds = MammographyInpaintRawDataset(
            image_dir=ds_cfg['im_path'],
            mask_dir=ds_cfg['tumormask_dir'],
            im_size=ds_cfg['im_size'],
            allow_missing=False,
            return_paths=False,
        )
        from torch.utils.data import random_split
        val_split = float(ds_cfg.get('val_split', 0.0))
        if val_split > 0.0:
            val_n = int(len(full_ds) * val_split)
            train_n = len(full_ds) - val_n
            train_ds, val_ds = random_split(full_ds, [train_n, val_n], generator=torch.Generator().manual_seed(tr_cfg['seed']))
        else:
            train_ds, val_ds = full_ds, None
        train_loader = DataLoader(train_ds, batch_size=int(tr_cfg['ldm_batch_size']), shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=int(tr_cfg['ldm_batch_size']), shuffle=False, num_workers=4, pin_memory=True) if val_ds is not None else None
        test_loader = None

    # Models
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg).to(device)
    vae.eval()
    if os.path.exists(tr_cfg['vqvae_autoencoder_ckpt_name']):
        vae.load_state_dict(torch.load(tr_cfg['vqvae_autoencoder_ckpt_name'], map_location=device))

    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.train()

    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    optimizer = Adam(unet.parameters(), lr=float(tr_cfg['ldm_lr']))

    best_val = float('inf')

    # Optionally resume epoch 90 checkpoint
    resume_ckpt = os.path.join(task_dir, 'Advinpaint_epoch_90.pth')
    start_epoch = 1
    if os.path.exists(resume_ckpt):
        print(f"Resuming training from {resume_ckpt}")
        unet.load_state_dict(torch.load(resume_ckpt, map_location=device))
        start_epoch = 91

    # -----------------
    # Epoch loop
    # -----------------
    for epoch in range(start_epoch, int(tr_cfg['ldm_epochs']) + 1):
        t0 = time.time()
        train_losses = []
        unet.train()

        for img, tumor_mask in tqdm(train_loader, desc=f"Epoch {epoch} (train)"):
            img, tumor_mask = img.to(device), tumor_mask.to(device)

            # Build a *training* mask by moving the tumor shape to healthy region
            silhouette = (img > -0.98).float()
            healthy = (silhouette - tumor_mask).clamp(0, 1)

            placed_masks = []
            keep_idx = []
            B = img.size(0)
            for b in range(B):
                ys, xs = torch.where(tumor_mask[b,0] > 0.5)
                if ys.numel() == 0:
                    continue
                y0,y1 = ys.min().item(), ys.max().item()
                x0,x1 = xs.min().item(), xs.max().item()
                shape = (tumor_mask[b,0,y0:y1+1, x0:x1+1] > 0.5).float()
                H,W = healthy[b,0].shape
                h,w = shape.shape
                if h>H or w>W:
                    continue
                ok = False
                for _ in range(80):
                    yy = random.randint(0, H-h)
                    xx = random.randint(0, W-w)
                    region = healthy[b,0,yy:yy+h, xx:xx+w]
                    if torch.all(region[shape.bool()] == 1):
                        pm = torch.zeros_like(healthy[b,0])
                        pm[yy:yy+h, xx:xx+w][shape.bool()] = 1.0
                        placed_masks.append(pm.unsqueeze(0).unsqueeze(0))
                        keep_idx.append(b)
                        ok = True
                        break
                if not ok:
                    continue

            if not placed_masks:
                continue

            img = img[keep_idx]
            placed_masks = torch.cat(placed_masks, dim=0).to(device)

            with torch.no_grad():
                z, _ = vae.encode(img)
                z_cond, _ = vae.encode(make_masked_image(img, placed_masks))

            # Cond drop
            if random.random() < cond_drop:
                z_cond = torch.zeros_like(z_cond)

            # Diffusion forward
            noise = torch.randn_like(z)
            t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
            z_noisy = scheduler.add_noise(z, noise, t)

            pred = unet(z_noisy, t, cond_input={'image': z_cond})

            # ----- Soft-rim loss -----
            W = build_soft_weight_map(placed_masks, z, r_out, r_in, sigma_lat, keep_core)
            l1_map = (pred - noise).abs()
            eps_den = 1e-8
            loss_in  = (l1_map * W).sum()        / (W.sum() + eps_den)
            loss_out = (l1_map * (1.0 - W)).sum() / ((1.0 - W).sum() + eps_den)
            loss = (loss_in + lambda_ctx * loss_out) / (1.0 + lambda_ctx)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        avg_train = float(np.mean(train_losses)) if train_losses else float('nan')

        # ----- Validation -----
        avg_val = avg_train
        if val_loader is not None:
            unet.eval()
            vals = []
            with torch.no_grad():
                for img, tumor_mask in tqdm(val_loader, desc=f"Epoch {epoch} (val)"):
                    img, tumor_mask = img.to(device), tumor_mask.to(device)

                    silhouette = (img > -0.98).float()
                    healthy = (silhouette - tumor_mask).clamp(0,1)

                    placed_masks = []
                    keep_idx = []
                    B = img.size(0)
                    for b in range(B):
                        ys, xs = torch.where(tumor_mask[b,0] > 0.5)
                        if ys.numel()==0:
                            continue
                        y0,y1 = ys.min().item(), ys.max().item()
                        x0,x1 = xs.min().item(), xs.max().item()
                        shape = (tumor_mask[b,0,y0:y1+1, x0:x1+1] > 0.5).float()
                        H,W = healthy[b,0].shape
                        h,w = shape.shape
                        if h>H or w>W:
                            continue
                        ok=False
                        for _ in range(80):
                            yy = random.randint(0, H-h)
                            xx = random.randint(0, W-w)
                            region = healthy[b,0,yy:yy+h, xx:xx+w]
                            if torch.all(region[shape.bool()] == 1):
                                pm = torch.zeros_like(healthy[b,0])
                                pm[yy:yy+h, xx:xx+w][shape.bool()] = 1.0
                                placed_masks.append(pm.unsqueeze(0).unsqueeze(0))
                                keep_idx.append(b)
                                ok=True
                                break
                        if not ok:
                            continue
                    if not placed_masks:
                        continue

                    img = img[keep_idx]
                    placed_masks = torch.cat(placed_masks, dim=0).to(device)

                    z, _ = vae.encode(img)
                    z_cond, _ = vae.encode(make_masked_image(img, placed_masks))

                    noise = torch.randn_like(z)
                    t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
                    z_noisy = scheduler.add_noise(z, noise, t)
                    pred = unet(z_noisy, t, cond_input={'image': z_cond})

                    W = build_soft_weight_map(placed_masks, z, r_out, r_in, sigma_lat, keep_core)
                    l1_map = (pred - noise).abs()
                    eps_den = 1e-8
                    loss_in  = (l1_map * W).sum()        / (W.sum() + eps_den)
                    loss_out = (l1_map * (1.0 - W)).sum() / ((1.0 - W).sum() + eps_den)
                    val_loss = (loss_in + lambda_ctx * loss_out) / (1.0 + lambda_ctx)
                    vals.append(float(val_loss.item()))

            if vals:
                avg_val = float(np.mean(vals))

        print(f"Epoch {epoch} | Train {avg_train:.4f} | Val {avg_val:.4f} | {(time.time()-t0):.1f}s")

        if avg_val < best_val:
            best_val = avg_val
            torch.save(unet.state_dict(), os.path.join(task_dir, 'best_Advinpaint.pth'))
            print(f"  ↳ Saved new best (val={best_val:.4f})")

        # ----- Sampling every 2 epochs (prefer test, then val, then train) -----
        if epoch % 2 == 0:
            torch.save(unet.state_dict(), os.path.join(task_dir, f"Advinpaint_epoch_{epoch}.pth"))
            unet.eval()
            with torch.no_grad():
                src = test_loader or val_loader or train_loader
                img0, mask0 = next(iter(src))
                img0, mask0 = img0.to(device), mask0.to(device)

                z0, _ = vae.encode(img0)
                z0_cond, _ = vae.encode(make_masked_image(img0, mask0))

                # Soft W_lat (use the *real* tumor mask at sampling)
                W_lat = build_soft_weight_map(mask0, z0, r_out, r_in, sigma_lat, keep_core)

                # Start from pure noise on original latent
                z_curr = scheduler.add_noise(
                    z0,
                    torch.randn_like(z0),
                    torch.full((z0.size(0),), diff_cfg['num_timesteps'] - 1, device=device)
                )
                for tstep in reversed(range(diff_cfg['num_timesteps'])):
                    t_b = torch.full((z_curr.size(0),), tstep, device=device, dtype=torch.long)
                    eps = unet(z_curr, t_b, cond_input={'image': z0_cond})
                    z_curr, _ = scheduler.sample_prev_timestep(z_curr, eps, tstep)
                    # Soft alpha blend in latent space (anti-halo)
                    z_curr = z_curr * W_lat + z0 * (1.0 - W_lat)

                out = vae.decode(z_curr)
                save_image((out[0:1] + 1) * 0.5, os.path.join(samples_dir, f"sample_epoch_{epoch}.png"), normalize=False)

    # Optional final test loss
    if test_loader is not None:
        unet.eval()
        tests = []
        with torch.no_grad():
            for img, tumor_mask in tqdm(test_loader, desc="Final test"):
                img, tumor_mask = img.to(device), tumor_mask.to(device)
                silhouette = (img > -0.98).float()
                healthy = (silhouette - tumor_mask).clamp(0,1)

                placed_masks = []
                keep_idx = []
                B = img.size(0)
                for b in range(B):
                    ys, xs = torch.where(tumor_mask[b,0] > 0.5)
                    if ys.numel()==0:
                        continue
                    y0,y1 = ys.min().item(), ys.max().item()
                    x0,x1 = xs.min().item(), xs.max().item()
                    shape = (tumor_mask[b,0,y0:y1+1, x0:x1+1] > 0.5).float()
                    H,W = healthy[b,0].shape
                    h,w = shape.shape
                    if h>H or w>W:
                        continue
                    ok=False
                    for _ in range(80):
                        yy = random.randint(0, H-h)
                        xx = random.randint(0, W-w)
                        region = healthy[b,0,yy:yy+h, xx:xx+w]
                        if torch.all(region[shape.bool()] == 1):
                            pm = torch.zeros_like(healthy[b,0])
                            pm[yy:yy+h, xx:xx+w][shape.bool()] = 1.0
                            placed_masks.append(pm.unsqueeze(0).unsqueeze(0))
                            keep_idx.append(b)
                            ok=True
                            break
                    if not ok:
                        continue
                if not placed_masks:
                    continue

                img = img[keep_idx]
                placed_masks = torch.cat(placed_masks, dim=0).to(device)

                z, _ = vae.encode(img)
                z_cond, _ = vae.encode(make_masked_image(img, placed_masks))
                noise = torch.randn_like(z)
                t = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
                z_noisy = scheduler.add_noise(z, noise, t)
                pred = unet(z_noisy, t, cond_input={'image': z_cond})

                W = build_soft_weight_map(placed_masks, z, r_out, r_in, sigma_lat, keep_core)
                l1_map = (pred - noise).abs()
                eps_den = 1e-8
                loss_in  = (l1_map * W).sum()        / (W.sum() + eps_den)
                loss_out = (l1_map * (1.0 - W)).sum() / ((1.0 - W).sum() + eps_den)
                tests.append(float(((loss_in + lambda_ctx * loss_out) / (1.0 + lambda_ctx)).item()))
        if tests:
            print(f"Final Test Loss: {float(np.mean(tests)):.4f}")

    torch.save(unet.state_dict(), os.path.join(task_dir, 'final_Advinpaint.pth'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DDPM (soft-rim) for mammography inpainting with 3-way split')
    parser.add_argument('--config_path', required=True, help='Path to YAML config')
    args = parser.parse_args()
    train(args)
