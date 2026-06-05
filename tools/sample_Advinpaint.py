#!/usr/bin/env python
import argparse
import yaml
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image
from contextlib import nullcontext

from models.vqvae import VQVAE
from models.unet_cond_base import Unet
from scheduler.linear_noise_scheduler import LinearNoiseScheduler

VERSION = "sample_Advinpaint v3 (autocast fp16, cpu_vae, dilate/feather, start_from, blend/device/im_size)"

# --------------------------
# Utilities (match training)
# --------------------------
def make_masked_image(img, mask_pix):
    return img * (1.0 - mask_pix)

def resize_mask_to_latent(mask_pix, z):
    return F.interpolate(mask_pix, size=z.shape[-2:], mode='nearest')

def load_image_mask(image_path, mask_path, size):
    tf_img = T.Compose([
        T.Resize(size),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5])  # [-1,1]
    ])
    tf_mask = T.Compose([
        T.Resize(size),
        T.ToTensor()  # [0,1]
    ])
    img = tf_img(Image.open(image_path).convert('L')).unsqueeze(0)  # [1,1,H,W]
    mask = tf_mask(Image.open(mask_path).convert('L')).unsqueeze(0) # [1,1,H,W]
    return img, mask

def dilate_and_feather(mask_img, dilate_px=0, feather_px=0):
    """IMAGE-space ops. Returns (mask_dil_hard, mask_soft)."""
    m = mask_img
    if dilate_px > 0:
        k = dilate_px
        m = (F.max_pool2d(m, kernel_size=2*k+1, stride=1, padding=k) > 0).float()
    if feather_px > 0:
        kf = feather_px
        m_soft = F.avg_pool2d(m, kernel_size=2*kf+1, stride=1, padding=kf).clamp(0, 1)
    else:
        m_soft = m
    return m, m_soft

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tumor inpainting sampler (image + mask)")
    p.add_argument("--config", required=True)
    p.add_argument("--ckpt", required=True, help="Path to UNet checkpoint")
    p.add_argument("--vae_ckpt", required=True, help="Path to VQ-VAE checkpoint")
    p.add_argument("--image", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fixed_seed", type=int, default=None)

    # Optional knobs (defaults preserve original hard-mask behavior)
    p.add_argument("--start_from", choices=["noise", "noisy_orig"], default="noise")
    p.add_argument("--device", type=int, default=0, help="CUDA device index (default 0)")
    p.add_argument("--im_size", type=int, default=None, help="Override YAML im_size (e.g., 256)")
    p.add_argument("--fp16", action="store_true", help="Use autocast fp16 for UNet forward")
    p.add_argument("--cpu_vae", action="store_true", help="Run VAE encode/decode on CPU to save VRAM")
    p.add_argument("--dilate_px", type=int, default=0, help="Mask dilation in IMAGE px")
    p.add_argument("--feather_px", type=int, default=0, help="Mask feather radius in IMAGE px")
    p.add_argument("--blend_keep_ratio", type=float, default=1.0,
                   help="Fraction of early steps to enforce copy-back (1.0 = enforce at all steps)")
    args = p.parse_args()

    print(f"[banner] {VERSION}")

    # Config
    cfg = yaml.safe_load(open(args.config, 'r'))
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    im_size  = args.im_size if args.im_size is not None else ds_cfg['im_size']

    # Device + autocast context (no unet.half() to avoid dtype mismatch)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    amp_ctx = torch.cuda.amp.autocast if (args.fp16 and device.type == "cuda") else nullcontext
    print(f"[info] device={device}, im_size={im_size}, fp16={args.fp16}, cpu_vae={args.cpu_vae}")

    # Models
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location="cpu"))
    vae.eval()
    if not args.cpu_vae:
        vae = vae.to(device)

    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.load_state_dict(torch.load(args.ckpt, map_location=device))
    unet.eval()
    # NOTE: we do NOT call unet.half(); autocast handles fp16 safely

    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    # Data
    img, mask = load_image_mask(args.image, args.mask, im_size)
    img = img.to(device)
    mask = (mask > 0.5).float().to(device)

    # Optional fixed seed (PyTorch<=1.9 friendly: set+restore global RNG)
    cpu_state = cuda_state = None
    if args.fixed_seed is not None:
        cpu_state = torch.get_rng_state()
        if torch.cuda.is_available():
            cuda_state = torch.cuda.get_rng_state(device)
        torch.manual_seed(int(args.fixed_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.fixed_seed))

    with torch.no_grad():
        # Encode original latent
        if args.cpu_vae:
            z0, _ = vae.encode(img.cpu());       z0 = z0.to(device)
        else:
            z0, _ = vae.encode(img)

        # Mask prep (optional cleanup)
        mask_dil, mask_soft = dilate_and_feather(mask, args.dilate_px, args.feather_px)

        # Conditioning latent from pixel-space masked image (use DILATED hole if requested)
        masked_img = make_masked_image(img, mask_dil)
        if args.cpu_vae:
            z0_cond, _ = vae.encode(masked_img.cpu()); z0_cond = z0_cond.to(device)
        else:
            z0_cond, _ = vae.encode(masked_img)

        # Latent-space mask for blending (soft if feathering > 0, else hard)
        mask_lat = resize_mask_to_latent(mask_soft if args.feather_px > 0 else mask, z0)

        # Init z_t
        if args.start_from == "noisy_orig":
            noise = torch.randn_like(z0)
            z_curr = scheduler.add_noise(
                z0, noise,
                torch.full((z0.size(0),), diff_cfg['num_timesteps'] - 1, device=device)
            )
            print("[info] start_from=noisy_orig")
        else:
            z_curr = torch.randn_like(z0)
            print("[info] start_from=noise")

        # Denoise
        T = diff_cfg['num_timesteps']
        cutoff = int(T * args.blend_keep_ratio)  # how long we enforce copy-back
        print(f"[info] steps={T}, blend_keep_ratio={args.blend_keep_ratio} -> early-enforce steps={cutoff}")

        for t in reversed(range(T)):
            t_b = torch.full((z_curr.size(0),), t, device=device, dtype=torch.long)
            # UNet forward under autocast if --fp16
            with amp_ctx():
                eps = unet(z_curr, t_b, cond_input={'image': z0_cond})
            z_curr, _ = scheduler.sample_prev_timestep(z_curr, eps, t)

            # Copy-back blend (like training) — optionally only in early part
            if t >= (T - cutoff):
                z_curr = z_curr * mask_lat + z0 * (1 - mask_lat)

        # Decode
        if args.cpu_vae:
            out = vae.decode(z_curr.float().cpu())
        else:
            out = vae.decode(z_curr.float())
        out_disp = (out + 1) * 0.5
        save_image(out_disp[0:1].cpu(), args.output, normalize=False)
        print(f"[done] saved: {args.output}")

    # Restore RNG
    if args.fixed_seed is not None:
        torch.set_rng_state(cpu_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(cuda_state, device=device)
