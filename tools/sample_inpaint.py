#!/usr/bin/env python
import os, sys
sys.path.insert(0, os.path.abspath(os.getcwd()))

import yaml, argparse, torch, torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from models.unet_cond_base import Unet
from models.vqvae            import VQVAE
from scheduler.linear_noise_scheduler import LinearNoiseScheduler

def load_image(path, size, device):
    img = Image.open(path).convert('L')
    tf  = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),             # [0,1]
        transforms.Normalize([0.5],[0.5])  # ? [-1,1]
    ])
    return tf(img).unsqueeze(0).to(device)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',   required=True)
    p.add_argument('--ckpt',     required=True)
    p.add_argument('--vae_ckpt', required=True)
    p.add_argument('--image',    required=True)
    p.add_argument('--mask',     required=True)
    p.add_argument('--out',      default='inpaint.png')
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config,'r'))
    ds, diff, ldm, ae = cfg['dataset_config'], cfg['diffusion_params'], cfg['ldm_params'], cfg['autoencoder_params']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(">> Loading U-Net from:", args.ckpt)
    unet = Unet(im_channels=ae['z_channels'], model_config=ldm).to(device)
    unet.load_state_dict(torch.load(args.ckpt, map_location=device)); unet.eval()

    print(">> Loading VQ-VAE from:", args.vae_ckpt)
    vae  = VQVAE(im_channels=ds['im_channels'], model_config=ae).to(device)
    vae.load_state_dict(torch.load(args.vae_ckpt, map_location=device)); vae.eval()

    sched = LinearNoiseScheduler(
        num_timesteps=diff['num_timesteps'],
        beta_start=diff['beta_start'],
        beta_end  =diff['beta_end']
    )

    img = load_image(args.image, ds['im_size'], device)
    msk = load_image(args.mask,  ds['im_size'], device)
    msk = (msk + 1) * 0.5  # [-1,1]?[0,1]
    print(f">> Raw mask sum (pixels white): {msk.sum().item():.1f}")

    with torch.no_grad():
        z0, _ = vae.encode(img)
    print(f">> z0 stats: min {z0.min().item():.3f}, max {z0.max().item():.3f}")

    mask_lat = F.interpolate(msk, size=z0.shape[-2:], mode='nearest')
    print(f">> mask_lat sum at latent resolution: {mask_lat.sum().item():.1f}")

    # initialize with noise
    T     = diff['num_timesteps'] - 1
    noise = torch.randn_like(z0 * (1-mask_lat))
    t0    = torch.full((1,), T, device=device, dtype=torch.long)
    z_t   = sched.add_noise(z0 * (1-mask_lat), noise, t0)

    # sampling
    for t in reversed(range(diff['num_timesteps'])):
        t_b = torch.full((1,), t, device=device, dtype=torch.long)
        with torch.no_grad():
            eps = unet(z_t, t_b, cond_input={'image': mask_lat})
        z_prev,_ = sched.sample_prev_timestep(z_t, eps, t)
        z_t      = z_prev * mask_lat + z0 * (1 - mask_lat)

    with torch.no_grad():
        recon = vae.decode(z_t)
    recon = (recon + 1) * 0.5
    save_image(recon, args.out, normalize=False)
    print(">> Saved:", args.out)

if __name__=='__main__':
    main()


"""
python -m tools.sample_inpaint \
  --config   config/Breast_inpaint_VinDr.yaml \
  --ckpt     Breast_training_VinDr/best_model.pth \
  --vae-ckpt Breast_training_VinDr/vqvae_best_ckpt.pth \
  --image    data/VinDr/300_m.png \
  --mask     data/VinDr/643.png \
  --out      data/VinDr/300_inpaint.png \
  --guidance 4.0

"""