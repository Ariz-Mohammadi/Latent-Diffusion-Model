import os
import sys
import yaml
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as T
from tqdm import tqdm

from models.unet_cond_base import Unet
from models.vqvae import VQVAE
from scheduler.linear_noise_scheduler import LinearNoiseScheduler

print("Code is reading")

# ------------------------
# Utilities
# ------------------------
def load_image(path, im_size):
    img = Image.open(path).convert('L')
    tf = T.Compose([
        T.Resize(im_size),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])  # scale to [-1, 1]
    ])
    return tf(img).unsqueeze(0)  # [1, 1, H, W]

def load_mask(path, im_size):
    mask = Image.open(path).convert('L')
    tf = T.Compose([
        T.Resize(im_size),
        T.ToTensor()
    ])
    mask = (tf(mask) > 0.5).float()  # binarize
    return mask.unsqueeze(0)  # [1, 1, H, W]

# ------------------------
# Sampling function
# ------------------------
def inpaint_tumor(config_path, ckpt_path, vae_ckpt_path,
                  img_path, mask_path, output_path,
                  start_from="noise", fixed_seed=None):

    # Load config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    im_size  = ds_cfg['im_size']

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Load data
    img  = load_image(img_path, im_size).to(device)   # [-1, 1]
    mask = load_mask(mask_path, im_size).to(device)   # {0, 1}

    # Load models
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg).to(device)
    vae.eval()
    vae.load_state_dict(torch.load(vae_ckpt_path, map_location=device))

    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.eval()
    unet.load_state_dict(torch.load(ckpt_path, map_location=device))

    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    # Optional fixed seed
    cpu_state = cuda_state = None
    if fixed_seed is not None:
        cpu_state = torch.get_rng_state()
        if torch.cuda.is_available():
            cuda_state = torch.cuda.get_rng_state(device)
        torch.manual_seed(fixed_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fixed_seed)

    with torch.no_grad():
        # Encode original image to latent
        z_orig, _ = vae.encode(img)
        mask_lat = F.interpolate(mask, size=z_orig.shape[-2:], mode='nearest')

        # Conditioning latent: pixel-space masked image
        masked_img = img * (1 - mask)
        z_cond, _  = vae.encode(masked_img)

        # Start z_t
        if start_from == "noisy_orig":
            noise = torch.randn_like(z_orig)
            z_t = scheduler.add_noise(
                z_orig, noise,
                torch.full((1,), diff_cfg['num_timesteps'] - 1, device=device)
            )
        else:
            z_t = torch.randn_like(z_orig)

        # Reverse process
        for t in tqdm(reversed(range(diff_cfg['num_timesteps'])), desc="Sampling"):
            t_tensor = torch.full((z_t.size(0),), t, device=device, dtype=torch.long)
            eps = unet(z_t, t_tensor, cond_input={'image': z_cond})
            z_t, _ = scheduler.sample_prev_timestep(z_t, eps, t)
            # Keep known pixels from original latent
            z_t = z_t * mask_lat + z_orig * (1 - mask_lat)

        # Decode
        out = vae.decode(z_t)
        out = (out + 1) * 0.5  # to [0, 1]
        save_image(out[0], output_path)
        print(f"Saved result to {output_path}")

    # Restore RNG
    if fixed_seed is not None:
        torch.set_rng_state(cpu_state)
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(cuda_state, device=device)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Tumor removal with inpainting")
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--vae_ckpt", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start_from", choices=["noise", "noisy_orig"], default="noise")
    parser.add_argument("--fixed_seed", type=int, default=None)
    args = parser.parse_args()

    inpaint_tumor(
        args.config, args.ckpt, args.vae_ckpt,
        args.image, args.mask, args.output,
        start_from=args.start_from, fixed_seed=args.fixed_seed
    )


"""
examples:

# Standard SD-inpaint style (pure noise start), reproducible:
python sample_Advinpaint_SDstyle.py \
  --config config/Breast_Advinpaint_VinDr.yaml \
  --ckpt Breast_training_VinDr/best_Advinpaint.pth \
  --vae_ckpt Breast_training_VinDr/vqvae_best_ckpt.pth \
  --image Breast_training_VinDr/ts29_bright.png \
  --mask Breast_training_VinDr/tsm29_bright.png \
  --output inpainted_.png
  --start_from noise \
  --fixed_seed 1234


# Alternative: start from noisy original latent (matches training sampler closer):
python sample_inpaint_SDstyle.py \
  --config config/Breast_inpaint_VinDr.yaml \
  --ckpt runs/inpaint_selfsup/best_Advinpaint.pth \
  --vae_ckpt path/to/vqvae_best_ckpt.pth \
  --image path/to/input.png \
  --mask  path/to/tumor_mask.png \
  --output out_inpaint.png \
  --start_from noisy_orig
"""
