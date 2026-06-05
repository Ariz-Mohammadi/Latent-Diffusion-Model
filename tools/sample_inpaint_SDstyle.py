import os
import yaml
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from PIL import Image
from models.unet_cond_base import Unet
from models.vqvae import VQVAE
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
import torchvision.transforms as T
from tqdm import tqdm

def load_image(path, im_size):
    img = Image.open(path).convert('L')
    tf = T.Compose([
        T.Resize(im_size),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])
    return tf(img).unsqueeze(0)  # [1, 1, H, W]

def load_mask(path, im_size):
    mask = Image.open(path).convert('L')
    tf = T.Compose([
        T.Resize(im_size),
        T.ToTensor()
    ])
    # Binarize mask (0 or 1)
    mask = tf(mask)
    mask = (mask > 0.5).float()
    return mask.unsqueeze(0)  # [1, 1, H, W]

def check_tumor_in_breast(img, tumor_mask, threshold=0.01):
    """
    Checks whether the tumor mask overlaps with the breast region (non-background) in the image.
    Assumes breast/background is separated by intensity (background is near -1 after normalization).
    """
    if tumor_mask.sum() == 0:
        print("Warning: Tumor mask is empty! Output will be normal tissue (no tumor inpainted).")
        return True  # Not an error, just a warning.
    # Consider breast region as img > -0.5 (can adjust if needed)
    overlap = (tumor_mask * (img > -0.5).float()).sum()
    if overlap < threshold * tumor_mask.sum():
        print("ERROR: Tumor mask does not overlap with breast region. Aborting.")
        return False
    return True

def sample_inpaint_single(config_path, checkpoint_path, vae_ckpt_path, img_path, mask_path, output_path):
    # Load config
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    ds_cfg   = cfg['dataset_config']
    diff_cfg = cfg['diffusion_params']
    ldm_cfg  = cfg['ldm_params']
    ae_cfg   = cfg['autoencoder_params']
    im_size  = ds_cfg['im_size']
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Load and preprocess image/mask
    img  = load_image(img_path, im_size).to(device)
    mask = load_mask(mask_path, im_size).to(device)

    # Check tumor mask overlap
    if not check_tumor_in_breast(img[0], mask[0]):
        return  # Exit if invalid

    # Load VQ-VAE
    vae = VQVAE(im_channels=ds_cfg['im_channels'], model_config=ae_cfg).to(device)
    vae.eval()
    vae.load_state_dict(torch.load(vae_ckpt_path, map_location=device))

    # Load UNet
    unet = Unet(im_channels=ae_cfg['z_channels'], model_config=ldm_cfg).to(device)
    unet.eval()
    unet.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Noise scheduler
    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    with torch.no_grad():
        # Encode image to latent
        z, _ = vae.encode(img)  # [1, z_channels, 64, 64]
        # Prepare mask in latent space
        mask_lat = F.interpolate(mask, size=z.shape[-2:], mode='nearest')
        z_masked = z * (1 - mask_lat)
        # Start from pure noise
        z_sample = torch.randn_like(z)
        # Reverse DDPM process
        print("Starting DDPM reverse process...")
        for t in tqdm(reversed(range(diff_cfg['num_timesteps'])), desc="DDPM Sampling"):
            t_tensor = torch.full((z_sample.size(0),), t, device=device, dtype=torch.long)
            eps = unet(z_sample, t_tensor, cond_input={'image': z_masked})
            z_sample, _ = scheduler.sample_prev_timestep(z_sample, eps, t)
            # Optionally enforce the mask
            z_sample = z_sample * mask_lat + z * (1 - mask_lat)
        # Decode to image
        img_out = vae.decode(z_sample)
        img_out = (img_out + 1) * 0.5  # [0,1] for saving
        save_image(img_out[0], output_path)
        print(f"Saved inpainted result to: {output_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Single Image Inpainting Sampling Script")
    parser.add_argument('--config', type=str, required=True, help="YAML config file")
    parser.add_argument('--ckpt', type=str, required=True, help="Path to trained UNet checkpoint")
    parser.add_argument('--vae_ckpt', type=str, required=True, help="Path to trained VQ-VAE checkpoint")
    parser.add_argument('--image', type=str, required=True, help="Path to the input image")
    parser.add_argument('--mask', type=str, required=True, help="Path to the binary mask")
    parser.add_argument('--output', type=str, required=True, help="Output filename for result")
    args = parser.parse_args()

    sample_inpaint_single(
        args.config,
        args.ckpt,
        args.vae_ckpt,
        args.image,
        args.mask,
        args.output
    )

"""
python sample_inpaint_SDstyle.py \
  --config config/Breast_inpaint_VinDr.yaml \
  --ckpt Breast_training_VinDr/best_inpaint.pth \
  --vae_ckpt Breast_training_VinDr/vqvae_best_ckpt.pth \
  --image Breast_training_VinDr/ts1.png \
  --mask Breast_training_VinDr/tsm1.png \
  --output inpainted_result.png
"""