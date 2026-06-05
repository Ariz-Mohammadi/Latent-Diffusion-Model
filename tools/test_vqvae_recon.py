# -*- coding: utf-8 -*-
"""
Encode & Decode New Images with a Trained VQ-VAE

This script expects:
  - A YAML config (e.g. config/VinDr_cls_con.yaml) that contains:
      * dataset_config.im_path       (folder where your new images live)
      * dataset_config.im_size       (e.g. 256)
      * dataset_config.im_channels   (1 or 3)
      * autoencoder_params           (z_channels, etc. must match your trained VQ-VAE)
      * train_params.vqvae_autoencoder_ckpt_name
  - A directory of new images (JPEG/PNG).
  - A trained VQ-VAE checkpoint saved via torch.save(model.state_dict(), ...).

Usage:
  python -m tools.test_vqvae_recon \
    --config   config/VinDr_cls_con.yaml \
    --new-data /path/to/new_images \
    --out-dir  /path/to/recon_results \
    --batch    8 \
    --device   cuda:0

Outputs (under --out-dir):
  latents/latent_<filename>.pt
  reconstructions/<filename>_recon.png

  python -m tools.test_vqvae_recon       --config     config/Breast_clmk_VinDr.yaml       --new-data /cta/users/undergrad2/StableDiffusion-PyTorch/data/VinDr/test_vq/        --out-dir    /cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_VinDr/latent_rec/ --batch    8       --device     cuda:0
"""

import os
import sys
import yaml
import argparse
from glob import glob
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.utils as vutils

# Ensure repo root is on Python path so that "models/" and "dataset/" modules import correctly
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo_root)

from models.vqvae import VQVAE


class NewImageFolder(Dataset):
    """
    Loads all images (jpg/png/bmp) from a folder.
    Applies resize ? ToTensor ? Normalize (to [-1,1]) according to im_channels.
    Returns (image_tensor, filename_without_ext).
    """
    def __init__(self, root_dir, im_size, im_channels):
        super().__init__()
        self.root_dir = root_dir
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        all_paths = []
        for ext in extensions:
            all_paths += glob(os.path.join(root_dir, ext))
        self.paths = sorted(all_paths)
        self.im_size = im_size
        self.im_channels = im_channels

        # Build transform:
        # If im_channels == 3, convert to RGB; if 1, convert to L (grayscale).
        channel_mode = "RGB" if im_channels == 3 else "L"
        self.transform = T.Compose([
            T.Resize((im_size, im_size)),
            T.Lambda(lambda img: img.convert(channel_mode)),
            T.ToTensor(),                                   # [0,1]
            T.Normalize([0.5] * im_channels, [0.5] * im_channels)
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path)
        img_t = self.transform(img)
        img.close()
        filename = os.path.splitext(os.path.basename(path))[0]
        return img_t, filename


def main(args):
    # 1) Load YAML config
    cfg = yaml.safe_load(open(args.config, "r"))
    d_cfg = cfg["dataset_config"]
    ae_cfg = cfg["autoencoder_params"]
    t_cfg = cfg["train_params"]

    # 2) Device selection
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 3) Instantiate VQ-VAE and load checkpoint
    vqvae = VQVAE(im_channels=d_cfg["im_channels"], model_config=ae_cfg).to(device)
    checkpoint_path = t_cfg["vqvae_autoencoder_ckpt_name"]
    if not os.path.isfile(checkpoint_path):
        print("ERROR: checkpoint not found at", checkpoint_path)
        sys.exit(1)
    state_dict = torch.load(checkpoint_path, map_location=device)
    vqvae.load_state_dict(state_dict)
    vqvae.eval()
    print("Loaded VQ-VAE from:", checkpoint_path)

    # 4) Prepare dataset of new images
    dataset = NewImageFolder(
        root_dir    = args.new_data,
        im_size     = d_cfg["im_size"],
        im_channels = d_cfg["im_channels"]
    )
    loader = DataLoader(
        dataset,
        batch_size   = args.batch,
        shuffle      = False,
        num_workers  = min(4, args.batch)
    )
    print(f"Found {len(dataset)} images under {args.new_data}")

    # 5) Make output directories
    latents_dir = os.path.join(args.out_dir, "latents")
    recons_dir  = os.path.join(args.out_dir, "reconstructions")
    os.makedirs(latents_dir, exist_ok=True)
    os.makedirs(recons_dir, exist_ok=True)

    # 6) Loop over images: encode ? decode ? save
    with torch.no_grad():
        for batch_idx, (imgs, filenames) in enumerate(loader):
            imgs = imgs.to(device).float()    # [B, C, H, W]
            # Encode to latent z
            z, _ = vqvae.encode(imgs)         # [B, zC, zH, zW]

            # Save each latent
            for i, fname in enumerate(filenames):
                latent_tensor = z[i].cpu()
                torch.save(latent_tensor, os.path.join(latents_dir, f"{fname}.pt"))

            # Decode back to image space
            recon = vqvae.decode(z)           # [B, C, H, W]
            # Unnormalize from [-1,1] ? [0,1]
            recon = (recon.clamp(-1, 1) + 1) / 2.0

            # Save each reconstructed image as PNG
            for i, fname in enumerate(filenames):
                single = recon[i : i+1]       # [1, C, H, W]
                out_path = os.path.join(recons_dir, f"{fname}_recon.png")
                vutils.save_image(single, out_path)

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):
                done = min((batch_idx + 1) * args.batch, len(dataset))
                print(f"  Processed {done}/{len(dataset)} images")

    print("? All latents saved to:", latents_dir)
    print("? All reconstructions saved to:", recons_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test VQ-VAE Reconstructions")
    parser.add_argument(
        "--config",   required=True,
        help="Path to the YAML used for VQ-VAE training"
    )
    parser.add_argument(
        "--new-data", required=True,
        help="Folder containing new images to encode/decode"
    )
    parser.add_argument(
        "--out-dir",  required=True,
        help="Directory where 'latents/' and 'reconstructions/' will be created"
    )
    parser.add_argument(
        "--batch", type=int, default=4,
        help="Batch size for encoding/decoding (default: 4)"
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="Device to run on (e.g., 'cuda:0' or 'cpu')"
    )
    args = parser.parse_args()
    main(args)
