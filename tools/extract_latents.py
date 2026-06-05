# tools/extract_latents.py
# ================================================================
# Extract and save VQ-VAE latents for all VinDr images
# ================================================================
import os
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from argparse import ArgumentParser

from models.vqvae import VQVAE
from dataset.mammography_clmkVinDr_dataset import MammographyClsconVinDrDataset

def extract_latents(config_path: str,
                    model_ckpt: str,
                    disc_ckpt: str,      # unused but kept for CLI compatibility
                    out_dir: str,
                    device_str: str):
    """
    Loads a trained VQ-VAE checkpoint and runs the encoder over the entire VinDr dataset,
    saving each latent tensor to `out_dir/latent_<idx>.pt`.
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")

    # 1) Load YAML config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg = cfg["dataset_config"]
    ae_cfg      = cfg["autoencoder_params"]

    # 2) Instantiate VQ-VAE and load weights
    vqvae = VQVAE(
        im_channels  = dataset_cfg["im_channels"],
        model_config = ae_cfg
    ).to(device)

    # Load only the VQ-VAE autoencoder weights:
    sd = torch.load(model_ckpt, map_location=device)
    vqvae.load_state_dict(sd, strict=True)
    vqvae.eval()

    # 3) Build the dataset (no latents yet)
    full_dataset = MammographyClsconVinDrDataset(
        split         = "train",
        im_path       = dataset_cfg["im_path"],
        silmask_dir   = dataset_cfg["silmask_dir"],
        tumormask_dir = dataset_cfg["tumormask_dir"],
        im_size       = dataset_cfg["im_size"],
        im_channels   = dataset_cfg["im_channels"],
        use_latents   = False,
        latent_path   = None
    )

    # 4) Single-image DataLoader
    loader = DataLoader(
        full_dataset,
        batch_size  = 1,
        shuffle     = False,
        num_workers = 4,
        pin_memory  = True
    )

    os.makedirs(out_dir, exist_ok=True)
    print(f"Saving latents to {out_dir} �")

    # 5) Iterate and save latents
    with torch.no_grad():
        for idx, (img, _label, _cond) in enumerate(tqdm(loader, desc="Extracting latents")):
            img = img.to(device).float()  # [1, 1, 256, 256]
            # Encode ? returns (quantized_latent, indices, losses_dict)
            latent, _ = vqvae.encode(img)
            # latent: [1, z_channels, H_lat, W_lat]
            latent_cpu = latent.squeeze(0).cpu()  # [z_channels, H_lat, W_lat]

            save_path = os.path.join(out_dir, f"latent_{idx}.pt")
            torch.save(latent_cpu, save_path)

    print("Latent extraction complete.")

if __name__ == "__main__":
    parser = ArgumentParser(description="Extract VQ-VAE latents for VinDr images")
    parser.add_argument(
        "--config", dest="config", type=str, required=True,
        help="Path to YAML config (e.g. config/Breast_clmk_VinDr.yaml)"
    )
    parser.add_argument(
        "--model-ckpt", dest="model_ckpt", type=str, required=True,
        help="Path to trained VQ-VAE autoencoder checkpoint (.pth)"
    )
    parser.add_argument(
        "--disc-ckpt", dest="disc_ckpt", type=str, required=False, default="",
        help="Path to VQ-VAE discriminator checkpoint (unused, for compatibility)"
    )
    parser.add_argument(
        "--out-dir", dest="out_dir", type=str, required=True,
        help="Directory where latents will be saved"
    )
    parser.add_argument(
        "--device", dest="device", type=str, default="cuda:0",
        help="Device to run on, e.g. cuda:0 or cpu"
    )

    args = parser.parse_args()
    extract_latents(
        config_path = args.config,
        model_ckpt  = args.model_ckpt,
        disc_ckpt   = args.disc_ckpt,
        out_dir     = args.out_dir,
        device_str  = args.device
    )
