# tools/check_vqvae_reconstruction.py
import torch
import torchvision
import os
import yaml
from torch.utils.data import DataLoader
from models.vqvae_4channel import VQVAE
from dataset.mammography_clscon_4channel import MammographyClsconJointDataset
from tqdm import tqdm

def check_reconstruction(config_path, split='val', num_samples=8, output_dir='vqvae_latents'):
    # Load config
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Config error: {e}")
        return

    # Setup paths with fallbacks
    base_output_dir = config.get('output_dir', 'Breast_training_4class_joint')
    data_dir = config.get('data_dir', '/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast')
    mask_dir = config.get('mask_dir', '/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/masks')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Set output directory
    recon_dir = os.path.join(base_output_dir, output_dir)
    os.makedirs(recon_dir, exist_ok=True)

    # Dataset (load small batch)
    try:
        dataset = MammographyClsconJointDataset(
            split=split,
            im_path=data_dir,
            mask_path=mask_dir,
            im_size=256
        )
        print(f"Loaded {len(dataset)} {split} images")
    except Exception as e:
        print(f"Dataset error: {e}")
        return

    # Take first num_samples
    loader = DataLoader(dataset, batch_size=num_samples, shuffle=True, num_workers=2)

    # Model
    try:
        model = VQVAE(im_channels=2, num_classes=4, model_config=config['model']).to(device)
        checkpoint_path = os.path.join(base_output_dir, 'vqvae_best_ckpt.pth')
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded checkpoint: {checkpoint_path}")
    except Exception as e:
        print(f"Checkpoint error: {e}")
        return
    model.eval()

    # Process one batch
    with torch.no_grad():
        for batch_idx, (joint_input, label) in enumerate(tqdm(loader, desc="Processing")):
            if batch_idx > 0:
                break  # One batch only
            joint_input, label = joint_input.to(device), label.to(device)

            try:
                # Generate latents
                output, z, quantize_losses, encoding_indices = model(joint_input, label)

                # Reconstruct from latents
                B, H, W = len(label), 32, 32
                z_q = model.embedding(encoding_indices).reshape(B, H, W, 4).permute(0, 3, 1, 2)
                recon_output = model.decode(z_q, skip_connections=None, class_ids=label)

                # Save input vs. reconstructed
                input_image = joint_input[:, 0:1]  # [B, 1, 256, 256]
                input_mask = joint_input[:, 1:2]
                recon_image = recon_output[:, :3].mean(dim=1, keepdim=True)
                recon_mask = recon_output[:, 3:]

                # Combine for visualization
                grid = torch.cat([
                    input_image, input_mask,
                    recon_image, recon_mask
                ], dim=0)
                torchvision.utils.save_image(
                    grid,
                    os.path.join(recon_dir, f'{split}_reconstruction.png'),
                    nrow=num_samples,
                    normalize=True
                )

                # Save latents for inspection
                torch.save({
                    'encoding_indices': encoding_indices.cpu(),
                    'labels': label.cpu()
                }, os.path.join(recon_dir, f'{split}_sample_latents.pt'))

                print(f"Saved reconstruction and latents to {recon_dir}")

            except Exception as e:
                print(f"Processing error: {e}")
                return

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/Breast_clscon_4channel.yaml')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--num_samples', type=int, default=8)
    parser.add_argument('--output_dir', type=str, default='vqvae_latents')
    args = parser.parse_args()
    check_reconstruction(args.config, args.split, args.num_samples, args.output_dir)