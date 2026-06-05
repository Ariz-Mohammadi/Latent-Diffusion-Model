# test_ddpm_vqvae_pipeline.py

"""
Run with:
python test_ddpm_vqvae_pipeline.py \
  --ddpm_checkpoint /path/to/model_epoch_160.pth \
  --vqvae_checkpoint /path/to/vqvae_final_ckpt.pth \
  --output_dir improved_generation_results \
  --guidance_scale 7.5
"""

import torch
import yaml
import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from models.vqvae_4channel import VQVAE
from models.unet_maskview_4channel_improved import Unet
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from torchvision.utils import save_image
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sample_ddpm(model, scheduler, batch_size, im_size, num_classes, class_label, device, guidance_scale=5.0):
    """Generate latent samples using the trained DDPM model with improved class conditioning."""
    model.eval()
    with torch.no_grad():
        # Start with random noise
        x = torch.randn(batch_size, 4, im_size, im_size).to(device) * 0.8  # Reduced noise magnitude
        pred_x0 = None

        for t in tqdm(range(scheduler.num_timesteps - 1, -1, -1), desc="Denoising"):
            t_tensor = torch.full((batch_size,), t, device=device, dtype=torch.long)

            # Always use class conditioning during sampling
            cond_input = {'class': class_label.to(device)}
            pred_noise_cond = model(x, t_tensor, cond_input)

            # For final steps, use stronger guidance to enforce structure
            curr_guidance = guidance_scale
            if t < 50:  # Increase guidance for final steps
                curr_guidance = guidance_scale * 1.5

            # Apply classifier-free guidance
            pred_noise_uncond = model(x, t_tensor, None)
            pred_noise = pred_noise_uncond + curr_guidance * (pred_noise_cond - pred_noise_uncond)
            pred_noise = torch.clamp(pred_noise, -1.0, 1.0)

            # Sample previous timestep
            x, current_pred_x0 = scheduler.sample_prev_timestep(x, pred_noise, t)

            # For final steps, improve stability with direct x0 substitution
            if t < 20:
                # Blend between prediction and noise-based step
                alpha = min(1.0, (20 - t) / 20)  # Gradually increase weight of prediction
                x = alpha * current_pred_x0 + (1 - alpha) * x
                pred_x0 = current_pred_x0

        return pred_x0 if pred_x0 is not None else x


def main(args):
    print("Loading configuration...")
    # Load YAML configuration
    with open("config/Breast_clscon_4channel.yaml", "r") as f:
        config = yaml.safe_load(f)

    ae_config = config['autoencoder_params']
    diffusion_config = config['diffusion_params']
    train_config = config['train_params']
    num_classes = config['ldm_params']['condition_config']['class_condition_config']['num_classes']
    im_size = config['dataset_config']['im_size']
    batch_size = train_config['num_samples']
    grid_rows = train_config['num_grid_rows']

    # Override guidance scale if provided
    guidance_scale = args.guidance_scale if args.guidance_scale is not None else train_config['cf_guidance_scale']
    print(f"Using guidance scale: {guidance_scale}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize and load VQVAE
    print("Loading VQVAE model...")
    vqvae = VQVAE(model_config=ae_config).to(device)
    vqvae_checkpoint = torch.load(args.vqvae_checkpoint, map_location=device)
    if 'model_state_dict' in vqvae_checkpoint:
        vqvae.load_state_dict(vqvae_checkpoint['model_state_dict'])
    else:
        vqvae.load_state_dict(vqvae_checkpoint)
    vqvae.eval()

    # Initialize and load UNet/DDPM model
    print("Loading DDPM model...")
    model = Unet(im_channels=4, model_config=config['ldm_params'], out_channels=4).to(device)
    ddpm_checkpoint = torch.load(args.ddpm_checkpoint, map_location=device)
    if 'model_state_dict' in ddpm_checkpoint:
        model.load_state_dict(ddpm_checkpoint['model_state_dict'])
    else:
        model.load_state_dict(ddpm_checkpoint)
    model.eval()

    # Initialize noise scheduler - REMOVED device parameter
    print("Initializing noise scheduler...")
    scheduler = LinearNoiseScheduler(**diffusion_config)

    # Move scheduler tensors to device manually
    scheduler.betas = scheduler.betas.to(device)
    scheduler.alphas = scheduler.alphas.to(device)
    scheduler.alpha_cum_prod = scheduler.alpha_cum_prod.to(device)
    scheduler.sqrt_alpha_cum_prod = scheduler.sqrt_alpha_cum_prod.to(device)
    scheduler.sqrt_one_minus_alpha_cum_prod = scheduler.sqrt_one_minus_alpha_cum_prod.to(device)

    print(f"Using noise scheduler with {scheduler.num_timesteps} timesteps")

    # Loop over classes and generate samples
    class_names = ['RIGHT-CC', 'RIGHT-MLO', 'LEFT-CC', 'LEFT-MLO']
    for class_idx in range(num_classes):
        print(f"--- Generating samples for class {class_idx} ---")
        class_tensor = torch.full((batch_size,), class_idx, dtype=torch.long, device=device)

        # Generate latents using DDPM
        sampled_latents = sample_ddpm(
            model=model,
            scheduler=scheduler,
            batch_size=batch_size,
            im_size=im_size // 8,
            num_classes=num_classes,
            class_label=class_tensor,
            device=device,
            guidance_scale=guidance_scale
        )

        # Print debug info
        print(f"Sampled latents shape: {sampled_latents.shape}, min: {sampled_latents.min().item()}, max: {sampled_latents.max().item()}, mean: {sampled_latents.mean().item()}")

        # Decode using VQVAE
        with torch.no_grad():
            # Call decode with the necessary parameters
            recon = vqvae.decode(sampled_latents, skip_connections=None, class_ids=class_tensor).cpu()

            # Print debug info about the reconstruction
            print(f"Reconstruction shape: {recon.shape}, min: {recon.min().item()}, max: {recon.max().item()}, mean: {recon.mean().item()}")

            # If the values are very small, try scaling them up
            if recon.max().item() < 0.1:  # If max value is very small
                print("Warning: Very small reconstruction values. Scaling up...")
                recon = recon * 10.0  # Scale up by a factor of 10

            # Ensure values are in a good range for visualization
            recon = torch.clamp(recon, 0.0, 1.0)

        # Save individual images
        os.makedirs(os.path.join(args.output_dir, class_names[class_idx]), exist_ok=True)
        for i in range(recon.size(0)):  # Save all images
            # Save breast channel (first channel)
            save_image(recon[i, 0:1], os.path.join(args.output_dir, class_names[class_idx], f'sample_{i}_breast.png'))

            # Save mask channel (fourth channel)
            save_image(recon[i, 3:4], os.path.join(args.output_dir, class_names[class_idx], f'sample_{i}_mask.png'))

            # Save as RGB visualization (breast in red, mask in green)
            rgb = torch.zeros(3, recon.size(2), recon.size(3))
            rgb[0] = recon[i, 0]  # Red channel - breast
            rgb[1] = recon[i, 3]  # Green channel - mask
            save_image(rgb, os.path.join(args.output_dir, class_names[class_idx], f'sample_{i}_rgb.png'))

            # Also save as numpy array for matplotlib visualization
            img_breast = recon[i, 0].numpy()
            img_mask = recon[i, 3].numpy()

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(img_breast, cmap='gray')
            axes[0].set_title('Breast Tissue')
            axes[0].axis('off')

            axes[1].imshow(img_mask, cmap='gray')
            axes[1].set_title('Mask')
            axes[1].axis('off')

            # Combined visualization
            combined = np.zeros((img_breast.shape[0], img_breast.shape[1], 3))
            combined[:, :, 0] = img_breast  # Red channel
            combined[:, :, 1] = img_mask    # Green channel
            axes[2].imshow(combined)
            axes[2].set_title('Combined (R=Breast, G=Mask)')
            axes[2].axis('off')

            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, class_names[class_idx], f'sample_{i}_visualization.png'))
            plt.close()

        # Save grid of breast images and mask images separately
        breast_imgs = recon[:, 0:1]
        mask_imgs = recon[:, 3:4]

        save_image(breast_imgs, os.path.join(args.output_dir, f'class_{class_names[class_idx]}_breast_samples.png'),
                  nrow=grid_rows, normalize=True)

        save_image(mask_imgs, os.path.join(args.output_dir, f'class_{class_names[class_idx]}_mask_samples.png'),
                  nrow=grid_rows, normalize=True)

        print(f"Saved samples for class {class_idx} ({class_names[class_idx]}).")

    print(f"All samples generated and saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddpm_checkpoint", type=str, required=True, help="Path to the DDPM checkpoint")
    parser.add_argument("--vqvae_checkpoint", type=str, required=True, help="Path to the VQVAE checkpoint")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Classifier-free guidance scale")
    parser.add_argument("--save_intermediate_steps", action="store_true", help="Save intermediate denoising steps")
    parser.add_argument("--normalize_latents", action="store_true", help="Apply normalization to latents")
    parser.add_argument("--norm_type", type=str, choices=["minmax", "std"], default="minmax", help="Type of normalization")

    args = parser.parse_args()
    main(args)