# test_vqvae_latent_manipulation.py
"""
python test_vqvae_latent_manipulation.py --checkpoint /cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class_joint/vqvae_final_ckpt.pth --output_dir latent_tests
"""
import torch
import yaml
import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from models.vqvae_4channel import VQVAE
from dataset.mammography_clscon_4channel import MammographyClsconJointDataset
from torch.utils.data.dataloader import DataLoader

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def manipulate_latents(args):
    with open(args.config_path, 'r') as file:
        config = yaml.safe_load(file)

    dataset_config = config['dataset_config']
    autoencoder_config = config['autoencoder_params']

    # Load the model
    model = VQVAE(im_channels=2, num_classes=4, model_config=autoencoder_config).to(device)
    model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
    model.eval()

    # Load dataset
    test_dataset = MammographyClsconJointDataset(
        split=dataset_config['split'],
        im_path=dataset_config['im_path'],
        mask_path=dataset_config['mask_path'],
        im_size=dataset_config['im_size']
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get a sample
    for sample_idx, (joint_input, label) in enumerate(test_loader):
        if sample_idx >= args.num_samples:
            break

        joint_input = joint_input.float().to(device)
        label = label.to(device)

        # Get original reconstruction
        with torch.no_grad():
            output_orig, _, _ = model(joint_input, label)

            # Get latent representation
            z, skip_connections = model.encode(joint_input, label)
            z_q, _ = model.quantize(z)

            # Create manipulations directory
            manip_dir = os.path.join(args.output_dir, f'sample_{sample_idx}_manipulations')
            os.makedirs(manip_dir, exist_ok=True)

            # Save original input and reconstruction
            save_comparison(joint_input, output_orig, os.path.join(manip_dir, 'original.png'))

            # Manipulate each latent channel
            for channel in range(z_q.shape[1]):
                # Amplify this channel
                z_mod = z_q.clone()
                z_mod[:, channel] *= args.amplification_factor

                # Reconstruct from modified latent
                output_mod = model.decode(z_mod, skip_connections, label)

                # Save comparison
                save_comparison(joint_input, output_mod,
                               os.path.join(manip_dir, f'amplify_channel_{channel}.png'),
                               title=f'Channel {channel} amplified {args.amplification_factor}x')

            # Try noise addition
            for noise_level in [0.1, 0.2, 0.5]:
                z_noise = z_q.clone()
                noise = torch.randn_like(z_noise) * noise_level
                z_noise += noise

                # Reconstruct from noisy latent
                output_noise = model.decode(z_noise, skip_connections, label)

                # Save comparison
                save_comparison(joint_input, output_noise,
                               os.path.join(manip_dir, f'noise_{noise_level}.png'),
                               title=f'Noise level {noise_level}')

            # Try switching latent values between two samples if possible
            if sample_idx < len(test_loader) - 1:
                try:
                    next_joint_input, next_label = next(iter(test_loader))
                    next_joint_input = next_joint_input.float().to(device)
                    next_label = next_label.to(device)

                    # Encode second sample
                    z2, _ = model.encode(next_joint_input, next_label)
                    z_q2, _ = model.quantize(z2)

                    # Swap channels
                    for channel in range(z_q.shape[1]):
                        z_swap = z_q.clone()
                        z_swap[:, channel] = z_q2[:, channel]

                        # Reconstruct from swapped latent
                        output_swap = model.decode(z_swap, skip_connections, label)

                        # Save comparison
                        save_comparison(joint_input, output_swap,
                                       os.path.join(manip_dir, f'swap_channel_{channel}.png'),
                                       title=f'Channel {channel} swapped with other sample')
                except:
                    print("Could not perform sample swapping")

            # Try interpolation between samples if possible
            if sample_idx < len(test_loader) - 1:
                try:
                    # Already have z_q and z_q2 from above
                    for alpha in [0.25, 0.5, 0.75]:
                        z_interp = alpha * z_q + (1 - alpha) * z_q2

                        # Reconstruct from interpolated latent
                        output_interp = model.decode(z_interp, skip_connections, label)

                        # Save comparison
                        save_comparison(joint_input, output_interp,
                                      os.path.join(manip_dir, f'interpolate_{alpha}.png'),
                                      title=f'Interpolation alpha={alpha}')
                except:
                    print("Could not perform interpolation")

            print(f"Processed sample {sample_idx}")

def save_comparison(joint_input, output, filename, title=None):
    """Save a comparison of input and reconstructed images and masks"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Get components
    input_image = joint_input[:, 0:1]
    input_mask = joint_input[:, 1:2]

    if output.shape[1] == 4:
        output_image = output[:, :3].mean(dim=1, keepdim=True)
        output_mask = output[:, 3:4]
    else:
        output_image = output[:, 0:1]
        output_mask = output[:, 1:2] if output.shape[1] > 1 else None

    # Input image and mask
    axes[0, 0].imshow(input_image[0, 0].cpu().numpy(), cmap='gray')
    axes[0, 0].set_title('Input Image')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(input_mask[0, 0].cpu().numpy(), cmap='gray')
    axes[0, 1].set_title('Input Mask')
    axes[0, 1].axis('off')

    # Combined input visualization
    combined_input = input_image[0, 0].cpu().numpy().copy()
    mask_overlay = np.zeros((combined_input.shape[0], combined_input.shape[1], 3))
    mask_overlay[:,:,0] = input_mask[0, 0].cpu().numpy() * 0.7  # Red channel
    axes[0, 2].imshow(combined_input, cmap='gray')
    axes[0, 2].imshow(mask_overlay, alpha=0.5)
    axes[0, 2].set_title('Combined Input (Image + Mask)')
    axes[0, 2].axis('off')

    # Output image and mask
    axes[1, 0].imshow(output_image[0, 0].cpu().numpy(), cmap='gray')
    axes[1, 0].set_title('Reconstructed Image')
    axes[1, 0].axis('off')

    if output_mask is not None:
        axes[1, 1].imshow(output_mask[0, 0].cpu().numpy(), cmap='gray')
        axes[1, 1].set_title('Reconstructed Mask')
        axes[1, 1].axis('off')

        # Combined output visualization
        combined_output = output_image[0, 0].cpu().numpy().copy()
        mask_overlay = np.zeros((combined_output.shape[0], combined_output.shape[1], 3))
        mask_overlay[:,:,0] = output_mask[0, 0].cpu().numpy() * 0.7  # Red channel
        axes[1, 2].imshow(combined_output, cmap='gray')
        axes[1, 2].imshow(mask_overlay, alpha=0.5)
        axes[1, 2].set_title('Combined Output (Image + Mask)')
        axes[1, 2].axis('off')

    if title:
        fig.suptitle(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Manipulate VQ-VAE latent space')
    parser.add_argument('--config', dest='config_path', default='config/Breast_clscon_4channel.yaml', type=str)
    parser.add_argument('--checkpoint', dest='checkpoint_path', required=True, type=str)
    parser.add_argument('--output_dir', default='latent_manipulations', type=str)
    parser.add_argument('--num_samples', default=3, type=int)
    parser.add_argument('--amplification_factor', default=1.5, type=float)
    args = parser.parse_args()
    manipulate_latents(args)