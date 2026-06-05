import torch
import os
import numpy as np

def analyze_latents(latent_dir):
    # Get list of latent files
    latent_files = [f for f in os.listdir(latent_dir) if f.endswith('.pt')]
    if not latent_files:
        raise ValueError(f"No latent files found in {latent_dir}")

    mins, maxs, means, stds = [], [], [], []
    for f in latent_files:
        try:
            latent = torch.load(os.path.join(latent_dir, f))  # Shape: [1, 4, 32, 32]
            latent = latent.squeeze(0)  # Shape: [4, 32, 32]
            mins.append(latent.min().item())
            maxs.append(latent.max().item())
            means.append(latent.mean().item())
            stds.append(latent.std().item())
        except Exception as e:
            print(f"Error loading {f}: {e}")
            continue

    # Compute statistics
    stats = {
        'min': np.min(mins),
        'max': np.max(maxs),
        'mean': np.mean(means),
        'std': np.mean(stds),
        'num_files': len(latent_files)
    }
    return stats

if __name__ == "__main__":
    # Replace with your actual latent directory path from train_vqvae_clscon_4channel.py
    latent_dir = '/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class_joint/vqvae_latents/'  # e.g., 'vqvae_latents'
    stats = analyze_latents(latent_dir)
    print("VQ-VAE Unquantized Latents Statistics:")
    print(f"  Min: {stats['min']:.4f}")
    print(f"  Max: {stats['max']:.4f}")
    print(f"  Mean: {stats['mean']:.4f}")
    print(f"  Std: {stats['std']:.4f}")
    print(f"  Number of latent files: {stats['num_files']}")