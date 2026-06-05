
import torch
latent = torch.load('/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training/vqvae_latents/latent_0.pt')
print(latent.shape)  # Should output: [channels, height, width]
