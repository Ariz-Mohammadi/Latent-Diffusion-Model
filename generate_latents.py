import os
import yaml
import torch
from dataset.mammography_dataset import MammographyDataset
from models.vqvae import VQVAE
from torch.utils.data import DataLoader

# Paths
vqvae_ckpt_path = '/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training/vqvae_autoencoder_ckpt.pth'
latent_dir = '/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training/vqvae_latents'
os.makedirs(latent_dir, exist_ok=True)

# Load configuration
with open('/cta/users/undergrad2/StableDiffusion-PyTorch/config/Breast.yaml', 'r') as file:
    config = yaml.safe_load(file)
model_config = config['autoencoder_params']

# Load VQ-VAE model
vqvae = VQVAE(im_channels=3, model_config=model_config).to('cuda:1')
vqvae.load_state_dict(torch.load(vqvae_ckpt_path, map_location='cuda:1'))
vqvae.eval()

# Dataset
dataset = MammographyDataset(
    split='train',
    im_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/Breast-img',
    im_size=256,
    im_channels=3
)
dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

# Generate and save latents
with torch.no_grad():
    for idx, img in enumerate(dataloader):
        img = img.to('cuda:1')
        latents, _ = vqvae.encode(img)
        torch.save(latents.cpu(), os.path.join(latent_dir, f'latents_{idx}.pt'))
