import torch
import yaml
import argparse
import os
import time
import numpy as np
from tqdm import tqdm
from torch.optim import Adam
from dataset.mammography_dataset import MammographyDataset
from torch.utils.data import DataLoader
from models.unet_base import Unet
from models.vqvae import VQVAE
from scheduler.linear_noise_scheduler import LinearNoiseScheduler

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def train(args):
    # Load the config file
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)

    diffusion_config = config['diffusion_params']
    dataset_config = config['dataset_config']
    diffusion_model_config = config['ldm_params']
    autoencoder_model_config = config['autoencoder_params']
    train_config = config['train_params']

    # Create the noise scheduler
    scheduler = LinearNoiseScheduler(num_timesteps=diffusion_config['num_timesteps'],
                                     beta_start=diffusion_config['beta_start'],
                                     beta_end=diffusion_config['beta_end'])

    # Initialize the dataset
    im_dataset = MammographyDataset(
        split='train',
        im_path=dataset_config['im_path'],
        im_size=dataset_config['im_size'],
        im_channels=dataset_config['im_channels'],
        use_latents=train_config['use_latents'],  # Automatically True/False based on Breast.yaml
        latent_path=train_config.get('vqvae_latent_dir_name', None)  # Use latents path if provided
    )

    data_loader = DataLoader(im_dataset,
                             batch_size=train_config['ldm_batch_size'],
                             shuffle=True)

    # Instantiate the model
    model = Unet(im_channels=autoencoder_model_config['z_channels'],
                 model_config=diffusion_model_config).to(device)
    model.train()

    # Load VQ-VAE model if not using precomputed latents
    if not train_config['use_latents']:
        print('Using VQ-VAE model for latent encoding during training...')
        vae = VQVAE(im_channels=dataset_config['im_channels'],
                    model_config=autoencoder_model_config).to(device)
        vae.eval()
        # Load the VQ-VAE checkpoint
        if os.path.exists(train_config['vqvae_autoencoder_ckpt_name']):
            print('Loaded VQ-VAE checkpoint.')
            vae.load_state_dict(torch.load(train_config['vqvae_autoencoder_ckpt_name'], map_location=device))

    # Training parameters
    num_epochs = train_config['ldm_epochs']
    optimizer = Adam(model.parameters(), lr=train_config['ldm_lr'])
    criterion = torch.nn.MSELoss()

    for epoch_idx in range(num_epochs):
        start_time = time.time()
        losses = []

        for im in tqdm(data_loader):
            optimizer.zero_grad()
            im = im.float().to(device)

            # Encode using VQ-VAE if not using precomputed latents
            if not train_config['use_latents']:
                with torch.no_grad():
                    im, _ = vae.encode(im)

            # Add noise
            noise = torch.randn_like(im).to(device)
            t = torch.randint(0, diffusion_config['num_timesteps'], (im.shape[0],)).to(device)
            noisy_im = scheduler.add_noise(im, noise, t)

            #print(f"Shape of input tensor to UNet: {noisy_im.shape}") # this line was for debugging
            # Predict noise and calculate loss
            noise_pred = model(noisy_im, t)
            loss = criterion(noise_pred, noise)
            losses.append(loss.item())

            # Backpropagate and optimize
            loss.backward()
            optimizer.step()

        print(f'Epoch {epoch_idx + 1}/{num_epochs} completed. Loss: {np.mean(losses):.4f}')
        epoch_time = time.time() - start_time
        print(f"Epoch duration: {epoch_time:.2f} seconds")

        # Save model checkpoint every 5 epochs
        if (epoch_idx + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(train_config['task_name'],
                                                        f'ldm_ckpt_epoch_{epoch_idx + 1}.pth'))

    # Save final model checkpoint
    torch.save(model.state_dict(), train_config['ldm_ckpt_name'])
    print('Training complete. Model saved.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DDPM with VQ-VAE latents')
    parser.add_argument('--config', dest='config_path', default='config/Breast.yaml', type=str)
    args = parser.parse_args()
    train(args)
