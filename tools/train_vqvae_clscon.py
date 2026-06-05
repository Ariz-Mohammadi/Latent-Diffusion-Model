import yaml
import argparse
import torch
import random
import torchvision
import os
import time
import numpy as np
from tqdm import tqdm
from models.vqvae import VQVAE
from models.lpips import LPIPS
from models.discriminator import Discriminator
from torch.utils.data.dataloader import DataLoader
from dataset.mnist_dataset import MnistDataset
from dataset.celeb_dataset import CelebDataset
from dataset.mammography_clscon_dataset import MammographyClsconDataset  # Updated import
from torch.optim import Adam
from torchvision.utils import make_grid

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

print("PyTorch CUDA version:", torch.version.cuda)
print("Is CUDA available:", torch.cuda.is_available())

def save_latents_per_image(model, dataset, latent_dir, device):
    """
    Generate and save latents for each image individually in the dataset.
    :param model: Trained VQ-VAE model.
    :param dataset: Dataset to encode.
    :param latent_dir: Directory to save latents.
    :param device: Device to run encoding (CPU/GPU).
    """
    os.makedirs(latent_dir, exist_ok=True)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)  # Batch size of 1 to save latents per image
    model.eval()

    with torch.no_grad():
        for idx, data in enumerate(dataloader):
            # Unpack image and label (ignore label for VQ-VAE encoding)
            image = data[0].to(device)  # Data is a tuple (image, label)
            latent, _ = model.encode(image)
            torch.save(latent.cpu(), os.path.join(latent_dir, f'latent_{idx}.pt'))
    print(f"Saved latents for {len(dataset)} images to {latent_dir}")

def train(args):
    # Read the config file
    with open(args.config_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    print(config)

    dataset_config = config['dataset_config']
    autoencoder_config = config['autoencoder_params']
    train_config = config['train_params']

    # Set the desired seed value
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    # Create the model and dataset
    model = VQVAE(im_channels=dataset_config['im_channels'],
                  model_config=autoencoder_config).to(device)

    im_dataset_cls = {
        'mnist': MnistDataset,
        'celebhq': CelebDataset,
        'Breast': MammographyClsconDataset,  # Updated to new dataset class
    }.get(dataset_config['name'])

    im_dataset = im_dataset_cls(split='train',
                                im_path=dataset_config['im_path'],
                                im_size=dataset_config['im_size'],
                                im_channels=dataset_config['im_channels'])

    data_loader = DataLoader(im_dataset,
                             batch_size=train_config['autoencoder_batch_size'],
                             shuffle=True)

    # Create output directories
    if not os.path.exists(train_config['task_name']):
        os.makedirs(train_config['task_name'], exist_ok=True)

    num_epochs = train_config['autoencoder_epochs']

    # L1/L2 loss for Reconstruction
    recon_criterion = torch.nn.MSELoss()
    disc_criterion = torch.nn.MSELoss()

    # No need to freeze lpips as lpips.py takes care of that
    lpips_model = LPIPS().eval().to(device)
    discriminator = Discriminator(im_channels=dataset_config['im_channels']).to(device)

    optimizer_d = Adam(discriminator.parameters(), lr=train_config['autoencoder_lr'], betas=(0.5, 0.999))
    optimizer_g = Adam(model.parameters(), lr=train_config['autoencoder_lr'], betas=(0.5, 0.999))

    disc_step_start = train_config['disc_start']
    step_count = 0

    acc_steps = train_config['autoencoder_acc_steps']
    image_save_steps = train_config['autoencoder_img_save_steps']
    img_save_count = 0

    for epoch_idx in range(num_epochs):
        start_time = time.time()
        recon_losses = []
        codebook_losses = []
        perceptual_losses = []
        disc_losses = []
        gen_losses = []
        losses = []

        optimizer_g.zero_grad()
        optimizer_d.zero_grad()

        for data in tqdm(data_loader):
            step_count += 1
            im = data[0].float().to(device)  # Unpack image from (image, label) tuple, ignore label

            # Fetch autoencoders output (reconstructions)
            model_output = model(im)
            output, z, quantize_losses = model_output

            # Image Saving Logic
            if step_count % image_save_steps == 0 or step_count == 1:
                sample_size = min(8, im.shape[0])
                save_output = torch.clamp(output[:sample_size], -1., 1.).detach().cpu()
                save_output = ((save_output + 1) / 2)
                save_input = ((im[:sample_size] + 1) / 2).detach().cpu()

                grid = make_grid(torch.cat([save_input, save_output], dim=0), nrow=sample_size)
                img = torchvision.transforms.ToPILImage()(grid)
                if not os.path.exists(os.path.join(train_config['task_name'], 'vqvae_autoencoder_samples')):
                    os.makedirs(os.path.join(train_config['task_name'], 'vqvae_autoencoder_samples'), exist_ok=True)
                img.save(os.path.join(train_config['task_name'], 'vqvae_autoencoder_samples',
                                      f'current_autoencoder_sample_{img_save_count}.png'))
                img_save_count += 1
                img.close()

            ######### Optimize Generator ##########
            recon_loss = recon_criterion(output, im)
            recon_losses.append(recon_loss.item())
            recon_loss = recon_loss / acc_steps
            g_loss = (recon_loss +
                      (train_config['codebook_weight'] * quantize_losses['codebook_loss'] / acc_steps) +
                      (train_config['commitment_beta'] * quantize_losses['commitment_loss'] / acc_steps))
            codebook_losses.append(train_config['codebook_weight'] * quantize_losses['codebook_loss'].item())

            if step_count > disc_step_start:
                disc_fake_pred = discriminator(model_output[0])
                disc_fake_loss = disc_criterion(disc_fake_pred,
                                                torch.ones(disc_fake_pred.shape,
                                                           device=disc_fake_pred.device))
                gen_losses.append(train_config['disc_weight'] * disc_fake_loss.item())
                g_loss += train_config['disc_weight'] * disc_fake_loss / acc_steps

            lpips_loss = torch.mean(lpips_model(output, im))
            perceptual_losses.append(train_config['perceptual_weight'] * lpips_loss.item())
            g_loss += train_config['perceptual_weight'] * lpips_loss / acc_steps
            losses.append(g_loss.item())
            g_loss.backward()

            ######### Optimize Discriminator #########
            if step_count > disc_step_start:
                fake = output
                disc_fake_pred = discriminator(fake.detach())
                disc_real_pred = discriminator(im)
                disc_fake_loss = disc_criterion(disc_fake_pred,
                                                torch.zeros(disc_fake_pred.shape,
                                                            device=disc_fake_pred.device))
                disc_real_loss = disc_criterion(disc_real_pred,
                                                torch.ones(disc_real_pred.shape,
                                                           device=disc_real_pred.device))
                disc_loss = train_config['disc_weight'] * (disc_fake_loss + disc_real_loss) / 2
                disc_losses.append(disc_loss.item())
                disc_loss = disc_loss / acc_steps
                disc_loss.backward()
                if step_count % acc_steps == 0:
                    optimizer_d.step()
                    optimizer_d.zero_grad()

            if step_count % acc_steps == 0:
                optimizer_g.step()
                optimizer_g.zero_grad()

        optimizer_d.step()
        optimizer_d.zero_grad()
        optimizer_g.step()
        optimizer_g.zero_grad()

        if len(disc_losses) > 0:
            print(
                'Finished epoch: {} | Recon Loss : {:.4f} | Perceptual Loss : {:.4f} | '
                'Codebook : {:.4f} | G Loss : {:.4f} | D Loss {:.4f}'.
                format(epoch_idx + 1,
                       np.mean(recon_losses),
                       np.mean(perceptual_losses),
                       np.mean(codebook_losses),
                       np.mean(gen_losses),
                       np.mean(disc_losses)))
        else:
            print('Finished epoch: {} | Recon Loss : {:.4f} | Perceptual Loss : {:.4f} | Codebook : {:.4f}'.
                  format(epoch_idx + 1,
                         np.mean(recon_losses),
                         np.mean(perceptual_losses),
                         np.mean(codebook_losses)))

        # Save checkpoints every 2 epochs
        if (epoch_idx + 1) % 5 == 0:
            print(f"Saving checkpoint for epoch {epoch_idx + 1}")
            torch.save(model.state_dict(), os.path.join(train_config['task_name'], f'vqvae_autoencoder_ckpt_epoch_{epoch_idx + 1}.pth'))
            torch.save(discriminator.state_dict(), os.path.join(train_config['task_name'], f'vqvae_discriminator_ckpt_epoch_{epoch_idx + 1}.pth'))

        end_time = time.time()
        epoch_time = end_time - start_time
        print(f"Epoch {epoch_idx + 1}/{num_epochs} completed in {epoch_time:.2f} seconds")

    # Save final checkpoint
    print("Saving final checkpoint...")
    torch.save(model.state_dict(), os.path.join(train_config['task_name'], 'vqvae_final_ckpt.pth'))
    torch.save(discriminator.state_dict(), os.path.join(train_config['task_name'], 'vqvae_discriminator_final_ckpt.pth'))

    # Save latents after training
    if train_config.get('save_latents', False):
        latent_dir = os.path.join(train_config['task_name'], train_config['vqvae_latent_dir_name'])
        save_latents_per_image(model, im_dataset, latent_dir, device)

    print('Done Training...')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for VQ-VAE training')
    parser.add_argument('--config', dest='config_path',
                        default='config/Breast_cls_con.yaml', type=str)  # Updated default
    args = parser.parse_args()
    train(args)