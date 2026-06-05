import torch
import yaml
import argparse
import os
import time
import numpy as np
import random
from tqdm import tqdm
from torch.optim import Adam
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from dataset.mammography_clmk_dataset import MammographyClsconDataset
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from models.unet_cond_base import Unet
from models.vqvae import VQVAE


# Device configuration
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def train(args):
    # ------------------ Load config ------------------
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    d_cfg    = config['dataset_config']
    diff_cfg = config['diffusion_params']
    ldm_cfg  = config['ldm_params']
    ae_cfg   = config['autoencoder_params']
    t_cfg    = config['train_params']

    # -------------- Reproducibility --------------
    seed = t_cfg.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ------------------ Scheduler ------------------
    scheduler = LinearNoiseScheduler(
        num_timesteps=diff_cfg['num_timesteps'],
        beta_start=diff_cfg['beta_start'],
        beta_end=diff_cfg['beta_end']
    )

    # ---------------- Dataset & Split ----------------
    full_dataset = MammographyClsconDataset(
        split='train',
        im_path=d_cfg['im_path'],
        im_size=d_cfg['im_size'],
        im_channels=d_cfg['im_channels'],
        use_latents=t_cfg['use_latents'],
        latent_path=t_cfg.get('vqvae_latent_dir_name'),
        mask_dir=d_cfg.get('mask_dir')
    )

    val_ratio = d_cfg.get('val_split', 0.0)
    if val_ratio > 0:
        idxs   = list(range(len(full_dataset)))
        labels = [full_dataset.labels[i] for i in idxs]
        train_idxs, val_idxs = train_test_split(
            idxs,
            test_size=val_ratio,
            stratify=labels,
            random_state=seed
        )
        train_dataset = Subset(full_dataset, train_idxs)
        val_dataset   = Subset(full_dataset, val_idxs)
    else:
        train_dataset, val_dataset = full_dataset, None

    train_loader = DataLoader(
        train_dataset,
        batch_size=t_cfg['ldm_batch_size'],
        shuffle=True,
        num_workers=t_cfg.get('num_workers', 4),
        pin_memory=True
    )
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=t_cfg['ldm_batch_size'],
            shuffle=False,
            num_workers=t_cfg.get('num_workers', 4),
            pin_memory=True
        )

    # ------------------ Model ------------------
    model = Unet(
        im_channels=ae_cfg['z_channels'],
        model_config=ldm_cfg
    ).to(device)
    model.train()

    # If encoding on-the-fly, load VQ-VAE
    if not t_cfg['use_latents']:
        vae = VQVAE(
            im_channels=d_cfg['im_channels'],
            model_config=ae_cfg
        ).to(device)
        vae.load_state_dict(torch.load(
            t_cfg['vqvae_autoencoder_ckpt_name'], map_location=device
        ))
        vae.eval()

    # ---------------- Optimizer & Loss ----------------
    optimizer = Adam(
        model.parameters(),
        lr=float(t_cfg['ldm_lr']),
        betas=(0.9, 0.999)
    )
    criterion = torch.nn.MSELoss()

    os.makedirs(t_cfg['task_name'], exist_ok=True)

    # ---------------- Early stopping ----------------
    best_val_loss    = float('inf')
    patience         = t_cfg.get('early_stopping_patience', None)
    patience_counter = 0

    # ---------------- Training loop ----------------
    for epoch in range(1, t_cfg['ldm_epochs'] + 1):
        epoch_losses = []
        start_time   = time.time()

        # -- Training --
        for latent, labels, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{t_cfg['ldm_epochs']}"):
            # Prepare input latent
            if t_cfg['use_latents']:
                z = latent.to(device).float()
            else:
                img = latent.to(device).float()
                with torch.no_grad():
                    z, _ = vae.encode(img)

            labels = labels.to(device)
            masks  = masks.to(device).float()

            # Add noise
            noise = torch.randn_like(z)
            t_vec = torch.randint(
                0, diff_cfg['num_timesteps'], (z.size(0),), device=device
            )
            z_noisy = scheduler.add_noise(z, noise, t_vec)

            # Conditions
            cond = {
                'class': torch.nn.functional.one_hot(
                    labels,
                    num_classes=ldm_cfg['condition_config']['class_condition_config']['num_classes']
                ).float().to(device),
                'image': masks
            }

            # Forward + loss
            pred_noise = model(z_noisy, t_vec, cond_input=cond)
            loss = criterion(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_train_loss = np.mean(epoch_losses)
        print(f"Epoch {epoch} Train Loss: {avg_train_loss:.4f} Time: {time.time()-start_time:.1f}s")

        # -- Validation --
        if val_dataset:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for latent, labels, masks in val_loader:
                    if t_cfg['use_latents']:
                        z = latent.to(device).float()
                    else:
                        img = latent.to(device).float()
                        z, _ = vae.encode(img)

                    labels = labels.to(device)
                    masks  = masks.to(device).float()
                    noise  = torch.randn_like(z)
                    t_vec  = torch.randint(0, diff_cfg['num_timesteps'], (z.size(0),), device=device)
                    z_noisy = scheduler.add_noise(z, noise, t_vec)
                    cond = {
                        'class': torch.nn.functional.one_hot(
                            labels,
                            num_classes=ldm_cfg['condition_config']['class_condition_config']['num_classes']
                        ).float().to(device),
                        'image': masks
                    }
                    pred_noise = model(z_noisy, t_vec, cond_input=cond)
                    val_losses.append(criterion(pred_noise, noise).item())
                avg_val_loss = np.mean(val_losses)
            print(f"Epoch {epoch} Val Loss: {avg_val_loss:.4f}")

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), os.path.join(t_cfg['task_name'], 'ldm_best.pth'))
                patience_counter = 0
                print("  * New best model saved.")
            else:
                if patience is not None:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping at epoch {epoch} (no improvement in {patience} epochs)")
                        break
            model.train()

        # -- Checkpointing --
        if epoch % t_cfg.get('ckpt_interval', 5) == 0:
            ckpt_path = os.path.join(t_cfg['task_name'], f'ldm_ckpt_epoch_{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # ---------------- Final save ----------------
    final_path = t_cfg['ldm_ckpt_name']
    torch.save(model.state_dict(), final_path)
    print(f"DDPM training complete. Final model saved at {final_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train class+mask-conditioned DDPM on VQ-VAE latents'
    )
    parser.add_argument(
        '--config', dest='config_path',
        default='config/Breast_clmk.yaml', type=str
    )
    args = parser.parse_args()
    train(args)
