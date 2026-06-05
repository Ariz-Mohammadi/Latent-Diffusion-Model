# -*- coding: utf-8 -*-

import os
import yaml
import torch
from PIL import Image
import torchvision.transforms as T
from models.vqvae import VQVAE

# 1) Load YAML config (must be the .yaml, not the .pth)
config_path = "/cta/users/undergrad2/StableDiffusion-PyTorch/config/Breast_clmk_VinDr.yaml"
with open(config_path, 'r') as f:
    cfg = yaml.safe_load(f)

dataset_cfg = cfg['dataset_config']
ae_cfg      = cfg['autoencoder_params']
train_cfg   = cfg['train_params']

# 2) Hard-code your folders here
image_dir  = "/cta/users/undergrad2/StableDiffusion-PyTorch/data/VinDr/allVinDr/"
latent_dir = '/cta/users/undergrad2/StableDiffusion-PyTorch/data/VinDr/Newlatents'
# this comes from your YAML now
ckpt_path  = train_cfg['vqvae_autoencoder_ckpt_name']

device = torch.device('cuda:1')
os.makedirs(latent_dir, exist_ok=True)

# 3) Build & load VQ-VAE
vqvae = VQVAE(
    im_channels = dataset_cfg['im_channels'],
    model_config= ae_cfg
).to(device)

state = torch.load(ckpt_path, map_location=device)
vqvae.load_state_dict(state)
vqvae.eval()

# 4) Preprocessing (must match training)
transform = T.Compose([
    T.Resize((dataset_cfg['im_size'], dataset_cfg['im_size'])),
    T.ToTensor(),
])

# 5) Gather & numerically sort your PNGs
files = [fn for fn in os.listdir(image_dir) if fn.lower().endswith('.png')]
files.sort(key=lambda fn: int(os.path.splitext(fn)[0]))  # numeric sort

# 6) Encode each image & save latent_<basename>.pt
with torch.no_grad():
    for fname in files:
        base, _ = os.path.splitext(fname)
        img_p   = os.path.join(image_dir, fname)

        mode = 'L' if dataset_cfg['im_channels'] == 1 else 'RGB'
        img  = Image.open(img_p).convert(mode)
        x    = transform(img).unsqueeze(0).to(device)

        latent, _ = vqvae.encode(x)
        out_p = os.path.join(latent_dir, f'latent_{base}.pt')
        torch.save(latent[0].cpu(), out_p)

print(f"✅ Processed {len(files)} images → saved latents in:\n   {latent_dir}")
