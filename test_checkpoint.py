"""
# test_checkpoint.py
import torch
from models.unet_mskcon_base import Unet

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

# Load the checkpoint
checkpoint_path = '/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_mask_cls_con_test/ldm_final.pth'
checkpoint_data = torch.load(checkpoint_path, map_location=device)

# Initialize the Unet model using the saved metadata
model = Unet(im_channels=checkpoint_data['im_channels'],
             model_config=checkpoint_data['model_config']).to(device)

# Load the state dictionary
model.load_state_dict(checkpoint_data['model_state_dict'])
model.eval()

print("Successfully loaded the checkpoint into the Unet model!")
"""
import torch
from models.vqvae import VQVAE
from PIL import Image

# Complete model_config from Breast_mask_cls_con.yaml
model_config = {
    'z_channels': 3,
    'codebook_size': 8192,
    'down_channels': [64, 128, 256, 256],
    'mid_channels': [256, 256],
    'down_sample': [True, True, True],
    'attn_down': [False, False, False],
    'norm_channels': 32,
    'num_heads': 4,
    'num_down_layers': 2,
    'num_mid_layers': 2,
    'num_up_layers': 2,
    'num_headblocks': 1
}

vqvae = VQVAE(im_channels=3, model_config=model_config).to('cuda')
vqvae.load_state_dict(torch.load("/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class/vqvae_final_ckpt.pth")['model_state_dict'])
vqvae.eval()

latent = torch.load("/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class/vqvae_latents/latent_0.pt").cuda()
if latent.ndim == 3:  # [3, 32, 32]
    latent = latent.unsqueeze(0)  # [1, 3, 32, 32]
img = vqvae.decode(latent).mean(dim=1, keepdim=True)  # [1, 1, 256, 256]
Image.fromarray((img[0, 0].cpu().numpy() * 255).astype(np.uint8)).save("latent_test.png")
print("Generated latent_test.png")255).astype(np.uint8)).save("latent_test.png")