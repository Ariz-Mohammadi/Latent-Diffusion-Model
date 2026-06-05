import os
import torch
import torchvision.utils as vutils
from PIL import Image
from torchvision import transforms
from models.vqvae import VQVAE
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import numpy as np

# ==== Hardcoded paths ====
CHECKPOINT_PATH = "/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_VinDr/vqvae_best_ckpt.pth"
IMAGE_DIR = "/cta/users/undergrad2/StableDiffusion-PyTorch/data/VinDr/aug2/"

# ==== VQ-VAE config (match training config) ====
ae_cfg = {
    'z_channels': 4,
    'codebook_size': 16384,
    'down_channels': [64, 128, 256],
    'mid_channels': [256, 256],
    'down_sample': [True, True],
    'attn_down': [False, False],
    'norm_channels': 32,
    'num_heads': 4,
    'num_down_layers': 2,
    'num_mid_layers': 2,
    'num_up_layers': 2
}

# ==== Model setup ====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vqvae = VQVAE(im_channels=1, model_config=ae_cfg).to(device)
vqvae.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
vqvae.eval()

# ==== Image transform ====
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

ssim_scores = []
psnr_scores = []

# ==== Inference ====
for fname in os.listdir(IMAGE_DIR):
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    path = os.path.join(IMAGE_DIR, fname)
    img = Image.open(path).convert("L")
    x = transform(img).unsqueeze(0).to(device)  # [1,1,256,256]

    with torch.no_grad():
        x_recon, _, _ = vqvae(x)

    # Unnormalize for visualization and metrics
    x_vis = (x + 1) / 2
    x_recon_vis = (x_recon + 1) / 2

    # Save side-by-side
    comparison = torch.cat([x_vis, x_recon_vis], dim=3)  # side by side
    out_path = os.path.join(IMAGE_DIR, fname.replace(".png", "_recon.png"))
    vutils.save_image(comparison, out_path)

    # Metrics: convert to numpy and squeeze to [H,W]
    x_np = x_vis.squeeze().cpu().numpy()
    x_recon_np = x_recon_vis.squeeze().cpu().numpy()

    # If shape is (1,256,256), squeeze first axis
    if x_np.ndim == 3 and x_np.shape[0] == 1:
        x_np = x_np[0]
        x_recon_np = x_recon_np[0]

    # SSIM/PSNR
    ssim_val = ssim(x_np, x_recon_np, data_range=1.0)
    psnr_val = psnr(x_np, x_recon_np, data_range=1.0)
    ssim_scores.append(ssim_val)
    psnr_scores.append(psnr_val)

    print(f"{fname}: SSIM={ssim_val:.4f}  PSNR={psnr_val:.2f}")

# Summary stats
if ssim_scores:
    print(f"\nAverage SSIM: {np.mean(ssim_scores):.4f}")
    print(f"Average PSNR: {np.mean(psnr_scores):.2f}")

print("? Reconstruction images and metrics saved.")
