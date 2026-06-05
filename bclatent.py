import torch
import os

latent_dir = '/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class/vqvae_latents'
mapping = {
    'mask_class_0.jpg': 'latent_375.pt',   # RIGHT-CC
    'mask_class_1.jpg': 'latent_1179.pt',  # RIGHT-MLO
    'mask_class_2.jpg': 'latent_1965.pt',  # LEFT-CC
    'mask_class_3.jpg': 'latent_2713.pt'   # LEFT-MLO
}

for mask_name, latent_file in mapping.items():
    latent_path = os.path.join(latent_dir, latent_file)
    if not os.path.exists(latent_path):
        print(f"Error: {latent_path} not found!")
        continue
    latent = torch.load(latent_path)
    if latent.dim() == 4:
        latent = latent.squeeze(0)  # [3, 32, 32]
    torch.save(latent, f'bg_latent_{mask_name.split(".")[0]}.pt')
print("Background latents saved: bg_latent_mask_class_0.pt to bg_latent_mask_class_3.pt")