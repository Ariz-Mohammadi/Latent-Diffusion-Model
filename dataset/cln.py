dataset = MammographyMaskViewDataset(
    split='train',
    im_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast',
    mask_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/mask',
    latent_path='/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class/vqvae_latents'
)
for i in [0, 751, 1609, 2322]:  # Start of each class
    print(f"Index {i}: Image: {dataset.images[i]}, Latent: latent_{i}.pt, Mask: {dataset.mask_maps[f'latent_{i}.pt']}, Label: {dataset.labels[i]}")