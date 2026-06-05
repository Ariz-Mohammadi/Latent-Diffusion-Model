import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
from torch.utils.data import Dataset

class MammographyClsconDataset(Dataset):
    def __init__(self, split, im_path, im_size=256, im_channels=3,
                 use_latents=False, latent_path=None):
        self.split = split
        self.im_size = im_size
        self.im_channels = im_channels
        self.use_latents = use_latents
        self.latent_path = latent_path
        self.classes = ['RIGHT-CC', 'RIGHT-MLO', 'LEFT-CC', 'LEFT-MLO']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # Load images and labels
        self.images, self.labels = self.load_images(im_path)
        self.latent_maps = {}

        # Transform for raw images
        self.transform = transforms.Compose([
            transforms.Resize((im_size, im_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * im_channels, [0.5] * im_channels)  # Normalize to [-1, 1]
        ])

        # Load latents if specified
        if self.use_latents and latent_path:
            self.latent_maps = self.load_latents(latent_path)
            if len(self.latent_maps) != len(self.images):
                print(f"Warning: Latents and images count mismatch. "
                      f"Found {len(self.latent_maps)} latents and {len(self.images)} images.")
                self.use_latents = False

    def load_images(self, im_path):
        assert os.path.exists(im_path), f"Images path {im_path} does not exist."
        images = []
        labels = []
        for class_name in self.classes:
            class_dir = os.path.join(im_path, class_name)
            if os.path.exists(class_dir):
                for f in os.listdir(class_dir):
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        images.append(os.path.join(class_dir, f))
                        labels.append(self.class_to_idx[class_name])
            else:
                print(f"Warning: Class directory {class_dir} not found.")
        print(f"Found {len(images)} images across {len(self.classes)} classes in {im_path}.")
        return images, labels

    def load_latents(self, latent_path):
        assert os.path.exists(latent_path), f"Latents path {latent_path} does not exist."
        latents = {}
        print(f"Loading latents from {latent_path}...")
        for latent_file in os.listdir(latent_path):
            if latent_file.endswith('.pt'):
                latents[latent_file] = torch.load(os.path.join(latent_path, latent_file))
        print(f"Loaded {len(latents)} latents.")
        return latents

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.use_latents:
            latent_key = f'latent_{index}.pt'
            if latent_key not in self.latent_maps:
                raise KeyError(f"Latent file {latent_key} not found in {self.latent_path}")
            latent = self.latent_maps[latent_key]
            if latent.ndim == 4 and latent.shape[0] == 1:
                latent = latent.squeeze(0)
            # Return latent and label
            label = self.labels[index]
            return latent, label

        # Load raw image if latents are not used
        img_path = self.images[index]
        label = self.labels[index]
        img = Image.open(img_path).convert('RGB' if self.im_channels == 3 else 'L')
        return self.transform(img), label

if __name__ == "__main__":
    dataset = MammographyClsconDataset(
        split='train',
        im_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast',
        im_size=256,
        im_channels=3
    )
    print(f"Dataset size: {len(dataset)}")
    img, lbl = dataset[0]
    print(f"Image shape: {img.shape}, Label: {lbl}")