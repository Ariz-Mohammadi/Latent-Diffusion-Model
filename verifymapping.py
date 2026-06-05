import os
import torch
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset

class MammographyMaskViewDataset(Dataset):
    def __init__(self, split, im_path, mask_path, latent_path, im_size=256, im_channels=3):
        self.split = split
        self.im_size = im_size
        self.im_channels = im_channels
        self.mask_path = mask_path
        self.latent_path = latent_path
        self.classes = ['RIGHT-CC', 'RIGHT-MLO', 'LEFT-CC', 'LEFT-MLO']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        self.images, self.labels = self.load_images(im_path)
        self.latent_maps = self.load_latents(latent_path)
        self.mask_maps = self.build_mask_mapping()

        self.mask_transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.float())
        ])

    def load_images(self, im_path):
        assert os.path.exists(im_path), f"Images path {im_path} does not exist."
        images = []
        labels = []
        for class_name in self.classes:
            class_dir = os.path.join(im_path, class_name)
            if os.path.exists(class_dir):
                class_files = sorted(os.listdir(class_dir))
                for f in class_files:
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                        images.append(os.path.join(class_dir, f))
                        labels.append(self.class_to_idx[class_name])
        print(f"Found {len(images)} images across {len(self.classes)} classes.")
        return images, labels

    def load_latents(self, latent_path):
        assert os.path.exists(latent_path), f"Latents path {latent_path} does not exist."
        latents = {}
        for i in range(len(self.images)):
            latent_file = f'latent_{i}.pt'
            latent = torch.load(os.path.join(latent_path, latent_file))
            if latent.dim() == 4:
                latent = latent.squeeze(0)
            latents[latent_file] = latent[0:1]
        print(f"Loaded {len(latents)} latents (1 channel each).")
        return latents

    def build_mask_mapping(self):
        mask_maps = {}
        available_masks = set(os.listdir(self.mask_path))
        for i, img_path in enumerate(self.images):
            img_name = os.path.basename(img_path)
            mask_path = os.path.join(self.mask_path, img_name)
            if os.path.exists(mask_path):
                mask_maps[f'latent_{i}.pt'] = mask_path
            else:
                base_name = img_name.replace(" - Copy", "").strip()
                mask_path = os.path.join(self.mask_path, base_name)
                if base_name in available_masks:
                    mask_maps[f'latent_{i}.pt'] = mask_path
                else:
                    print(f"Warning: Mask for {img_path} not found at {mask_path}")
                    mask_maps[f'latent_{i}.pt'] = None
        print(f"Mapped {len([v for v in mask_maps.values() if v is not None])} masks.")
        return mask_maps

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        latent_key = f'latent_{index}.pt'
        latent = self.latent_maps[latent_key]
        mask_path = self.mask_maps[latent_key]
        mask = Image.open(mask_path).convert('L') if mask_path else torch.zeros(1, 32, 32)
        mask = self.mask_transform(mask)
        label = self.labels[index]
        return latent, mask, label

# Verification
dataset = MammographyMaskViewDataset(
    split='train',
    im_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast',
    mask_path='/cta/users/undergrad2/StableDiffusion-PyTorch/data/Breast/mask',
    latent_path='/cta/users/undergrad2/StableDiffusion-PyTorch/Breast_training_4class/vqvae_latents'
)
for i in [0, 751, 1609, 2322]:
    print(f"Index {i}: Image: {dataset.images[i]}, Latent: latent_{i}.pt, Mask: {dataset.mask_maps[f'latent_{i}.pt']}, Label: {dataset.labels[i]}")