import os
from pathlib import Path

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image

class MammographyInpaintRawDataset(Dataset):
    """
    Dataset for DDPM inpainting trained on raw mammograms:

    - Loads grayscale mammogram PNGs (or JPGs) and their corresponding tumor masks.
    - Resizes both to `im_size`.
    - Normalizes images to [-1,1] for VQ-VAE compatibility.
    - Returns:
        img_t  : Tensor [1, H, W]  (image in [-1,1])
        mask_t : Tensor [1, H, W]  (binary mask in [0,1])
    """
    def __init__(self, image_dir: str, mask_dir: str, im_size: int = 256):
        super().__init__()
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)
        # list all image files, sorted numerically by basename
        self.files = sorted(
            [f for f in os.listdir(self.image_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))],
            key=lambda x: int(Path(x).stem)
        )
        # transforms
        self.img_tf = T.Compose([
            T.Resize(im_size),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])  # normalize to [-1,1]
        ])
        self.mask_tf = T.Compose([
            T.Resize(im_size),
            T.ToTensor()  # mask stays 0-1
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        fn        = self.files[idx]
        img_path  = self.image_dir / fn
        mask_path = self.mask_dir  / fn

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {fn}")

        img  = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img_t  = self.img_tf(img)   # [1, H, W] in [-1,1]
        mask_t = self.mask_tf(mask) # [1, H, W] in [0,1]

        return img_t, mask_t
