import os
from pathlib import Path
import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import torchvision.transforms as T

class MammographyInpaintVinDrDataset(Dataset):
    """
    Inpainting dataset aligning latents to tumor masks using the same image order
    as the VQ-VAE dataloader (RIGHT-CC, RIGHT-MLO, LEFT-CC, LEFT-MLO).

    - Latents are stored as 'latent_{idx}.pt' (idx from 0 to N-1).
    - Images in im_path/[CLASS]/X.png correspond in order to latent files.
    - Tumor masks in tumormask_dir/X.png use the image basename X.
    592.png is first image in RIGHT-CC vindr, it will be mapped to latent_0.pt likewise  850.png

    Returns for each sample:
      latent        : torch.Tensor [C, H_lat, W_lat]
      masked_latent : torch.Tensor [C, H_lat, W_lat] (tumor region zeroed)
      mask          : torch.Tensor [1, H_lat, W_lat] (binary tumor mask)

    """
    def __init__(
        self,
        im_path: str,
        tumormask_dir: str,
        latent_path: str,
        im_size: int = 256,
        im_channels: int = 1,
        use_latents: bool = True,
    ):
        super().__init__()
        self.im_path = Path(im_path)
        self.tumormask_dir = Path(tumormask_dir)
        self.latent_path = Path(latent_path)
        self.im_size = im_size
        self.im_channels = im_channels
        self.use_latents = use_latents

        # Classes and image ordering matching VQ-VAE dataloader
        self.classes = ['RIGHT-CC', 'RIGHT-MLO', 'LEFT-CC', 'LEFT-MLO']

        # Build list of image file paths in the correct order
        self.images = []
        for cls in self.classes:
            folder = self.im_path / cls
            if not folder.is_dir():
                raise FileNotFoundError(f"Image folder not found: {folder}")
            # sort numerically by basename
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.jpeg'))]
            files.sort(key=lambda x: int(Path(x).stem))
            for fn in files:
                self.images.append(folder / fn)

        # Load latents map if requested
        self.latent_maps = {}
        if self.use_latents:
            for fn in os.listdir(self.latent_path):
                if fn.endswith('.pt'):
                    tensor = torch.load(self.latent_path / fn)
                    # remove batch dim if present
                    if tensor.ndim == 4 and tensor.shape[0] == 1:
                        tensor = tensor.squeeze(0)
                    self.latent_maps[fn] = tensor
            # Ensure counts match
            if len(self.latent_maps) != len(self.images):
                raise ValueError(
                    f"Count mismatch: {len(self.latent_maps)} latents vs {len(self.images)} images"
                )

        # Mask transform: resize to latent resolution (inferred)
        sample_lat = next(iter(self.latent_maps.values()))
        _, H_lat, W_lat = sample_lat.shape
        self.mask_tf = T.Compose([
            T.Resize((H_lat, W_lat), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx: int):
        # 1) Load latent
        key = f"latent_{idx}.pt"
        if key not in self.latent_maps:
            raise KeyError(f"Missing latent: {key}")
        latent = self.latent_maps[key]

        # 2) Load tumor mask corresponding to image basename
        img_path = self.images[idx]
        base = img_path.stem  # e.g. '592'
        mask_path = self.tumormask_dir / f"{base}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask not found for {img_path}: {mask_path}")
        mask_img = Image.open(mask_path).convert('L')
        mask = self.mask_tf(mask_img).squeeze(0)  # [H_lat, W_lat]
        mask = mask.unsqueeze(0)                  # [1, H_lat, W_lat]

        # 3) Create masked latent (zero-out tumor region)
        masked_latent = latent.clone() * (1 - mask)

        return latent, masked_latent, mask