import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


def _natural_key(s: str):
    # "12a3" -> [12, 'a', 3] so sorting is human/numeric friendly
    return [int(t) if t.isdigit() else t.lower() for t in re.findall(r'\d+|\D+', s)]

ALLOWED_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


class MammographyInpaintRawDataset(Dataset):
    """
    Loads grayscale mammograms and corresponding tumor masks.

    - Images normalized to [-1, 1]
    - Masks binarized to {0,1}
    - Both resized to (im_size, im_size)
    - Returns: (img: [1,H,W] float in [-1,1], mask: [1,H,W] float in {0,1})
    """
    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        im_size: int = 256,
        threshold: float = 0.5,
        allow_missing: bool = False,   # if True, silently skip images with no mask
        return_paths: bool = False,
    ):
        super().__init__()
        self.image_dir = Path(image_dir)
        self.mask_dir  = Path(mask_dir)
        self.im_size = int(im_size)
        self.threshold = float(threshold)
        self.allow_missing = bool(allow_missing)
        self.return_paths = bool(return_paths)

        # collect image files
        imgs = [f for f in os.listdir(self.image_dir) if f.lower().endswith(ALLOWED_EXTS)]
        imgs.sort(key=_natural_key)

        # pair each image with a mask of the same stem (any ext)
        self.pairs: List[Tuple[Path, Path]] = []
        missing = 0
        for fn in imgs:
            stem = Path(fn).stem
            img_path = self.image_dir / fn

            # try any allowed mask extension
            mpath: Optional[Path] = None
            for ext in ALLOWED_EXTS:
                cand = self.mask_dir / f"{stem}{ext}"
                if cand.exists():
                    mpath = cand
                    break

            if mpath is None:
                if self.allow_missing:
                    missing += 1
                    continue
                else:
                    raise FileNotFoundError(f"Mask not found for '{fn}' under {self.mask_dir}")
            self.pairs.append((img_path, mpath))

        if len(self.pairs) == 0:
            raise RuntimeError(f"No (image, mask) pairs found in {self.image_dir} / {self.mask_dir}")

        if missing and self.allow_missing:
            print(f"[MammographyInpaintRawDataset] Skipped {missing} images without masks.")

        # transforms: bilinear for image, NEAREST for mask
        self.img_tf = T.Compose([
            T.Resize((self.im_size, self.im_size), interpolation=InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),  # [0,1] -> [-1,1]
        ])
        self.mask_tf = T.Compose([
            T.Resize((self.im_size, self.im_size), interpolation=InterpolationMode.NEAREST),
            T.ToTensor(),  # keep as [0,1], then binarize
        ])

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]

        img = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')

        img_t  = self.img_tf(img)                    # [1,H,W] in [-1,1]
        mask_t = self.mask_tf(mask)                  # [1,H,W] in [0,1]
        mask_t = (mask_t >= self.threshold).float()  # binarize, keep {0,1}

        if self.return_paths:
            return img_t, mask_t, str(img_path), str(mask_path)
        return img_t, mask_t
