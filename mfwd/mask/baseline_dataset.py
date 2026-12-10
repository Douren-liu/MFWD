"""Clean single-plant crops, letterboxed RGB and binary labels with valid pixels."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def letterbox(image, mask, size):
    w, h = image.size
    ratio = min(size / w, size / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (size-nw)//2, (size-nh)//2
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    target = np.zeros((size, size), dtype=np.uint8)
    valid = np.zeros_like(target)
    rgb[top:top+nh, left:left+nw] = np.array(image.resize((nw, nh), Image.Resampling.BILINEAR))
    target[top:top+nh, left:left+nw] = np.array(mask.resize((nw, nh), Image.Resampling.NEAREST))
    valid[top:top+nh, left:left+nw] = 1
    return rgb, target, valid, (left, top, nw, nh, w, h)


class PlantDataset(Dataset):
    def __init__(self, root, rows, size=320, augment=False, color_mode="rgb"):
        if color_mode not in ("rgb", "gray"):
            raise ValueError("color_mode must be rgb or gray")
        self.color_mode = color_mode
        self.root, self.rows, self.augment = Path(root), rows, augment
        self.cache = []
        for row in rows:
            with Image.open(self.root / row["clean_rgb"]) as im:
                image = im.convert("RGB")
                if color_mode == "gray":
                    # Fixed PIL luminance conversion before resizing; retain 3-channel architecture.
                    image = image.convert("L").convert("RGB")
            with Image.open(self.root / row["clean_mask"]) as im:
                mask = im.copy()
            if not set(np.unique(mask)).issubset({0, 1}):
                raise ValueError("Mask must contain only 0/1")
            self.cache.append(letterbox(image, mask, size))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rgb, target, valid, geometry = self.cache[index]
        if self.augment:
            if torch.rand(()) < .5:
                rgb, target, valid = (np.flip(a, axis=1) for a in (rgb, target, valid))
            if torch.rand(()) < .5:
                rgb, target, valid = (np.flip(a, axis=0) for a in (rgb, target, valid))
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255)
        return x, torch.from_numpy(target.copy()).float().unsqueeze(0), torch.from_numpy(valid.copy()).float().unsqueeze(0), index
