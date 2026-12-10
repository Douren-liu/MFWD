import torch
import numpy as np

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


class BasicTransform:
    def __init__(self, image_size):
        self.image_size = image_size

    def __call__(self, image, mask):
        image = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR,
        )

        mask = torch.from_numpy(mask)

        mask = TF.resize(
            mask.unsqueeze(0),
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.NEAREST,
        ).squeeze(0)

        image = TF.to_tensor(image)

        return image, mask.long()