"""Shared RGB input contract: path, PIL image, or uint8 HWC array."""
from pathlib import Path
import numpy as np
from PIL import Image


def prepare(image, bbox=None):
    """Return an owned RGB PIL image, optionally cropped to an integer xyxy box."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            result = opened.convert('RGB')
    elif isinstance(image, Image.Image):
        result = image.convert('RGB').copy()
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('RGB array must be uint8 with shape (height, width, 3)')
        result = Image.fromarray(image.copy())
    else:
        raise TypeError('Expected an image path, PIL image or uint8 RGB array')
    if result.width == 0 or result.height == 0:
        raise ValueError('Image must be nonempty')
    if bbox is not None:
        if len(bbox) != 4 or any(not isinstance(v, (int, np.integer)) for v in bbox):
            raise ValueError('bbox must contain four integer xyxy coordinates')
        x1, y1, x2, y2 = bbox
        if not (0 <= x1 < x2 <= result.width and 0 <= y1 < y2 <= result.height):
            raise ValueError('bbox must stay inside the image')
        result = result.crop(tuple(bbox))
    return result
