"""Raw bbox crops; no resize/normalization and no overlap-based exclusion."""
from PIL import Image
import numpy as np


def bbox_overlap_area(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    return max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))


def crop_bbox(rgb, semantic, panoptic, bbox, instance_id=None):
    """Return RGB crop, all-plant 0/1 mask, optional target-only 0/1 mask.

    Target-only mask is diagnostic, NOT a default training label when neighbors
    are visible. Bounds follow the dataset author's NumPy half-open slicing.
    """
    x1, y1, x2, y2 = bbox
    width, height = rgb.size
    if semantic.shape != (height, width) or panoptic.shape != semantic.shape:
        raise ValueError("RGB and masks have different shapes")
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Out-of-bounds or empty bbox: {bbox}")
    image = rgb.crop(bbox)
    foreground = (semantic[y1:y2, x1:x2] > 0).astype(np.uint8)
    target = None
    if instance_id is not None:
        target = (panoptic[y1:y2, x1:x2] == instance_id).astype(np.uint8)
    return image, Image.fromarray(foreground), None if target is None else Image.fromarray(target)
