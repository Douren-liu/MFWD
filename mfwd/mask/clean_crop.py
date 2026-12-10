"""Remove neighbors by rectangular cropping only, never by editing RGB pixels."""
import numpy as np


def clean_box(panoptic, box, instance):
    x1, y1, x2, y2 = box
    target = panoptic == instance
    yy, xx = np.nonzero(target)
    if not len(xx):
        return None, "missing_target"
    tight = (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)
    a, b, c, d = tight
    if a < x1 or b < y1 or c > x2 or d > y2:
        return None, "original_bbox_truncates_target"
    neighbor = (panoptic != 0) & ~target
    if not neighbor[y1:y2, x1:x2].any():
        return box, "unchanged"
    if neighbor[b:d, a:c].any():
        return None, "neighbor_inside_target_envelope"
    # Expand the clean target envelope in a fixed documented order. This is a
    # valid context-preserving rectangle, not a claim of maximum-area optimality.
    occupied = np.flatnonzero(neighbor[b:d, x1:a].any(axis=0))
    a = x1 + int(occupied[-1]) + 1 if len(occupied) else x1
    occupied = np.flatnonzero(neighbor[b:d, c:x2].any(axis=0))
    c = c + int(occupied[0]) if len(occupied) else x2
    occupied = np.flatnonzero(neighbor[y1:b, a:c].any(axis=1))
    b = y1 + int(occupied[-1]) + 1 if len(occupied) else y1
    occupied = np.flatnonzero(neighbor[d:y2, a:c].any(axis=1))
    d = d + int(occupied[0]) if len(occupied) else y2
    assert not neighbor[b:d, a:c].any()
    assert int(target[b:d, a:c].sum()) == len(xx)
    return (a, b, c, d), "recropped"
