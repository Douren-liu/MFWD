"""Conservative per-frame bbox-to-instance matching, never assume ID = track ID."""
from collections import Counter
import numpy as np


def match_instances(mask, boxes, min_purity=0.8, min_coverage=0.9):
    """boxes: list of (xmin,ymin,xmax,ymax), right/bottom exclusive.

    Each bbox selects the instance with most pixels inside it. Require dominance
    (purity) and inclusion of the full instance (coverage). Duplicate claims and
    ties are rejected rather than resolved arbitrarily. Rejection affects target
    area analysis only; it does not discard otherwise valid semantic crops.
    """
    if mask.ndim != 2 or mask.dtype.kind not in "bui" or mask.min() < 0:
        raise ValueError("Expected a nonnegative integer instance mask")
    ids, counts = np.unique(mask, return_counts=True)
    areas = {int(i): int(n) for i, n in zip(ids, counts) if i != 0}
    results = []
    height, width = mask.shape
    for x1, y1, x2, y2 in boxes:
        result = {"status": "invalid_bbox", "instance_id": None,
                  "purity": 0.0, "coverage": 0.0, "area_pixels": None,
                  "inside_pixels": None}
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            results.append(result)
            continue
        crop = mask[y1:y2, x1:x2]
        present, frequencies = np.unique(crop[crop > 0], return_counts=True)
        if not len(present):
            result["status"] = "no_foreground"
            results.append(result)
            continue
        maximum = int(frequencies.max())
        winners = present[frequencies == maximum]
        if len(winners) != 1:
            result["status"] = "tied_candidates"
            results.append(result)
            continue
        instance = int(winners[0])
        purity = maximum / int(frequencies.sum())
        coverage = maximum / areas[instance]
        result.update(instance_id=instance, purity=purity, coverage=coverage,
                      area_pixels=areas[instance], inside_pixels=maximum)
        result["status"] = ("low_purity" if purity < min_purity else
                            "low_coverage" if coverage < min_coverage else "matched")
        results.append(result)
    claims = Counter(r["instance_id"] for r in results if r["instance_id"] is not None)
    for result in results:
        if result["instance_id"] is not None and claims[result["instance_id"]] > 1:
            result["status"] = "duplicate_instance_claim"
    return results
