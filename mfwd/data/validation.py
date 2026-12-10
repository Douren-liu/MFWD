"""Independently compare saved crops/areas against original files, frame by frame."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image
from mfwd.data.annotations import parse_name
from mfwd.data.prepare import read_csv, sha256_file


def verify(output):
    output = Path(output)
    rows = read_csv(output / "observations.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_image"]].append(row)
    failures, verified, areas = [], 0, 0
    seen_samples = set()
    for number, (source_path, records) in enumerate(grouped.items(), 1):
        with Image.open(source_path) as im:
            rgb = np.array(im.convert("RGB"))
        with Image.open(records[0]["source_semantic"]) as im:
            semantic = np.array(im) > 0
        with Image.open(records[0]["source_panoptic"]) as im:
            panoptic = np.array(im)
        claimed_ids = set()
        for row in records:
            sample_id = row["sample_id"]
            try:
                if sample_id in seen_samples:
                    raise ValueError("duplicate sample ID")
                seen_samples.add(sample_id)
                if row["crop_status"] != "saved":
                    continue
                x1, y1, x2, y2 = (int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                with Image.open(output / row["rgb_crop"]) as im:
                    actual_rgb = np.array(im)
                with Image.open(output / row["semantic_crop"]) as im:
                    actual_mask = np.array(im)
                if not np.array_equal(actual_rgb, rgb[y1:y2, x1:x2]):
                    raise ValueError("RGB crop differs from source")
                if not np.array_equal(actual_mask, semantic[y1:y2, x1:x2].astype(np.uint8)):
                    raise ValueError("semantic crop differs from source")
                if not set(np.unique(actual_mask)).issubset({0, 1}):
                    raise ValueError("non-binary semantic crop")
                if int(actual_mask.sum()) != int(row["all_plant_pixels_in_crop"]):
                    raise ValueError("semantic pixel count mismatch")
                if parse_name(source_path)[2].isoformat() != row["capture_time"]:
                    raise ValueError("timestamp mismatch")
                if min(float(row[k]) for k in ("days_since_track_first", "days_since_tray_first")) < 0:
                    raise ValueError("negative elapsed time")
                if row["instance_match_status"] == "matched":
                    instance = int(row["instance_id"])
                    if instance in claimed_ids:
                        raise ValueError("instance assigned to multiple tracks in one image")
                    claimed_ids.add(instance)
                    area = int(np.count_nonzero(panoptic == instance))
                    if area != int(row["plant_area_pixels"]) or area == 0:
                        raise ValueError("full target area mismatch")
                    target = (panoptic[y1:y2, x1:x2] == instance).astype(np.uint8)
                    with Image.open(output / row["target_diagnostic_crop"]) as im:
                        actual_target = np.array(im)
                    if not np.array_equal(actual_target, target):
                        raise ValueError("target mask differs from source")
                    inside = int(target.sum())
                    if inside != int(row["target_pixels_in_crop"]):
                        raise ValueError("target crop count mismatch")
                    if int(actual_mask.sum()) - inside != int(row["neighbor_pixels_in_crop"]):
                        raise ValueError("neighbor count mismatch")
                    areas += 1
                elif row["plant_area_pixels"] or row["target_diagnostic_crop"]:
                    raise ValueError("unresolved identity must not have accepted target area")
                verified += 1
            except (OSError, ValueError) as error:
                failures.append({"sample_id": sample_id, "error": str(error)})
        if number % 100 == 0 or number == len(grouped):
            print(f"Verified source images {number}/{len(grouped)}", flush=True)
    report = {"manifest_rows": len(rows), "saved_crop_rows": sum(r['crop_status'] == 'saved' for r in rows),
              "verified_crops": verified, "verified_target_areas": areas,
              "observations_sha256": sha256_file(output / "observations.csv"),
              "failure_count": len(failures), "failures": failures,
              "scope": "Exact saved pixels/counts and bookkeeping; does not prove biological identity or annotation truth"}
    (output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


