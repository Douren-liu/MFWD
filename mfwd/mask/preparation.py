"""Audit clean rectangles, select long tracks and freeze an exploratory split."""
from pathlib import Path
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import random
import sys
import numpy as np
from PIL import Image

from mfwd.mask.clean_crop import clean_box
from mfwd.data.prepare import read_csv, write_csv, sha256_file

PERIODS = ("Early", "Middle", "Late")


def period_at(time, first, last):
    t, f, l = map(datetime.fromisoformat, (time, first, last))
    duration = (l - f).total_seconds()
    if duration <= 0 or not f <= t <= l:
        raise ValueError("Invalid observation interval")
    r = (t - f).total_seconds() / duration
    return PERIODS[min(int(r * 3), 2)], r


def run(source, output, seed=67, minimum=3):
    source, output = Path(source).resolve(), Path(output).resolve()
    verification = json.loads((source / "verification.json").read_text())
    if verification["failure_count"] or verification["observations_sha256"] != sha256_file(source / "observations.csv"):
        raise ValueError("Source manifest must have valid verification")
    output.mkdir(parents=True, exist_ok=False)
    (output / "rgb").mkdir()
    (output / "masks").mkdir()
    rows = read_csv(source / "observations.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source_image"]].append(row)
    audit, clean = [], []
    for index, (image_path, records) in enumerate(grouped.items(), 1):
        with Image.open(records[0]["source_panoptic"]) as im:
            panoptic = np.array(im)
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
        for row in records:
            item = dict(row)
            item.update(clean_status="unreliable_instance", clean_box="", clean_rgb="", clean_mask="")
            if row["instance_match_status"] == "matched":
                box = tuple(int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                instance = int(row["instance_id"])
                selected, status = clean_box(panoptic, box, instance)
                item["clean_status"] = status
                if selected:
                    a, b, c, d = selected
                    mask = (panoptic[b:d, a:c] == instance).astype(np.uint8)
                    assert int(mask.sum()) == int(row["plant_area_pixels"])
                    assert not ((panoptic[b:d, a:c] > 0) & (mask == 0)).any()
                    item["clean_box"] = json.dumps(selected)
                    item["clean_rgb"] = f"rgb/{row['sample_id']}.png"
                    item["clean_mask"] = f"masks/{row['sample_id']}.png"
                    rgb.crop(selected).save(output / item["clean_rgb"])
                    Image.fromarray(mask).save(output / item["clean_mask"])
                    # Verify serialized pixels, not just in-memory construction.
                    with Image.open(output / item["clean_rgb"]) as im:
                        assert np.array_equal(np.array(im), np.array(rgb.crop(selected)))
                    with Image.open(output / item["clean_mask"]) as im:
                        assert np.array_equal(np.array(im), mask)
                    clean.append(item)
            audit.append(item)
        if index % 100 == 0 or index == len(grouped):
            print(f"Clean audit {index}/{len(grouped)}", flush=True)
    write_csv(output / "crop_audit.csv", audit)
    tracks = defaultdict(list)
    for row in clean:
        tracks[(row["tray_id"], row["track_id"])].append(row)
    track_audit, eligible = [], {}
    for track in read_csv(source / "tracks.csv"):
        key = (track["tray_id"], track["track_id"])
        records = tracks[key]
        counts = Counter()
        for row in records:
            row["period"], row["relative_time"] = period_at(row["capture_time"], track["first_csv"], track["last_csv"])
            counts[row["period"]] += 1
        accepted = float(track["observation_span_days"]) > 20 and all(counts[p] >= minimum for p in PERIODS)
        item = dict(track)
        item.update({f"clean_{p}": counts[p] for p in PERIODS})
        item["eligible"] = accepted
        item["selection_reason"] = "eligible" if accepted else ("span_not_over_20_days" if float(track["observation_span_days"]) <= 20 else "insufficient_period_observations")
        track_audit.append(item)
        if accepted:
            eligible[key] = records
    by_species = defaultdict(list)
    for key, records in eligible.items():
        by_species[records[0]["folder_species"]].append(key)
    # Species with >=3 tracks contribute one validation and one test track.
    # Others are training-only. No image-based random split or metric selection.
    rng = random.Random(seed)
    assignments = {}
    for species, keys in sorted(by_species.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        for i, key in enumerate(keys):
            assignments[key] = ("val" if i == 0 else "test" if i == 1 else "train") if len(keys) >= 3 else "train"
    selected = []
    for key, records in eligible.items():
        for row in records:
            row["split"] = assignments[key]
            selected.append(row)
    thresholds = {}
    for species in sorted(by_species):
        areas = [int(r["plant_area_pixels"]) for r in selected if r["folder_species"] == species and r["split"] == "train"]
        lo, hi = min(areas), max(areas)
        thresholds[species] = {"min": lo, "max": hi, "lower": lo + (hi-lo)/3, "upper": lo + 2*(hi-lo)/3}
    for row in selected:
        t = thresholds[row["folder_species"]]
        area = int(row["plant_area_pixels"])
        row["size_group"] = "Small" if area < t["lower"] else "Medium" if area < t["upper"] else "Large"
    if not all(any(r["split"] == s for r in selected) for s in ("train", "val", "test")):
        raise ValueError("Insufficient independent tracks for baseline")
    write_csv(output / "track_selection.csv", track_audit)
    write_csv(output / "manifest.csv", selected)
    intersections = {}
    for s, t in (("train", "val"), ("train", "test"), ("val", "test")):
        intersections[f"{s}_{t}_shared_source_images"] = len({r["source_image"] for r in selected if r["split"] == s} & {r["source_image"] for r in selected if r["split"] == t})
    summary = {"source": str(source), "source_sha256": sha256_file(source / "observations.csv"), "manifest_sha256": sha256_file(output / "manifest.csv"), "seed": seed,
        "crop_counts": dict(Counter(r["clean_status"] for r in audit)), "eligible_tracks": len(eligible), "min_observations_per_period": minimum,
        "split_tracks": dict(Counter(assignments.values())), "split_samples": dict(Counter(r["split"] for r in selected)),
        "counts_split_period": dict(Counter(r["split"]+"/"+r["period"] for r in selected)),
        "test_species": sorted({r["folder_species"] for r in selected if r["split"] == "test"}), "size_thresholds_training_only": thresholds,
        "shared_sources": intersections, "scope": "Exploratory held-out-track baseline within shared trays; not unseen-tray or unseen-species generalization. Long-track and clean-crop selection bias applies.",
        "crop_rule": "Preserve all visible target pixels within original bbox; reject impossible cases; expand clean envelope left/right/top/bottom. No RGB retouching.",
        "period_rule": "Own full CSV time span thirds, span >20 days; relative observation periods, not BBCH or biological age."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


