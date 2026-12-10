"""Prepare auditable native-resolution crops and time/area observations.

No model training, period assignment, split, smoothing, or interpolation here.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import platform

import numpy as np
from PIL import Image

from mfwd.data.annotations import AnnotationIndex, elapsed_days, parse_name
from mfwd.rgb.crop import bbox_overlap_area, crop_bbox
from mfwd.mask.instance_match import match_instances


def write_csv(path, records, fields=None):
    fields = fields or (list(records[0]) if records else ["status"])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_dataset(data_root, output, min_purity=0.8, min_coverage=0.9, species=None):
    data_root, output = Path(data_root).resolve(), Path(output).resolve()
    if not 0 < min_purity <= 1 or not 0 < min_coverage <= 1:
        raise ValueError("Matching thresholds must be in (0, 1]")
    if output.is_relative_to(data_root):
        raise ValueError("Keep output outside the original data directory")
    if output.exists():
        raise FileExistsError(f"Choose a NEW output directory: {output}")
    image_root = data_root / "jpegs"
    semantic_root = data_root / "masks/semantic_segmentation"
    panoptic_root = data_root / "masks/panoptic_segmentation"
    images = sorted(image_root.rglob("*.jpeg"))
    if species is not None:
        from .source import normalize_species
        selected = {normalize_species(s) for s in species}
        images = [p for p in images
                  if normalize_species(p.relative_to(image_root).parts[0]) in selected]
    if not images:
        raise ValueError(f"No images under {image_root}")
    index = AnnotationIndex(data_root / "gt.csv")
    output.mkdir(parents=True)
    for folder in ("rgb", "semantic", "target_diagnostic"):
        (output / folder).mkdir()
    observations, image_rows, issues = [], [], []
    selected_trays = set()
    used_sample_ids = set()

    for number, image_path in enumerate(images, 1):
        relative = image_path.relative_to(image_root)
        rows, name_status, csv_name = index.match_image(image_path, image_root)
        species_folder, tray = relative.parts[:2]
        selected_trays.add(tray)
        _, _, captured = parse_name(image_path.name)
        tray_first = min(index.tray_times[tray]) if index.tray_times[tray] else captured
        semantic_path = (semantic_root / relative).with_suffix(".png")
        panoptic_path = (panoptic_root / relative).with_suffix(".png")
        frame = {"image_path": str(image_path), "folder_species": species_folder,
                 "tray_id": tray, "capture_time": captured.isoformat(),
                 "days_since_tray_first": elapsed_days(captured, tray_first),
                 "csv_filename": csv_name, "name_match_status": name_status,
                 "annotation_count": len(rows), "track_count": len({r.track_id for r in rows}),
                 "panoptic_instance_count": "", "matched_target_count": 0,
                 "overlap_pair_count": 0, "status": "pending"}
        image_rows.append(frame)
        if name_status not in {"exact", "documented_variety_alias"}:
            frame["status"] = "unresolved_csv_match"
            issues.append({"sample": str(relative), "reason": frame["status"], "detail": name_status})
            continue
        try:
            with Image.open(image_path) as source:
                source.load()
                rgb = source.convert("RGB")
            with Image.open(semantic_path) as source:
                if source.mode != "L":
                    raise ValueError(f"Unexpected semantic mode {source.mode}")
                semantic = np.array(source)
            with Image.open(panoptic_path) as source:
                if source.mode != "L":
                    raise ValueError(f"Unexpected panoptic mode {source.mode}")
                panoptic = np.array(source)
            if semantic.shape != (rgb.height, rgb.width) or panoptic.shape != semantic.shape:
                raise ValueError("RGB and mask sizes disagree")
            if not np.all((semantic == 0) | (semantic == 255)):
                raise ValueError("Unexpected semantic values")
            if not np.array_equal(semantic > 0, panoptic > 0):
                raise ValueError("Semantic and panoptic foreground differ")
        except (OSError, ValueError) as error:
            frame["status"] = "invalid_source"
            issues.append({"sample": str(relative), "reason": frame["status"], "detail": str(error)})
            continue
        boxes = [r.bbox for r in rows]
        matches = match_instances(panoptic, boxes, min_purity, min_coverage)
        ids = np.unique(panoptic)
        frame["panoptic_instance_count"] = int(np.count_nonzero(ids))
        duplicate_tracks = Counter(r.track_id for r in rows)
        for row, match in zip(rows, matches):
            if duplicate_tracks[row.track_id] > 1:
                match["status"] = "duplicate_track_in_frame"
        frame["overlap_pair_count"] = sum(
            bbox_overlap_area(a, b) > 0 for i, a in enumerate(boxes) for b in boxes[i + 1:]
        )
        frame["matched_target_count"] = sum(m["status"] == "matched" for m in matches)
        frame["status"] = "checked"
        for row, match in zip(rows, matches):
            track_rows = index.tracks[(tray, row.track_id)]
            track_first = min(r.captured for r in track_rows)
            track_last = max(r.captured for r in track_rows)
            x1, y1, x2, y2 = row.bbox
            sample_id = f"{image_path.stem}__track{int(row.track_id)}__bbox{int(row.bbox_id)}"
            if sample_id in used_sample_ids:
                raise ValueError(f"Duplicate sample ID before saving: {sample_id}")
            used_sample_ids.add(sample_id)
            accepted = match["status"] == "matched"
            item = {
                "sample_id": sample_id, "source_image": str(image_path),
                "source_semantic": str(semantic_path), "source_panoptic": str(panoptic_path),
                "csv_filename": csv_name, "name_match_status": name_status,
                "folder_species": species_folder, "label_id_raw": row.label_id,
                "tray_id": tray, "track_id": row.track_id, "bbox_id": row.bbox_id,
                "capture_time": captured.isoformat(),
                "days_since_tray_first": elapsed_days(captured, tray_first),
                "days_since_track_first": elapsed_days(captured, track_first),
                "track_first_csv": track_first.isoformat(), "track_last_csv": track_last.isoformat(),
                "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
                "crop_width": x2-x1, "crop_height": y2-y1,
                "bbox_overlap_neighbors": sum(bbox_overlap_area(row.bbox, other.bbox) > 0
                                                for other in rows if other is not row),
                "instance_match_status": match["status"],
                "candidate_instance_id": match["instance_id"],
                "instance_id": match["instance_id"] if accepted else "",
                "match_purity": match["purity"], "match_coverage": match["coverage"],
                "plant_area_pixels": match["area_pixels"] if accepted else "",
                "target_pixels_in_crop": match["inside_pixels"] if accepted else "",
                "all_plant_pixels_in_crop": "", "neighbor_pixels_in_crop": "",
                "rgb_crop": "", "semantic_crop": "", "target_diagnostic_crop": "",
                "crop_status": "pending",
            }
            try:
                image_crop, mask_crop, target_crop = crop_bbox(
                    rgb, semantic, panoptic, row.bbox, match["instance_id"] if accepted else None)
                filenames = {"rgb_crop": f"rgb/{sample_id}.png",
                             "semantic_crop": f"semantic/{sample_id}.png"}
                image_crop.save(output / filenames["rgb_crop"], compress_level=1)
                mask_crop.save(output / filenames["semantic_crop"], compress_level=1)
                if target_crop is not None:
                    filenames["target_diagnostic_crop"] = f"target_diagnostic/{sample_id}.png"
                    target_crop.save(output / filenames["target_diagnostic_crop"], compress_level=1)
                item.update(filenames)
                foreground_count = int(np.asarray(mask_crop).sum())
                item["all_plant_pixels_in_crop"] = foreground_count
                if accepted:
                    item["neighbor_pixels_in_crop"] = foreground_count - match["inside_pixels"]
                item["crop_status"] = "saved"
            except ValueError as error:
                item["crop_status"] = "invalid_bbox"
                issues.append({"sample": sample_id, "reason": "invalid_bbox", "detail": str(error)})
            if not accepted:
                issues.append({"sample": sample_id, "reason": "unresolved_instance",
                               "detail": match["status"]})
            observations.append(item)
        rgb.close()
        if number % 100 == 0 or number == len(images):
            print(f"Prepared {number}/{len(images)} images; {len(observations)} observations", flush=True)

    if len({r['sample_id'] for r in observations}) != len(observations):
        raise ValueError("Duplicate sample IDs; output must not be used")
    # All CSV observations for selected trays, including times without local masks.
    timeline = defaultdict(list)
    for filename, records in index.by_filename.items():
        for row in records:
            if row.tray_id in selected_trays:
                timeline[(row.tray_id, row.captured)].append(row)
    frame_counts = []
    for (tray, time), records in sorted(timeline.items()):
        frame_counts.append({"tray_id": tray, "capture_time": time.isoformat(),
                             "days_since_tray_first": elapsed_days(time, min(index.tray_times[tray])),
                             "annotated_track_count": len({r.track_id for r in records})})
    local_by_track = defaultdict(list)
    for row in observations:
        local_by_track[(row["tray_id"], row["track_id"])].append(row)
    tracks = []
    for (tray, track), records in sorted(index.tracks.items()):
        if tray not in selected_trays:
            continue
        times = sorted({r.captured for r in records})
        tray_first, tray_last = min(index.tray_times[tray]), max(index.tray_times[tray])
        local = local_by_track[(tray, track)]
        gaps = [elapsed_days(b, a) for a, b in zip(times, times[1:])]
        tracks.append({"tray_id": tray, "track_id": track,
                       "labels_raw": "|".join(sorted({r.label_id for r in records})),
                       "first_csv": times[0].isoformat(), "last_csv": times[-1].isoformat(),
                       "observation_span_days": elapsed_days(times[-1], times[0]),
                       "starts_after_tray_days": elapsed_days(times[0], tray_first),
                       "ends_before_tray_days": elapsed_days(tray_last, times[-1]),
                       "max_gap_days": max(gaps, default=0), "csv_timepoints": len(times),
                       "local_crop_observations": sum(r["crop_status"] == "saved" for r in local),
                       "reliable_area_observations": sum(r["instance_match_status"] == "matched" for r in local)})
    write_csv(output / "observations.csv", observations)
    write_csv(output / "images.csv", image_rows)
    write_csv(output / "tracks.csv", tracks)
    write_csv(output / "csv_frame_counts.csv", frame_counts)
    write_csv(output / "issues.csv", issues, ["sample", "reason", "detail"])
    write_csv(output / "csv_parse_errors.csv", index.errors, ["row", "filename", "error"])
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(data_root),
        "csv_sha256": sha256_file(data_root / "gt.csv"), "python": platform.python_version(),
        "input_images": len(images), "csv_total_rows": index.row_count,
        "csv_parse_errors": len(index.errors), "selected_trays": sorted(selected_trays),
        "selected_tray_csv_rows": sum(len(v) for v in timeline.values()),
        "local_annotation_observations": len(observations),
        "local_track_pairs": len(local_by_track), "full_csv_track_pairs_in_trays": len(tracks),
        "name_matching": dict(Counter(r["name_match_status"] for r in image_rows)),
        "image_status": dict(Counter(r["status"] for r in image_rows)),
        "instance_matching": dict(Counter(r["instance_match_status"] for r in observations)),
        "crop_status": dict(Counter(r["crop_status"] for r in observations)),
        "crops_with_overlapping_bbox": sum(r["bbox_overlap_neighbors"] > 0 for r in observations),
        "matched_crops_with_neighbor_pixels": sum(isinstance(r["neighbor_pixels_in_crop"], int)
                                                  and r["neighbor_pixels_in_crop"] > 0 for r in observations),
        "min_purity": min_purity, "min_coverage": min_coverage,
        "bbox_convention": "[xmin:xmax), [ymin:ymax); same as original prepare_data.py",
        "area_definition": "Full original-resolution visible target instance pixel count, before crop/resize",
        "semantic_crop_definition": "All visible plant foreground in bbox; 0 background, 1 plant",
        "target_mask_definition": "Diagnostic only; not training label for crops containing neighbors",
        "alias_evidence": "MFWD/prepare_data.py merge_varieties(); original labels preserved",
        "period_labels_assigned": False, "dataset_split_assigned": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary
