"""Synthetic ground truth tests; run with unittest, no GPU or test dependency."""
from datetime import datetime
from pathlib import Path
import csv
import importlib.util
import json
import tempfile
import unittest

import numpy as np
from PIL import Image

from mfwd.data.annotations import AnnotationIndex, parse_name
from mfwd.rgb.crop import bbox_overlap_area, crop_bbox
from mfwd.mask.instance_match import match_instances
from mfwd.data.prepare import prepare_dataset, read_csv


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_bbox_data", ROOT/"scripts/verify_bbox_data.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


def make_fixture(base):
    data = base/"data"
    records = []
    for day in (1, 3, 11):
        stem = f"ZEAMX_139837_2021Y11M{day:02d}D_08H00M00S_img"
        csv_stem = stem.replace("ZEAMX_", "ZEAKJ_", 1)
        instance = np.zeros((12, 12), dtype=np.uint8)
        instance[2:6, 2:5] = 1
        instance[2:6, 7:10] = 2
        # Two bbox rectangles overlap, their masks do not.
        boxes = [(1, 1, 7, 8), (6, 1, 11, 8)]
        for folder, extension, array in [
            ("jpegs", ".jpeg", np.repeat((instance*60)[:, :, None], 3, axis=2)),
            ("masks/semantic_segmentation", ".png", (instance > 0).astype(np.uint8)*255),
            ("masks/panoptic_segmentation", ".png", instance),
        ]:
            target = data/folder/"ZEAMX/139837/139837"/(stem+extension)
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(target)
        for track, box in enumerate(boxes, 1):
            records.append({"track_id": str(track), "label_id": "ZEAKJ",
                            "bbox_id": str(day*10+track),
                            **dict(zip(("xmin", "ymin", "xmax", "ymax"), box)),
                            "filename": f"ZEAMX/139837/{csv_stem}", "tray_id": "139837"})
    # An earlier observation without a downloaded pixel mask establishes time origin.
    extra = dict(records[0])
    extra["filename"] = "ZEAMX/139837/ZEAKJ_139837_2021Y10M31D_08H00M00S_img"
    extra["bbox_id"] = "1000"
    records.append(extra)
    with (data/"gt.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    return data


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((10, 12), np.uint8)
        self.mask[2:6, 2:5] = 1
        self.mask[2:6, 7:10] = 2

    def test_overlapping_boxes_can_match_separate_instances(self):
        boxes = [(1, 1, 7, 8), (6, 1, 11, 8)]
        self.assertGreater(bbox_overlap_area(*boxes), 0)
        result = match_instances(self.mask, boxes)
        self.assertEqual([r["status"] for r in result], ["matched", "matched"])
        self.assertEqual([r["area_pixels"] for r in result], [12, 12])

    def test_duplicate_claim_rejected(self):
        results = match_instances(self.mask, [(1, 1, 6, 7)]*2)
        self.assertTrue(all(r["status"] == "duplicate_instance_claim" for r in results))

    def test_tie_rejected(self):
        self.assertEqual(match_instances(self.mask, [(0, 0, 12, 10)])[0]["status"], "tied_candidates")

    def test_partial_target_flagged_not_silently_measured(self):
        result = match_instances(self.mask, [(2, 2, 5, 4)])[0]
        self.assertEqual(result["status"], "low_coverage")
        self.assertEqual(result["area_pixels"], 12)
        self.assertEqual(result["inside_pixels"], 6)

    def test_low_purity_and_empty_boxes(self):
        result = match_instances(self.mask, [(1, 1, 9, 7)])[0]
        self.assertEqual(result["status"], "low_purity")
        self.assertEqual(match_instances(self.mask, [(0, 0, 1, 1)])[0]["status"], "no_foreground")

    def test_crop_retains_neighbor_as_foreground(self):
        semantic = (self.mask > 0).astype(np.uint8)*255
        rgb = Image.fromarray(np.zeros((10, 12, 3), np.uint8))
        im, all_mask, target = crop_bbox(rgb, semantic, self.mask, (1, 1, 11, 7), 1)
        self.assertEqual(im.size, (10, 6))
        self.assertEqual(int(np.asarray(all_mask).sum()), 24)
        self.assertEqual(int(np.asarray(target).sum()), 12)

    def test_invalid_bbox_not_clamped(self):
        rgb = Image.fromarray(np.zeros((10, 12, 3), np.uint8))
        with self.assertRaises(ValueError):
            crop_bbox(rgb, self.mask, self.mask, (-1, 0, 8, 8))
        self.assertEqual(bbox_overlap_area((0, 0, 2, 2), (2, 0, 4, 2)), 0)


class PipelineTests(unittest.TestCase):
    def test_read_match_crop_verify_and_time_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = make_fixture(root)
            index = AnnotationIndex(data/"gt.csv")
            image = sorted((data/"jpegs").rglob("*.jpeg"))[0]
            rows, status, _ = index.match_image(image, data/"jpegs")
            self.assertEqual(status, "documented_variety_alias")
            self.assertEqual(rows[0].label_id, "ZEAKJ")
            out = root/"prepared"
            summary = prepare_dataset(data, out)
            self.assertEqual(summary["crop_status"], {"saved": 6})
            self.assertEqual(summary["instance_matching"], {"matched": 6})
            self.assertEqual(summary["crops_with_overlapping_bbox"], 6)
            observations = read_csv(out/"observations.csv")
            self.assertEqual(float(observations[0]["days_since_tray_first"]), 1.0)
            self.assertNotIn("period", observations[0])
            self.assertNotIn("split", observations[0])
            report = verifier.verify(out)
            self.assertEqual(report["failure_count"], 0)
            self.assertEqual(report["verified_crops"], 6)
            self.assertEqual(report["verified_target_areas"], 6)
            # Intentional corruption is caught, including on-disk output checks.
            path = out/observations[0]["semantic_crop"]
            with Image.open(path) as im:
                broken = np.array(im)
            broken[0, 0] = 1 - broken[0, 0]
            Image.fromarray(broken).save(path)
            self.assertEqual(verifier.verify(out)["failure_count"], 1)
            with self.assertRaises(FileExistsError):
                prepare_dataset(data, out)

    def test_unverified_alias_not_accepted_as_documented(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = make_fixture(root)
            text = (data/"gt.csv").read_text(encoding="utf-8").replace("ZEAKJ_", "UNKNOWN_")
            (data/"gt.csv").write_text(text, encoding="utf-8")
            index = AnnotationIndex(data/"gt.csv")
            image = sorted((data/"jpegs").rglob("*.jpeg"))[0]
            self.assertEqual(index.match_image(image, data/"jpegs")[1], "unverified_time_candidate")

    def test_filename_parsing(self):
        label, tray, time = parse_name("ARTVU/132801/ARTVU_132801_2021Y08M02D_12H42M52S_img")
        self.assertEqual((label, tray), ("ARTVU", "132801"))
        self.assertEqual(time, datetime(2021, 8, 2, 12, 42, 52))
        with self.assertRaises(ValueError):
            parse_name("not_a_mfwd_name.jpeg")


if __name__ == "__main__":
    unittest.main()
