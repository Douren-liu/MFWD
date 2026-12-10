"""Independent source-pixel and split audit for the frozen clean baseline."""
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import argparse
import json
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.data.prepare import read_csv, sha256_file, write_csv


def verify(root):
    root = Path(root).resolve()
    rows = read_csv(root / "manifest.csv")
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert sha256_file(root / "manifest.csv") == summary["manifest_sha256"]
    assert len({r["sample_id"] for r in rows}) == len(rows)
    grouped, tracks = defaultdict(list), defaultdict(list)
    for row in rows:
        grouped[row["source_image"]].append(row)
        tracks[(row["tray_id"], row["track_id"])].append(row)
    for key, records in tracks.items():
        assert len({r["split"] for r in records}) == 1, f"Track leakage: {key}"
        assert all(sum(r["period"] == p for r in records) >= 3 for p in ("Early", "Middle", "Late"))
    verified = 0
    for index, (source, records) in enumerate(grouped.items(), 1):
        with Image.open(source) as im:
            rgb = np.array(im.convert("RGB"))
        with Image.open(records[0]["source_panoptic"]) as im:
            panoptic = np.array(im)
        for row in records:
            x1, y1, x2, y2 = json.loads(row["clean_box"])
            instance = int(row["instance_id"])
            full_area = int((panoptic == instance).sum())
            target = panoptic[y1:y2, x1:x2] == instance
            assert int(target.sum()) == full_area == int(row["plant_area_pixels"])
            assert not ((panoptic[y1:y2, x1:x2] > 0) & ~target).any()
            with Image.open(root / row["clean_rgb"]) as im:
                assert np.array_equal(np.array(im), rgb[y1:y2, x1:x2])
            with Image.open(root / row["clean_mask"]) as im:
                assert np.array_equal(np.array(im), target.astype(np.uint8))
            first, last, time = (datetime.fromisoformat(row[k]) for k in ("track_first_csv", "track_last_csv", "capture_time"))
            span = (last-first).total_seconds()
            assert span > 20*86400
            relative = (time-first).total_seconds()/span
            expected = "Early" if relative < 1/3 else "Middle" if relative < 2/3 else "Late"
            assert row["period"] == expected
            verified += 1
        if index % 100 == 0 or index == len(grouped):
            print(f"Independent baseline verification {index}/{len(grouped)}", flush=True)
    track_report = []
    for key, records in sorted(tracks.items()):
        times = sorted(datetime.fromisoformat(r["capture_time"]) for r in records)
        gap = max((b-a).total_seconds()/86400 for a, b in zip(times, times[1:]))
        track_report.append({"tray": key[0], "track": key[1], "species": records[0]["folder_species"], "split": records[0]["split"], "clean_max_gap_days": gap, **dict(Counter(r["period"] for r in records))})
    write_csv(root / "split_track_audit.csv", track_report)
    result = {"verified_samples": verified, "verified_tracks": len(tracks), "manifest_sha256": sha256_file(root / "manifest.csv"), "failures": 0,
              "checks": "Saved RGB equals original pixels; full target conserved; no neighbor; binary labels exact; time periods correct; no cross-split tracks; >=3 observations/period",
              "limitation": "This does not certify panoptic biological identity, absence of background leakage, or formal developmental stages."}
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    verify(p.parse_args().data)
