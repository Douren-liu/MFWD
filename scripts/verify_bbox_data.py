"""Verify prepared crops using the installed package implementation."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.data.validation import verify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.input)
    if report["failure_count"] or report["verified_crops"] != report["saved_crop_rows"]:
        raise SystemExit(1)
