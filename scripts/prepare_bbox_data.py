"""Run from project root: python scripts/prepare_bbox_data.py --output outputs/bbox_audit_v1"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.config import MFWD_ROOT
from mfwd.data.prepare import prepare_dataset


def main():
    parser = argparse.ArgumentParser(description="Read MFWD, save raw bbox crops and time-area records")
    parser.add_argument("--data-root", type=Path, default=MFWD_ROOT / "data")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside original data")
    parser.add_argument("--min-purity", type=float, default=0.8)
    parser.add_argument("--min-coverage", type=float, default=0.9)
    parser.add_argument("--config", type=Path, help="MFWD source/species JSON config")
    args = parser.parse_args()
    species = None
    if args.config:
        from mfwd.data.source import MFWDSource
        source = MFWDSource.from_config(args.config)
        source.validate_files()
        args.data_root = source.data_root
        species = source.selected_species()
    prepare_dataset(args.data_root, args.output, args.min_purity, args.min_coverage, species)


if __name__ == "__main__":
    main()
