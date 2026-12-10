"""Command-line adapter for the public MFWD package."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.mask.preparation import run, period_at

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    from mfwd.mask import prepare
    prepare(args.source, args.output)
