"""Prepare classification data through the package API."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.classification.preparation import prepare

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('outputs/clean_baseline_v1'))
    parser.add_argument('--output', type=Path, default=Path('outputs/classification_local_v1'))
    parser.add_argument('--config', type=Path, required=True)
    args=parser.parse_args()
    return prepare(args.source, args.output, args.config)

if __name__ == '__main__':
    main()
