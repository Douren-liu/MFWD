"""Command-line adapter for the public MFWD package."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.classification.training import _run as main

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/classification_local_v1')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--cache-limit',type=int,default=None,help='Maximum cached images per split; default preloads all; 0 disables caching')
    parser.add_argument('--validation-only',action='store_true',help='Train/select on validation; never open or evaluate test images')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--batch-pause-seconds', type=float)
    parser.add_argument('--head-epochs', type=int)
    parser.add_argument('--finetune-max-epochs', type=int)
    parser.add_argument('--finetune-patience', type=int)
    from mfwd.classification import TrainConfig, train
    train(TrainConfig(**vars(parser.parse_args())))
