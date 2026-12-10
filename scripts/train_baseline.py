"""Command-line adapter for the public MFWD package."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.mask.training import select_training_rows
from mfwd.mask.training import _run as main

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--base", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=67)
    p.add_argument("--architecture", choices=("unet", "fcn", "deeplabv3plus"), default="unet")
    p.add_argument("--period", choices=("All", "Early", "Middle", "Late"), default="All")
    p.add_argument("--sampling", choices=("natural", "matched-track"), default="natural")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--batch-pause", type=float, default=0.1, help="Idle seconds after every train/evaluation batch")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--color-mode", choices=("rgb", "gray"), default="rgb")
    p.add_argument("--background-bank", default=None)
    p.add_argument("--background-probability", type=float, default=.5)
    from mfwd.mask import TrainConfig, train
    train(TrainConfig(**vars(p.parse_args())))
