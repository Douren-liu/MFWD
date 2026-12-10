from dataclasses import dataclass, asdict
from pathlib import Path
from argparse import Namespace

from mfwd.results import TrainingResult


@dataclass(frozen=True)
class TrainConfig:
    data: str | Path
    output: str | Path
    epochs: int = 40
    patience: int = 8
    size: int = 320
    batch: int = 4
    base: int = 16
    lr: float = 0.001
    seed: int = 67
    architecture: str = 'unet'
    period: str = 'All'
    sampling: str = 'natural'
    smoke: bool = False
    resume: bool = False
    batch_pause: float = 0.1
    cpu_threads: int = 4
    color_mode: str = 'rgb'
    background_bank: str | Path | None = None
    background_probability: float = 0.5

    def __post_init__(self):
        if min(self.epochs, self.patience, self.size, self.batch, self.base, self.cpu_threads) < 1:
            raise ValueError('Training sizes, epochs and patience must be positive')
        if self.size < 16 or self.lr <= 0 or self.batch_pause < 0:
            raise ValueError('Require size >= 16, lr > 0 and batch_pause >= 0')
        if self.base % 4:
            raise ValueError('base must be divisible by 4 for U-Net GroupNorm')
        for value, choices in [(self.architecture, ('unet', 'fcn', 'deeplabv3plus')),
                               (self.period, ('All', 'Early', 'Middle', 'Late')),
                               (self.sampling, ('natural', 'matched-track')),
                               (self.color_mode, ('rgb', 'gray'))]:
            if value not in choices:
                raise ValueError(f'{value!r} must be one of {choices}')
        if not 0 <= self.background_probability <= 1:
            raise ValueError('background_probability must be in [0, 1]')


def prepare(source, output, *, seed=67, minimum=3):
    """Create clean RGB/mask crops and track splits from prepared bbox data."""
    from .preparation import run
    if minimum < 1:
        raise ValueError('minimum must be positive')
    run(source, output, seed=seed, minimum=minimum)
    return Path(output).resolve()


def train(config: TrainConfig):
    """Train on CUDA with validation selection; return checkpoint and metrics."""
    from .training import _run
    options = asdict(config)
    for key in ('data', 'output', 'background_bank'):
        if options[key] is not None:
            options[key] = str(Path(options[key]).resolve())
    _run(Namespace(**options))
    return TrainingResult.from_directory(config.output)
