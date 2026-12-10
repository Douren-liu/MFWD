from dataclasses import dataclass, asdict
from argparse import Namespace
from pathlib import Path

from mfwd.results import TrainingResult


@dataclass(frozen=True)
class TrainConfig:
    data: str | Path
    output: str | Path | None = None
    smoke: bool = False
    cache_limit: int | None = None
    validation_only: bool = False
    seed: int | None = None
    batch_size: int | None = None
    cpu_threads: int | None = None
    batch_pause_seconds: float | None = None
    head_epochs: int | None = None
    finetune_max_epochs: int | None = None
    finetune_patience: int | None = None

    def __post_init__(self):
        for name in ('batch_size', 'cpu_threads', 'head_epochs', 'finetune_max_epochs', 'finetune_patience'):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f'{name} must be positive')
        if self.cache_limit is not None and self.cache_limit < 0:
            raise ValueError('cache_limit must be nonnegative')
        if self.batch_pause_seconds is not None and self.batch_pause_seconds < 0:
            raise ValueError('batch_pause_seconds must be nonnegative')


def train(config: TrainConfig):
    """Use protocol defaults unless explicitly overridden by the config."""
    from .training import _run
    options = asdict(config)
    options['data'] = Path(config.data).resolve()
    options['output'] = (Path(config.output).resolve() if config.output else
                         options['data'] / ('smoke' if config.smoke else 'resnet18_All'))
    _run(Namespace(**options))
    return TrainingResult.from_directory(options['output'])
