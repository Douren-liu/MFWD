"""Shared return types for programmatic callers."""
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class TrainingResult:
    output: Path
    checkpoint: Path
    metrics: dict

    @classmethod
    def from_directory(cls, output):
        output = Path(output).resolve()
        metrics = output / 'results.json'
        return cls(output, output / 'best.pt',
                   json.loads(metrics.read_text(encoding='utf-8')) if metrics.exists() else {})
