"""Local MFWD source selection; no dataset download or implicit species list."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

from .annotations import AnnotationIndex, VARIETY_TO_SPECIES


def normalize_species(value):
    return VARIETY_TO_SPECIES.get(value, value)


@dataclass(frozen=True)
class MFWDSource:
    root: Path
    species: tuple[str, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, 'root', Path(self.root).expanduser().resolve())
        if self.species is not None:
            if isinstance(self.species, str) or not self.species or not all(
                isinstance(s, str) and s and s.strip() == s for s in self.species
            ):
                raise ValueError('species must be a nonempty sequence of codes, or None for all')
            species = tuple(normalize_species(s) for s in self.species)
            if len(set(species)) != len(species):
                raise ValueError('Duplicate species after MFWD variety normalization')
            object.__setattr__(self, 'species', species)

    @classmethod
    def from_config(cls, path):
        path = Path(path).resolve()
        config = json.loads(path.read_text(encoding='utf-8'))
        if config.get('dataset') != 'MFWD':
            raise ValueError('Only the MFWD dataset is supported')
        unknown = set(config) - {'dataset', 'root', 'species'}
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        root_value = os.environ.get('MFWD_ROOT') or config.get('root')
        if not isinstance(root_value, str) or not root_value.strip():
            raise ValueError('Set root in the config or MFWD_ROOT in the environment')
        root = Path(root_value).expanduser()
        if not root.is_absolute():
            root = path.parent / root
        selected = config.get('species')
        if selected != 'all':
            if not isinstance(selected, list) or not selected or not all(
                isinstance(s, str) and s.strip() == s and s for s in selected
            ):
                raise ValueError('species must be "all" or a nonempty list of MFWD codes')
            selected = tuple(normalize_species(s) for s in selected)
            if len(set(selected)) != len(selected):
                raise ValueError('Duplicate species after MFWD variety normalization')
        return cls(root.resolve(), None if selected == 'all' else selected)

    @property
    def data_root(self):
        return self.root / 'data'

    def available_species(self):
        index = AnnotationIndex(self.data_root / 'gt.csv')
        if index.errors:
            raise ValueError(f'MFWD annotation errors: {index.errors[:3]}')
        return sorted({normalize_species(row.label_id)
                       for rows in index.tracks.values() for row in rows})

    def selected_species(self):
        available = self.available_species()
        selected = list(self.species) if self.species is not None else available
        missing = set(selected) - set(available)
        if missing:
            raise ValueError(f'Species not in MFWD annotations: {sorted(missing)}')
        if not selected:
            raise ValueError('No MFWD species selected')
        return selected

    def validate_files(self):
        """Require local RGB and corresponding masks for each selected species."""
        report = self.audit_files()
        if report['unknown_species'] or report['annotation_errors'] or report['invalid_image_names']:
            raise ValueError('Invalid MFWD selection or annotations; inspect audit_files()')
        if report['missing_species'] or not report['selected_species']:
            raise ValueError(f"No local MFWD RGB images for {report['missing_species']}")
        if report['missing_masks']:
            raise FileNotFoundError(f"Missing MFWD mask: {self.data_root / report['missing_masks'][0]}; "
                                    f"{len(report['missing_masks'])} missing masks total. Use audit_files().")
        return report['local_images']

    def audit_files(self):
        """Return every missing local mask and absent annotated RGB frame."""
        from .audit import audit_source
        return audit_source(self)
