from pathlib import Path
from .source import MFWDSource
from .prepare import prepare_dataset


def prepare(config, output, *, min_purity=0.8, min_coverage=0.9):
    """Prepare selected MFWD bbox crops; return the output directory."""
    source = config if isinstance(config, MFWDSource) else MFWDSource.from_config(config)
    source.validate_files()
    prepare_dataset(source.data_root, output, min_purity, min_coverage,
                    species=source.selected_species())
    from .validation import verify
    report = verify(output)
    if report['failure_count'] or report['verified_crops'] != report['saved_crop_rows']:
        raise ValueError('Prepared MFWD crops failed verification; inspect verification.json')
    return Path(output).resolve()
