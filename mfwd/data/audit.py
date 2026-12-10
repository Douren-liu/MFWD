"""Collect all missing files without modifying the source dataset."""
from pathlib import Path

from .annotations import AnnotationIndex, parse_name, VARIETY_TO_SPECIES


def audit_source(source):
    index = AnnotationIndex(source.data_root / 'gt.csv')
    canonical = lambda value: VARIETY_TO_SPECIES.get(value, value)
    available = sorted({canonical(row.label_id) for group in index.tracks.values() for row in group})
    selected = list(source.species) if source.species is not None else available
    image_root = source.data_root / 'jpegs'
    counts = dict.fromkeys(selected, 0)
    missing_masks, invalid_names, present = [], [], set()

    # Traverse the image tree once, even when many species are selected.
    for image in sorted(image_root.rglob('*.jpeg')):
        relative = image.relative_to(image_root)
        species = canonical(relative.parts[0])
        if species not in counts:
            continue
        counts[species] += 1
        try:
            _, tray, captured = parse_name(image.name)
            present.add((species, tray, captured))
        except ValueError as error:
            invalid_names.append({'image': relative.as_posix(), 'error': str(error)})
        for kind in ('semantic_segmentation', 'panoptic_segmentation'):
            mask = Path('masks') / kind / relative.with_suffix('.png')
            if not (source.data_root / mask).is_file():
                missing_masks.append(mask.as_posix())

    # A CSV frame may have several plant rows; report each absent frame once.
    # Canonical species + tray + time handles documented MFWD variety aliases
    # and the extra tray-directory level found in some extracted archives.
    missing_images = []
    for filename in sorted(index.by_filename):
        label, tray, captured = parse_name(filename)
        species = canonical(label)
        if species in counts and (species, tray, captured) not in present:
            missing_images.append(filename + '.jpeg')
    missing_species = [name for name, count in counts.items() if count == 0]
    unknown_species = sorted(set(selected) - set(available))
    local_ok = bool(selected) and not any((missing_masks, missing_species, unknown_species,
                                          invalid_names, index.errors))
    return {
        'dataset': 'MFWD', 'selected_species': selected, 'available_species': available,
        'local_images': counts, 'missing_masks': missing_masks,
        'missing_images': missing_images, 'missing_species': missing_species,
        'unknown_species': unknown_species, 'invalid_image_names': invalid_names,
        'annotation_errors': index.errors, 'local_pairs_complete': local_ok,
        'annotation_coverage_complete': local_ok and not missing_images,
        'counts': {'missing_masks': len(missing_masks), 'missing_images': len(missing_images)},
        'scope': 'Existence audit only; missing_images are CSV frames absent from the local subset. '
                 'Pixel decoding and geometry are checked during preparation.',
    }
