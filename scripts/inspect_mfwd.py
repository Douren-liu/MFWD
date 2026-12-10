"""List MFWD annotation species and validate selected local data."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfwd.data.source import MFWDSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--check-files', action='store_true')
    parser.add_argument('--output', type=Path, help='Write the complete JSON audit')
    parser.add_argument('--require-all-annotated', action='store_true',
                        help='Also fail when CSV frames are absent from the local subset')
    args = parser.parse_args()
    source = MFWDSource.from_config(args.config)
    if args.check_files or args.require_all_annotated:
        result = source.audit_files()
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        # Keep terminal output compact when a full report was written to disk.
        display = {key: result[key] for key in ('selected_species', 'local_images', 'counts',
                   'local_pairs_complete', 'annotation_coverage_complete')} if args.output else result
        print(json.dumps(display, ensure_ascii=False, indent=2))
        complete = result['annotation_coverage_complete'] if args.require_all_annotated else result['local_pairs_complete']
        return 0 if complete else 1
    result = {'dataset': 'MFWD', 'root': str(source.root),
              'available_species': source.available_species(),
              'selected_species': source.selected_species()}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
