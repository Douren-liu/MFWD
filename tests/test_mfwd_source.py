import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from mfwd.data.source import MFWDSource
from mfwd.data.prepare import prepare_dataset, read_csv
from scripts.prepare_local_classification import main as prepare_classification
from test_bbox_pipeline import make_fixture


class MFWDSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_fixture(self.root)
        self.config = self.root / 'source.json'
        self.config.write_text(json.dumps({'dataset': 'MFWD', 'root': '.',
                                           'species': ['ZEAKJ']}), encoding='utf-8')
        # Replace the mapping instead of clearing the process environment.
        # On Windows, restoring empty Git config values via putenv can drop them.
        env = patch('os.environ', dict(os.environ, MFWD_ROOT=''))
        env.start()
        self.addCleanup(env.stop)

    def test_alias_selection_relative_root_and_masks(self):
        source = MFWDSource.from_config(self.config)
        self.assertEqual(source.root, self.root.resolve())
        self.assertEqual(source.selected_species(), ['ZEAMX'])
        self.assertEqual(source.validate_files(), {'ZEAMX': 3})

    def test_all_and_environment_override(self):
        self.config.write_text(json.dumps({'dataset': 'MFWD', 'root': 'missing',
                                           'species': 'all'}), encoding='utf-8')
        with patch.dict(os.environ, {'MFWD_ROOT': str(self.root)}):
            self.assertEqual(MFWDSource.from_config(self.config).selected_species(), ['ZEAMX'])

    def test_unknown_species_and_non_mfwd_rejected(self):
        with self.assertRaisesRegex(ValueError, 'not in MFWD'):
            MFWDSource(self.root, ('UNKNOWN',)).selected_species()
        self.config.write_text('{"dataset": "Other"}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Only the MFWD'):
            MFWDSource.from_config(self.config)

    def test_missing_mask_rejected(self):
        mask = next((self.root / 'data/masks/panoptic_segmentation').rglob('*.png'))
        mask.unlink()
        with self.assertRaises(FileNotFoundError):
            MFWDSource.from_config(self.config).validate_files()

    def test_audit_collects_all_missing_masks_and_distinguishes_subset(self):
        source = MFWDSource.from_config(self.config)
        report = source.audit_files()
        self.assertTrue(report['local_pairs_complete'])
        self.assertFalse(report['annotation_coverage_complete'])
        self.assertEqual(len(report['missing_images']), 1)  # Earlier CSV-only frame.
        masks = sorted((self.root/'data/masks').rglob('*.png'))[:3]
        expected = {p.relative_to(self.root/'data').as_posix() for p in masks}
        for path in masks:
            path.unlink()
        report = source.audit_files()
        self.assertEqual(set(report['missing_masks']), expected)
        self.assertEqual(report['counts']['missing_masks'], 3)
        self.assertFalse(report['local_pairs_complete'])

    def test_audit_reports_each_absent_frame_once(self):
        image = next((self.root/'data/jpegs').rglob('*.jpeg'))
        image.unlink()
        report = MFWDSource.from_config(self.config).audit_files()
        self.assertEqual(len(report['missing_images']), 2)
        self.assertEqual(report['local_images']['ZEAMX'], 2)

    def test_audit_cli_writes_full_report_before_failure(self):
        from scripts.inspect_mfwd import main
        path = next((self.root/'data/masks').rglob('*.png'))
        path.unlink()
        output = self.root/'audit.json'
        with patch('sys.argv', ['audit', '--config', str(self.config), '--check-files', '--output', str(output)]):
            self.assertEqual(main(), 1)
        self.assertEqual(json.loads(output.read_text())['counts']['missing_masks'], 1)

    def test_selected_species_reaches_crop_preparation(self):
        out = self.root / 'prepared'
        prepare_dataset(self.root / 'data', out, species=['ZEAMX'])
        self.assertEqual(len(read_csv(out / 'observations.csv')), 6)
        with self.assertRaisesRegex(ValueError, 'No images'):
            prepare_dataset(self.root / 'data', self.root / 'empty', species=['ARTVU'])

    def test_public_preparation_produces_required_verification(self):
        from mfwd import data
        output = data.prepare(MFWDSource.from_config(self.config), self.root / 'public')
        report = json.loads((output / 'verification.json').read_text(encoding='utf-8'))
        self.assertEqual(report['failure_count'], 0)
        self.assertEqual(report['verified_crops'], 6)
        import hashlib
        self.assertEqual(report['observations_sha256'],
                         hashlib.sha256((output / 'observations.csv').read_bytes()).hexdigest())

    def test_configured_classes_reach_frozen_training_protocol(self):
        source = self.root / 'clean'
        source.mkdir()
        rows = []
        for index, split in enumerate(('train', 'val', 'test')):
            Image.new('RGB', (4, 4), (index * 60, 10, 20)).save(source / f'{split}.png')
            Image.new('L', (4, 4), 1).save(source / f'{split}_mask.png')
            rows.append(dict(sample_id=split, tray_id='139837', track_id=str(index),
                             split=split, period='Early', capture_time='2021-11-01T08:00:00',
                             source_image=split, clean_box='0,0,4,4', target_pixels_in_crop='16',
                             label_id_raw='ZEAKJ', folder_species='ZEAMX',
                             clean_rgb=f'{split}.png', clean_mask=f'{split}_mask.png'))
        with (source / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        out = self.root / 'classification'
        with patch('sys.argv', ['prepare', '--source', str(source), '--output', str(out),
                                '--config', str(self.config)]):
            prepare_classification()
        protocol = json.loads((out / 'protocol.json').read_text(encoding='utf-8'))
        self.assertEqual(protocol['classes'], ['ZEAMX'])
        self.assertIn('1-output', protocol['model'])
        self.assertEqual({row['class_id'] for row in read_csv(out / 'manifest.csv')}, {'0'})


if __name__ == '__main__':
    unittest.main()
