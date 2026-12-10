from pathlib import Path
import subprocess
import tempfile
import unittest
from scripts.check_release import check


class ReleaseCheckTests(unittest.TestCase):
    def test_ignored_assets_are_excluded_but_force_tracked_assets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'.gitignore').write_text('*.pt\n', encoding='utf-8')
            (root/'model.pt').write_bytes(b'test fixture, not a model')
            report = check(root)
            self.assertFalse(any('model.pt' in error for error in report['errors']))
            subprocess.run(['git', 'init', '-q', str(root)], check=True, capture_output=True)
            subprocess.run(['git', '-C', str(root), 'add', '-f', 'model.pt'], check=True, capture_output=True)
            report = check(root)
            self.assertTrue(any('model.pt' in error for error in report['errors']))

    def test_broken_local_document_link_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'README.md').write_text('[Missing](docs/absent.md)', encoding='utf-8')
            self.assertTrue(any('Broken local link' in error for error in check(root)['errors']))
