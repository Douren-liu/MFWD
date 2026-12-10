import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
from mfwd.mask.unet import UNet
from mfwd.mask import Predictor
from scripts.export_checkpoint import export


class CheckpointExportTests(unittest.TestCase):
    def test_portable_bundle_preserves_prediction_and_drops_training_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root/'training.pt'
            torch.save({'model': UNet(4).state_dict(), 'epoch': 3,
                        'optimizer': {'private': 'training only'},
                        'config': {'size': 32, 'base': 4, 'data': '/private/local/dataset'}}, original)
            metadata = export(original, root/'bundle', 'mask')
            saved = torch.load(root/'bundle/best.pt', weights_only=False)
            self.assertNotIn('optimizer', saved)
            self.assertNotIn('data', saved['config'])
            self.assertEqual(metadata['sha256'], hashlib.sha256((root/'bundle/best.pt').read_bytes()).hexdigest())
            image = Image.new('RGB', (24, 18), (50, 100, 20))
            before = Predictor(original).predict(image)
            after = Predictor(root/'bundle/best.pt').predict(image)
            np.testing.assert_array_equal(before['probabilities'], after['probabilities'])
            self.assertNotIn('/private', (root/'bundle/metadata.json').read_text())
            with self.assertRaises(FileExistsError):
                export(original, root/'bundle', 'mask')
