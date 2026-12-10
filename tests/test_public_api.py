from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18

from mfwd import rgb, mask, classification
from mfwd.data import MFWDSource
from mfwd.mask.unet import UNet


class PublicAPITests(unittest.TestCase):
    def test_rgb_contract_and_no_input_mutation(self):
        array = np.zeros((9, 13, 3), dtype=np.uint8)
        array[2:5, 3:8, 0] = 255
        cropped = rgb.prepare(array, bbox=(3, 2, 8, 5))
        self.assertEqual(cropped.size, (5, 3))
        self.assertTrue(np.all(np.asarray(cropped)[:, :, 0] == 255))
        self.assertEqual(array.shape, (9, 13, 3))
        with self.assertRaises(ValueError):
            rgb.prepare(array, bbox=(-1, 0, 2, 2))
        with self.assertRaises(ValueError):
            rgb.prepare(array.astype(float))

    def test_config_validation_and_source_direct_construction(self):
        self.assertEqual(MFWDSource('.', ['ZEAKJ']).species, ('ZEAMX',))
        with self.assertRaises(ValueError):
            MFWDSource('.', ['ZEAKJ', 'ZEAMX'])
        with self.assertRaises(ValueError):
            mask.TrainConfig('data', 'output', architecture='typo')
        with self.assertRaises(ValueError):
            classification.TrainConfig('data', batch_size=0)

    def test_training_adapters_forward_options_and_return_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'run'
            with patch('mfwd.mask.training._run') as run:
                result = mask.train(mask.TrainConfig('data', out, epochs=2, smoke=True))
            self.assertEqual(run.call_args.args[0].epochs, 2)
            self.assertTrue(run.call_args.args[0].smoke)
            self.assertEqual(result.checkpoint, out / 'best.pt')
            with patch('mfwd.classification.training._run') as run:
                result = classification.train(classification.TrainConfig('data', out, batch_size=3))
            self.assertEqual(run.call_args.args[0].batch_size, 3)
            self.assertEqual(run.call_args.args[0].output, out)
            self.assertEqual(result.output, out)

    def test_mask_prediction_preserves_native_geometry(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'mask.pt'
            model = UNet(4)
            for parameter in model.parameters():
                nn.init.zeros_(parameter)
            torch.save({'model': model.state_dict(), 'config': {'size': 32, 'base': 4}}, path)
            predictor = mask.Predictor(path, threshold=0.4)
            result = predictor.predict(Image.new('RGB', (29, 11)))
            self.assertEqual(result['mask'].shape, (11, 29))
            self.assertEqual(result['mask'].dtype, np.uint8)
            np.testing.assert_allclose(result['probabilities'], 0.5, atol=1e-6)
            self.assertTrue(result['mask'].all())
            result = predictor.predict(np.zeros((17, 19, 3), np.uint8), bbox=(1, 2, 11, 8))
            self.assertEqual(result['mask'].shape, (6, 10))

    def test_classifier_uses_checkpoint_order_and_reuses_model(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'classifier.pt'
            model = resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, 2)
            nn.init.zeros_(model.fc.weight)
            with torch.no_grad():
                model.fc.bias.copy_(torch.tensor([-1., 1.]))
            torch.save({'model': model.state_dict(), 'config': {'classes': ['VIOAR', 'ARTVU']}, 'epoch': 4}, path)
            predictor = classification.Predictor(path)
            original_model = predictor.model
            for image in (Image.new('RGB', (15, 9)), np.zeros((9, 15, 3), np.uint8)):
                result = predictor.predict(image)
                self.assertEqual(result['predicted_species'], 'ARTVU')
                self.assertEqual(list(result['class_probabilities']), ['VIOAR', 'ARTVU'])
                self.assertAlmostEqual(sum(result['class_probabilities'].values()), 1, places=6)
                self.assertIs(original_model, predictor.model)
            # An exported bundle must retain the original class IDs and logits.
            from scripts.export_checkpoint import export
            export(path, Path(temp)/'bundle', 'classification')
            restored = classification.Predictor(Path(temp)/'bundle/best.pt')
            self.assertEqual(restored.predict(image), predictor.predict(image))


if __name__ == '__main__':
    unittest.main()
