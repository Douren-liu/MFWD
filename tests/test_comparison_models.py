import unittest
import torch
from mfwd.mask.comparison import build_model, DeepLabV3Plus


class ComparisonModelTests(unittest.TestCase):
    def test_logits_shape_and_finite_backward(self):
        torch.set_num_threads(2)
        for name in ("fcn", "deeplabv3plus"):
            with self.subTest(name=name):
                model, _ = build_model(name)
                model.train()
                logits = model(torch.randn(2, 3, 64, 80))
                self.assertEqual(logits.shape, (2, 1, 64, 80))
                logits.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_v3plus_has_low_level_decoder_and_os16(self):
        model = DeepLabV3Plus().eval()
        with torch.no_grad():
            features = model.backbone(torch.zeros(1, 3, 64, 64))
        self.assertEqual(features["low"].shape[-2:], (16, 16))
        self.assertEqual(features["high"].shape[-2:], (4, 4))
        self.assertEqual(model.low[0].out_channels, 48)
