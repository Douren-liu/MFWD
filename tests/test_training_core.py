import unittest
import numpy as np
from PIL import Image
import torch
from mfwd.mask.baseline_dataset import letterbox
from mfwd.mask.engine import segmentation_loss, overlap_metrics, aggregate
from mfwd.mask.unet import UNet


class TrainingTests(unittest.TestCase):
    def test_padding_does_not_affect_loss_or_gradients(self):
        x = torch.zeros((1, 1, 8, 8), requires_grad=True)
        y = torch.zeros_like(x)
        valid = torch.zeros_like(x)
        valid[:, :, 2:6, 2:6] = 1
        other = x.detach().clone()
        other[valid == 0] = 100
        self.assertAlmostEqual(segmentation_loss(x, y, valid).item(), segmentation_loss(other, y, valid).item())
        segmentation_loss(x, y, valid).backward()
        self.assertEqual(x.grad[valid == 0].abs().sum().item(), 0)

    def test_letterbox_alignment_and_valid_region(self):
        image = Image.fromarray(np.full((10, 20, 3), 200, dtype=np.uint8))
        mask = Image.fromarray(np.ones((10, 20), dtype=np.uint8))
        rgb, target, valid, geometry = letterbox(image, mask, 32)
        self.assertEqual(geometry, (0, 8, 32, 16, 20, 10))
        self.assertTrue(np.array_equal(target, valid))
        self.assertEqual(int(valid.sum()), 512)

    def test_model_backward_arbitrary_rectangle(self):
        model = UNet(base=4)
        x = torch.randn(2, 3, 33, 49)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 1, 33, 49))
        loss = segmentation_loss(logits, torch.ones_like(logits), torch.ones_like(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_metrics_and_equal_track_weight(self):
        self.assertEqual(overlap_metrics(np.array([True, False]), np.array([True, True]))["iou"], .5)
        rows = [{"tray_id": "1", "track_id": "a", "iou": 1., "dice": 1., "tp": 1, "fp": 0, "fn": 0} for _ in range(9)]
        rows.append({"tray_id": "1", "track_id": "b", "iou": 0., "dice": 0., "tp": 0, "fp": 1, "fn": 1})
        self.assertEqual(aggregate(rows)["track_macro_dice"], .5)
        self.assertEqual(aggregate(rows)["image_macro_dice"], .9)
