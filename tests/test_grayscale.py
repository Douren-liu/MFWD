import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from mfwd.mask.baseline_dataset import PlantDataset


class GrayscaleTests(unittest.TestCase):
    def test_color_removed_without_changing_mask_or_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pixels = np.zeros((8, 16, 3), dtype=np.uint8)
            pixels[:, :8, 0] = 255
            pixels[:, 8:, 1] = 255
            Image.fromarray(pixels).save(root / "image.png")
            Image.fromarray((pixels[:, :, 0] > 0).astype(np.uint8)).save(root / "mask.png")
            rows = [{"clean_rgb": "image.png", "clean_mask": "mask.png"}]
            rgb = PlantDataset(root, rows, size=32)
            gray = PlantDataset(root, rows, size=32, color_mode="gray")
            x, y, valid, _ = gray[0]
            self.assertTrue((x[0] == x[1]).all() and (x[1] == x[2]).all())
            self.assertFalse((rgb[0][0] == x).all())
            self.assertTrue((y == rgb[0][1]).all())
            self.assertTrue((valid == rgb[0][2]).all())
            self.assertEqual(gray.cache[0][3], rgb.cache[0][3])
            self.assertEqual(int(gray.cache[0][0][8, 0, 0]), 76)
            self.assertEqual(int(gray.cache[0][0][8, -1, 0]), 150)


if __name__ == "__main__":
    unittest.main()
