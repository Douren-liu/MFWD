import unittest
import numpy as np
from mfwd.mask.clean_crop import clean_box
from scripts.prepare_baseline import period_at


class CleanCropTests(unittest.TestCase):
    def test_remove_neighbor_and_keep_entire_target(self):
        p = np.zeros((20, 25), dtype=np.uint8)
        p[5:12, 6:10] = 1
        p[4:13, 18:22] = 2
        box, status = clean_box(p, (0, 0, 25, 20), 1)
        a, b, c, d = box
        self.assertEqual(status, "recropped")
        self.assertEqual((p[b:d, a:c] == 1).sum(), 28)
        self.assertFalse((p[b:d, a:c] == 2).any())

    def test_interleaved_neighbor_impossible(self):
        p = np.zeros((10, 10), dtype=np.uint8)
        p[2, 2] = p[7, 7] = 1
        p[4, 4] = 2
        self.assertEqual(clean_box(p, (0, 0, 10, 10), 1), (None, "neighbor_inside_target_envelope"))

    def test_cannot_silently_truncate_target(self):
        p = np.ones((10, 10), dtype=np.uint8)
        self.assertEqual(clean_box(p, (1, 0, 10, 10), 1)[1], "original_bbox_truncates_target")

    def test_unchanged(self):
        p = np.zeros((10, 10), dtype=np.uint8)
        p[2:5, 3:8] = 1
        self.assertEqual(clean_box(p, (0, 0, 10, 10), 1), ((0, 0, 10, 10), "unchanged"))

    def test_time_not_photo_count(self):
        first, last = "2021-01-01T00:00:00", "2021-01-31T00:00:00"
        self.assertEqual(period_at("2021-01-11T00:00:00", first, last)[0], "Middle")
        self.assertEqual(period_at("2021-01-21T00:00:00", first, last)[0], "Late")
        self.assertEqual(period_at(last, first, last), ("Late", 1.0))
