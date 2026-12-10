import unittest
from scripts.train_baseline import select_training_rows


class PeriodSelectionTests(unittest.TestCase):
    def test_matched_counts_and_reproducibility(self):
        rows = []
        for track, counts in (("a", (7, 3, 4)), ("b", (2, 5, 6))):
            for period, n in zip(("Early", "Middle", "Late"), counts):
                rows.extend({"tray_id": "1", "track_id": track, "period": period, "sample_id": f"{track}_{period}_{i}"} for i in range(n))
        for period in ("Early", "Middle", "Late"):
            selected = select_training_rows(rows, period, "matched-track")
            self.assertEqual(len(selected), 5)
            self.assertEqual(sum(r["track_id"] == "a" for r in selected), 3)
            self.assertTrue(all(r["period"] == period for r in selected))
            self.assertEqual(selected, select_training_rows(rows, period, "matched-track"))
        self.assertEqual(select_training_rows(rows, "All"), rows)
