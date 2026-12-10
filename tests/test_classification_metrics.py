import unittest

from mfwd.classification.metrics import classification_metrics, summarize_by_period


def record(true_class, pred_class, track_id, tray_id="1", period="Early"):
    return {"true_class": true_class, "pred_class": pred_class,
            "track_id": track_id, "tray_id": tray_id, "period": period}


class ClassificationMetricsTests(unittest.TestCase):
    def test_asymmetric_imbalanced_confusion_matrix(self):
        pairs = [(0, 0)] * 3 + [(0, 1)] * 2 + [(1, 0)] + [(1, 1)] + [(2, 1)] + [(2, 2)] * 2
        rows = [record(truth, prediction, str(index)) for index, (truth, prediction) in enumerate(pairs)]
        result = classification_metrics(rows, 5)
        self.assertEqual(result["images"], 10)
        self.assertEqual(result["tracks"], 10)
        self.assertEqual(result["confusion_matrix"], [[3, 2, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 2, 0, 0], [0] * 5, [0] * 5])
        self.assertAlmostEqual(result["accuracy"], .6)
        self.assertAlmostEqual(result["macro_f1"], .36)
        self.assertAlmostEqual(result["balanced_accuracy"], 53 / 150)
        self.assertEqual([item["support"] for item in result["per_class"]], [5, 2, 3, 0, 0])
        self.assertAlmostEqual(result["per_class"][0]["precision"], .75)
        self.assertAlmostEqual(result["per_class"][0]["recall"], .6)
        self.assertAlmostEqual(result["per_class"][0]["f1"], 2 / 3)
        self.assertAlmostEqual(result["per_class"][1]["f1"], 1 / 3)
        self.assertAlmostEqual(result["per_class"][2]["f1"], .8)
        self.assertAlmostEqual(result["track_weighted_macro_f1"], result["macro_f1"])

    def test_repeated_observations_have_equal_total_plant_weight(self):
        rows = [record(0, 0, "long") for _ in range(9)] + [record(1, 0, "short")]
        result = classification_metrics(rows)
        self.assertAlmostEqual(result["accuracy"], .9)
        self.assertAlmostEqual(result["track_balanced_accuracy"], .5)
        self.assertAlmostEqual(result["macro_f1"], 18 / 95)
        self.assertAlmostEqual(result["track_weighted_macro_f1"], 2 / 15)
        self.assertAlmostEqual(result["track_weighted_confusion_matrix"][0][0], 1)
        self.assertAlmostEqual(result["track_weighted_confusion_matrix"][1][0], 1)
        self.assertAlmostEqual(sum(map(sum, result["track_weighted_confusion_matrix"])), 2)

    def test_track_identity_includes_tray(self):
        rows = [record(0, 0, "same", "tray_a"), record(1, 0, "same", "tray_b")]
        self.assertEqual(classification_metrics(rows)["tracks"], 2)

    def test_missing_classes_keep_fixed_five_class_denominator(self):
        result = classification_metrics([record(2, 2, "a")])
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["macro_f1"], .2)
        self.assertEqual(result["balanced_accuracy"], .2)
        self.assertEqual(len(result["per_class"]), 5)
        self.assertEqual(result["per_class"][0], {"class_index": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0})

    def test_empty_records_are_undefined_not_perfect(self):
        result = classification_metrics([])
        self.assertEqual(result["images"], 0)
        self.assertEqual(result["tracks"], 0)
        for key in ("accuracy", "macro_f1", "balanced_accuracy", "track_balanced_accuracy", "track_weighted_macro_f1"):
            self.assertIsNone(result[key])
        self.assertEqual(result["confusion_matrix"], [[0] * 5 for _ in range(5)])
        self.assertEqual([item["support"] for item in result["per_class"]], [0] * 5)
        self.assertTrue(all(item["f1"] is None for item in result["per_class"]))

    def test_period_summaries_recalculate_plant_weights_within_period(self):
        rows = [record(0, 0, "a", period="Early") for _ in range(3)]
        rows += [record(0, 1, "a", period="Middle"), record(1, 1, "b", period="Middle")]
        summary = summarize_by_period(iter(rows))
        self.assertEqual(list(summary), ["All", "Early", "Middle", "Late"])
        self.assertEqual(summary["All"]["images"], 5)
        self.assertEqual(summary["Early"]["tracks"], 1)
        self.assertEqual(summary["Early"]["accuracy"], 1)
        self.assertEqual(summary["Middle"]["track_balanced_accuracy"], .5)
        self.assertAlmostEqual(summary["All"]["track_balanced_accuracy"], .875)
        self.assertIsNone(summary["Late"]["accuracy"])
        self.assertEqual(summary["Middle"]["track_weighted_confusion_matrix"][0][1], 1)

    def test_invalid_classes_and_periods_fail_explicitly(self):
        for value in (-1, 5, "1", 1.2, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                classification_metrics([record(value, 0, "a")])
        with self.assertRaises(ValueError):
            classification_metrics([record(0, 5, "a")])
        with self.assertRaises(ValueError):
            classification_metrics([], 0)
        with self.assertRaises(ValueError):
            summarize_by_period([record(0, 0, "a", period="Unknown")])


if __name__ == "__main__":
    unittest.main()
