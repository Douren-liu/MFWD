"""Classification metrics with fixed classes and equal-weight plant summaries.

This module uses only the Python standard library. Confusion-matrix rows are
true classes and columns are predicted classes. Classes absent from a nonempty
evaluation set contribute zero to macro F1 and balanced accuracy, so results
always refer to the same ``num_classes`` classification task.
"""

from collections import Counter, defaultdict
from numbers import Integral


def _class_metrics(matrix):
    """Return per-class metrics and macro scores for a count/weight matrix."""
    num_classes = len(matrix)
    total = sum(sum(row) for row in matrix)
    per_class = []
    for class_index in range(num_classes):
        true_positive = matrix[class_index][class_index]
        support = sum(matrix[class_index])
        predicted = sum(row[class_index] for row in matrix)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * true_positive / (support + predicted) if support + predicted else 0.0
        per_class.append({
            "class_index": class_index,
            "precision": precision if total else None,
            "recall": recall if total else None,
            "f1": f1 if total else None,
            "support": support,
        })
    return {
        "per_class": per_class,
        "macro_f1": sum(row["f1"] for row in per_class) / num_classes if total else None,
        "balanced_accuracy": sum(row["recall"] for row in per_class) / num_classes if total else None,
    }


def classification_metrics(records, num_classes=5):
    """Evaluate image predictions and plant-balanced predictions.

    Each record needs integer ``true_class`` and ``pred_class`` in
    ``[0, num_classes)``, plus ``tray_id`` and ``track_id``. Plant identity is
    the pair ``(tray_id, track_id)``. Input records are never modified.

    ``track_balanced_accuracy`` is the average of the accuracy of each plant
    (not class-balanced accuracy). ``track_weighted_macro_f1`` is calculated
    from a separate confusion matrix in which every image has weight
    ``1 / number_of_images_of_its_plant``. Its total weight equals the number
    of plants. Counts and weights are calculated within the records supplied,
    including when evaluating one period separately.

    For an empty collection, counts are zero, matrices retain their fixed
    dimensions, and undefined scalar metrics are ``None``.
    """
    if not isinstance(num_classes, Integral) or isinstance(num_classes, bool) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    num_classes = int(num_classes)
    records = list(records)
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    weighted_matrix = [[0.0 for _ in range(num_classes)] for _ in range(num_classes)]
    track_counts = Counter()
    track_correct = defaultdict(int)
    prepared = []
    for row in records:
        true_class = row["true_class"]
        pred_class = row["pred_class"]
        for name, value in (("true_class", true_class), ("pred_class", pred_class)):
            if not isinstance(value, Integral) or isinstance(value, bool) or not 0 <= value < num_classes:
                raise ValueError(f"{name} must be an integer in [0, {num_classes}): {value!r}")
        true_class, pred_class = int(true_class), int(pred_class)
        track = (row["tray_id"], row["track_id"])
        prepared.append((true_class, pred_class, track))
        matrix[true_class][pred_class] += 1
        track_counts[track] += 1
        track_correct[track] += int(true_class == pred_class)

    for true_class, pred_class, track in prepared:
        weighted_matrix[true_class][pred_class] += 1.0 / track_counts[track]

    image_scores = _class_metrics(matrix)
    weighted_scores = _class_metrics(weighted_matrix)
    return {
        "images": len(records),
        "tracks": len(track_counts),
        "accuracy": sum(matrix[index][index] for index in range(num_classes)) / len(records) if records else None,
        "macro_f1": image_scores["macro_f1"],
        "balanced_accuracy": image_scores["balanced_accuracy"],
        "confusion_matrix": matrix,
        "per_class": image_scores["per_class"],
        "track_balanced_accuracy": sum(track_correct[track] / count for track, count in track_counts.items()) / len(track_counts) if track_counts else None,
        "track_weighted_macro_f1": weighted_scores["macro_f1"],
        "track_weighted_confusion_matrix": weighted_matrix,
    }


def summarize_by_period(records, num_classes=5):
    """Return All/Early/Middle/Late results using the same fixed classes.

    Records must contain one of the three relative observation-period names.
    Unsupported/missing names raise an error to prevent silent omission.
    """
    records = list(records)
    periods = ("Early", "Middle", "Late")
    grouped = {period: [] for period in periods}
    for row in records:
        period = row.get("period")
        if period not in grouped:
            raise ValueError(f"period must be Early, Middle or Late: {period!r}")
        grouped[period].append(row)
    return {
        "All": classification_metrics(records, num_classes),
        **{period: classification_metrics(grouped[period], num_classes) for period in periods},
    }
