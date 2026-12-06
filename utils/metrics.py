import re
from typing import Dict, List, Optional, Sequence

def normalize_free_text(value: Optional[str]) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def compute_binary_classification_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    total: Optional[int] = None,
) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    resolved_total = total if total is not None else tp + fp + fn + tn
    accuracy = (tp + tn) / resolved_total if resolved_total > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def compute_label_accuracy(
    groundtruth_labels: Sequence[str],
    predicted_labels: Sequence[Optional[str]],
) -> Optional[float]:
    if not groundtruth_labels:
        return None
    correct = sum(
        1
        for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
        if gt_label == pred_label
    )
    return correct / len(groundtruth_labels)


def compute_macro_f1(
    groundtruth_labels: Sequence[str],
    predicted_labels: Sequence[Optional[str]],
) -> Optional[float]:
    if not groundtruth_labels:
        return None

    label_set = sorted(
        set(groundtruth_labels) | {label for label in predicted_labels if label is not None}
    )
    if not label_set:
        return None

    f1_scores: List[float] = []
    for label in label_set:
        tp = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label == label and pred_label == label
        )
        fp = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label != label and pred_label == label
        )
        fn = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label == label and pred_label != label
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1_scores.append(f1)

    return sum(f1_scores) / len(f1_scores) if f1_scores else None


def compute_per_label_f1(
    groundtruth_labels: Sequence[str],
    predicted_labels: Sequence[Optional[str]],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    if labels is None:
        label_set = sorted(
            set(groundtruth_labels) | {label for label in predicted_labels if label is not None}
        )
    else:
        label_set = list(dict.fromkeys(labels))

    scores: Dict[str, Dict[str, float]] = {}
    for label in label_set:
        tp = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label == label and pred_label == label
        )
        fp = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label != label and pred_label == label
        )
        fn = sum(
            1
            for gt_label, pred_label in zip(groundtruth_labels, predicted_labels)
            if gt_label == label and pred_label != label
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        scores[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(sum(1 for gt_label in groundtruth_labels if gt_label == label)),
        }

    return scores

