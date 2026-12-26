"""The metric quadruple and the acceptance predicate.

Every gate, operator acceptance and outer-loop acceptance is expressed as a
quadruple predicate ``(ad_f1, ad_acc, ati_acc, ati_macro_f1)``. There is no scalar
objective anywhere in this package, by design: averaging the four numbers hides the
exact trade-off the experiment is trying to expose.

Two AD conventions, never mixed:

* primary -- NORMAL rows count ``w_split = w_test * n_pos_split / n_neg_split``, where
  ``w_test = n_neg_test / n_pos_test``. This makes the reported AD-F1 answer "what would
  this model score under the deployment class prior", which is what the final test set
  measures. Every gate and every acceptance decision reads this quad. ``w_split`` is 1.0
  on D_test by construction and 5.96 on the 160:200 D_val, so an unweighted D_val number
  overstates AD-F1 by roughly a factor of two.
* secondary (``unweighted``) -- byte-identical to
  ``utils.metrics.compute_binary_classification_metrics`` on the full split, which is
  what historical self-discovery baselines (F1 0.7188 / P 0.6525) were measured with.
  Reported next to the primary numbers and never used to decide anything.

``ati_acc`` / ``ati_macro_f1`` are computed on the anomaly subset only, with the
same per-label macro definition as ``evaluate_qwen_models.py``: four labels, one
F1 each, arithmetic mean, no "labels that occur" shortcut. They do not depend on the
NORMAL weight.

    python -m library.metrics --selftest
    python -m library.metrics --preds results/lib/r0/preds.jsonl --out metrics.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass, asdict, field, replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Import the existing implementation instead of re-deriving the formulas, so the
# unweighted convention cannot drift away from the evaluator.
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.metrics import (  # noqa: E402
    compute_binary_classification_metrics,
    compute_per_label_f1,
)

DEFAULT_ANOMALY_TYPES: Tuple[str, ...] = ("CPU", "MEMORY", "NETWORK", "DISK")
DATASET_ANOMALY_TYPES: Dict[str, Tuple[str, ...]] = {
    "aiops2022": ("CPU", "MEMORY", "NETWORK", "DISK"),
    "aiops2021": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM"),
    "aiops2025": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM", "CODE_ERROR", "PORT_MISCONFIG"),
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
}


def anomaly_types_for(dataset: str = "aiops2022") -> Tuple[str, ...]:
    key = str(dataset or "aiops2022").strip().lower()
    return DATASET_ANOMALY_TYPES.get(key, DEFAULT_ANOMALY_TYPES)


def infer_anomaly_types(
    preds: Sequence[Any],
    default: Sequence[str] = DEFAULT_ANOMALY_TYPES,
) -> Tuple[str, ...]:
    """Return 5-class tuple when JVM appears in ground truth, else ``default``."""
    observed = {
        str(getattr(p, "gt_type", "") or "").strip().upper()
        for p in preds
        if getattr(p, "gt_is_anomaly", False) and getattr(p, "gt_type", None)
    }
    if "PORT_MISCONFIG" in observed or ("CODE_ERROR" in observed and bool({"MEMORY", "DISK", "JVM"} & observed)):
        return DATASET_ANOMALY_TYPES["aiops2025"]
    if "CODE_ERROR" in observed:
        return DATASET_ANOMALY_TYPES["nezha"]
    if "JVM" in observed:
        return DATASET_ANOMALY_TYPES["aiops2021"]
    return tuple(default)

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


@dataclass(frozen=True)
class Quad:
    """The four numbers every decision is written against."""

    ad_f1: float
    ad_acc: float
    ati_acc: float
    ati_macro_f1: float

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.ad_f1, self.ad_acc, self.ati_acc, self.ati_macro_f1)

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)

    def show(self, ndigits: int = 2) -> str:
        """Render as percentage points, the only place the 0-1 scale is converted."""
        parts = []
        for key in QUAD_KEYS:
            parts.append(f"{key}={getattr(self, key) * 100:.{ndigits}f}pp")
        return " ".join(parts)


def diff(new: Quad, old: Quad) -> Dict[str, float]:
    """new - old per metric, in 0-1 absolute units."""
    return {key: getattr(new, key) - getattr(old, key) for key in QUAD_KEYS}


@dataclass
class SamplePrediction:
    """One row of preds.jsonl: the prediction plus the labels it is scored against.

    ``pred_is_anomaly`` is None when the output could not be parsed at all. Such a
    row still exists, because dropping it would silently remove the hardest cases
    from the metrics.
    """

    sample_id: str
    pred_is_anomaly: Optional[bool]
    pred_type: Optional[str]
    gt_is_anomaly: bool
    gt_type: Optional[str]
    date: str = "unknown"
    block_order: str = ""
    select_mode: str = ""
    source: str = ""
    # P(class A | A or B) at the final <class> decision, filled by the evaluator when
    # it is called with --class-prob. ``None`` means the score was not recorded; the
    # calibrated decision must report that row instead of treating it as NORMAL.
    class_prob: Optional[float] = None

    def ad_correct(self) -> bool:
        return bool(self.pred_is_anomaly) == bool(self.gt_is_anomaly)

    def ati_correct(self) -> Optional[bool]:
        """None when the ground truth is NORMAL: type accuracy has no meaning there."""
        if not self.gt_is_anomaly:
            return None
        return normalize_type(self.pred_type) == normalize_type(self.gt_type)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["ad_correct"] = self.ad_correct()
        payload["ati_correct"] = self.ati_correct()
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SamplePrediction":
        pred = raw.get("pred_is_anomaly")
        if isinstance(pred, str):
            pred = pred.strip().lower() in ("true", "1", "yes", "a")
        return cls(
            sample_id=str(raw.get("sample_id") or ""),
            pred_is_anomaly=pred,
            pred_type=raw.get("pred_type"),
            gt_is_anomaly=bool(raw.get("gt_is_anomaly")),
            gt_type=raw.get("gt_type"),
            date=str(raw.get("date") or "unknown"),
            block_order=str(raw.get("block_order") or ""),
            select_mode=str(raw.get("select_mode") or ""),
            source=str(raw.get("source") or ""),
            class_prob=(
                float(raw["class_prob"])
                if isinstance(raw.get("class_prob"), (int, float))
                else None
            ),
        )


def normalize_type(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ("", "NONE", "NULL", "N/A"):
        return None
    return text


def collect_illegal_types(
    preds: Sequence[SamplePrediction],
    anomaly_types: Sequence[str] = DEFAULT_ANOMALY_TYPES,
) -> Dict[str, Any]:
    """Predicted types outside the allowed set, counted instead of dropped.

    The type metrics use a fixed ``labels=anomaly_types`` denominator, so an out-of-set
    prediction (``SERVICE``, ``LOAD``) is silently scored as a miss for the true class.
    That keeps the macro-F1 comparable but hides the fact that the model is emitting a
    value the task never allowed. This function is the visible half: the count, its
    share of rows, how many sit on real anomalies, and the distribution by label.
    """
    allowed = {str(label).upper() for label in anomaly_types}
    counts: Dict[str, int] = {}
    on_anomaly = 0
    for pred in preds:
        value = normalize_type(pred.pred_type)
        if value is None or value in allowed:
            continue
        counts[value] = counts.get(value, 0) + 1
        if pred.gt_is_anomaly:
            on_anomaly += 1
    total = sum(counts.values())
    return {
        "count": total,
        "rate": round(total / max(len(list(preds)), 1), 6),
        "on_anomaly_count": on_anomaly,
        "by_label": dict(sorted(counts.items(), key=lambda item: (-item[1], item[0]))),
    }


def collect_class_type_contradictions(
    preds: Sequence[SamplePrediction],
) -> Dict[str, Any]:
    """Count rows where ``pred_is_anomaly=True`` (class A) is paired with ``<type>None``.

    A self-contradictory class-A + type-None output inflates NORMAL false positives and
    erodes anomaly type accuracy while hiding inside ordinary FP/FN totals.
    """
    on_normal = 0
    on_anomaly = 0
    for pred in preds:
        if pred.pred_is_anomaly is True and normalize_type(pred.pred_type) is None:
            if pred.gt_is_anomaly:
                on_anomaly += 1
            else:
                on_normal += 1
    total = on_normal + on_anomaly
    n = len(preds)
    return {
        "count": total,
        "rate": round(total / max(n, 1), 6),
        "on_normal_count": on_normal,
        "on_anomaly_count": on_anomaly,
    }


@dataclass
class QuadReport:
    """A quadruple plus everything the report has to show next to it.

    ``primary`` follows the deployment prior: NORMAL rows are scaled so the split's
    class ratio matches D_test. ``unweighted`` is the historical convention, kept for
    comparison with numbers published before the weighting was corrected.
    """

    primary: Quad
    unweighted: Quad
    support: Dict[str, Any]
    per_type: Dict[str, Dict[str, float]]
    per_date: Dict[str, Dict[str, Any]]
    normal_false_positives: int
    normal_count: int
    precision: float
    recall: float
    n: int
    unweighted_precision: float = 0.0
    normal_fpr: float = 0.0
    effective_normal_weight: float = 1.0
    test_neg_pos_ratio: Optional[float] = None
    illegal_types: Dict[str, Any] = field(default_factory=dict)
    class_a_type_none: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary": self.primary.to_dict(),
            "primary_label": (
                "normal rows scaled to the D_test class prior (gate convention)"
                if self.test_neg_pos_ratio is not None
                else "unweighted (no w available; not comparable to the test prior)"
            ),
            "unweighted": self.unweighted.to_dict(),
            "unweighted_label": "reference only; ignores the deployment class prior",
            "effective_normal_weight": round(self.effective_normal_weight, 6),
            "test_neg_pos_ratio": self.test_neg_pos_ratio,
            "support": self.support,
            "per_type": self.per_type,
            "per_date": self.per_date,
            "normal_false_positives": self.normal_false_positives,
            "normal_count": self.normal_count,
            "normal_fpr": round(self.normal_fpr, 6),
            "precision": self.precision,
            "unweighted_precision": self.unweighted_precision,
            "recall": self.recall,
            "n": self.n,
            "illegal_types": self.illegal_types,
            "class_a_type_none": self.class_a_type_none,
        }


def effective_normal_weight(
    preds: Sequence[SamplePrediction],
    target_neg_pos_ratio: Optional[float],
) -> float:
    """Scale NORMAL rows so the split matches ``D_test``'s neg:pos prior.

    ``target_neg_pos_ratio`` is the single ``w`` measured on D_test
    (``n_neg / n_pos``). Using it directly on another split would apply the test prior
    to a different class balance -- the 160:200 D_val would become 9.3:1 instead of
    7.45:1 -- so the split's own positive/negative counts are divided out first. On
    D_test the factor is exactly 1.0.
    """
    if target_neg_pos_ratio is None:
        return 1.0
    positives = sum(1 for pred in preds if pred.gt_is_anomaly)
    negatives = sum(1 for pred in preds if not pred.gt_is_anomaly)
    if positives <= 0 or negatives <= 0:
        return 1.0
    return float(target_neg_pos_ratio) * (positives / negatives)


def compute(
    preds: Sequence[SamplePrediction],
    weighted: bool = False,
    normal_weight: Optional[float] = None,
    anomaly_types: Sequence[str] = DEFAULT_ANOMALY_TYPES,
) -> Quad:
    """The quadruple for one set of predictions.

    ``weighted=True`` multiplies the NORMAL rows' contribution to the confusion
    matrix by ``normal_weight``. NORMAL rows only ever land in FP or TN, so the
    weighting changes FP and accuracy; AD-F1 moves only through FP.
    """
    if not preds:
        return Quad(0.0, 0.0, 0.0, 0.0)

    tp = fp = fn = tn = 0
    for pred in preds:
        predicted = bool(pred.pred_is_anomaly)
        truth = bool(pred.gt_is_anomaly)
        if truth and predicted:
            tp += 1
        elif not truth and predicted:
            fp += 1
        elif truth and not predicted:
            fn += 1
        else:
            tn += 1

    total: float = len(preds)
    if weighted:
        weight = float(normal_weight if normal_weight is not None else 1.0)
        fp = fp * weight
        tn = tn * weight
        total = (tp + fn) + (fp + tn)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    accuracy = (tp + tn) / total if total > 0 else 0.0

    ati_acc, ati_macro = _type_metrics(preds, anomaly_types)

    # The unweighted branch must be bit-identical to the evaluator.
    if not weighted:
        reference = compute_binary_classification_metrics(
            tp=tp, fp=fp, fn=fn, tn=tn, total=len(preds)
        )
        if (
            abs(reference["f1"] - f1) > 1e-12
            or abs(reference["accuracy"] - accuracy) > 1e-12
        ):
            raise AssertionError(
                "unweighted metrics diverged from utils.metrics: "
                f"{reference} vs f1={f1} acc={accuracy}"
            )
        f1 = reference["f1"]
        accuracy = reference["accuracy"]

    return Quad(
        ad_f1=float(f1),
        ad_acc=float(accuracy),
        ati_acc=float(ati_acc),
        ati_macro_f1=float(ati_macro),
    )


def _type_metrics(
    preds: Sequence[SamplePrediction],
    anomaly_types: Sequence[str],
) -> Tuple[float, float]:
    gt_labels: List[str] = []
    pred_labels: List[Optional[str]] = []
    for pred in preds:
        if not pred.gt_is_anomaly:
            continue
        gt_labels.append(str(normalize_type(pred.gt_type)))
        pred_labels.append(normalize_type(pred.pred_type))
    if not gt_labels:
        return 0.0, 0.0
    per_label = compute_per_label_f1(gt_labels, pred_labels, labels=list(anomaly_types))
    accuracy = (
        sum(1 for gt, pt in zip(gt_labels, pred_labels) if gt == pt) / len(gt_labels)
    )
    macro = sum(per_label[label]["f1"] for label in anomaly_types) / len(anomaly_types)
    return accuracy, macro


def evaluate(
    preds: Sequence[SamplePrediction],
    normal_weight: Optional[float] = None,
    anomaly_types: Sequence[str] = DEFAULT_ANOMALY_TYPES,
) -> QuadReport:
    """The gate quadruple plus the breakdowns the report must contain.

    ``normal_weight`` is the single ``w_test`` from the split manifest, not the weight
    to apply directly: the split's own class ratio is divided out first
    (:func:`effective_normal_weight`). Passing ``None`` leaves ``primary`` unweighted,
    which is what a split with no recorded manifest weight can report and nothing else
    may be compared against.
    """
    if tuple(anomaly_types) == DEFAULT_ANOMALY_TYPES:
        anomaly_types = infer_anomaly_types(preds, anomaly_types)
    weighted = normal_weight is not None
    weight = effective_normal_weight(preds, normal_weight) if weighted else 1.0
    primary = compute(
        preds, weighted=weighted, normal_weight=weight, anomaly_types=anomaly_types
    )
    unweighted = (
        compute(preds, weighted=False, anomaly_types=anomaly_types)
        if weighted
        else primary
    )

    tp = sum(1 for p in preds if p.gt_is_anomaly and bool(p.pred_is_anomaly))
    fp = sum(1 for p in preds if not p.gt_is_anomaly and bool(p.pred_is_anomaly))
    fn = sum(1 for p in preds if p.gt_is_anomaly and not bool(p.pred_is_anomaly))
    tn = sum(1 for p in preds if not p.gt_is_anomaly and not bool(p.pred_is_anomaly))
    unweighted_precision = tp / (tp + fp) if (tp + fp) else 0.0
    # The primary precision must use the same weight as the primary F1, otherwise the
    # report shows a precision that does not belong to the number next to it.
    weighted_fp = fp * weight
    precision = tp / (tp + weighted_fp) if (tp + weighted_fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    # False-positive rate is a rate: the weight cancels, so it reads the same in both
    # conventions. It is reported because an AD-F1 alone hides the 43%-vs-8% gap.
    normal_fpr = fp / (fp + tn) if (fp + tn) else 0.0

    gt_labels = [str(normalize_type(p.gt_type)) for p in preds if p.gt_is_anomaly]
    pred_labels = [normalize_type(p.pred_type) for p in preds if p.gt_is_anomaly]
    per_type = compute_per_label_f1(gt_labels, pred_labels, labels=list(anomaly_types))

    per_date: Dict[str, Dict[str, Any]] = {}
    by_date: Dict[str, List[SamplePrediction]] = {}
    for pred in preds:
        by_date.setdefault(pred.date or "unknown", []).append(pred)
    for date, group in sorted(by_date.items()):
        per_date[date] = {
            "n": len(group),
            "primary": compute(
                group, weighted=weighted, normal_weight=weight,
                anomaly_types=anomaly_types,
            ).to_dict(),
            "unweighted": compute(
                group, weighted=False, anomaly_types=anomaly_types
            ).to_dict(),
        }

    return QuadReport(
        primary=primary,
        unweighted=unweighted,
        support={
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "positives": tp + fn,
            "negatives": fp + tn,
            "test_neg_pos_ratio": normal_weight,
            "effective_normal_weight": round(weight, 6),
        },
        per_type={
            label: {
                "precision": per_type[label]["precision"],
                "recall": per_type[label]["recall"],
                "f1": per_type[label]["f1"],
                "support": per_type[label]["support"],
            }
            for label in anomaly_types
        },
        per_date=per_date,
        normal_false_positives=fp,
        normal_count=fp + tn,
        precision=precision,
        unweighted_precision=unweighted_precision,
        normal_fpr=normal_fpr,
        recall=recall,
        n=len(preds),
        effective_normal_weight=weight,
        test_neg_pos_ratio=normal_weight,
        illegal_types=collect_illegal_types(preds, anomaly_types),
        class_a_type_none=collect_class_type_contradictions(preds),
    )


# --------------------------------------------------------------------------- #
# acceptance
# --------------------------------------------------------------------------- #


def accept_quad(
    candidate: Quad,
    baseline: Quad,
    min_f1_gain_abs: float,
    max_other_drop_abs: float,
    prob_gain: Optional[Dict[str, float]] = None,
    min_prob_gain: Optional[float] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """The single acceptance predicate used by gates, operators and the outer loop.

    Both F1s must gain at least ``min_f1_gain_abs``, neither accuracy may drop by
    more than ``max_other_drop_abs``, and when bootstrap probabilities are supplied
    every F1's ``P(delta > 0)`` must clear ``min_prob_gain``.
    """
    delta = diff(candidate, baseline)
    checks: Dict[str, Any] = {
        "delta": delta,
        "ad_f1_gain": delta["ad_f1"] >= min_f1_gain_abs,
        "ati_macro_f1_gain": delta["ati_macro_f1"] >= min_f1_gain_abs,
        "ad_acc_ok": delta["ad_acc"] >= -max_other_drop_abs,
        "ati_acc_ok": delta["ati_acc"] >= -max_other_drop_abs,
    }
    passed = all(
        checks[key]
        for key in ("ad_f1_gain", "ati_macro_f1_gain", "ad_acc_ok", "ati_acc_ok")
    )
    if prob_gain is not None and min_prob_gain is not None:
        prob_checks = {
            "ad_f1_prob": prob_gain.get("ad_f1", 0.0) >= min_prob_gain,
            "ati_macro_f1_prob": prob_gain.get("ati_macro_f1", 0.0) >= min_prob_gain,
        }
        checks.update(prob_checks)
        checks["prob_gain"] = prob_gain
        checks["min_prob_gain"] = min_prob_gain
        passed = passed and all(prob_checks.values())
    checks["accept"] = passed
    return passed, checks


def corrected_min_prob_gain(min_prob_gain: float, n_candidates: int) -> float:
    """Holm-style correction for picking the best of ``n_candidates`` edits."""
    if n_candidates <= 1:
        return min_prob_gain
    return 1.0 - (1.0 - min_prob_gain) / float(n_candidates)


# --------------------------------------------------------------------------- #
# Pareto selection (no weighted sums anywhere)
# --------------------------------------------------------------------------- #


@dataclass
class Candidate:
    candidate_id: str
    quad: Quad
    route_auc: Optional[float] = None
    edit_cost: Optional[int] = None
    operator: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "quad": self.quad.to_dict(),
            "route_auc": self.route_auc,
            "edit_cost": self.edit_cost,
            "operator": self.operator,
        }


def pareto_front(candidates: Sequence[Candidate]) -> List[Candidate]:
    """Non-dominated candidates on the four metric dimensions."""
    front: List[Candidate] = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            if _dominates(other.quad, cand.quad):
                dominated = True
                break
        if not dominated:
            front.append(cand)
    return front


def _dominates(left: Quad, right: Quad) -> bool:
    left_values = left.as_tuple()
    right_values = right.as_tuple()
    at_least_as_good = all(a >= b - 1e-12 for a, b in zip(left_values, right_values))
    strictly_better = any(a > b + 1e-12 for a, b in zip(left_values, right_values))
    return at_least_as_good and strictly_better


_OPERATOR_COST = {"prune": 0, "merge": 1, "add": 2}


def select_pareto(candidates: Sequence[Candidate]) -> Tuple[Optional[Candidate], Dict[str, Any]]:
    """Pick one candidate by the fixed secondary order, or refuse on a tie.

    Order: highest ``ati_macro_f1``, then highest ``ad_f1``, then highest routing
    separability (OOF AUC), then the smaller edit (PRUNE over MERGE over ADD, fewer
    steps), then refuse -- a random tie-break would make a run unreproducible.
    """
    if not candidates:
        return None, {"reason": "no_candidates", "front": []}
    front = pareto_front(candidates)
    if len(front) == 1:
        return front[0], {"reason": "unique_non_dominated", "front": [c.candidate_id for c in front]}

    ranked = sorted(front, key=_secondary_key)
    best = ranked[0]
    tied = [
        cand
        for cand in ranked[1:]
        if abs(cand.quad.ati_macro_f1 - best.quad.ati_macro_f1) <= 1e-12
        and abs(cand.quad.ad_f1 - best.quad.ad_f1) <= 1e-12
        and _auc(cand) == _auc(best)
        and _cost(cand) == _cost(best)
    ]
    if tied:
        return None, {
            "reason": "tie_refused",
            "front": [c.candidate_id for c in front],
            "tied": [c.candidate_id for c in [best] + tied],
        }
    return best, {
        "reason": "secondary_order",
        "front": [c.candidate_id for c in front],
        "chosen": best.candidate_id,
    }


def _secondary_key(cand: Candidate) -> Tuple[float, float, float, int, str]:
    return (
        -cand.quad.ati_macro_f1,
        -cand.quad.ad_f1,
        -_auc(cand),
        _cost(cand),
        cand.candidate_id,
    )


def _auc(cand: Candidate) -> float:
    return float(cand.route_auc) if cand.route_auc is not None else 0.0


def _cost(cand: Candidate) -> int:
    if cand.edit_cost is not None:
        return int(cand.edit_cost)
    return _OPERATOR_COST.get(cand.operator, 3)


# --------------------------------------------------------------------------- #
# load / save / CLI
# --------------------------------------------------------------------------- #


def evaluate_seen_unseen(
    preds: Sequence[SamplePrediction],
    seen_types: Sequence[str],
    unseen_types: Sequence[str],
    allowed_types: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Unweighted (w=1) quadruple plus the seen / unseen breakdown of a transfer run.

    ``seen_types`` and ``unseen_types`` partition the target's labels by whether the
    model was trained on them. ``allowed_types`` is the list the prompt offered, which
    is what ``illegal_types`` is measured against (default: seen plus unseen).
    """
    seen = [str(t).upper() for t in seen_types]
    unseen = [str(t).upper() for t in unseen_types]
    every = seen + unseen
    offered = [str(t).upper() for t in (allowed_types or every)]

    def rate(count: int, total: int) -> Optional[float]:
        return round(count / total, 6) if total else None

    # Per-type F1 over all anomaly rows: an unseen window predicted as a seen type
    # lowers that seen type's precision instead of vanishing from the seen group.
    per_label = compute_per_label_f1(
        [str(normalize_type(p.gt_type)) for p in preds if p.gt_is_anomaly],
        [normalize_type(p.pred_type) for p in preds if p.gt_is_anomaly],
        labels=every,
    )

    def group(types: Sequence[str]) -> Dict[str, Any]:
        rows = [p for p in preds if p.gt_is_anomaly and normalize_type(p.gt_type) in types]
        present = [t for t in types if per_label.get(t, {}).get("support")]
        return {
            "rows": rows,
            "n": len(rows),
            "ati_acc": rate(sum(bool(p.ati_correct()) for p in rows), len(rows)),
            "ati_macro_f1": (
                round(sum(per_label[t]["f1"] for t in present) / len(present), 6)
                if present
                else None
            ),
        }

    tp = sum(1 for p in preds if p.gt_is_anomaly and bool(p.pred_is_anomaly))
    fp = sum(1 for p in preds if not p.gt_is_anomaly and bool(p.pred_is_anomaly))
    fn = sum(1 for p in preds if p.gt_is_anomaly and not bool(p.pred_is_anomaly))
    tn = len(preds) - tp - fp - fn
    anomalies = group(every)
    seen_group = group(seen)
    unseen_group = group(unseen)
    unseen_rows = unseen_group["rows"]
    return {
        "w_split": 1.0,
        "n": len(preds),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "ad_f1": rate(2 * tp, 2 * tp + fp + fn),
        "ad_acc": rate(tp + tn, len(preds)),
        "ati_acc": anomalies["ati_acc"],
        "ati_macro_f1": anomalies["ati_macro_f1"],
        "seen_types": seen,
        "unseen_types": unseen,
        "seen_n": seen_group["n"],
        "seen_ati_acc": seen_group["ati_acc"],
        "seen_ati_macro_f1": seen_group["ati_macro_f1"],
        "unseen_n": unseen_group["n"],
        "unseen_ad_recall": rate(
            sum(bool(p.pred_is_anomaly) for p in unseen_rows), len(unseen_rows)
        ),
        "unseen_ati_acc": unseen_group["ati_acc"],
        "unseen_ati_macro_f1": unseen_group["ati_macro_f1"],
        "unseen_to_seen_confusion_rate": rate(
            sum(
                bool(p.pred_is_anomaly) and normalize_type(p.pred_type) in seen
                for p in unseen_rows
            ),
            len(unseen_rows),
        ),
        "unseen_to_normal_fn_rate": rate(
            sum(not p.pred_is_anomaly for p in unseen_rows), len(unseen_rows)
        ),
        "per_type": {
            t: {k: per_label[t][k] for k in ("precision", "recall", "f1", "support")}
            for t in every
        },
        "illegal_types": collect_illegal_types(preds, offered),
    }


def load_preds(path: pathlib.Path) -> List[SamplePrediction]:
    rows: List[SamplePrediction] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(SamplePrediction.from_dict(json.loads(line)))
    return rows


def save_preds(path: pathlib.Path, preds: Iterable[SamplePrediction]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pred in preds:
            handle.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")
    return path


def resolve_normal_weight(split_manifest_path: pathlib.Path) -> Optional[float]:
    """Read the single ``w`` recorded by check_split_manifest.py from D_test."""
    if not split_manifest_path.exists():
        return None
    payload = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    weight = payload.get("normal_weight")
    if isinstance(weight, (int, float)):
        return float(weight)
    test_counts = payload.get("counts", {}).get("test", {})
    positives = test_counts.get("anomaly")
    negatives = test_counts.get("normal")
    if positives and negatives:
        return float(negatives) / float(positives)
    return None


def selftest() -> int:
    """Fixed vectors: the four base cases, the boundaries, and evaluator parity."""
    import random

    def make(gts: Sequence[Tuple[bool, Optional[str]]], preds: Sequence[Tuple[Optional[bool], Optional[str]]], **kwargs) -> List[SamplePrediction]:
        return [
            SamplePrediction(
                sample_id=f"s{i}",
                pred_is_anomaly=pred[0],
                pred_type=pred[1],
                gt_is_anomaly=gt[0],
                gt_type=gt[1],
                **kwargs,
            )
            for i, (gt, pred) in enumerate(zip(gts, preds))
        ]

    # 1) NORMAL correct, NORMAL false positive, missed anomaly, detected but wrong type.
    preds = make(
        [(False, None), (False, None), (True, "CPU"), (True, "MEMORY")],
        [(False, None), (True, "CPU"), (False, None), (True, "DISK")],
    )
    quad = compute(preds)
    # tp=1 fn=1 fp=1 tn=1 -> P=0.5 R=0.5 F1=0.5 acc=0.5
    assert abs(quad.ad_f1 - 0.5) < 1e-12, quad
    assert abs(quad.ad_acc - 0.5) < 1e-12, quad
    # anomalies: (CPU,None) miss and (MEMORY,DISK) wrong -> acc 0; macro over 4 labels
    assert abs(quad.ati_acc - 0.0) < 1e-12, quad

    # 2) all NORMAL, all correct
    preds = make([(False, None)] * 5, [(False, None)] * 5)
    quad = compute(preds)
    assert quad.ad_f1 == 0.0 and quad.ad_acc == 1.0 and quad.ati_macro_f1 == 0.0

    # 3) all anomaly, all correct type
    preds = make([(True, "CPU")] * 4, [(True, "CPU")] * 4)
    quad = compute(preds)
    assert abs(quad.ad_f1 - 1.0) < 1e-12 and abs(quad.ati_acc - 1.0) < 1e-12
    assert abs(quad.ati_macro_f1 - 0.25) < 1e-12  # 3 of 4 labels have F1 0

    # 4) unparsable prediction counts as "no anomaly"
    preds = make([(True, "CPU")], [(None, None)])
    quad = compute(preds)
    assert quad.ad_f1 == 0.0 and quad.ad_acc == 0.0

    # 5) evaluator parity on random data
    random.seed(20261207)
    gts, preds_list = [], []
    for _ in range(500):
        gt_anom = random.random() < 0.15
        gt_type = random.choice(DEFAULT_ANOMALY_TYPES) if gt_anom else None
        pred_anom = gt_anom if random.random() < 0.7 else not gt_anom
        pred_type = (
            gt_type if pred_anom and random.random() < 0.6 else random.choice(DEFAULT_ANOMALY_TYPES)
        )
        if not pred_anom:
            pred_type = None
        if random.random() < 0.02:
            pred_anom, pred_type = None, None
        gts.append((gt_anom, gt_type))
        preds_list.append((pred_anom, pred_type))
    preds = make(gts, preds_list)
    quad = compute(preds)

    tp = sum(1 for g, p in zip(gts, preds_list) if g[0] and bool(p[0]))
    fp = sum(1 for g, p in zip(gts, preds_list) if not g[0] and bool(p[0]))
    fn = sum(1 for g, p in zip(gts, preds_list) if g[0] and not bool(p[0]))
    tn = sum(1 for g, p in zip(gts, preds_list) if not g[0] and not bool(p[0]))
    reference = compute_binary_classification_metrics(
        tp=tp, fp=fp, fn=fn, tn=tn, total=len(preds_list)
    )
    assert abs(quad.ad_f1 - reference["f1"]) < 1e-12, (quad, reference)
    assert abs(quad.ad_acc - reference["accuracy"]) < 1e-12, (quad, reference)

    gt_labels = [g[1] for g in gts if g[0]]
    pred_labels = [p[1] for g, p in zip(gts, preds_list) if g[0]]
    per_label = compute_per_label_f1(gt_labels, pred_labels, labels=list(DEFAULT_ANOMALY_TYPES))
    macro = sum(per_label[label]["f1"] for label in DEFAULT_ANOMALY_TYPES) / 4
    assert abs(quad.ati_macro_f1 - macro) < 1e-12

    # 6) weighted variant matches a hand computation with w = 7.45
    w = 7.45
    weighted = compute(preds, weighted=True, normal_weight=w)
    w_tp, w_fp, w_fn, w_tn = float(tp), fp * w, float(fn), tn * w
    precision = w_tp / (w_tp + w_fp) if (w_tp + w_fp) else 0.0
    recall = w_tp / (w_tp + w_fn) if (w_tp + w_fn) else 0.0
    expected_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    expected_acc = (w_tp + w_tn) / (w_tp + w_fp + w_fn + w_tn)
    assert abs(weighted.ad_f1 - expected_f1) < 1e-12, (weighted, expected_f1)
    assert abs(weighted.ad_acc - expected_acc) < 1e-12, (weighted, expected_acc)

    # 6b) the split weight divides out the split's own class ratio: the same w_test
    # that gives 5.9617 on the 160:200 D_val gives exactly 1.0 on the split it was
    # measured on, which is what stops D_test from being weighted twice.
    n_pos = sum(1 for g in gts if g[0])
    n_neg = len(gts) - n_pos
    split_ratio = n_pos / n_neg
    assert abs(effective_normal_weight(preds, 7.452174) - 7.452174 * split_ratio) < 1e-9
    test_like = make([(False, None), (True, "CPU")], [(False, None), (True, "CPU")])
    assert abs(effective_normal_weight(test_like, 1.0) - 1.0) < 1e-12
    assert effective_normal_weight(preds, None) == 1.0
    # a split with no anomalies has no ratio to divide by; fall back to 1.0
    assert effective_normal_weight(make([(False, None)], [(False, None)]), 7.45) == 1.0

    # 6c) the primary quad is the weighted one, the unweighted one is kept beside it
    report = evaluate(preds, normal_weight=7.452174)
    expected_weight = 7.452174 * split_ratio
    assert abs(report.effective_normal_weight - expected_weight) < 1e-9
    assert report.primary == compute(preds, weighted=True, normal_weight=expected_weight)
    assert report.unweighted == compute(preds)
    assert report.primary.ad_f1 != report.unweighted.ad_f1
    payload = report.to_dict()
    assert "weighted" not in payload and "unweighted" in payload
    assert payload["support"]["effective_normal_weight"] == round(expected_weight, 6)
    # without a manifest weight nothing is scaled and both quads agree
    plain = evaluate(preds)
    assert plain.primary == plain.unweighted == compute(preds)
    assert plain.effective_normal_weight == 1.0

    # 6d) precision follows the same weight as the F1 next to it, and the FPR does not
    assert abs(
        report.precision - tp / (tp + fp * expected_weight)
    ) < 1e-12, (report.precision, tp, fp, expected_weight)
    assert abs(report.unweighted_precision - (tp / (tp + fp) if tp + fp else 0.0)) < 1e-12
    assert abs(report.normal_fpr - (fp / (fp + tn) if fp + tn else 0.0)) < 1e-12

    # 6e) illegal types are counted, not silently scored only as misses. The four-tuple
    # must not change: an out-of-set prediction is still a wrong type for the true class.
    illegal = make(
        [(True, "CPU"), (True, "MEMORY"), (False, None), (True, "DISK")],
        [(True, "SERVICE"), (True, "LOAD"), (False, "SERVICE"), (True, "SERVICE")],
    )
    legal_but_wrong = make(
        [(True, "CPU"), (True, "MEMORY"), (False, None), (True, "DISK")],
        [(True, "DISK"), (True, "CPU"), (False, None), (True, "DISK")],
    )
    illegal_report = evaluate(illegal)
    legal_report = evaluate(legal_but_wrong)
    assert illegal_report.illegal_types["count"] == 4, illegal_report.illegal_types
    assert illegal_report.illegal_types["by_label"] == {"SERVICE": 3, "LOAD": 1}
    assert illegal_report.illegal_types["on_anomaly_count"] == 3
    assert abs(illegal_report.illegal_types["rate"] - 1.0) < 1e-12
    assert illegal_report.illegal_types["count"] == 4
    # the same number of wrong type predictions, so AD must match exactly; the type
    # macro keeps its fixed four-label denominator instead of growing a SERVICE class
    assert illegal_report.primary.ad_f1 == legal_report.primary.ad_f1
    assert illegal_report.primary.ad_acc == legal_report.primary.ad_acc
    assert set(illegal_report.per_type) == set(DEFAULT_ANOMALY_TYPES)
    assert "SERVICE" not in illegal_report.per_type
    assert legal_report.illegal_types["count"] == 0
    assert collect_illegal_types(legal_but_wrong)["by_label"] == {}

    # 7) acceptance predicate
    base = Quad(0.70, 0.86, 0.50, 0.69)
    ok, detail = accept_quad(Quad(0.71, 0.86, 0.50, 0.70), base, 0.005, 0.005)
    assert ok, detail
    ok, _ = accept_quad(Quad(0.71, 0.80, 0.50, 0.70), base, 0.005, 0.005)
    assert not ok, "accuracy drop must reject"
    ok, _ = accept_quad(
        Quad(0.71, 0.86, 0.50, 0.70), base, 0.005, 0.005,
        prob_gain={"ad_f1": 0.5, "ati_macro_f1": 0.5}, min_prob_gain=0.8,
    )
    assert not ok, "bootstrap probability must reject"

    # 8) Pareto: a dominated candidate never wins, and a tie is refused
    cands = [
        Candidate("a", Quad(0.70, 0.86, 0.50, 0.70)),
        Candidate("b", Quad(0.70, 0.86, 0.50, 0.70)),
        Candidate("c", Quad(0.60, 0.80, 0.40, 0.60)),
    ]
    chosen, detail = select_pareto(cands)
    assert chosen is None, detail
    cands = [
        Candidate("a", Quad(0.70, 0.86, 0.50, 0.70)),
        Candidate("b", Quad(0.72, 0.86, 0.50, 0.70)),
    ]
    chosen, detail = select_pareto(cands)
    assert chosen is not None and chosen.candidate_id == "b", detail

    # 9) candidate-count correction
    assert abs(corrected_min_prob_gain(0.8, 6) - 0.9666666666666667) < 1e-9

    # 10) class_prob survives a preds round trip and stays None when absent
    scored_pred = SamplePrediction(
        sample_id="s",
        pred_is_anomaly=True,
        pred_type="CPU",
        gt_is_anomaly=True,
        gt_type="CPU",
        class_prob=0.73,
    )
    assert SamplePrediction.from_dict(scored_pred.to_dict()).class_prob == 0.73
    without = SamplePrediction("s", True, "CPU", True, "CPU")
    assert SamplePrediction.from_dict(without.to_dict()).class_prob is None

    # 11) class-A + type-None contradiction tracking
    contradiction_preds = [
        SamplePrediction("c1", True, "None", False, None),
        SamplePrediction("c2", True, None, True, "CPU"),
        SamplePrediction("c3", False, "None", False, None),
        SamplePrediction("c4", True, "CPU", True, "CPU"),
    ]
    contradiction_report = evaluate(contradiction_preds)
    assert contradiction_report.class_a_type_none == {
        "count": 2,
        "rate": 0.5,
        "on_normal_count": 1,
        "on_anomaly_count": 1,
    }, contradiction_report.class_a_type_none

    print("library.metrics selftest: ok")
    print(f"  parity sample: n=500 ad_f1={quad.ad_f1:.6f} ad_acc={quad.ad_acc:.6f} "
          f"ati_acc={quad.ati_acc:.6f} ati_macro_f1={quad.ati_macro_f1:.6f}")
    print(f"  weighted w={w}: ad_f1={weighted.ad_f1:.6f} ad_acc={weighted.ad_acc:.6f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="run the fixed vectors")
    parser.add_argument("--preds", default=None, help="preds.jsonl to score")
    parser.add_argument("--out", default=None, help="metrics.json output path")
    parser.add_argument(
        "--split-manifest",
        default="results/lib/r0/split_manifest.json",
        help="source of the single normal weight w",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=None,
        help="override w (only for reproducing an old number; gates always use the manifest)",
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not args.preds:
        parser.error("--preds is required unless --selftest is given")

    preds = load_preds(pathlib.Path(args.preds))
    weight = args.weight
    if weight is None:
        weight = resolve_normal_weight(pathlib.Path(args.split_manifest))
    report = evaluate(preds, normal_weight=weight)
    payload = report.to_dict()
    payload["preds_file"] = args.preds
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(f"[metrics] wrote {path}")
    else:
        print(text)
    print("[metrics] primary    " + report.primary.show())
    print(
        "[metrics] unweighted " + report.unweighted.show()
        + f"  (w_test={report.test_neg_pos_ratio} "
        f"w_split={report.effective_normal_weight:.6f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
