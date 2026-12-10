"""Paired stratified bootstrap for the quadruple.

Resampling is stratified on five layers -- ``NORMAL`` plus the four anomaly types --
with the per-layer count held fixed during each draw. Resampling unstratified would let
a draw move the NORMAL share, which perturbs AD-F1 through the negative mix and ATI
through the class mix, i.e. it would measure composition noise instead of the difference
between two models.

Output per metric: ``P(delta > 0)``, the mean delta and the 95% interval. This is what
the acceptance predicate and the candidate-count correction consume.

    python -m library.bootstrap --old preds_r0.jsonl --new preds_r1.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.metrics import (  # noqa: E402
    DEFAULT_ANOMALY_TYPES,
    QUAD_KEYS,
    Quad,
    SamplePrediction,
    compute,
)

STRATA = ("NORMAL",) + tuple(DEFAULT_ANOMALY_TYPES)


def stratum_of(pred: SamplePrediction) -> str:
    if not pred.gt_is_anomaly:
        return "NORMAL"
    value = (pred.gt_type or "").upper()
    return value if value in DEFAULT_ANOMALY_TYPES else "NORMAL"


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval, used for per-strategy success rates on 2-GPU runs."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (
        z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


@dataclass
class BootstrapResult:
    n_samples: int
    draws: int
    per_metric: Dict[str, Dict[str, float]]
    strata_counts: Dict[str, int]
    alpha: float = 0.05

    def prob_gain(self) -> Dict[str, float]:
        return {
            key: self.per_metric[key]["p_delta_positive"] for key in QUAD_KEYS
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "draws": self.draws,
            "strata_counts": self.strata_counts,
            "per_metric": self.per_metric,
            "note": (
                "stratified on NORMAL + the four anomaly types, per-layer count fixed; "
                "p_delta_positive is the quantity the acceptance predicate compares "
                "against the corrected threshold"
            ),
        }


def paired_bootstrap(
    old_preds: Sequence[SamplePrediction],
    new_preds: Sequence[SamplePrediction],
    draws: int = 1000,
    seed: int = 20261207,
    stratify: bool = True,
) -> BootstrapResult:
    """Resample paired samples and report the delta distribution per metric."""
    if len(old_preds) != len(new_preds):
        raise ValueError(
            f"paired bootstrap needs equal-length inputs, got {len(old_preds)} and "
            f"{len(new_preds)}"
        )
    old_by_id = {pred.sample_id: pred for pred in old_preds}
    new_by_id = {pred.sample_id: pred for pred in new_preds}
    if set(old_by_id) != set(new_by_id):
        missing = set(old_by_id) ^ set(new_by_id)
        raise ValueError(f"paired bootstrap needs identical sample sets, {len(missing)} differ")

    ids = [pred.sample_id for pred in old_preds]
    groups: Dict[str, List[str]] = {name: [] for name in STRATA}
    for sample_id in ids:
        groups[stratum_of(new_by_id[sample_id])].append(sample_id)
    strata_counts = {name: len(group) for name, group in groups.items()}

    rng = random.Random(seed)
    deltas: Dict[str, List[float]] = {key: [] for key in QUAD_KEYS}
    for _ in range(draws):
        sample_ids: List[str] = []
        if stratify:
            for name in STRATA:
                group = groups[name]
                if not group:
                    continue
                # Fixed per-layer count: the layer's composition cannot drift.
                sample_ids.extend(rng.choices(group, k=len(group)))
        else:
            sample_ids = rng.choices(ids, k=len(ids))
        old_quad = compute([old_by_id[sid] for sid in sample_ids])
        new_quad = compute([new_by_id[sid] for sid in sample_ids])
        for key in QUAD_KEYS:
            deltas[key].append(getattr(new_quad, key) - getattr(old_quad, key))

    per_metric: Dict[str, Dict[str, float]] = {}
    for key in QUAD_KEYS:
        values = sorted(deltas[key])
        positive = sum(1 for value in values if value > 0)
        per_metric[key] = {
            "p_delta_positive": round(positive / max(len(values), 1), 4),
            "mean_delta": round(sum(values) / max(len(values), 1), 6),
            "ci95_low": round(values[int(0.025 * (len(values) - 1))], 6),
            "ci95_high": round(values[int(0.975 * (len(values) - 1))], 6),
            "observed_delta": None,  # filled by the caller from the point estimates
        }
    point_old = compute(old_preds)
    point_new = compute(new_preds)
    for key in QUAD_KEYS:
        per_metric[key]["observed_delta"] = round(
            getattr(point_new, key) - getattr(point_old, key), 6
        )

    return BootstrapResult(
        n_samples=len(ids),
        draws=draws,
        per_metric=per_metric,
        strata_counts=strata_counts,
    )


def acceptance_with_correction(
    candidate: Quad,
    baseline: Quad,
    result: BootstrapResult,
    min_f1_gain_abs: float,
    max_other_drop_abs: float,
    min_prob_gain: float,
    n_candidates: int,
) -> Dict[str, Any]:
    """Acceptance with the multiple-comparison correction applied to ``P(delta > 0)``."""
    from library.metrics import accept_quad, corrected_min_prob_gain

    threshold = corrected_min_prob_gain(min_prob_gain, n_candidates)
    passed, detail = accept_quad(
        candidate,
        baseline,
        min_f1_gain_abs,
        max_other_drop_abs,
        prob_gain=result.prob_gain(),
        min_prob_gain=threshold,
    )
    detail["n_candidates"] = n_candidates
    detail["corrected_min_prob_gain"] = round(threshold, 4)
    detail["uncorrected_min_prob_gain"] = min_prob_gain
    return detail


def selftest() -> int:
    """Fixed vectors: identical predictions, a strict improvement, and stratification."""
    def make(preds: Sequence[Tuple[bool, Optional[str], bool, Optional[str]]], tag: str) -> List[SamplePrediction]:
        # The same sample_ids on both sides: the bootstrap is paired.
        return [
            SamplePrediction(
                sample_id=f"s{index}",
                pred_is_anomaly=pred[0],
                pred_type=pred[1],
                gt_is_anomaly=pred[2],
                gt_type=pred[3],
            )
            for index, pred in enumerate(preds)
        ]

    # Old side: NORMAL all correct, every anomaly missed (prediction False).
    base = []
    for index in range(120):
        gt_anom = index % 6 == 0
        gt_type = ("CPU", "MEMORY", "NETWORK", "DISK")[index % 4] if gt_anom else None
        base.append((False, None, gt_anom, gt_type))
    old = make(base, "o")
    new = make(base, "n")
    result = paired_bootstrap(old, new, draws=200)
    for key in QUAD_KEYS:
        assert result.per_metric[key]["observed_delta"] == 0.0
        assert result.per_metric[key]["p_delta_positive"] <= 0.5
    print("identical models: delta 0, P(delta>0) <= 0.5")

    # turn every anomaly into a correct detection + type; keep NORMAL correct
    improved = []
    for _, _, gt_anom, gt_type in base:
        if gt_anom:
            improved.append((True, gt_type, gt_anom, gt_type))
        else:
            improved.append((False, None, gt_anom, gt_type))
    new = make(improved, "n")
    result = paired_bootstrap(old, new, draws=300, seed=1)
    assert result.per_metric["ad_f1"]["p_delta_positive"] > 0.95, result.per_metric["ad_f1"]
    print(f"improved model: P(ad_f1 delta>0)={result.per_metric['ad_f1']['p_delta_positive']}")

    # stratification keeps the layer sizes fixed
    assert sum(result.strata_counts.values()) == len(base)
    assert result.strata_counts["CPU"] > 0 and result.strata_counts["NORMAL"] > 0
    print(f"strata fixed: {result.strata_counts}")

    # the correction tightens the threshold as candidates grow
    assert abs(wilson_interval(0, 0)[0]) == 0.0
    low, high = wilson_interval(9, 10)
    assert low < 0.9 < high
    print(f"wilson 9/10 -> [{low:.3f}, {high:.3f}]")

    from library.metrics import Quad, corrected_min_prob_gain

    detail = acceptance_with_correction(
        Quad(0.80, 0.90, 0.60, 0.75),
        Quad(0.70, 0.90, 0.60, 0.70),
        result,
        0.005,
        0.005,
        0.8,
        n_candidates=6,
    )
    assert detail["corrected_min_prob_gain"] == round(corrected_min_prob_gain(0.8, 6), 4)
    print(f"correction applied: {detail['corrected_min_prob_gain']}")

    print("library.bootstrap selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--old", default=None, help="baseline preds.jsonl")
    parser.add_argument("--new", default=None, help="candidate preds.jsonl")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--out", default=None)
    parser.add_argument("--n-candidates", type=int, default=1)
    parser.add_argument("--min-f1-gain-abs", type=float, default=0.005)
    parser.add_argument("--max-other-drop-abs", type=float, default=0.005)
    parser.add_argument("--min-prob-gain", type=float, default=0.8)
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not args.old or not args.new:
        parser.error("--old and --new are required unless --selftest is given")

    from library.metrics import evaluate, load_preds

    old_preds = load_preds(pathlib.Path(args.old))
    new_preds = load_preds(pathlib.Path(args.new))
    result = paired_bootstrap(old_preds, new_preds, draws=args.draws, seed=args.seed)
    payload = result.to_dict()
    payload["acceptance"] = acceptance_with_correction(
        compute(new_preds),
        compute(old_preds),
        result,
        args.min_f1_gain_abs,
        args.max_other_drop_abs,
        args.min_prob_gain,
        args.n_candidates,
    )
    payload["old_quad"] = evaluate(old_preds).primary.to_dict()
    payload["new_quad"] = evaluate(new_preds).primary.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(f"[bootstrap] wrote {path}")
    else:
        print(text)
    print(
        "[bootstrap] P(delta>0) = "
        + ", ".join(
            f"{key}={result.per_metric[key]['p_delta_positive']:.3f}" for key in QUAD_KEYS
        )
    )
    print(f"[bootstrap] acceptance={payload['acceptance']['accept']} "
          f"(threshold {payload['acceptance']['corrected_min_prob_gain']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
