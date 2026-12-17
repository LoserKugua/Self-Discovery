"""Paired stratified bootstrap for the quadruple.

Resampling is stratified on five layers -- ``NORMAL`` plus the four anomaly types --
with the per-layer count held fixed during each draw. Resampling unstratified would let
a draw move the NORMAL share, which perturbs AD-F1 through the negative mix and ATI
through the class mix, i.e. it would measure composition noise instead of the difference
between two models.

Output per metric: ``P(delta > 0)``, the mean delta and the 95% interval. This is what
the acceptance predicate and the candidate-count correction consume.

Single seed is the gate default (greedy evaluation). When a comparison was measured at
T>0, pass every seed and ``paired_bootstrap_multiseed`` also resamples the seed, so the
interval contains decoding variance; the per-seed point estimates and their range are
written as ``seed_spread``.

    python -m library.bootstrap --old preds_r0.jsonl --new preds_r1.jsonl
    python -m library.bootstrap \
        --old-seed-files 20261207=a_r0.jsonl,20261208=b_r0.jsonl \
        --new-seed-files 20261207=a_r1.jsonl,20261208=b_r1.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from dataclasses import dataclass, field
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
    effective_normal_weight,
    infer_anomaly_types,
)

STRATA = ("NORMAL",) + tuple(DEFAULT_ANOMALY_TYPES)


def stratum_of(
    pred: SamplePrediction,
    anomaly_types: Sequence[str] = DEFAULT_ANOMALY_TYPES,
) -> str:
    if not pred.gt_is_anomaly:
        return "NORMAL"
    value = (pred.gt_type or "").upper()
    return value if value in anomaly_types else "NORMAL"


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
    # ``w_test`` from the split manifest and the weight the draws actually used. Both
    # are recorded so a delta distribution can be traced back to its convention.
    test_neg_pos_ratio: Optional[float] = None
    effective_normal_weight: float = 1.0
    # Multi-seed runs: the seeds the draws picked from, and the spread of the point
    # estimate across them. A gain below ``range`` is not a result.
    seeds: List[int] = field(default_factory=list)
    seed_spread: Dict[str, Dict[str, Any]] = field(default_factory=dict)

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
            "test_neg_pos_ratio": self.test_neg_pos_ratio,
            "effective_normal_weight": round(self.effective_normal_weight, 6),
            "n_seeds": len(self.seeds) or 1,
            "seeds": self.seeds,
            "seed_spread": self.seed_spread,
            "convention": (
                "primary (NORMAL rows scaled to the D_test class prior)"
                if self.test_neg_pos_ratio is not None
                else "unweighted (no w given)"
            ),
            "note": (
                "stratified on NORMAL + the four anomaly types, per-layer count fixed"
                + (
                    "; each draw also picks one seed uniformly, so the interval "
                    "contains decoding variance"
                    if len(self.seeds) > 1
                    else ""
                )
                + "; p_delta_positive is the quantity the acceptance predicate "
                "compares against the corrected threshold"
            ),
        }


def paired_bootstrap(
    old_preds: Sequence[SamplePrediction],
    new_preds: Sequence[SamplePrediction],
    draws: int = 1000,
    seed: int = 20261207,
    stratify: bool = True,
    target_neg_pos_ratio: Optional[float] = None,
) -> BootstrapResult:
    """Resample paired samples and report the delta distribution per metric.

    ``target_neg_pos_ratio`` is ``w_test`` from the split manifest. When it is given,
    every draw -- and the point estimate -- is scored with the primary convention, so
    ``P(delta > 0)`` describes the metric the gate actually decides on. Leaving it
    ``None`` keeps the historical unweighted distribution and must not be used to
    accept an edit.
    """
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
    active_types = infer_anomaly_types(new_preds)
    active_strata = ("NORMAL",) + tuple(active_types)
    groups: Dict[str, List[str]] = {name: [] for name in active_strata}
    for sample_id in ids:
        groups[stratum_of(new_by_id[sample_id], active_types)].append(sample_id)
    strata_counts = {name: len(group) for name, group in groups.items()}

    weighted = target_neg_pos_ratio is not None
    # Stratification holds every layer count fixed, so n_pos and n_neg -- and therefore
    # the effective weight -- are the same in every draw. An unstratified draw can move
    # them, so the weight is recomputed per draw in that case.
    point_weight = (
        effective_normal_weight(new_preds, target_neg_pos_ratio) if weighted else 1.0
    )
    rng = random.Random(seed)
    deltas: Dict[str, List[float]] = {key: [] for key in QUAD_KEYS}
    for _ in range(draws):
        sample_ids: List[str] = []
        if stratify:
            for name in active_strata:
                group = groups[name]
                if not group:
                    continue
                # Fixed per-layer count: the layer's composition cannot drift.
                sample_ids.extend(rng.choices(group, k=len(group)))
        else:
            sample_ids = rng.choices(ids, k=len(ids))
        draw_old = [old_by_id[sid] for sid in sample_ids]
        draw_new = [new_by_id[sid] for sid in sample_ids]
        weight = (
            point_weight
            if stratify
            else effective_normal_weight(draw_new, target_neg_pos_ratio)
        )
        old_quad = compute(draw_old, weighted=weighted, normal_weight=weight, anomaly_types=active_types)
        new_quad = compute(draw_new, weighted=weighted, normal_weight=weight, anomaly_types=active_types)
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
    point_old = compute(old_preds, weighted=weighted, normal_weight=point_weight, anomaly_types=active_types)
    point_new = compute(new_preds, weighted=weighted, normal_weight=point_weight, anomaly_types=active_types)
    for key in QUAD_KEYS:
        per_metric[key]["observed_delta"] = round(
            getattr(point_new, key) - getattr(point_old, key), 6
        )

    return BootstrapResult(
        n_samples=len(ids),
        draws=draws,
        per_metric=per_metric,
        strata_counts=strata_counts,
        test_neg_pos_ratio=target_neg_pos_ratio,
        effective_normal_weight=point_weight,
    )


def _validate_seed_maps(
    old_by_seed: Mapping[int, Sequence[SamplePrediction]],
    new_by_seed: Mapping[int, Sequence[SamplePrediction]],
) -> List[int]:
    if set(old_by_seed) != set(new_by_seed):
        raise ValueError(
            "multi-seed bootstrap needs the same seed keys on both sides, got "
            f"{sorted(old_by_seed)} and {sorted(new_by_seed)}"
        )
    seeds = sorted(old_by_seed)
    if not seeds:
        raise ValueError("multi-seed bootstrap needs at least one seed")
    reference = {pred.sample_id for pred in new_by_seed[seeds[0]]}
    for current in seeds:
        for label, side in (("old", old_by_seed), ("new", new_by_seed)):
            ids = {pred.sample_id for pred in side[current]}
            if len(ids) != len(side[current]) or ids != reference:
                raise ValueError(
                    f"seed {current} {label} side does not cover the same sample set as "
                    f"seed {seeds[0]}"
                )
    return seeds


def paired_bootstrap_multiseed(
    old_by_seed: Mapping[int, Sequence[SamplePrediction]],
    new_by_seed: Mapping[int, Sequence[SamplePrediction]],
    draws: int = 1000,
    seed: int = 20261207,
    stratify: bool = True,
    target_neg_pos_ratio: Optional[float] = None,
) -> BootstrapResult:
    """Paired bootstrap over windows and decoding seeds.

    Each draw resamples the windows (stratified, fixed per-layer count) and then picks
    one seed uniformly from the seeds present on both sides, replaying that seed's
    prediction for every resampled window. The resulting interval therefore contains
    the decoding variance that a single-seed bootstrap misses: at T>0 two runs of the
    same checkpoint are two samples, not one answer.

    ``old_by_seed`` / ``new_by_seed`` map a seed to that run's predictions; every seed
    must cover the same sample ids.
    """
    seeds = _validate_seed_maps(old_by_seed, new_by_seed)
    reference_seed = seeds[0]
    old_maps = {
        current: {pred.sample_id: pred for pred in old_by_seed[current]}
        for current in seeds
    }
    new_maps = {
        current: {pred.sample_id: pred for pred in new_by_seed[current]}
        for current in seeds
    }
    ids = [pred.sample_id for pred in new_by_seed[reference_seed]]
    groups: Dict[str, List[str]] = {name: [] for name in STRATA}
    for sample_id in ids:
        groups[stratum_of(new_maps[reference_seed][sample_id])].append(sample_id)
    strata_counts = {name: len(group) for name, group in groups.items()}

    weighted = target_neg_pos_ratio is not None
    # Stratification holds every layer count fixed, so n_pos/n_neg -- and therefore
    # the effective weight -- are the same in every draw.
    point_weight = (
        effective_normal_weight(new_by_seed[reference_seed], target_neg_pos_ratio)
        if weighted
        else 1.0
    )

    # Per-seed point estimates: their range is the decoding noise a reported gain must
    # exceed, and the same side of the comparison for every seed.
    per_seed_delta: Dict[str, Dict[int, float]] = {key: {} for key in QUAD_KEYS}
    for current in seeds:
        seed_old = compute(
            old_by_seed[current], weighted=weighted, normal_weight=point_weight
        )
        seed_new = compute(
            new_by_seed[current], weighted=weighted, normal_weight=point_weight
        )
        for key in QUAD_KEYS:
            per_seed_delta[key][current] = (
                getattr(seed_new, key) - getattr(seed_old, key)
            )

    rng = random.Random(seed)
    deltas: Dict[str, List[float]] = {key: [] for key in QUAD_KEYS}
    for _ in range(draws):
        chosen = seeds[rng.randrange(len(seeds))]
        if stratify:
            sample_ids: List[str] = []
            for name in STRATA:
                group = groups[name]
                if not group:
                    continue
                sample_ids.extend(rng.choices(group, k=len(group)))
        else:
            sample_ids = rng.choices(ids, k=len(ids))
        old_side = old_maps[chosen]
        new_side = new_maps[chosen]
        draw_old = [old_side[sample_id] for sample_id in sample_ids]
        draw_new = [new_side[sample_id] for sample_id in sample_ids]
        weight = (
            point_weight
            if stratify
            else effective_normal_weight(draw_new, target_neg_pos_ratio)
        )
        old_quad = compute(draw_old, weighted=weighted, normal_weight=weight)
        new_quad = compute(draw_new, weighted=weighted, normal_weight=weight)
        for key in QUAD_KEYS:
            deltas[key].append(getattr(new_quad, key) - getattr(old_quad, key))

    per_metric: Dict[str, Dict[str, float]] = {}
    seed_spread: Dict[str, Dict[str, Any]] = {}
    for key in QUAD_KEYS:
        values = sorted(deltas[key])
        positive = sum(1 for value in values if value > 0)
        seed_values = [per_seed_delta[key][current] for current in seeds]
        mean_delta = sum(seed_values) / len(seed_values)
        per_metric[key] = {
            "p_delta_positive": round(positive / max(len(values), 1), 4),
            "mean_delta": round(sum(values) / max(len(values), 1), 6),
            "ci95_low": round(values[int(0.025 * (len(values) - 1))], 6),
            "ci95_high": round(values[int(0.975 * (len(values) - 1))], 6),
            "observed_delta": round(mean_delta, 6),
        }
        seed_spread[key] = {
            "per_seed_delta": {
                str(current): round(value, 6)
                for current, value in per_seed_delta[key].items()
            },
            "mean": round(mean_delta, 6),
            "range": round(max(seed_values) - min(seed_values), 6),
        }

    return BootstrapResult(
        n_samples=len(ids),
        draws=draws,
        per_metric=per_metric,
        strata_counts=strata_counts,
        test_neg_pos_ratio=target_neg_pos_ratio,
        effective_normal_weight=point_weight,
        seeds=seeds,
        seed_spread=seed_spread,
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

    # weighted convention: the same weights as library.metrics, and a weight of 1.0
    # on a split whose own class ratio equals the target ratio
    weighted = paired_bootstrap(old, new, draws=50, target_neg_pos_ratio=6.0)
    assert weighted.test_neg_pos_ratio == 6.0
    strata = weighted.strata_counts
    n_pos = sum(count for name, count in strata.items() if name != "NORMAL")
    n_neg = strata["NORMAL"]
    assert abs(weighted.effective_normal_weight - 6.0 * (n_pos / n_neg)) < 1e-9, (
        weighted.effective_normal_weight, strata
    )
    assert weighted.to_dict()["convention"].startswith("primary")
    # a target ratio that equals the split's own neg:pos ratio leaves w_split at 1.0:
    # this is the D_test case, where the split is the source of w_test
    same_prior = paired_bootstrap(
        old, new, draws=50, target_neg_pos_ratio=n_neg / n_pos
    )
    assert abs(same_prior.effective_normal_weight - 1.0) < 1e-9
    # a weighted delta must differ from the unweighted one as soon as the change moves
    # NORMAL rows: predicting every window anomalous gains recall and pays 100 FPs
    all_anomaly = []
    for _, _, gt_anom, gt_type in base:
        all_anomaly.append((True, gt_type or "CPU", gt_anom, gt_type))
    new_all = make(all_anomaly, "n")
    plain = paired_bootstrap(old, new_all, draws=200, seed=3)
    scaled = paired_bootstrap(
        old, new_all, draws=200, seed=3, target_neg_pos_ratio=1.0
    )
    # w_split = 1.0 * 20/100 = 0.2, so the 100 false positives cost a fifth as much and
    # the AD-F1 gain is larger than the unweighted one
    assert abs(scaled.effective_normal_weight - 0.2) < 1e-9
    assert (
        scaled.per_metric["ad_f1"]["observed_delta"]
        > plain.per_metric["ad_f1"]["observed_delta"] + 0.3
    ), (plain.per_metric["ad_f1"], scaled.per_metric["ad_f1"])
    print(
        "weighted convention: w_split="
        f"{weighted.effective_normal_weight:.3f}, "
        f"delta ad_f1 unweighted={plain.per_metric['ad_f1']['observed_delta']:.4f} "
        f"weighted={scaled.per_metric['ad_f1']['observed_delta']:.4f}"
    )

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

    # Multi-seed: the same improvement measured twice. Both seeds see the same windows,
    # one seed misses two detections, so the per-seed point estimates differ and the
    # interval must be at least as wide as the single-seed one.
    improved_b = list(improved)
    for offset in (12, 42):
        _, _, gt_anom, gt_type = improved_b[offset]
        assert gt_anom
        improved_b[offset] = (False, None, gt_anom, gt_type)
    multi = paired_bootstrap_multiseed(
        {1: old, 2: old}, {1: new, 2: make(improved_b, "n")}, draws=300, seed=5,
        target_neg_pos_ratio=6.0,
    )
    assert multi.seeds == [1, 2]
    assert multi.to_dict()["n_seeds"] == 2
    spread = multi.seed_spread["ad_f1"]
    assert set(spread["per_seed_delta"]) == {"1", "2"}, spread
    assert spread["range"] > 0.0, spread
    assert abs(
        multi.per_metric["ad_f1"]["observed_delta"] - spread["mean"]
    ) < 1e-9, (multi.per_metric["ad_f1"], spread)
    assert multi.effective_normal_weight == weighted.effective_normal_weight
    print(
        f"multi-seed: per-seed ad_f1 delta={spread['per_seed_delta']} "
        f"range={spread['range']:.4f} P(delta>0)={multi.per_metric['ad_f1']['p_delta_positive']}"
    )
    # Mismatched seed keys or sample sets must fail loudly, not silently drop a seed.
    for broken_old, broken_new in (
        ({1: old}, {2: new}),
        ({1: old}, {1: new[:-1]}),
    ):
        try:
            paired_bootstrap_multiseed(broken_old, broken_new, draws=10)
        except ValueError:
            pass
        else:
            raise AssertionError("multi-seed bootstrap accepted mismatched inputs")

    print("library.bootstrap selftest: ok")
    return 0


def _load_seed_files(spec: str) -> Dict[int, List[SamplePrediction]]:
    from library.metrics import load_preds

    out: Dict[int, List[SamplePrediction]] = {}
    for item in str(spec).split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise SystemExit(
                f"[bootstrap] --seed-files expects seed=path pairs, got {item!r}"
            )
        raw_seed, raw_path = item.split("=", 1)
        out[int(raw_seed.strip())] = load_preds(pathlib.Path(raw_path.strip()))
    return out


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
    parser.add_argument(
        "--split-manifest",
        default="results/lib/r0/split_manifest.json",
        help="source of w_test; every draw is scored under the primary convention",
    )
    parser.add_argument(
        "--weight",
        type=float,
        default=None,
        help="override w_test (reproducing an old number only)",
    )
    parser.add_argument(
        "--unweighted",
        action="store_true",
        help="historical convention; not a gate input",
    )
    parser.add_argument(
        "--old-seed-files",
        default=None,
        help=(
            "multi-seed baseline, as seed=path pairs: every draw then also samples a "
            "seed, so the interval contains decoding variance"
        ),
    )
    parser.add_argument(
        "--new-seed-files",
        default=None,
        help="multi-seed candidate, same format as --old-seed-files",
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    multiseed = bool(args.old_seed_files or args.new_seed_files)
    if multiseed and not (args.old_seed_files and args.new_seed_files):
        parser.error("--old-seed-files and --new-seed-files must be given together")
    if not multiseed and (not args.old or not args.new):
        parser.error(
            "--old and --new are required unless --selftest or the seed-file pair is given"
        )

    from library.metrics import evaluate, load_preds, resolve_normal_weight

    weight = None if args.unweighted else args.weight
    if weight is None and not args.unweighted:
        weight = resolve_normal_weight(pathlib.Path(args.split_manifest))
        if weight is None:
            raise SystemExit(
                f"[bootstrap] no w_test in {args.split_manifest}; the primary convention "
                "needs it.\nfix: pass --split-manifest <run-dir>/split_manifest.json, "
                "--weight <w>, or --unweighted to reproduce the historical number"
            )
    if multiseed:
        old_by_seed = _load_seed_files(args.old_seed_files)
        new_by_seed = _load_seed_files(args.new_seed_files)
        result = paired_bootstrap_multiseed(
            old_by_seed, new_by_seed, draws=args.draws, seed=args.seed,
            target_neg_pos_ratio=weight,
        )
        # The point estimate table reports the first seed; the spread is in the payload.
        first = result.seeds[0]
        old_preds = old_by_seed[first]
        new_preds = new_by_seed[first]
    else:
        old_preds = load_preds(pathlib.Path(args.old))
        new_preds = load_preds(pathlib.Path(args.new))
        result = paired_bootstrap(
            old_preds, new_preds, draws=args.draws, seed=args.seed,
            target_neg_pos_ratio=weight,
        )
    old_report = evaluate(old_preds, normal_weight=weight)
    new_report = evaluate(new_preds, normal_weight=weight)
    payload = result.to_dict()
    payload["acceptance"] = acceptance_with_correction(
        new_report.primary,
        old_report.primary,
        result,
        args.min_f1_gain_abs,
        args.max_other_drop_abs,
        args.min_prob_gain,
        args.n_candidates,
    )
    payload["old_quad"] = old_report.primary.to_dict()
    payload["new_quad"] = new_report.primary.to_dict()
    payload["old_unweighted"] = old_report.unweighted.to_dict()
    payload["new_unweighted"] = new_report.unweighted.to_dict()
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
    if len(result.seeds) > 1:
        spread = ", ".join(
            f"{key}={result.seed_spread[key]['range'] * 100:.2f}pp" for key in QUAD_KEYS
        )
        print(f"[bootstrap] seed spread over {result.seeds}: {spread}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
