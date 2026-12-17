"""Signal utility report, in two stages.

Stage 1 (``stage1``) is independent of the coverage matrix and only answers "is this
signal usable at all": missing rate, variance, univariate AUC per anomaly type,
signal-to-signal correlation, and the distribution of the entity each signal picks.
It is a hard-failure screen only. A weak univariate AUC does **not** switch a signal
off -- it queues it for the L0.4 downstream ablation.

Stage 2 (``stage2``) needs the coverage matrix and measures signal x strategy
success mutual information plus the ablation of dropping one signal and refitting
the router on the cached matrix.

Label scope is enforced, not remembered: every entry point takes ``split`` and calls
``assert_no_val`` / ``assert_no_test``. Stage 1 is restricted to ``D_tr`` (or a subset
of it); the historical AUC table in docs/analysis was measured on D_test and is only
a magnitude reference.

``eg.jsonl`` is built from the 1800-row training pool, so its rows all carry
``split: train`` -- including the 360 that belong to D_val. The split manifest is
therefore a required input: every row is re-tagged from it and non-``train`` rows are
dropped before any statistic is computed.

    python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl \
        --manifest results/lib/r0/split_manifest.json
    python -m knowledge.signal_report 2 --coverage results/lib/r0/coverage_probe.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knowledge.eg_lite import (  # noqa: E402
    EvidenceGraph,
    assert_no_test,
    assert_no_val,
    eg_config_from_profile,
    load_eg_split,
    load_records,
    tag_splits,
)

DEFAULT_MANIFEST = "results/lib/r0/split_manifest.json"

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")

# Historical univariate AUC on D_test, from
# Historical AUC values from the archived 4-class diagnosis (copy removed). Magnitude only:
# a different split or negative mix legitimately lands 0.15 away.
HISTORICAL_REL_AUC = {"CPU": 0.97, "DISK": 0.79, "MEMORY": 0.89, "NETWORK": 0.55}
HISTORICAL_TOLERANCE = 0.15


@dataclass
class SignalStats:
    name: str
    n: int
    missing_rate: float
    variance: float
    constant_rate: float
    univariate_auc: Dict[str, Optional[float]]
    auc_vs_historical: Dict[str, Optional[float]]
    mean: float
    p50: float
    p99: float
    top_entities: List[Tuple[str, int]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "missing_rate": self.missing_rate,
            "variance": self.variance,
            "constant_rate": self.constant_rate,
            "univariate_auc": self.univariate_auc,
            "auc_vs_historical": self.auc_vs_historical,
            "mean": self.mean,
            "p50": self.p50,
            "p99": self.p99,
            "top_entities": self.top_entities,
        }


def auc_score(positives: Sequence[float], negatives: Sequence[float]) -> Optional[float]:
    """Rank AUC with ties counted as 0.5, so a constant signal gives exactly 0.5."""
    if not positives or not negatives:
        return None
    wins = 0.0
    for value in positives:
        for other in negatives:
            if value > other:
                wins += 1.0
            elif value == other:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _feature_value(graph: EvidenceGraph, name: str) -> float:
    entry = (graph.signals or {}).get(name) or {}
    if not entry.get("present"):
        return float("nan")
    return float(entry.get("value", 0.0))


def _entity(graph: EvidenceGraph, name: str) -> str:
    entry = (graph.signals or {}).get(name) or {}
    return str(entry.get("entity") or "")


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def stage1(
    graphs: Sequence[EvidenceGraph],
    signal_names: Sequence[str],
    split: str,
    weak_auc_margin_abs: float = 0.10,
) -> Dict[str, Any]:
    """Per-signal descriptive statistics on one split. Never called with D_val."""
    assert_no_val(graphs, "signal_report.stage1")
    assert_no_test(graphs, "signal_report.stage1")
    if not graphs:
        raise ValueError("stage1 needs at least one EG row")
    splits = {graph.split for graph in graphs}
    if len(splits) > 1:
        raise AssertionError(f"stage1 received mixed splits {sorted(splits)}")

    sample_ids = [graph.sample_id for graph in graphs]
    per_signal: Dict[str, SignalStats] = {}
    for name in signal_names:
        raw = [_feature_value(graph, name) for graph in graphs]
        present = [value for value in raw if not math.isnan(value)]
        missing_rate = 1.0 - (len(present) / len(raw)) if raw else 1.0
        variance = _variance(present)
        constant_rate = (
            sum(1 for value in present if abs(value - present[0]) <= 1e-12) / len(present)
            if present
            else 1.0
        )
        auc_by_type: Dict[str, Optional[float]] = {}
        for anomaly_type in ANOMALY_TYPES:
            positives = [
                value
                for value, graph in zip(raw, graphs)
                if not math.isnan(value)
                and graph.gt_is_anomaly
                and (graph.gt_type or "").upper() == anomaly_type
            ]
            negatives = [
                value
                for value, graph in zip(raw, graphs)
                if not math.isnan(value) and not graph.gt_is_anomaly
            ]
            auc_by_type[anomaly_type] = auc_score(positives, negatives)
        auc_vs_history: Dict[str, Optional[float]] = {}
        for anomaly_type, auc in auc_by_type.items():
            reference = HISTORICAL_REL_AUC.get(anomaly_type)
            auc_vs_history[anomaly_type] = (
                None if auc is None or reference is None else auc - reference
            )
        entity_counter = Counter(
            _entity(graph, name) for graph in graphs if (graph.signals.get(name) or {}).get("present")
        )
        per_signal[name] = SignalStats(
            name=name,
            n=len(present),
            missing_rate=round(missing_rate, 6),
            variance=round(variance, 6),
            constant_rate=round(constant_rate, 6),
            univariate_auc={
                key: (None if value is None else round(value, 4))
                for key, value in auc_by_type.items()
            },
            auc_vs_historical={
                key: (None if value is None else round(value, 4))
                for key, value in auc_vs_history.items()
            },
            mean=round(_mean(present), 6),
            p50=round(_quantile(present, 0.50), 6),
            p99=round(_quantile(present, 0.99), 6),
            top_entities=entity_counter.most_common(5),
        )

    correlations = _correlation_matrix(graphs, signal_names)
    verdicts = _verdicts(per_signal, weak_auc_margin_abs)
    return {
        "stage": 1,
        "split": split,
        "scope": "D_tr (labels read only from the training pool)",
        "label_guard": "assert_no_val + assert_no_test passed at entry",
        "sample_count": len(graphs),
        "sample_ids": sample_ids,
        "signals": {name: stats.to_dict() for name, stats in per_signal.items()},
        "correlation": correlations,
        "verdicts": verdicts,
        "weak_auc_margin_abs": weak_auc_margin_abs,
        "baseline_note": (
            "historical AUC values in the archived 4-class diagnosis (copy removed) "
            "were measured on D_test and are a magnitude reference, not a reproduction target"
        ),
    }


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _correlation_matrix(
    graphs: Sequence[EvidenceGraph], signal_names: Sequence[str]
) -> Dict[str, Dict[str, float]]:
    columns: Dict[str, List[float]] = {}
    for name in signal_names:
        columns[name] = [_feature_value(graph, name) for graph in graphs]
    matrix: Dict[str, Dict[str, float]] = {}
    for left in signal_names:
        matrix[left] = {}
        for right in signal_names:
            matrix[left][right] = round(_pearson(columns[left], columns[right]), 4)
    return matrix


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    pairs = [
        (a, b)
        for a, b in zip(left, right)
        if not math.isnan(a) and not math.isnan(b)
    ]
    if len(pairs) < 3:
        return 0.0
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    mean_x, mean_y = _mean(xs), _mean(ys)
    num = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    if den_x <= 1e-12 or den_y <= 1e-12:
        return 0.0
    return num / (den_x * den_y)


def _verdicts(
    per_signal: Mapping[str, SignalStats], weak_auc_margin_abs: float
) -> Dict[str, Any]:
    """Hard-failure screen plus the weak-univariate queue.

    Neither verdict removes a signal. ``hard_failure`` is a bug report against our own
    extractor; ``weak_univariate`` only queues the signal for the L0.4 ablation,
    because a weak marginal signal can still be the one that separates two strategies.
    """
    hard_failure: List[str] = []
    weak: List[str] = []
    notes: Dict[str, str] = {}
    for name, stats in per_signal.items():
        reasons = []
        if stats.missing_rate > 0.5:
            reasons.append(f"missing_rate {stats.missing_rate:.2f} > 0.5")
        if stats.n > 0 and stats.variance <= 1e-9:
            reasons.append("variance ~ 0")
        if reasons:
            hard_failure.append(name)
            notes[name] = "; ".join(reasons)
            continue
        for anomaly_type, auc in stats.univariate_auc.items():
            if auc is None:
                continue
            if abs(auc - 0.5) < weak_auc_margin_abs:
                weak.append(name)
                notes[name] = (
                    f"weak_univariate: {anomaly_type} AUC {auc:.3f} within "
                    f"{weak_auc_margin_abs} of 0.5"
                )
                break
    return {
        "hard_failure": hard_failure,
        "weak_univariate": sorted(set(weak)),
        "notes": notes,
        "action": (
            "no signal is switched off here; hard_failure means fix the extractor, "
            "weak_univariate means queue for the L0.4 downstream ablation"
        ),
    }


def network_verdict(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Pre-register the "NETWORK evidence is not separable" conclusion.

    Written into the report **before** Gate A so a failing gate cannot be retroactively
    explained by it. A type is declared non-separable when no enabled signal reaches a
    usable univariate AUC for it on D_tr.
    """
    best: Optional[Tuple[str, float]] = None
    for name, stats in (report.get("signals") or {}).items():
        auc = (stats.get("univariate_auc") or {}).get("NETWORK")
        if auc is None:
            continue
        distance = abs(auc - 0.5)
        if best is None or distance > best[1]:
            best = (name, distance)
    if best is None:
        return {"separable": None, "reason": "no NETWORK AUC computed"}
    name, distance = best
    auc = report["signals"][name]["univariate_auc"]["NETWORK"]
    margin = float(report.get("weak_auc_margin_abs") or 0.10)
    separable = distance >= margin and auc > 0.5
    return {
        "separable": separable,
        "best_signal": name,
        "best_auc": auc,
        "best_distance_from_chance": round(distance, 4),
        "margin_abs": margin,
        "historical_reference_auc": HISTORICAL_REL_AUC["NETWORK"],
        "statement": (
            "NETWORK evidence is separable on D_tr; it stays inside the H1/H2 conclusion set"
            if separable
            else "NETWORK evidence is NOT separable on D_tr: report it as its own conclusion "
            "and keep it out of the H1/H2 claims (docs/library.md, L0.2)"
        ),
    }


# --------------------------------------------------------------------------- #
# stage 2: needs the coverage matrix
# --------------------------------------------------------------------------- #


def mutual_information(
    values: Sequence[float], labels: Sequence[int], bins: int = 4
) -> float:
    """Mutual information between a discretised signal and a binary success label.

    Equal-frequency binning keeps the estimate from collapsing on skewed signals.
    """
    pairs = [
        (value, label)
        for value, label in zip(values, labels)
        if not math.isnan(value)
    ]
    if len(pairs) < bins * 2:
        return 0.0
    ordered = sorted(pairs, key=lambda pair: pair[0])
    edges = [ordered[int(len(ordered) * i / bins)][0] for i in range(1, bins)]
    joint: Counter = Counter()
    marginal_x: Counter = Counter()
    marginal_y: Counter = Counter()
    total = len(ordered)
    for value, label in ordered:
        bucket = sum(1 for edge in edges if value >= edge)
        joint[(bucket, label)] += 1
        marginal_x[bucket] += 1
        marginal_y[label] += 1
    mi = 0.0
    for (bucket, label), count in joint.items():
        p_xy = count / total
        p_x = marginal_x[bucket] / total
        p_y = marginal_y[label] / total
        mi += p_xy * math.log(p_xy / (p_x * p_y), 2)
    return mi


def stage2(
    graphs: Sequence[EvidenceGraph],
    success: Mapping[Tuple[str, str], float],
    strategy_ids: Sequence[str],
    signal_names: Sequence[str],
    split: str = "probe",
) -> Dict[str, Any]:
    """Signal x per-strategy success mutual information. D_val rows are refused."""
    assert_no_val(graphs, "signal_report.stage2")
    assert_no_test(graphs, "signal_report.stage2")
    by_id = {graph.sample_id: graph for graph in graphs}
    result: Dict[str, Any] = {"stage": 2, "split": split, "per_strategy": {}}
    for strategy_id in strategy_ids:
        labels: List[int] = []
        ordered_graphs: List[EvidenceGraph] = []
        for (sample_id, sid), value in success.items():
            if sid != strategy_id or sample_id not in by_id:
                continue
            ordered_graphs.append(by_id[sample_id])
            labels.append(1 if value >= 0.5 else 0)
        if len(labels) < 30 or sum(labels) in (0, len(labels)):
            result["per_strategy"][strategy_id] = {
                "skipped": True,
                "reason": f"{len(labels)} rows, {sum(labels)} successes",
            }
            continue
        mi: Dict[str, float] = {}
        for name in signal_names:
            values = [_feature_value(graph, name) for graph in ordered_graphs]
            mi[name] = round(mutual_information(values, labels), 5)
        result["per_strategy"][strategy_id] = {
            "skipped": False,
            "n": len(labels),
            "success_rate": round(sum(labels) / len(labels), 4),
            "mutual_information_bits": mi,
        }
    return result


# --------------------------------------------------------------------------- #
# markdown rendering
# --------------------------------------------------------------------------- #


def render_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Signal utility report (stage 1)")
    lines.append("")
    lines.append(
        f"- split: `{report['split']}` -- {report['scope']}; "
        f"n = {report['sample_count']}"
    )
    lines.append(f"- label guard: {report['label_guard']}")
    scope = report.get("split_scope") or {}
    if scope:
        lines.append(
            f"- split authority: `{scope.get('manifest_path')}` "
            f"(seed {scope.get('manifest_seed')}); dropped {scope.get('dropped_non_train')} "
            f"non-D_tr rows; D_val overlap {scope.get('val_overlap')}; "
            f"sample_count == |D_tr|: {scope.get('matches_d_tr')}"
        )
    lines.append(f"- deviation baseline: `{report.get('deviation_baseline', 'n/a')}`")
    lines.append("")
    lines.append(
        "Historical AUC values below are from the archived 4-class diagnosis (copy removed) "
        "measured on **D_test**; they are a magnitude reference, not a reproduction target."
    )
    lines.append("")
    header = "| signal | missing | var | const | " + " | ".join(
        f"AUC {name}" for name in ANOMALY_TYPES
    ) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (4 + len(ANOMALY_TYPES)))
    for name, stats in report["signals"].items():
        cells = [
            name,
            f"{stats['missing_rate']:.3f}",
            f"{stats['variance']:.4g}",
            f"{stats['constant_rate']:.3f}",
        ]
        for anomaly_type in ANOMALY_TYPES:
            auc = stats["univariate_auc"].get(anomaly_type)
            cells.append("n/a" if auc is None else f"{auc:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Verdicts")
    lines.append("")
    verdicts = report["verdicts"]
    lines.append(
        f"- hard failure: {verdicts['hard_failure'] or 'none'}"
    )
    lines.append(
        f"- weak univariate (queued for the L0.4 ablation): {verdicts['weak_univariate'] or 'none'}"
    )
    for name, note in (verdicts.get("notes") or {}).items():
        lines.append(f"  - `{name}`: {note}")
    lines.append("")
    network = report.get("network") or {}
    if network:
        lines.append("## NETWORK separability (pre-registered)")
        lines.append("")
        lines.append(
            f"- separable on D_tr: **{network.get('separable')}** "
            f"(best signal `{network.get('best_signal')}`, AUC "
            f"{network.get('best_auc')}, historical reference "
            f"{network.get('historical_reference_auc')})"
        )
        lines.append(f"- {network.get('statement')}")
        lines.append("")
    lines.append("## Entity concentration")
    lines.append("")
    for name, stats in report["signals"].items():
        top = stats.get("top_entities") or []
        if not top:
            continue
        rendered = ", ".join(f"`{entity}` x{count}" for entity, count in top[:3])
        lines.append(f"- `{name}`: {rendered}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    stage_one = sub.add_parser("1", help="descriptive stats on D_tr (no coverage matrix)")
    stage_one.add_argument("--input", default=None)
    stage_one.add_argument("--dataset", default="aiops2022")
    stage_one.add_argument(
        "--split",
        default="train",
        choices=("train",),
        help="stage 1 only reads the training pool",
    )
    stage_one.add_argument("--eg", default=None, help="reuse an existing eg.jsonl")
    stage_one.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help=(
            "split_manifest.json; the only authority on which eg.jsonl rows are D_val. "
            "Rows outside D_tr are dropped before any statistic is computed."
        ),
    )
    stage_one.add_argument("--out", default="results/lib/r0/signal_report.json")
    stage_one.add_argument("--profile", default=None)

    stage_two = sub.add_parser("2", help="signal x strategy success, needs coverage.jsonl")
    stage_two.add_argument("--coverage", default="results/lib/r0/coverage.jsonl")
    stage_two.add_argument("--eg", default="results/lib/r0/eg.jsonl")
    stage_two.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST,
        help="split_manifest.json; the only authority on which eg.jsonl rows are D_val",
    )
    stage_two.add_argument("--out", default="results/lib/r0/signal_report_stage2.json")
    stage_two.add_argument("--profile", default=None)

    args = parser.parse_args()
    from library.profile import load_profile

    profile = load_profile(args.profile)
    config = eg_config_from_profile(
        profile, pathlib.Path(args.eg).parent if getattr(args, "eg", None) else None
    )

    manifest = _load_manifest(args.manifest)
    if args.stage == "1":
        if args.eg:
            graphs, dropped = _load_graphs(args.eg, manifest)
        else:
            graphs, dropped = _build_graphs(args, config, manifest)
        report = stage1(
            graphs,
            list(config.signals_enabled),
            split="train",
            weak_auc_margin_abs=config.weak_auc_margin_abs,
        )
        report["split_scope"] = _scope_audit(graphs, manifest, args.manifest, dropped)
        report["deviation_baseline"] = config.deviation_baseline
        report["network"] = network_verdict(report)
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md = out.with_suffix(".md")
        md.write_text(render_markdown(report) + "\n", encoding="utf-8")
        print(f"[signal_report] wrote {out}")
        print(f"[signal_report] wrote {md}")
        print(f"[signal_report] hard_failure={report['verdicts']['hard_failure'] or 'none'}")
        print(
            "[signal_report] weak_univariate="
            f"{report['verdicts']['weak_univariate'] or 'none'}"
        )
        print(f"[signal_report] network separable={report['network'].get('separable')}")
        return 0

    from library.coverage import load_coverage

    graphs, dropped = _load_graphs(args.eg, manifest)
    records = load_coverage(pathlib.Path(args.coverage), allow_val=False)
    success: Dict[Tuple[str, str], float] = {}
    strategy_ids: List[str] = []
    for record in records:
        success[(record.sample_id, record.strategy_id)] = float(record.ad_correct)
        if record.strategy_id not in strategy_ids:
            strategy_ids.append(record.strategy_id)
    report = stage2(graphs, success, strategy_ids, list(config.signals_enabled))
    report["split_scope"] = _scope_audit(graphs, manifest, args.manifest, dropped)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[signal_report] wrote {out}")
    return 0


def _load_manifest(path: Optional[str]) -> Any:
    """The split manifest is mandatory: ``eg.jsonl`` tags every row ``split=train``.

    Without it the 360 D_val rows look like training rows and ``assert_no_val`` cannot
    see the difference (I10). Missing manifest is a hard error, not a fallback.
    """
    from library.split import SplitManifest

    manifest_path = pathlib.Path(path or DEFAULT_MANIFEST)
    if not manifest_path.exists():
        raise SystemExit(
            f"[signal_report] missing split manifest {manifest_path}; the report would "
            "count D_val rows as training rows.\n"
            f"fix: python -m library.split --out {manifest_path}"
        )
    return SplitManifest.load(manifest_path)


def _train_graphs(
    graphs: Sequence[EvidenceGraph],
) -> Tuple[List[EvidenceGraph], int]:
    kept = [graph for graph in graphs if graph.split == "train"]
    return kept, len(graphs) - len(kept)


def _scope_audit(
    graphs: Sequence[EvidenceGraph],
    manifest: Any,
    manifest_path: Optional[str],
    dropped: int,
) -> Dict[str, Any]:
    ids = {graph.sample_id for graph in graphs}
    val_ids = {entry.sample_id for entry in manifest.by_split("val")}
    test_ids = {entry.sample_id for entry in manifest.by_split("test")}
    train_ids = {entry.sample_id for entry in manifest.by_split("train")}
    overlap = len(ids & (val_ids | test_ids))
    if overlap:
        raise SystemExit(
            f"[signal_report] {overlap} rows outside D_tr survived the split filter; "
            "refusing to report on them"
        )
    return {
        "manifest_path": str(manifest_path or DEFAULT_MANIFEST),
        "manifest_seed": manifest.seed,
        "dropped_non_train": dropped,
        "val_overlap": len(ids & val_ids),
        "test_overlap": len(ids & test_ids),
        "matches_d_tr": ids == train_ids,
        "d_tr_size": len(train_ids),
        "sample_count": len(ids),
    }


def _build_graphs(
    args: Any, config: Any, manifest: Any
) -> Tuple[List[EvidenceGraph], int]:
    from knowledge.eg_lite import _default_evidence_path, build_eg

    path = (
        pathlib.Path(args.input)
        if args.input
        else _default_evidence_path(args.dataset, "train")
    )
    records = load_records(path, split="train")
    graphs = [build_eg(record, config, split="train") for record in records]
    tag_splits(graphs, manifest)
    return _train_graphs(graphs)


def _load_graphs(
    path: Optional[str], manifest: Any
) -> Tuple[List[EvidenceGraph], int]:
    if not path:
        raise SystemExit("[signal_report] --eg is required when the split is not rebuilt")
    graphs = load_eg_split(pathlib.Path(path), manifest)
    return _train_graphs(graphs)


if __name__ == "__main__":
    sys.exit(main())
