"""Library-side coverage statistics and the S[m, x] matrix artifact.

The strategy schema carries five coverage fields that must be filled after the coverage
matrix exists, and that nothing was filling: ``coverage_share``, ``per_type_coverage``,
``exclusive_type_coverage``, ``loo_quad`` and ``mean_auc``. PRUNE and the entry truncation
both depend on them, and the spec forbids ordering by overall mean AUC, so a library
without these fields cannot be truncated on its merits.

``loo_quad`` means: remove this entry, re-route the remaining entries with the frozen
heads, and re-score from the coverage table. It costs no generation, which is why the
spec expects it at L0.4.

    python -m library.diagnostics --run-dir results/lib/r0 --library results/lib/r0/library_it1.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")


def routed_preds(
    strategy_ids: Sequence[str],
    sample_ids: Sequence[str],
    table: Any,
    probabilities: Mapping[str, Mapping[str, float]],
) -> List[Any]:
    """Route each sample to the argmax head inside ``strategy_ids`` and read that cell.

    The cell's own ``pred_is_anomaly`` / ``pred_type`` is used. The composite score is a
    coverage key ("did this entry answer correctly"), and inverting it back into a
    prediction labels every correctly-solved NORMAL window as a false positive.
    """
    from library.router import _prediction_from_cell

    preds = []
    for sample_id in sample_ids:
        best = max(
            strategy_ids,
            key=lambda m: probabilities.get(m, {}).get(sample_id, 0.0),
        )
        preds.append(_prediction_from_cell(sample_id, best, table))
    return preds


def compute_coverage_stats(
    library: Any,
    table: Any,
    probabilities: Mapping[str, Mapping[str, float]],
    sample_ids: Sequence[str],
    records: Optional[Sequence[Any]] = None,
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Fill every coverage field on every entry, in place, and return a summary.

    ``normal_weight`` is ``w_test``; the routed quad that the summary reports is the
    primary (deployment-prior) one, with the unweighted value beside it.
    """
    from library.coverage import exclusive_type_coverage
    from library.metrics import compute, effective_normal_weight

    scores = table.scores
    gt = table.gt
    strategy_ids = [s.strategy_id for s in library.strategies]
    routed = routed_preds(strategy_ids, sample_ids, table, probabilities)
    weighted = normal_weight is not None
    weight = effective_normal_weight(routed, normal_weight) if weighted else 1.0
    baseline = compute(routed, weighted=weighted, normal_weight=weight)
    baseline_unweighted = compute(routed)

    # how often each entry is the routed winner
    routed_count = {sid: 0 for sid in strategy_ids}
    for sample_id in sample_ids:
        winner = max(
            strategy_ids, key=lambda m: probabilities.get(m, {}).get(sample_id, 0.0)
        )
        routed_count[winner] += 1

    summary: Dict[str, Any] = {
        "routed_quad": baseline.to_dict(),
        "routed_quad_unweighted": baseline_unweighted.to_dict(),
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior)"
            if weighted
            else "unweighted (no w given)"
        ),
        "entries": {},
    }
    for strategy in library.strategies:
        sid = strategy.strategy_id
        solved = [
            sample_id
            for sample_id in sample_ids
            if (scores.get((sample_id, sid)) or 0.0) >= 1.0
        ]
        per_type = {}
        for anomaly_type in ANOMALY_TYPES:
            members = [
                sample_id
                for sample_id in sample_ids
                if gt[sample_id][0] and (gt[sample_id][1] or "").upper() == anomaly_type
            ]
            hit = sum(1 for sample_id in members if sample_id in set(solved))
            per_type[anomaly_type] = round(hit / len(members), 4) if members else 0.0

        exclusive = (
            exclusive_type_coverage(list(records), sid) if records else {}
        )
        remaining = [m for m in strategy_ids if m != sid]
        without = (
            compute(
                routed_preds(remaining, sample_ids, table, probabilities),
                weighted=weighted,
                normal_weight=weight,
            )
            if remaining
            else None
        )
        loo = (
            {
                key: round(getattr(without, key) - getattr(baseline, key), 6)
                for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
            }
            if without is not None
            else None
        )
        auc_values = [
            probabilities.get(sid, {}).get(sample_id, 0.0) for sample_id in sample_ids
        ]

        strategy.coverage.coverage_share = round(
            routed_count[sid] / max(len(sample_ids), 1), 4
        )
        strategy.coverage.per_type_coverage = per_type
        strategy.coverage.exclusive_type_coverage = int(sum(exclusive.values()))
        strategy.coverage.loo_quad = loo
        strategy.coverage.mean_auc = round(
            sum(auc_values) / max(len(auc_values), 1), 4
        )
        summary["entries"][sid] = {
            "coverage_share": strategy.coverage.coverage_share,
            "per_type_coverage": per_type,
            "exclusive_type_coverage": strategy.coverage.exclusive_type_coverage,
            "exclusive_by_type": exclusive,
            "loo_quad": loo,
            "mean_auc": strategy.coverage.mean_auc,
            "own_solved": len(solved),
        }
    return summary


def truncation_candidates(
    library: Any, summary: Mapping[str, Any]
) -> Dict[str, Any]:
    """The PRUNE order the spec fixes, evaluated on the filled fields.

    1. ``exclusive_type_coverage > 0`` protects an entry regardless of anything else.
    2. otherwise, a ``loo_quad`` that costs less than 0.005 on both F1s makes it a PRUNE
       candidate;
    3. mean AUC only breaks ties and never decides on its own.
    """
    entries = summary.get("entries") or {}
    protected: List[str] = []
    candidates: List[Dict[str, Any]] = []
    for strategy_id, stats in entries.items():
        if stats["exclusive_type_coverage"] > 0:
            protected.append(strategy_id)
            continue
        loo = stats.get("loo_quad") or {}
        cost = max(-loo.get("ad_f1", 0.0), -loo.get("ati_macro_f1", 0.0))
        candidates.append(
            {
                "strategy_id": strategy_id,
                "loo_cost_abs": round(cost, 6),
                "candidate": cost < 0.005,
                "mean_auc": stats.get("mean_auc"),
            }
        )
    candidates.sort(key=lambda item: (item["loo_cost_abs"], item["mean_auc"] or 0.0))
    return {
        "protected_by_exclusive_coverage": protected,
        "prune_candidates": [c for c in candidates if c["candidate"]],
        "order": "sorted by loo cost then mean AUC; mean AUC never decides alone",
        "all": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--library", default="results/lib/r0/library_it1.json")
    parser.add_argument("--split", default="val", choices=("probe", "val"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from library.coverage import build_matrix, load_coverage
    from library.metrics import resolve_normal_weight
    from library.router import Router
    from library.router_fit import load_cell_table
    from library.strategy import Library

    run_dir = pathlib.Path(args.run_dir)
    library = Library.load(pathlib.Path(args.library))
    router = Router.load(run_dir / "router.json")
    # Diagnostics read D_val on purpose: the numbers describe the library, and no fitting
    # happens here. ``for_fitting=False`` is the explicit acknowledgement of that.
    table = load_cell_table(
        run_dir / f"coverage_{args.split}.jsonl", for_fitting=(args.split == "probe")
    )
    scores = table.scores
    w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    sample_ids = sorted({s for (s, _) in scores})
    records = load_coverage(
        run_dir / f"coverage_{args.split}.jsonl", allow_val=(args.split == "val")
    )
    probabilities = {sid: {} for sid in library.ids()}
    for sample_id in sample_ids:
        for sid in library.ids():
            probabilities[sid][sample_id] = scores.get((sample_id, sid)) and 0.0 or 0.0
    # Reroute with the frozen heads, not the table: the table is the outcome, the heads are
    # the policy. Scores without a fitted head keep 0 and never win the argmax.
    from knowledge.eg_lite import load_eg_split
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    graphs = {g.sample_id: g for g in load_eg_split(run_dir / "eg.jsonl", manifest)}
    for sample_id in sample_ids:
        graph = graphs.get(sample_id)
        if graph is None:
            continue
        probs = router.probabilities(graph.signature)
        for sid in library.ids():
            probabilities[sid][sample_id] = probs.get(sid, 0.0)

    summary = compute_coverage_stats(
        library, table, probabilities, sample_ids, records, normal_weight=w_test
    )
    prune = truncation_candidates(library, summary)
    payload = {
        "split": args.split,
        "shape_caveat": (
            "the routed quadruple here is a cover-shape lookup: the cells were measured "
            "with evidence first and the library last, which conditions the model less "
            "than the eval shape. Compare it with other cover-shape numbers only; the "
            "deployed form is measured by the ablation groups."
        ),
        "n_samples": len(sample_ids),
        "library_hash": library.hash(),
        "coverage": summary,
        "truncation": prune,
    }
    out = pathlib.Path(args.out or (run_dir / f"library_diagnostics_{args.split}.json"))
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    library.save(pathlib.Path(args.library))

    matrix = build_matrix(records)
    npz = matrix.to_npz(run_dir / f"coverage_{args.split}.npz")
    print(f"[diag] wrote {out}")
    print(f"[diag] wrote {npz}  ({len(matrix.strategy_ids)} x {len(matrix.sample_ids)})")
    print(f"[diag] routed quad on {args.split}: "
          + " ".join(f"{k}={v * 100:.2f}pp" for k, v in summary['routed_quad'].items()))
    for sid, stats in summary["entries"].items():
        loo = stats["loo_quad"] or {}
        print(
            f"[diag]   {sid:4s} routed={stats['coverage_share']:.3f} "
            f"exclusive={stats['exclusive_type_coverage']} "
            f"loo_ad_f1={(loo.get('ad_f1') or 0) * 100:+.2f}pp "
            f"auc={stats['mean_auc']:.3f}"
        )
    print(f"[diag] protected by exclusive coverage: {prune['protected_by_exclusive_coverage']}")
    print(f"[diag] prune candidates: "
          f"{[c['strategy_id'] for c in prune['prune_candidates']] or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
