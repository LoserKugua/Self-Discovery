"""Fit and freeze the router on D_probe, then pick R0.

Everything here reads D_probe only: ``load_coverage(..., allow_val=False)`` refuses a
matrix row tagged ``val``, and the EG signatures come from ``eg.jsonl`` for the probe
sample ids. R0 is chosen and frozen before any D_val number is looked at, because the
H1 threshold of +0.05 can be manufactured by picking a weak R0 after the fact.

    python -m library.router_fit --run-dir results/lib/r0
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


def load_signatures(path: pathlib.Path) -> Tuple[Dict[str, List[float]], List[str]]:
    from knowledge.eg_lite import EvidenceGraph

    signatures: Dict[str, List[float]] = {}
    names: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            signatures[graph.sample_id] = list(graph.signature)
            if not names:
                names = list(graph.dimension_names)
    return signatures, names


def load_scores(
    path: pathlib.Path,
    for_fitting: bool = True,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Optional[float]], Dict[str, Tuple[bool, Optional[str]]]]:
    """``(score, ad_success, gt)`` tables from a coverage matrix.

    ``for_fitting=True`` is the only default and refuses ``split=val``. Reading D_val to
    *judge* a gate is a different operation and has to say so explicitly, which is what
    ``library.gate_a`` does; nothing that fits a model may pass ``False`` here.
    """
    from library.coverage import load_coverage

    records = load_coverage(path, allow_val=not for_fitting)
    score: Dict[Tuple[str, str], float] = {}
    ad: Dict[str, Dict[str, Optional[float]]] = {}
    gt: Dict[str, Tuple[bool, Optional[str]]] = {}
    grouped: Dict[Tuple[str, str], List[Any]] = {}
    for record in records:
        grouped.setdefault((record.strategy_id, record.sample_id), []).append(record)
        gt[record.sample_id] = (record.gt_is_anomaly, record.gt_type)
    for (strategy_id, sample_id), cells in grouped.items():
        score[(sample_id, strategy_id)] = sum(c.composite_score for c in cells) / len(cells)
        ad.setdefault(sample_id, {})[strategy_id] = (
            sum(1.0 for c in cells if c.ad_correct) / len(cells)
        )
    return score, ad, gt


def fit(
    run_dir: pathlib.Path,
    profile: Any,
    tau_scan: bool = True,
    library_path: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    from library.ablation import r0_choice, variants_from_matrix
    from library.coverage import build_matrix, load_coverage
    from library.router import (
        Router,
        RouterConfig,
        fit_normal_guard,
        fit_oof,
        scan_tau,
        top1_agreement,
        expected_calibration_error,
    )
    from library.rules import RuleSet, guard_to_rule
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    signatures, names = load_signatures(run_dir / "eg.jsonl")
    score, ad, gt = load_scores(run_dir / "coverage_probe.jsonl")
    sample_ids = sorted({sample_id for (sample_id, _) in score})
    sample_ids = [sid for sid in sample_ids if sid in signatures]
    print(f"[router] probe samples={len(sample_ids)} strategies={library.ids()}")

    config = RouterConfig(
        oof_folds=int(profile.get("route.oof_folds") or 5),
        guard_min_trigger_rate=float(profile.get("route.guard_min_trigger_rate") or 0.01),
        guard_min_normal_precision=float(profile.get("route.guard_min_normal_precision") or 0.95),
    )
    features = {sid: signatures[sid] for sid in sample_ids}
    strategy_ids = [s.strategy_id for s in library.strategies]

    oof = fit_oof(features, ad, strategy_ids, gt, config, head="ad_correct")
    ati_oof = fit_oof(features, ad, strategy_ids, gt, config, head="ati_correct")
    print(f"[router] oof auc: { {k: None if v is None else round(v,3) for k,v in oof.auc.items()} }")
    agreement = top1_agreement(oof.probabilities, score, sample_ids, strategy_ids)
    print(f"[router] top1 agreement={agreement['top1_agreement']} "
          f"(comparable {agreement['comparable_samples']})")

    labels: List[int] = []
    probs: List[float] = []
    for strategy_id in strategy_ids:
        for sample_id in sample_ids:
            value = (ad.get(sample_id) or {}).get(strategy_id)
            if value is None:
                continue
            labels.append(1 if value >= 0.5 else 0)
            probs.append(oof.probabilities[strategy_id][sample_id])
    ece = expected_calibration_error(probs, labels)
    print(f"[router] ECE={ece:.4f}")

    guard = fit_normal_guard(features, gt, names, config)
    print(f"[router] guard admitted={guard.admitted} "
          f"dim={guard.dimension_name} thr={guard.threshold} "
          f"rate={guard.trigger_rate} P(NORM|trig)={guard.normal_precision}")
    if not guard.admitted:
        print(f"[router] guard rejected: {guard.reason}")

    scan: Dict[str, Any] = {}
    tau: Optional[float] = None
    if tau_scan:
        guarded_ids = [
            sid for sid in sample_ids if not guard.triggers(features[sid])
        ]
        scan = scan_tau(
            oof.probabilities, score, gt, guarded_ids,
            profile.get("route.global_entry_id") or "G",
        )
        tau = scan.get("tau_route")
        print(f"[router] tau_route={tau} ({scan.get('reason', '')[:70]})")

    # Final heads refit on the whole probe set: the OOF numbers describe generalisation,
    # this model is what D_val actually uses.
    import numpy as np

    from library.router import MultiLabelModel, _target_matrix

    def fit_full(head: str) -> MultiLabelModel:
        targets, masks = _target_matrix(sample_ids, ad, strategy_ids, head, gt)
        return MultiLabelModel(config, strategy_ids).fit(
            [features[sid] for sid in sample_ids], targets, masks
        )

    router = Router(
        strategy_ids=strategy_ids,
        ad_model=fit_full("ad_correct"),
        ati_model=fit_full("ati_correct"),
        guard=guard,
        tau_route=tau,
        global_entry_id=str(profile.get("route.global_entry_id") or "G"),
        k_fallback=int(profile.get("route.k_fallback") or 2),
        dimension_names=names,
    )
    router.save(run_dir / "router.json")
    print(f"[router] wrote {run_dir / 'router.json'} "
          f"(global_batch={profile.global_batch()})")

    # freeze R0
    choice = r0_choice(score, sample_ids, strategy_ids, gt)
    (run_dir / "r0_choice.json").write_text(
        json.dumps(choice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[router] R0 frozen on D_probe: {choice['r0']} "
          f"(kept {choice['kept_after_filter']})")
    for strategy_id, quad in choice["candidates"].items():
        print(f"[router]   {strategy_id}: ad_f1={quad['ad_f1']:.4f} "
              f"ati_macro_f1={quad['ati_macro_f1']:.4f}")

    variants = variants_from_matrix(
        score, sample_ids, strategy_ids, gt, choice["r0"] or strategy_ids[0],
        oof.probabilities,
    )
    (run_dir / "variants_probe.json").write_text(
        json.dumps(variants, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("[router] D_probe simulated variants (not the gate):")
    for name in ("R0(sim)", "R_oracle(sim)", "R_argmax(sim)"):
        if name in variants:
            quad = variants[name]["quad"]
            print(f"[router]   {name}: ad_f1={quad['ad_f1']:.4f} "
                  f"ati_macro_f1={quad['ati_macro_f1']:.4f}")
    print(f"[router]   oracle coverage={variants['oracle_coverage']}")

    # applicability_pred: distilled from the routing head, not learned by the tree from
    # labels. The tree does not route -- the heads do -- it only produces a decidable
    # predicate for the rule audit. Per Implement.md the tree wins over the mined prose.
    from library.router import distill_applicability
    from library.rules import predicate_to_rule

    rules_list = [guard_to_rule(guard)]
    predicates = {}
    for strategy in library.strategies:
        strategy_id = strategy.strategy_id
        head = oof.probabilities.get(strategy_id) or {}
        if len(head) < 10:
            continue
        predicate = distill_applicability(
            strategy_id,
            [features[sid] for sid in sample_ids],
            [head.get(sid, 0.0) for sid in sample_ids],
            names,
            max_depth=int(profile.get("route.distill_max_depth") or 3),
        )
        predicates[strategy_id] = predicate
        if predicate.conditions:
            strategy.applicability_pred = predicate.text
            rules_list.append(predicate_to_rule(strategy_id, predicate, strategy.applicability))
    # Written back to the same file: applicability_pred and the coverage fields are not
    # part of prompt_signature(), so the library hash is unchanged and the ablation on disk
    # still refers to the same library.
    library.save(library_path or (run_dir / "library_it0.json"))
    rules = RuleSet(rules=rules_list, dimensions=names)
    rules.save(run_dir / "rules.json")
    print(
        f"[router] wrote {run_dir / 'rules.json'} "
        f"({len(rules_list)} rules: 1 guard + {len(rules_list) - 1} applicability)"
    )

    summary = {
        "probe_samples": len(sample_ids),
        "applicability": {
            strategy_id: predicate.to_dict()
            for strategy_id, predicate in predicates.items()
        },
        "oof_auc": oof.auc,
        "oof_variance": oof.variance,
        "top1_agreement": agreement,
        "ece": round(ece, 4),
        "guard": guard.to_dict(),
        "tau_scan": scan,
        "tau_route": tau,
        "r0_choice": choice,
        "variants_probe": {
            key: value for key, value in variants.items() if key != "R_argmax(sim)"
        },
        "note": "all numbers here are D_probe; the gate is judged on D_val",
    }
    (run_dir / "router_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--no-tau-scan", action="store_true")
    parser.add_argument("--library", default=None)
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    fit(
        pathlib.Path(args.run_dir), profile,
        tau_scan=not args.no_tau_scan,
        library_path=pathlib.Path(args.library) if args.library else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
