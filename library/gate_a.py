"""Gate A: the three pre-registered comparisons, from artifacts on disk.

This is the only place that reads the D_val coverage matrix, and it reads it to *judge*,
never to fit: every fitting step (router, tau, R0, guard) happened earlier on D_probe and
is frozen in ``router.json`` / ``r0_choice.json``.

    python -m library.gate_a --run-dir results/lib/r0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional

def _pred(sample_id: str, predicted: Any, pred_type: Any, truth: bool, gt_type: Any) -> Any:
    from library.metrics import SamplePrediction

    return SamplePrediction(
        sample_id=sample_id,
        pred_is_anomaly=predicted,
        pred_type=pred_type,
        gt_is_anomaly=truth,
        gt_type=gt_type,
    )


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def judge_from_artifacts(
    run_dir: pathlib.Path,
    profile: Any,
    ablation_limit: Optional[int] = None,
    library_path: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    from library.ablation import attribution, judge, r0_choice, variants_from_matrix
    from library.router_fit import load_scores
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    strategy_ids = library.ids()
    frozen = json.loads((run_dir / "r0_choice.json").read_text(encoding="utf-8"))
    r0_id = frozen["r0"]

    # H1: simulated, on the full D_val coverage table.
    score, ad, gt = load_scores(run_dir / "coverage_val.jsonl", for_fitting=False)
    sample_ids = [sid for sid in sorted({s for (s, _) in score})]
    print(f"[gate-a] D_val coverage rows: {len(sample_ids)} samples x {len(strategy_ids)} strategies")
    simulated = variants_from_matrix(score, sample_ids, strategy_ids, gt, r0_id)
    per_strategy: Dict[str, Dict[str, float]] = {}
    from library.metrics import compute
    from library.router import _prediction_from_cell

    for strategy_id in strategy_ids:
        preds = [
            _prediction_from_cell(sid, strategy_id, score, *gt[sid])
            for sid in sample_ids
        ]
        quad = compute(preds)
        per_strategy[strategy_id] = quad.to_dict()
    print("[gate-a] every strategy routed to all of D_val (the H1 denominator per entry):")
    for strategy_id, quad in per_strategy.items():
        marker = " <- R0" if strategy_id == r0_id else ""
        print(
            f"[gate-a]   {strategy_id}: ad_f1={quad['ad_f1']:.4f} "
            f"ati_macro_f1={quad['ati_macro_f1']:.4f}{marker}"
        )

    # H2 / H3: real runs of the five groups.
    ablation_path = run_dir / "ablation.json"
    if not ablation_path.exists():
        raise SystemExit(
            f"[gate-a] missing {ablation_path}\n"
            f"fix: python -m library.coverage_runner --stage ablation --limit 120"
        )
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    groups = {
        group: {"quad": payload["quad"], "source": "real"}
        for group, payload in ablation["groups"].items()
    }
    n_val_rows = ablation.get("n_val_rows") or ablation_limit or 0
    print(f"[gate-a] ablation groups on {n_val_rows or 'all'} D_val rows: {sorted(groups)}")

    # The gate requires P(delta > 0) on both F1s for every comparison. Computing it here,
    # rather than accepting ``bootstrap=None``, is what stops a verdict from being written
    # on deltas alone -- which is exactly what happened once and had to be re-judged.
    from library.bootstrap import paired_bootstrap

    def sim_preds(selector: Any) -> List[Any]:
        out = []
        for sample_id in sample_ids:
            strategy_id = selector(sample_id)
            value = score.get((sample_id, strategy_id)) or 0.0
            is_anomaly, gt_type = gt[sample_id]
            if value >= 1.0:
                out.append(_pred(sample_id, True, gt_type, is_anomaly, gt_type))
            elif value >= 0.5:
                out.append(_pred(sample_id, True, "__WRONG__", is_anomaly, gt_type))
            else:
                out.append(_pred(sample_id, False, None, is_anomaly, gt_type))
        return out

    from library.metrics import load_preds

    def group_preds(name: str) -> List[Any]:
        path = run_dir / f"preds_group_{name}.jsonl"
        if not path.exists():
            raise SystemExit(
                f"[gate-a] missing {path}\n"
                f"fix: python -m library.coverage_runner --stage ablation"
            )
        return load_preds(path)

    r0_sim = sim_preds(lambda sample_id: r0_id)
    oracle_sim = sim_preds(
        lambda sample_id: max(
            strategy_ids, key=lambda m: score.get((sample_id, m)) or 0.0
        )
    )
    bootstrap: Dict[str, Dict[str, float]] = {
        "H1": paired_bootstrap(r0_sim, oracle_sim, draws=1000).prob_gain()
    }
    if (run_dir / "preds_group_A.jsonl").exists():
        bootstrap["H2"] = paired_bootstrap(
            group_preds("A"), group_preds("D"), draws=1000
        ).prob_gain()
        bootstrap["H3"] = paired_bootstrap(
            group_preds("E"), group_preds("D"), draws=1000
        ).prob_gain()

    gates = dict(profile.section("gates"))
    verdict = judge(groups, simulated, gates, bootstrap=bootstrap, profile=profile.name)
    verdict["bootstrap"] = {
        name: {key: round(value, 4) for key, value in prob.items()}
        for name, prob in bootstrap.items()
    }
    verdict["n_val_rows"] = n_val_rows or len(sample_ids)
    verdict["per_strategy_on_val"] = per_strategy
    verdict["r0"] = r0_id
    verdict["ablation_limit_note"] = (
        "H1 uses the full D_val coverage table; H2/H3 use the subset actually generated. "
        "A reduced subset is directional only and cannot pass a gate on its own."
    )

    # A reduced ablation may never be reported as a passing gate.
    if n_val_rows and n_val_rows < 360:
        for name in ("H2", "H3"):
            comparison = verdict["comparisons"].get(name)
            if comparison is not None:
                comparison["reduced_subset"] = True
                comparison["pass_on_reduced_subset"] = comparison["pass"]
                comparison["pass"] = False
                comparison["reduced_subset_note"] = (
                    f"measured on {n_val_rows} of 360 D_val rows; the gate cannot pass on "
                    f"a subset, run the full ablation to decide"
                )

    verdict["gate_a_pass"] = all(
        comparison["pass"] for comparison in verdict["comparisons"].values()
    )
    verdict["attribution"] = attribution(groups)
    verdict["requested_limit"] = ablation_limit
    verdict["ablation_digest_version"] = ablation.get("digest_version")
    verdict["ablation_library_hash"] = ablation.get("library_hash")
    verdict["ablation_path"] = str(ablation_path)
    verdict["coverage_table_note"] = (
        "H1 reads coverage_val.jsonl; that summary does not record its digest version. "
        "H2/H3 are the ablation's, and the ablation records its own version."
    )
    return verdict


def render(verdict: Mapping[str, Any], simulated: Mapping[str, Any]) -> str:
    lines = ["# Gate A", ""]
    lines.append(f"- profile: `{verdict['profile']}`")
    lines.append(f"- R0 (frozen on D_probe): `{verdict['r0']}`")
    lines.append(f"- verdict: **{'PASS' if verdict['gate_a_pass'] else 'FAIL'}**")
    lines.append(
        f"- ablation digest: `{verdict.get('ablation_digest_version') or 'not recorded'}`"
    )
    lines.append(
        f"- ablation library hash: `{verdict.get('ablation_library_hash') or 'not recorded'}`"
    )
    lines.append("")
    lines.append(
        "| comparison | delta ad_f1 | P(>0) | delta ati_macro_f1 | P(>0) | delta ad_acc | delta ati_acc | pass |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    prob = verdict.get("bootstrap") or {}
    for name, comparison in verdict["comparisons"].items():
        delta = comparison["delta"]
        p_ad = prob.get(name, {}).get("ad_f1")
        p_ati = prob.get(name, {}).get("ati_macro_f1")
        lines.append(
            f"| {name} | {delta['ad_f1']:+.4f} | "
            f"{'n/a' if p_ad is None else f'{p_ad:.3f}'} | "
            f"{delta['ati_macro_f1']:+.4f} | "
            f"{'n/a' if p_ati is None else f'{p_ati:.3f}'} | "
            f"{delta['ad_acc']:+.4f} | {delta['ati_acc']:+.4f} | "
            f"{'yes' if comparison['pass'] else 'NO'} |"
        )
    lines.append("")
    for name, comparison in verdict["comparisons"].items():
        lines.append(f"- **{name}**: {comparison.get('statement', '')}")
        if comparison.get("reduced_subset"):
            lines.append(f"  - {comparison['reduced_subset_note']}")
    lines.append("")
    lines.append("## H1 basis")
    lines.append("")
    lines.append(
        "| variant | ad_f1 | ati_macro_f1 |"
    )
    lines.append("|---|---|---|")
    for name in ("R0(sim)", "R_oracle(sim)", "R_argmax(sim)"):
        if name in simulated:
            quad = simulated[name]["quad"]
            lines.append(f"| {name} | {quad['ad_f1']:.4f} | {quad['ati_macro_f1']:.4f} |")
    lines.append("")
    coverage = simulated.get("oracle_coverage") or {}
    lines.append(
        f"- oracle coverage: full split {coverage.get('full_split')}, "
        f"positive subset {coverage.get('positive_subset')} "
        f"({coverage.get('positives')} positives)"
    )
    lines.append("")
    lines.append("## Per-strategy on D_val (each routed to every sample)")
    lines.append("")
    lines.append("| strategy | ad_f1 | ati_macro_f1 |")
    lines.append("|---|---|---|")
    for strategy_id, quad in verdict["per_strategy_on_val"].items():
        lines.append(
            f"| {strategy_id} | {quad['ad_f1']:.4f} | {quad['ati_macro_f1']:.4f} |"
        )
    lines.append("")
    lines.append("## Attribution")
    lines.append("")
    attribution_payload = verdict.get("attribution") or {}
    for family in ("library_net", "digest_net"):
        for pair, delta in (attribution_payload.get(family) or {}).items():
            if not delta:
                continue
            lines.append(
                f"- {family} `{pair}`: d_ad_f1={delta['ad_f1']:+.4f} "
                f"d_ati_macro_f1={delta['ati_macro_f1']:+.4f}"
            )
    lines.append("")
    lines.append(
        "`D - A` is not reported as the library's effect: it mixes the library, the digest "
        "and their interaction."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--library", default=None)
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    profile.require_gpu("report")
    run_dir = pathlib.Path(args.run_dir)
    library_path = pathlib.Path(args.library) if args.library else None
    verdict = judge_from_artifacts(run_dir, profile, library_path=library_path)

    score, _, gt = None, None, None
    from library.ablation import variants_from_matrix
    from library.router_fit import load_scores
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    frozen = json.loads((run_dir / "r0_choice.json").read_text(encoding="utf-8"))["r0"]
    score, _, gt = load_scores(run_dir / "coverage_val.jsonl", for_fitting=False)
    sample_ids = sorted({s for (s, _) in score})
    simulated = variants_from_matrix(score, sample_ids, library.ids(), gt, frozen)

    out_json = pathlib.Path(args.out or (run_dir / "gate_a_verdict.json"))
    out_json.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    out_md = out_json.with_name("gate_a.md")
    out_md.write_text(render(verdict, simulated) + "\n", encoding="utf-8")

    print(f"[gate-a] wrote {out_json}")
    print(f"[gate-a] wrote {out_md}")
    for name, comparison in verdict["comparisons"].items():
        delta = comparison["delta"]
        print(
            f"[gate-a] {name}: d_ad_f1={delta['ad_f1']:+.4f} "
            f"d_ati_macro_f1={delta['ati_macro_f1']:+.4f} "
            f"-> {'PASS' if comparison['pass'] else 'FAIL'}"
        )
    print(f"[gate-a] gate_a_pass={verdict['gate_a_pass']}")
    return 0 if verdict["gate_a_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
