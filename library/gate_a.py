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

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _oracle_preds(table: Any, strategy_ids: Sequence[str]) -> List[Any]:
    """One prediction per sample from its best-scoring cell (the coverage upper bound).

    The entry is chosen by the coverage score ("which entry answered this window
    correctly"), which is why this is an oracle and not a deployable policy. The
    prediction itself comes from the cell's own answer columns.
    """
    from library.router import _prediction_from_cell

    return [
        _prediction_from_cell(
            sample_id,
            max(strategy_ids, key=lambda m: table.scores.get((sample_id, m)) or 0.0),
            table,
        )
        for sample_id in table.sample_ids()
    ]


def null_control(
    run_dir: pathlib.Path,
    strategy_ids: Sequence[str],
    w_test: Optional[float],
    min_prob_gain: float,
    draws: int = 1000,
) -> Optional[Dict[str, Any]]:
    """H1_vs_null: the library oracle against the step-permutation oracle.

    The real matrix and the null matrix share samples, digests and prompt shape; only the
    entries differ (R0's steps in five permuted orders, ``--stage null-cover``). A library
    that does not beat this null has no evidence that the path carries information: any
    ordering of the same probes scores as well, so the oracle gain over the real entries
    would be prompt perturbation.

    D_val is preferred because that is the split H1 is judged on; a D_probe pair is
    accepted as a fallback and recorded as such. ``None`` means no null pair exists.
    """
    from library.bootstrap import paired_bootstrap
    from library.metrics import compute, effective_normal_weight
    from library.router_fit import load_cell_table

    for split, real_name, null_name in (
        ("val", "coverage_val.jsonl", "coverage_val_null.jsonl"),
        ("probe", "coverage_probe.jsonl", "coverage_probe_null.jsonl"),
    ):
        real_path = run_dir / real_name
        null_path = run_dir / null_name
        if not real_path.exists() or not null_path.exists():
            continue
        fitting = split == "probe"
        real = load_cell_table(real_path, for_fitting=fitting)
        null = load_cell_table(null_path, for_fitting=fitting)
        null_sample_ids = set(null.sample_ids())
        null_strategy_ids = sorted({strategy_id for _, strategy_id in null.scores})
        shared = [sid for sid in real.sample_ids() if sid in null_sample_ids]
        if not shared or not null_strategy_ids:
            continue
        shared_set = set(shared)
        real_preds = [
            pred for pred in _oracle_preds(real, strategy_ids) if pred.sample_id in shared_set
        ]
        null_preds = [
            pred for pred in _oracle_preds(null, null_strategy_ids)
            if pred.sample_id in shared_set
        ]
        weighted = w_test is not None
        real_weight = effective_normal_weight(real_preds, w_test) if weighted else 1.0
        null_weight = effective_normal_weight(null_preds, w_test) if weighted else 1.0
        real_quad = compute(real_preds, weighted=weighted, normal_weight=real_weight)
        null_quad = compute(null_preds, weighted=weighted, normal_weight=null_weight)
        result = paired_bootstrap(
            null_preds, real_preds, draws=draws, target_neg_pos_ratio=w_test
        )
        prob = result.prob_gain()
        delta = {
            key: getattr(real_quad, key) - getattr(null_quad, key)
            for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
        }
        checks = {
            "ad_f1_gain": delta["ad_f1"] > 0,
            "ati_macro_f1_gain": delta["ati_macro_f1"] > 0,
        }
        prob_checks = {
            "ad_f1_prob": prob.get("ad_f1", 0.0) >= min_prob_gain,
            "ati_macro_f1_prob": prob.get("ati_macro_f1", 0.0) >= min_prob_gain,
        }
        return {
            "split": split,
            "n": len(shared),
            "null_strategy_ids": null_strategy_ids,
            "checks": checks,
            "prob_checks": prob_checks,
            "prob_gain": {key: round(value, 4) for key, value in prob.items()},
            "min_prob_gain": min_prob_gain,
            "delta": delta,
            "oracle_quad": real_quad.to_dict(),
            "null_oracle_quad": null_quad.to_dict(),
            "oracle_unweighted": compute(real_preds).to_dict(),
            "null_oracle_unweighted": compute(null_preds).to_dict(),
            "status": "run",
            "artifacts": {"real": str(real_path), "null": str(null_path)},
            "pass": all(checks.values()) and all(prob_checks.values()),
            "statement": (
                "library oracle vs the step-permutation null oracle on the same samples: "
                "the library must beat a reordering of the same probes, otherwise the "
                "oracle gain is prompt perturbation"
            ),
        }
    return None


def judge_from_artifacts(
    run_dir: pathlib.Path,
    profile: Any,
    ablation_limit: Optional[int] = None,
    library_path: Optional[pathlib.Path] = None,
    require_null_control: bool = False,
) -> Dict[str, Any]:
    from library.ablation import attribution, judge, variants_from_matrix
    from library.metrics import compute, effective_normal_weight, resolve_normal_weight
    from library.router import _prediction_from_cell
    from library.router_fit import load_cell_table
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    strategy_ids = library.ids()
    frozen = json.loads((run_dir / "r0_choice.json").read_text(encoding="utf-8"))
    r0_id = frozen["r0"]

    # ``w_test`` from the manifest; every quad below is the primary (deployment-prior)
    # one, with the unweighted value recorded next to it.
    w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    table = load_cell_table(run_dir / "coverage_val.jsonl", for_fitting=False)
    gt = table.gt
    sample_ids = table.sample_ids()

    # H1: simulated, on the full D_val coverage table.
    simulated = variants_from_matrix(
        table, sample_ids, strategy_ids, r0_id, normal_weight=w_test
    )
    print(f"[gate-a] D_val coverage rows: {len(sample_ids)} samples x {len(strategy_ids)} strategies")

    per_strategy: Dict[str, Dict[str, float]] = {}
    per_strategy_unweighted: Dict[str, Dict[str, float]] = {}

    for strategy_id in strategy_ids:
        preds = [
            _prediction_from_cell(sid, strategy_id, table) for sid in sample_ids
        ]
        weight = effective_normal_weight(preds, w_test) if w_test is not None else 1.0
        quad = compute(
            preds, weighted=w_test is not None, normal_weight=weight
        )
        per_strategy[strategy_id] = quad.to_dict()
        per_strategy_unweighted[strategy_id] = compute(preds).to_dict()
    print("[gate-a] every strategy routed to all of D_val (the H1 denominator per entry):")
    for strategy_id, quad in per_strategy.items():
        marker = " <- R0" if strategy_id == r0_id else ""
        print(
            f"[gate-a]   {strategy_id}: ad_f1={quad['ad_f1']:.4f} "
            f"ati_macro_f1={quad['ati_macro_f1']:.4f}"
            f" (unweighted ad_f1={per_strategy_unweighted[strategy_id]['ad_f1']:.4f})"
            f"{marker}"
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
        """Every sample routed to the chosen entry, read from the cell's own answer."""
        return [
            _prediction_from_cell(sample_id, selector(sample_id), table)
            for sample_id in sample_ids
        ]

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
    # The oracle entry is chosen by the coverage score ("which entry answered this window
    # correctly"), while the prediction itself comes from the cell's own answer.
    oracle_sim = _oracle_preds(table, strategy_ids)
    bootstrap: Dict[str, Dict[str, float]] = {
        "H1": paired_bootstrap(
            r0_sim, oracle_sim, draws=1000, target_neg_pos_ratio=w_test
        ).prob_gain()
    }
    if (run_dir / "preds_group_A.jsonl").exists():
        bootstrap["H2"] = paired_bootstrap(
            group_preds("A"), group_preds("D"), draws=1000,
            target_neg_pos_ratio=w_test,
        ).prob_gain()
        bootstrap["H3"] = paired_bootstrap(
            group_preds("E"), group_preds("D"), draws=1000,
            target_neg_pos_ratio=w_test,
        ).prob_gain()

    gates = dict(profile.section("gates"))
    verdict = judge(groups, simulated, gates, bootstrap=bootstrap, profile=profile.name)
    verdict["bootstrap"] = {
        name: {key: round(value, 4) for key, value in prob.items()}
        for name, prob in bootstrap.items()
    }
    verdict["n_val_rows"] = n_val_rows or len(sample_ids)
    verdict["normal_weight"] = w_test
    verdict["convention"] = (
        "primary (NORMAL rows scaled to the D_test class prior); unweighted is recorded "
        "beside every quad and never decides"
    )
    verdict["per_strategy_on_val"] = per_strategy
    verdict["per_strategy_on_val_unweighted"] = per_strategy_unweighted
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

    # H1_vs_null: the perturbation null control. It blocks the gate when it is present
    # and fails; a missing artifact is ``not_run`` unless the caller requires it, in
    # which case the gate cannot pass on an unmeasured control.
    null = null_control(
        run_dir,
        strategy_ids,
        w_test,
        float(gates.get("min_prob_gain", 0.8)),
    )
    if null is None:
        verdict["comparisons"]["H1_vs_null"] = {
            "status": "not_run",
            "pass": not require_null_control,
            "delta": None,
            "checks": {},
            "prob_checks": {},
            "statement": (
                "library oracle vs the step-permutation null oracle; the control has "
                "not been measured"
            ),
            "fix": (
                "python -m library.coverage_runner --stage null-cover --split val "
                f"--run-dir {run_dir}"
            ),
        }
        verdict["null_control"] = {
            "status": "not_run",
            "required": bool(require_null_control),
        }
    else:
        verdict["comparisons"]["H1_vs_null"] = null
        verdict["bootstrap"]["H1_vs_null"] = null["prob_gain"]
        verdict["null_control"] = {
            "status": "run",
            "split": null["split"],
            "required": bool(require_null_control),
            "artifacts": null.get("artifacts"),
        }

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
    lines.append(
        f"- metric convention: {verdict.get('convention') or 'not recorded'}; "
        f"`w_test={verdict.get('normal_weight')}`"
    )
    lines.append("")
    lines.append(
        "| comparison | delta ad_f1 | P(>0) | delta ati_macro_f1 | P(>0) | delta ad_acc | delta ati_acc | pass |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    prob = verdict.get("bootstrap") or {}

    def _delta_text(delta: Mapping[str, Any], key: str) -> str:
        value = delta.get(key)
        return "n/a" if value is None else f"{value:+.4f}"

    for name, comparison in verdict["comparisons"].items():
        delta = comparison.get("delta") or {}
        p_ad = prob.get(name, {}).get("ad_f1")
        p_ati = prob.get(name, {}).get("ati_macro_f1")
        status = comparison.get("status")
        verdict_text = (
            "not_run" if status == "not_run" else ("yes" if comparison["pass"] else "NO")
        )
        lines.append(
            f"| {name} | {_delta_text(delta, 'ad_f1')} | "
            f"{'n/a' if p_ad is None else f'{p_ad:.3f}'} | "
            f"{_delta_text(delta, 'ati_macro_f1')} | "
            f"{'n/a' if p_ati is None else f'{p_ati:.3f}'} | "
            f"{_delta_text(delta, 'ad_acc')} | {_delta_text(delta, 'ati_acc')} | "
            f"{verdict_text} |"
        )
    lines.append("")
    for name, comparison in verdict["comparisons"].items():
        lines.append(f"- **{name}**: {comparison.get('statement', '')}")
        if comparison.get("reduced_subset"):
            lines.append(f"  - {comparison['reduced_subset_note']}")
        if comparison.get("status") == "not_run" and comparison.get("fix"):
            lines.append(f"  - not measured; fix: `{comparison['fix']}`")
        if comparison.get("split"):
            lines.append(
                f"  - null control on split `{comparison['split']}` "
                f"({comparison.get('n')} samples), oracle "
                f"{comparison.get('delta', {}).get('ad_f1', 0.0):+.4f} ad_f1 over the null"
            )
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
    parser.add_argument(
        "--require-null-control",
        action="store_true",
        help="fail the gate when coverage_{split}_null.jsonl has not been measured",
    )
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    profile.require_gpu("report")
    run_dir = pathlib.Path(args.run_dir)
    library_path = pathlib.Path(args.library) if args.library else None
    verdict = judge_from_artifacts(
        run_dir,
        profile,
        library_path=library_path,
        require_null_control=args.require_null_control,
    )

    from library.ablation import variants_from_matrix
    from library.metrics import resolve_normal_weight
    from library.router_fit import load_cell_table
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    frozen = json.loads((run_dir / "r0_choice.json").read_text(encoding="utf-8"))["r0"]
    w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    table = load_cell_table(run_dir / "coverage_val.jsonl", for_fitting=False)
    simulated = variants_from_matrix(
        table, table.sample_ids(), library.ids(), frozen, normal_weight=w_test
    )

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
        status = "PASS" if comparison["pass"] else "FAIL"
        if not isinstance(delta, dict):
            # H1_vs_null is None when the permutation control was not measured.
            print(f"[gate-a] {name}: not_run -> {status}")
            continue
        print(
            f"[gate-a] {name}: d_ad_f1={delta['ad_f1']:+.4f} "
            f"d_ati_macro_f1={delta['ati_macro_f1']:+.4f} -> {status}"
        )
    print(f"[gate-a] gate_a_pass={verdict['gate_a_pass']}")
    return 0 if verdict["gate_a_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
