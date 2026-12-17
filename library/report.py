"""Stage 8: assemble ``report.md`` and decide Gate B.

The report is built from artifacts, never from memory. Every number is read from a file
under the run directory and rendered with its path; a missing stage is printed as
``not_run`` instead of being silently omitted or filled with a plausible value.

Gate B is a checklist, not a scalar. Each item is ``pass``/``fail``/``not_run`` with the
file it was read from. The verdict is ``pass`` only when every required item passes, and
the report always prints the P0 verification boundary even when the gate fails.

    python -m library.report --run-dir results/lib/r0
    python -m library.report --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
BOUNDARY_LINES = (
    "推理忠实性未验证：S4 只做 A 类目标完整性检查（格式、证据 ID 存在、标签一致、"
    "步骤数与模态前缀），不判断证据是否支持结论。",
    "深度/层未验证：P0 的 d 固定为 1，步骤只用模态粗分类，没有层控制。",
    "知识约束未验证：P0 没有 necessary / discriminative 规则，编辑前没有 EG 谓词静态检查。",
    "运行时 Switch 未实现：只记录候选 fallback，只报离线 fallback 增益。",
    "S0 自拟计划在 lite 中不作为数据源；ADD 只用库模式 rollouts 的成功轨迹。",
    "contam 两版未做：本轮没有可复现的打标口径，报告不把 50z 诊断当成两版结果。",
)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #


def _json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _pp(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.{digits}f}pp"


def _quad_row(label: str, quad: Mapping[str, float], extra: str = "") -> str:
    cells = [_pp(quad.get(key)) for key in QUAD_KEYS]
    suffix = f" | {extra}" if extra else ""
    return f"| {label} | " + " | ".join(cells) + suffix + " |"


def _delta(new: Mapping[str, float], old: Mapping[str, float]) -> Dict[str, float]:
    return {key: float(new[key]) - float(old[key]) for key in QUAD_KEYS}


def _delta_row(label: str, delta: Mapping[str, float]) -> str:
    return f"| {label} | " + " | ".join(
        f"{float(delta[key]) * 100:+.2f}pp" for key in QUAD_KEYS
    ) + " |"


# --------------------------------------------------------------------------- #
# artifact collection
# --------------------------------------------------------------------------- #


def latest_library_path(run_dir: pathlib.Path) -> Optional[pathlib.Path]:
    candidates = sorted(
        run_dir.glob("library_it*.json"),
        key=lambda path: int(re.sub(r"\D", "", path.stem) or 0),
    )
    if not candidates:
        candidates = sorted(run_dir.glob("library*.json"))
    return candidates[-1] if candidates else None


def load_library(run_dir: pathlib.Path) -> Any:
    from library.strategy import Library

    path = latest_library_path(run_dir)
    return Library.load(path) if path else None


@dataclass
class RoundArtifacts:
    index: int
    directory: pathlib.Path
    metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    sft_stats: Dict[str, Any] = field(default_factory=dict)
    decision: Dict[str, Any] = field(default_factory=dict)


def _round_metrics(directory: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    metrics: Dict[str, Dict[str, Any]] = {}
    for mode in ("forced", "self"):
        payload = _json(directory / f"metrics_val_{mode}.json")
        if payload:
            metrics[mode] = payload
    return metrics


def collect_rounds(run_dir: pathlib.Path) -> List[RoundArtifacts]:
    rounds: List[RoundArtifacts] = []
    root = RoundArtifacts(
        index=0,
        directory=run_dir,
        metrics=_round_metrics(run_dir),
        sft_stats=_json(run_dir / "sft_stats.json", {}) or {},
    )
    if root.metrics or root.sft_stats:
        rounds.append(root)
    for directory in sorted(
        (run_dir / "rounds").glob("r*"),
        key=lambda path: int(re.sub(r"\D", "", path.name) or 0),
    ):
        index = int(re.sub(r"\D", "", directory.name) or 0)
        artifact = RoundArtifacts(
            index=index,
            directory=directory,
            metrics=_round_metrics(directory),
            sft_stats=_json(directory / "sft_stats.json", {}) or {},
            decision=_json(directory / "decision.json", {}) or {},
        )
        rounds.append(artifact)
    return rounds


def collect_state(run_dir: pathlib.Path) -> Dict[str, Any]:
    return _json(run_dir / "rounds" / "state.json", {}) or {}


def collect_evolve_log(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    return _jsonl(run_dir / "evolve_log.jsonl")


def coverage_oracle(run_dir: pathlib.Path) -> Dict[str, Any]:
    """Oracle coverage from the D_val matrix, both denominators."""
    from library.coverage import load_coverage

    path = run_dir / "coverage_val.jsonl"
    if not path.exists():
        return {}
    records = load_coverage(path, allow_val=True)
    by_sample: Dict[str, List[Any]] = {}
    for record in records:
        by_sample.setdefault(record.sample_id, []).append(record)
    full_solved = 0
    positives = 0
    positive_solved = 0
    for rows in by_sample.values():
        solved = any(row.composite_score >= 1.0 for row in rows)
        is_anomaly = rows[0].gt_is_anomaly
        full_solved += 1 if solved else 0
        if is_anomaly:
            positives += 1
            positive_solved += 1 if solved else 0
    total = max(len(by_sample), 1)
    return {
        "full_split": round(full_solved / total, 4),
        "positive_subset": round(positive_solved / max(positives, 1), 4),
        "n": len(by_sample),
        "positives": positives,
    }


def coverage_structure(library: Any) -> List[Dict[str, Any]]:
    if library is None:
        return []
    rows = []
    for strategy in library.strategies:
        coverage = strategy.coverage
        loo = coverage.loo_quad or {}
        rows.append(
            {
                "strategy_id": strategy.strategy_id,
                "source": strategy.source_operator,
                "coverage_share": coverage.coverage_share,
                "per_type": coverage.per_type_coverage,
                "exclusive": coverage.exclusive_type_coverage,
                "loo_ad_f1": loo.get("ad_f1"),
                "loo_ati_macro_f1": loo.get("ati_macro_f1"),
                "mean_auc": coverage.mean_auc,
            }
        )
    return rows


def rule_audit_payload(run_dir: pathlib.Path) -> Dict[str, Any]:
    payload = _json(run_dir / "rules_audit.json")
    if payload:
        return payload
    disabled = _json(run_dir / "rules_disabled.json", {}) or {}
    md = run_dir / "rules_audit.md"
    return {
        "rows": [],
        "disabled": disabled.get("disabled") or [],
        "markdown": md.read_text(encoding="utf-8") if md.exists() else "",
    }


def signal_section(run_dir: pathlib.Path) -> Dict[str, Any]:
    return _json(run_dir / "signal_report.json", {}) or {}


# --------------------------------------------------------------------------- #
# Gate B
# --------------------------------------------------------------------------- #


def three_way_control(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    """D_val comparison that separates the digest from the library block (I8).

    ``baseline_1440`` and ``baseline_1440_digest`` share the 1440 self_disc targets,
    the budget and the evaluation shape; only the prompt carries the digest block. The
    library row is the deployed ``self`` prediction, so the delta against
    ``baseline_1440 + digest`` is the part the library itself contributes.
    """
    from library.bootstrap import paired_bootstrap
    from library.metrics import evaluate, load_preds

    manifest = _json(run_dir / "split_manifest.json", {}) or {}
    weight = manifest.get("normal_weight")
    paths = {
        "baseline_1440": run_dir / "baseline_1440" / "preds_val.jsonl",
        "baseline_1440 + digest": run_dir / "baseline_1440_digest" / "preds_val.jsonl",
        "library (self)": run_dir / "preds_val_self.jsonl",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        return {"missing": missing}
    preds = {label: load_preds(path) for label, path in paths.items()}
    rows = []
    for label, items in preds.items():
        report = evaluate(items, normal_weight=weight)
        rows.append(
            {
                "label": label,
                "primary": report.primary.to_dict(),
                "precision": report.precision,
                "normal_false_positives": report.normal_false_positives,
                "n": report.n,
            }
        )
    digest_names = {pred.sample_id for pred in preds["baseline_1440 + digest"]}
    library_names = {pred.sample_id for pred in preds["library (self)"]}
    if digest_names != library_names:
        return {
            "weight": weight,
            "rows": rows,
            "error": (
                f"library preds cover {len(library_names)} samples, digest control "
                f"covers {len(digest_names)}; paired bootstrap needs one sample set"
            ),
        }
    boot = paired_bootstrap(
        preds["baseline_1440 + digest"],
        preds["library (self)"],
        draws=1000,
        target_neg_pos_ratio=weight,
    )
    delta = {
        key: rows[2]["primary"][key] - rows[1]["primary"][key] for key in QUAD_KEYS
    }
    return {
        "weight": weight,
        "rows": rows,
        "library_vs_digest": {
            "delta": {key: round(value, 6) for key, value in delta.items()},
            "p_delta_positive": boot.prob_gain(),
            "ci95_low": {
                key: boot.per_metric[key]["ci95_low"] for key in QUAD_KEYS
            },
        },
    }


def _check(
    name: str,
    status: str,
    detail: str,
    evidence: str = "",
) -> Dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, "evidence": evidence}


def gate_b_verdict(
    run_dir: pathlib.Path,
    profile: Any,
    rounds: Sequence[RoundArtifacts],
    state: Mapping[str, Any],
    gate_a: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the Gate B checklist from artifacts. Missing evidence is ``not_run``."""
    from library.metrics import compute

    checks: List[Dict[str, Any]] = []
    three_way = three_way_control(run_dir, profile)
    cascade = _json(run_dir / "gate_a_cascade_verdict.json", {}) or {}
    gate_a_ok = bool(gate_a.get("gate_a_pass") or cascade.get("gate_a_cascade_pass"))
    checks.append(
        _check(
            "gate_a_passed",
            "pass" if gate_a_ok else "fail",
            (
                "Gate A passed"
                if gate_a.get("gate_a_pass")
                else (
                    "Gate A failed; Gate A-cascade (E->D) passed and is the adopted "
                    "training precondition"
                    if cascade.get("gate_a_cascade_pass")
                    else "neither Gate A nor Gate A-cascade passed"
                )
            ),
            "gate_a_verdict.json / gate_a_cascade_verdict.json",
        )
    )

    accepted = [
        entry for entry in collect_evolve_log(run_dir) if entry.get("outcome") == "accepted"
    ]
    if not gate_a_ok:
        checks.append(
            _check(
                "accepted_round_exists",
                "not_run",
                "the outer loop never started because Gate A failed",
                "evolve_log.jsonl",
            )
        )
    else:
        checks.append(
            _check(
                "accepted_round_exists",
                "pass" if accepted else "fail",
                f"{len(accepted)} accepted round(s)",
                "evolve_log.jsonl",
            )
        )

    accepted_indexes = [
        int(index) for index in (state.get("accepted_rounds") or [])
    ]
    if not accepted_indexes:
        accepted_indexes = [
            int(entry.get("round") or 0)
            for entry in collect_evolve_log(run_dir)
            if entry.get("outcome") == "accepted"
        ]
    final_index = max(accepted_indexes) if accepted_indexes else 0
    final_round = next(
        (artifact for artifact in rounds if artifact.index == final_index),
        rounds[0] if rounds else None,
    )
    final_stats = final_round.sft_stats if final_round else {}
    production = final_stats.get("production_lines") or {}
    if not production:
        checks.append(
            _check(
                "production_lines",
                "not_run",
                "sft_stats.json is missing (S4 was not entered)",
                "sft_stats.json",
            )
        )
    else:
        status = "pass" if production.get("passed") else "fail"
        checks.append(
            _check(
                "production_lines",
                status,
                f"target_ratio={production.get('target_ratio')} "
                f"gt_fallback_rate={production.get('gt_fallback_rate')}",
                "sft_stats.json",
            )
        )

    test_calls = _test_eval_calls(run_dir)
    checks.append(
        _check(
            "test_evaluated_once",
            "pass" if test_calls == 1 else ("not_run" if test_calls == 0 else "fail"),
            f"test_eval_calls={test_calls}",
            "run_meta.json",
        )
    )

    r0_self = rounds[0].metrics.get("self") if rounds else None
    final_self = final_round.metrics.get("self") if final_round else None
    if not r0_self or not final_self:
        checks.append(
            _check(
                "final_val_improves_over_r0",
                "not_run",
                "D_val metrics are missing for r0 or the final round",
                "metrics_val_self.json",
            )
        )
    elif not accepted:
        checks.append(
            _check(
                "final_val_improves_over_r0",
                "pass" if _accepts(final_self, r0_self, profile) else "fail",
                "informational when no round was accepted",
                "metrics_val_self.json",
            )
        )
    else:
        checks.append(
            _check(
                "final_val_improves_over_r0",
                "pass" if _accepts(final_self, r0_self, profile) else "fail",
                "quadruple predicate on self-mode D_val",
                "metrics_val_self.json",
            )
        )

    test_metrics = _json(run_dir / "test_metrics.json")
    meta = _json(run_dir / "run_meta.json", {}) or {}
    if not test_metrics:
        checks.append(
            _check(
                "test_results_present",
                "not_run",
                "FINAL_TEST=1 has not been run",
                "test_metrics.json",
            )
        )
        checks.append(
            _check(
                "final_checkpoint_matches_test",
                "not_run",
                "no test run to bind to the final checkpoint",
                "run_meta.json",
            )
        )
        checks.append(
            _check(
                "noninferiority_vs_baseline_1440",
                "not_run",
                "baseline_1440 test predictions are missing",
                "baseline_1440/preds_test.jsonl",
            )
        )
    else:
        checks.append(
            _check(
                "test_results_present",
                "pass",
                _quad_text(test_metrics.get("primary") or {}),
                "test_metrics.json",
            )
        )
        checkpoint = meta.get("final_checkpoint")
        checks.append(
            _check(
                "final_checkpoint_matches_test",
                "pass" if checkpoint and test_metrics.get("checkpoint") == checkpoint else "fail",
                f"final_checkpoint={checkpoint}",
                "run_meta.json",
            )
        )
        baseline_path = run_dir / "baseline_1440" / "preds_test.jsonl"
        if baseline_path.exists():
            from library.metrics import load_preds

            manifest_weight = (manifest or {}).get("normal_weight")
            if manifest_weight is not None:
                from library.metrics import effective_normal_weight

                baseline_preds = load_preds(baseline_path)
                base_quad = compute(
                    baseline_preds,
                    weighted=True,
                    normal_weight=effective_normal_weight(
                        baseline_preds, manifest_weight
                    ),
                )
            else:
                base_quad = compute(load_preds(baseline_path))
            new_quad = test_metrics.get("primary") or {}
            delta = _delta(new_quad, base_quad.to_dict())
            bootstrap = _json(run_dir / "bootstrap_test.json", {}) or {}
            ci_low = {
                key: bootstrap.get("per_metric", {}).get(key, {}).get("ci95_low")
                for key in ("ad_f1", "ati_macro_f1")
            }
            passed = (
                bool(bootstrap)
                and delta["ad_f1"] >= -0.02
                and delta["ati_macro_f1"] >= -0.02
                and all(
                    value is not None and value >= -0.05
                    for value in ci_low.values()
                )
                and (test_metrics.get("precision") or 0.0)
                >= float(profile.get("gates.gate_b_min_precision") or 0.60)
            )
            checks.append(
                _check(
                    "noninferiority_vs_baseline_1440",
                    "pass" if passed else "fail",
                    f"delta_ad_f1={delta['ad_f1']:+.4f} "
                    f"delta_ati_macro_f1={delta['ati_macro_f1']:+.4f} "
                    f"ci_low={ci_low}",
                    "bootstrap_test.json",
                )
            )
        else:
            checks.append(
                _check(
                    "noninferiority_vs_baseline_1440",
                    "not_run",
                    "baseline_1440/preds_test.jsonl is missing",
                    "baseline_1440/preds_test.jsonl",
                )
            )

    # I8: the digest is a control, not part of the library. The library only adds
    # information if it beats the same budget with the digest already in the prompt.
    if not three_way.get("library_vs_digest"):
        checks.append(
            _check(
                "beats_baseline_with_digest",
                "not_run",
                three_way.get("error")
                or (
                    "run `library.baseline_1440 --with-digest` and evaluate D_val "
                    f"first; missing {three_way.get('missing')}"
                ),
                "baseline_1440_digest/preds_val.jsonl",
            )
        )
    else:
        comparison = three_way["library_vs_digest"]
        delta = comparison["delta"]
        probabilities = comparison["p_delta_positive"]
        min_prob = float(profile.get("gates.min_prob_gain") or 0.8)
        beats = (
            delta.get("ad_f1", 0.0) > 0
            and delta.get("ati_macro_f1", 0.0) > 0
            and probabilities.get("ad_f1", 0.0) >= min_prob
            and probabilities.get("ati_macro_f1", 0.0) >= min_prob
        )
        checks.append(
            _check(
                "beats_baseline_with_digest",
                "pass" if beats else "fail",
                f"delta_ad_f1={delta.get('ad_f1', 0.0):+.4f} "
                f"delta_ati_macro_f1={delta.get('ati_macro_f1', 0.0):+.4f} "
                f"P(delta>0)={probabilities.get('ad_f1')}/"
                f"{probabilities.get('ati_macro_f1')}",
                "baseline_1440_digest/preds_val.jsonl",
            )
        )

    controls = sorted((run_dir / "test_controls").glob("*.json"))
    checks.append(
        _check(
            "frozen_test_controls",
            "pass" if controls else "not_run",
            f"{len(controls)} frozen control files",
            "test_controls/",
        )
    )

    audit = rule_audit_payload(run_dir)
    checks.append(
        _check(
            "rule_audit_conclusion",
            "pass" if audit.get("rows") or audit.get("markdown") else "fail",
            f"{len(audit.get('rows') or [])} audited rules, "
            f"{len(audit.get('disabled') or [])} disabled",
            "rules_audit.json",
        )
    )

    s4 = _s4_trend(rounds)
    checks.append(
        _check(
            "s4_trend_explainable",
            "pass" if s4.get("explainable") else "not_run",
            s4.get("detail") or "",
            "sft_stats.json",
        )
    )
    checks.append(
        _check(
            "verification_boundary_declared",
            "pass",
            "the report carries the five boundary lines plus the contam note",
            "report.md",
        )
    )

    required = [
        item
        for item in checks
        if item["name"] not in ("s4_trend_explainable",)
    ]
    passed = all(item["status"] == "pass" for item in required)
    return {
        "passed": passed,
        "checks": checks,
        "three_way_control": three_way,
        "n_pass": sum(1 for item in checks if item["status"] == "pass"),
        "n_fail": sum(1 for item in checks if item["status"] == "fail"),
        "n_not_run": sum(1 for item in checks if item["status"] == "not_run"),
    }


def _accepts(
    new: Mapping[str, Any],
    old: Mapping[str, Any],
    profile: Any,
) -> bool:
    from library.metrics import Quad, accept_quad

    new_quad = Quad(**(new.get("primary") or {}))
    old_quad = Quad(**(old.get("primary") or {}))
    passed, _ = accept_quad(
        new_quad,
        old_quad,
        float(profile.get("evolve.min_f1_gain_abs") or 0.005),
        float(profile.get("evolve.max_other_drop_abs") or 0.005),
    )
    return passed


def _test_eval_calls(run_dir: pathlib.Path) -> int:
    meta = _json(run_dir / "run_meta.json", {}) or {}
    run = meta.get("run") or {}
    return int(run.get("test_eval_calls") or meta.get("test_eval_calls") or 0)


def _unweighted_ad_f1(payload: Mapping[str, Any]) -> str:
    """The historical convention, when the artifact still carries it."""
    unweighted = (payload.get("unweighted") or {}).get("ad_f1")
    if unweighted is None:
        return "n/a"
    return _pp(unweighted)


def _illegal_type_cell(payload: Mapping[str, Any]) -> str:
    """``count (LABEL:n, ...)`` for the out-of-set anomaly types of one run.

    ``n/a`` when the artifact predates the counter: "not recorded" is not "zero".
    """
    illegal = payload.get("illegal_types")
    if not isinstance(illegal, dict):
        return "n/a"
    count = int(illegal.get("count") or 0)
    by_label = illegal.get("by_label") or {}
    if not count:
        return "0"
    labels = ", ".join(f"{label}:{value}" for label, value in by_label.items())
    return f"{count} ({labels})"


def _quad_text(quad: Mapping[str, float]) -> str:
    return " ".join(f"{key}={_pp(quad.get(key))}" for key in QUAD_KEYS)


def _s4_trend(rounds: Sequence[RoundArtifacts]) -> Dict[str, Any]:
    rows = [
        {
            "round": round_artifact.index,
            "blind_pass_rate_at_1": round_artifact.sft_stats.get("blind_pass_rate_at_1"),
            "gt_fallback_rate": round_artifact.sft_stats.get("gt_fallback_rate"),
        }
        for round_artifact in rounds
        if round_artifact.sft_stats
    ]
    if len(rows) < 2:
        return {"rows": rows, "explainable": False, "detail": "fewer than two S4 rounds"}
    blind = [row["blind_pass_rate_at_1"] for row in rows]
    fallback = [row["gt_fallback_rate"] for row in rows]
    explainable = all(
        later is None or earlier is None or later <= earlier
        for earlier, later in zip(fallback, fallback[1:])
    ) and any(
        later is not None and earlier is not None and later > earlier
        for earlier, later in zip(blind, blind[1:])
    )
    return {
        "rows": rows,
        "explainable": explainable,
        "detail": f"blind={blind} gt_fallback={fallback}",
    }


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


def render_report(
    run_dir: pathlib.Path,
    profile: Any,
    gate_b: Optional[Mapping[str, Any]] = None,
) -> str:
    rounds = collect_rounds(run_dir)
    state = collect_state(run_dir)
    gate_a = _json(run_dir / "gate_a_verdict.json", {}) or {}
    ablation = _json(run_dir / "ablation.json", {}) or {}
    router = (
        _json(run_dir / "final_router_summary.json", {})
        or _json(run_dir / "router_summary.json", {})
        or {}
    )
    manifest = _json(run_dir / "split_manifest.json", {}) or {}
    meta = _json(run_dir / "run_meta.json", {}) or {}
    library = load_library(run_dir)
    coverage_probe = (
        _json(run_dir / "final_coverage_probe_summary.json", {})
        or _json(run_dir / "coverage_probe_summary.json", {})
        or {}
    )
    coverage_val = (
        _json(run_dir / "final_coverage_val_summary.json", {})
        or _json(run_dir / "coverage_val_summary.json", {})
        or {}
    )
    rules = rule_audit_payload(run_dir)
    signals = signal_section(run_dir)
    oracle = coverage_oracle(run_dir)
    gate_b = gate_b or gate_b_verdict(run_dir, profile, rounds, state, gate_a)

    lines: List[str] = []
    lines.append("# Meta-CoT library: P0 lite report")
    lines.append("")
    lines.append(f"- run dir: `{run_dir}`")
    lines.append(f"- profile: `{profile.name}`")
    lines.append(f"- git sha: `{meta.get('git_sha') or 'unknown'}`")
    lines.append(
        f"- normal weight `w`: `{manifest.get('normal_weight')}` "
        "(from D_test labels, the only w in the phase)"
    )
    lines.append(
        "- metric convention: every quad below is the **primary** one -- NORMAL rows "
        "scaled so the split matches D_test's class ratio "
        "(`w_split = w_test × n_pos/n_neg`, 5.9617 on the 160:200 D_val, 1.0 on D_test). "
        "The unweighted value is recorded beside it (`unweighted` in "
        "`metrics_*.json`) for comparison with numbers published before the correction."
    )
    lines.append(f"- library: `{latest_library_path(run_dir)}`")
    lines.append(f"- final checkpoint: `{meta.get('final_checkpoint') or 'not recorded'}`")
    lines.append(f"- test_eval_calls: `{_test_eval_calls(run_dir)}`")
    lines.append("")
    lines.append("## 1. Verdicts")
    lines.append("")
    lines.append("| gate | result | evidence |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Gate A | {'PASS' if gate_a.get('gate_a_pass') else 'FAIL'} | "
        "`gate_a_verdict.json` |"
    )
    cascade = _json(run_dir / "gate_a_cascade_verdict.json", {}) or {}
    if cascade:
        lines.append(
            f"| Gate A-cascade (E→D) | "
            f"{'PASS' if cascade.get('gate_a_cascade_pass') else 'FAIL'} | "
            "`gate_a_cascade_verdict.json` |"
        )
    lines.append(
        f"| Gate B | {'PASS' if gate_b.get('passed') else 'FAIL'} | "
        "`gate_b_verdict.json` |"
    )
    lines.append("")
    cascade = _json(run_dir / "gate_a_cascade_verdict.json", {}) or {}
    if not gate_a.get("gate_a_pass") and not cascade.get("gate_a_cascade_pass"):
        lines.append(
            "Neither Gate A nor Gate A-cascade passed, so stages 4-9 are not "
            "legitimately runnable on this run. The missing rows below are marked "
            "`not_run`; they are not zeroes."
        )
        lines.append("")
    elif not gate_a.get("gate_a_pass"):
        lines.append(
            "Gate A failed, but the new Gate A-cascade (E→D) passed. The two verdicts "
            "are separate: the original Gate A numbers below are unchanged, and the "
            "cascade is a runtime policy measured on the same D_val predictions."
        )
        lines.append("")

    lines.append("## 2. Split and data discipline")
    lines.append("")
    counts = manifest.get("counts") or {}
    lines.append("| split | NORMAL | CPU | MEMORY | NETWORK | DISK | total |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in ("train_pool", "train", "probe", "val", "test"):
        row = counts.get(name) or {}
        total = row.get("total") or sum(
            int(row.get(key) or 0) for key in ("NORMAL",) + ANOMALY_TYPES
        )
        lines.append(
            f"| {name} | {row.get('NORMAL', 0)} | {row.get('CPU', 0)} | "
            f"{row.get('MEMORY', 0)} | {row.get('NETWORK', 0)} | {row.get('DISK', 0)} | "
            f"{total} |"
        )
    lines.append("")
    lines.append(
        "- D_probe ⊆ D_tr, D_tr ⊎ D_val = train_pool, train_pool ∩ D_test = ∅; "
        "`split_check.md` carries the 20 hard gates."
    )
    lines.append(
        "- D_val is read for accept/reject only. The round artifacts record each read; "
        "no fitting function receives a `split=val` row."
    )
    lines.append("")

    lines.append("## 3. Gate A and the five groups")
    lines.append("")
    if gate_a.get("comparisons"):
        lines.append("| hypothesis | comparison | " + " | ".join(QUAD_KEYS) + " | result |")
        lines.append("|---|---|---|---|---|---|---|")
        for name, comparison in gate_a["comparisons"].items():
            delta = comparison.get("delta") or {}
            lines.append(
                f"| {name} | {comparison.get('statement', '')} | "
                + " | ".join(
                    f"{float(delta.get(key, 0.0)) * 100:+.2f}pp" for key in QUAD_KEYS
                )
                + f" | {'PASS' if comparison.get('pass') else 'FAIL'} |"
            )
        lines.append("")
        lines.append(
            f"- ablation digest: `{gate_a.get('ablation_digest_version') or 'not recorded'}`; "
            f"H1 coverage table: `{gate_a.get('coverage_table_note') or 'see gate_a_verdict.json'}`"
        )
        lines.append("")
    if ablation.get("groups"):
        lines.append("| group | content | " + " | ".join(QUAD_KEYS) + " | P | R | FP |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for group, payload in ablation["groups"].items():
            quad = (payload.get("quad") or {})
            lines.append(
                f"| {group} | {ablation.get('group_definition', {}).get(group, '')} | "
                + " | ".join(_pp(quad.get(key)) for key in QUAD_KEYS)
                + f" | {payload.get('precision')} | {payload.get('recall')} | "
                f"{payload.get('normal_false_positives')} |"
            )
        lines.append("")
        try:
            from library.ablation import attribution

            attr = attribution(ablation["groups"])
            lines.append("| difference | " + " | ".join(QUAD_KEYS) + " |")
            lines.append("|---|---|---|---|---|")
            for section in ("library_net", "digest_net", "incumbent_over_digest"):
                for label, delta in (attr.get(section) or {}).items():
                    if delta:
                        lines.append(_delta_row(label, delta))
            lines.append("")
            lines.append(f"- {attr.get('forbidden_attribution')}")
            lines.append("")
        except Exception:
            pass
    lines.append("")
    cascade_verdict = _json(run_dir / "gate_a_cascade_verdict.json", {}) or {}
    if cascade_verdict:
        lines.append("### Gate A-cascade (E→D, new pre-registered gate)")
        lines.append("")
        lines.append("| arm | " + " | ".join(QUAD_KEYS) + " |")
        lines.append("|---|---|---|---|---|")
        for label, key in (
            ("E (digest only)", "base_quad"),
            ("D (full library)", "second_quad"),
            ("A (R0 only)", "baseline_quad"),
            ("cascade", "cascade_quad"),
        ):
            quad = cascade_verdict.get(key) or {}
            lines.append(
                f"| {label} | "
                + " | ".join(_pp(quad.get(name)) for name in QUAD_KEYS)
                + " |"
            )
        lines.append("")
        for name, label in (("H2c", "cascade vs A"), ("H3c", "cascade vs E")):
            item = cascade_verdict.get(name) or {}
            delta = item.get("delta") or {}
            lines.append(
                f"- {name} ({label}): "
                + " ".join(
                    f"`{key}={float(delta.get(key, 0.0)) * 100:+.2f}pp`"
                    for key in QUAD_KEYS
                )
                + f"; pass={item.get('pass')}"
            )
        lines.append(
            f"- verdict: **{'PASS' if cascade_verdict.get('gate_a_cascade_pass') else 'FAIL'}**; "
            f"caveat: {cascade_verdict.get('caveat')}"
        )
        lines.append("")
    lines.append("### Oracle coverage (D_val, two denominators)")
    lines.append("")
    if oracle:
        lines.append(
            f"- full split: `{oracle['full_split']}`; positive subset: "
            f"`{oracle['positive_subset']}` ({oracle['positives']} anomalies). "
            "The positive-subset figure never replaces AD-F1."
        )
    else:
        lines.append("- `coverage_val.jsonl` is missing; oracle coverage not computed.")
    lines.append("")

    lines.append("## 4. D_val by round")
    lines.append("")
    if not rounds:
        lines.append("`not_run`: no `metrics_val_{self,forced}.json` exists.")
    else:
        lines.append(
            "| round | mode | " + " | ".join(QUAD_KEYS)
            + " | ad_f1_unweighted | precision | FP | illegal_type | select_agree |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for round_artifact in rounds:
            for mode, payload in sorted(round_artifact.metrics.items()):
                quad = payload.get("primary") or {}
                agreement = (payload.get("select_agreement") or {}).get("rate")
                lines.append(
                    f"| r{round_artifact.index} | {mode} | "
                    + " | ".join(_pp(quad.get(key)) for key in QUAD_KEYS)
                    + f" | {_unweighted_ad_f1(payload)} | "
                    f"{payload.get('precision')} | "
                    f"{payload.get('normal_false_positives')} | "
                    f"{_illegal_type_cell(payload)} | {agreement} |"
                )
        lines.append("")
    spread = next(
        (
            payload["seed_deltas"]
            for artifact in rounds
            for _, payload in sorted(artifact.metrics.items())
            if (payload.get("seed_deltas") or {}).get("per_metric")
        ),
        None,
    )
    if spread:
        lines.append("### Decoding variance (D_val)")
        lines.append("")
        lines.append(
            f"- seeds: `{spread.get('seeds')}`; reference "
            f"`{spread.get('reference_seed')}`. A reported gain must exceed "
            "`max_abs_delta_vs_first`."
        )
        lines.append("| metric | per-seed value (pp) | range | max abs delta vs first |")
        lines.append("|---|---|---|---|")
        for key in QUAD_KEYS:
            item = (spread.get("per_metric") or {}).get(key) or {}
            values = "/".join(
                f"{float(value) * 100:.2f}" for value in item.get("values") or []
            )
            lines.append(
                f"| `{key}` | {values} "
                f"| {float(item.get('range') or 0.0) * 100:.2f}pp "
                f"| {float(item.get('max_abs_delta_vs_first') or 0.0) * 100:.2f}pp |"
            )
        lines.append("")
    baseline_root = run_dir / "baseline_1440"
    baseline_val = _json(baseline_root / "metrics_val_self.json", {}) or {}
    baseline_test = _json(baseline_root / "metrics_test.json", {}) or {}
    if baseline_val or baseline_test:
        lines.append("")
        lines.append("### baseline_1440 (same-budget self_disc)")
        lines.append("")
        lines.append("| split | " + " | ".join(QUAD_KEYS) + " | precision | FP |")
        lines.append("|---|---|---|---|---|---|")
        for split, payload in (("val", baseline_val), ("test", baseline_test)):
            if not payload:
                continue
            quad = payload.get("primary") or {}
            lines.append(
                f"| {split} | "
                + " | ".join(_pp(quad.get(key)) for key in QUAD_KEYS)
                + f" | {payload.get('precision')} | "
                f"{payload.get('normal_false_positives')} |"
            )
        lines.append("")
    three_way = (gate_b or {}).get("three_way_control") or three_way_control(
        run_dir, profile
    )
    if three_way.get("rows") and three_way.get("library_vs_digest"):
        comparison = three_way["library_vs_digest"]
        lines.append("")
        lines.append("### Three-way control (D_val, weighted)")
        lines.append("")
        lines.append(
            "Same 1440 self_disc targets and budget for the first two rows; only the "
            "prompt carries the digest. The last row is the library's deployed `self` "
            "prediction, so its delta against `baseline_1440 + digest` is the library's "
            "own contribution."
        )
        lines.append("")
        lines.append(
            "| model | " + " | ".join(QUAD_KEYS)
            + " | precision | FP | illegal_type | delta ad_f1 vs +digest | "
            "delta ati_macro_f1 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        digest_quad = next(
            item["primary"]
            for item in three_way["rows"]
            if item["label"] == "baseline_1440 + digest"
        )
        for row in three_way["rows"]:
            quad = row.get("primary") or {}
            lines.append(
                f"| {row['label']} | "
                + " | ".join(_pp(quad.get(key)) for key in QUAD_KEYS)
                + f" | {float(row.get('precision') or 0.0):.3f} | "
                f"{row.get('normal_false_positives')} | "
                f"{_illegal_type_cell(row)} | "
                f"{(quad.get('ad_f1', 0.0) - digest_quad.get('ad_f1', 0.0)) * 100:+.2f}pp | "
                f"{(quad.get('ati_macro_f1', 0.0) - digest_quad.get('ati_macro_f1', 0.0)) * 100:+.2f}pp |"
            )
        probabilities = comparison["p_delta_positive"]
        lines.append("")
        lines.append(
            "Library vs `baseline_1440 + digest`: "
            f"`delta_ad_f1={comparison['delta'].get('ad_f1', 0.0) * 100:+.2f}pp` "
            f"`P(delta>0)={probabilities.get('ad_f1')}`; "
            f"`delta_ati_macro_f1={comparison['delta'].get('ati_macro_f1', 0.0) * 100:+.2f}pp` "
            f"`P(delta>0)={probabilities.get('ati_macro_f1')}`; "
            f"CI low `{comparison['ci95_low'].get('ad_f1')}` / "
            f"`{comparison['ci95_low'].get('ati_macro_f1')}`."
        )
        lines.append(
            "The library adds information only when both deltas are positive and both "
            "probabilities clear `gates.min_prob_gain`; otherwise the gate gap belongs "
            "to the digest or to the data, not to the library."
        )
        lines.append("")
    lines.append(
        "`forced` prefills the frozen route and is directly comparable to Gate A; "
        "`self` is the deployment shape and is the one Gate B judges. Their difference "
        "is the cost of internalizing the selection."
    )
    lines.append("")
    calibration = _json(run_dir / "calibration.json", {}) or {}
    if calibration:
        lines.append("### T1 calibrated decision (threshold from D_probe)")
        lines.append("")
        selection = calibration.get("selection") or {}
        lines.append(
            f"- tau = `{selection.get('tau')}`, precision floor = "
            f"`{selection.get('min_precision')}`, feasible = "
            f"`{selection.get('feasible')}`; selection split = D_probe."
        )
        lines.append(
            "| target | arm | " + " | ".join(QUAD_KEYS) + " | precision | FP |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for target in calibration.get("targets") or []:
            for label, key in (("argmax", "argmax"), ("calibrated", "calibrated")):
                payload = target.get(key) or {}
                quad = payload.get("primary") or {}
                lines.append(
                    f"| {target.get('name')} | {label} | "
                    + " | ".join(_pp(quad.get(item)) for item in QUAD_KEYS)
                    + f" | {payload.get('precision')} | "
                    f"{payload.get('normal_false_positives')} |"
                )
        lines.append("")
    stage1 = _json(run_dir / "stage1_apply.json", {}) or {}
    if stage1:
        lines.append("### T1 stage-1 evidence classifier")
        lines.append("")
        lines.append(
            f"- tau = `{stage1.get('tau')}`; fitted on D_probe with OOF predictions; "
            "the LLM supplies the type only."
        )
        lines.append(
            "| target | arm | " + " | ".join(QUAD_KEYS) + " | precision | FP |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for target in stage1.get("targets") or []:
            for label, key in (("LLM", "llm"), ("stage1", "stage1")):
                payload = target.get(key) or {}
                quad = payload.get("primary") or {}
                lines.append(
                    f"| {target.get('name')} | {label} | "
                    + " | ".join(_pp(quad.get(item)) for item in QUAD_KEYS)
                    + f" | {payload.get('precision')} | "
                    f"{payload.get('normal_false_positives')} |"
                )
            per_metric = ((target.get("bootstrap") or {}).get("per_metric") or {})
            if per_metric:
                lines.append(
                    f"| {target.get('name')} | P(Δ>0) | "
                    + " | ".join(
                        f"{per_metric[key]['p_delta_positive']:.3f}" for key in QUAD_KEYS
                    )
                    + " | | |"
                )
        lines.append("")
    t2 = _json(run_dir / "t2_ablation_val.json", {}) or {}
    if t2:
        lines.append("### T2 library-block ablation (D_val)")
        lines.append("")
        lines.append(
            "| variant | mode | " + " | ".join(QUAD_KEYS)
            + " | precision | FP | select_agree |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for variant, modes in (t2.get("variants") or {}).items():
            for mode, payload in sorted(modes.items()):
                quad = payload.get("primary") or {}
                agreement = (payload.get("select_agreement") or {}).get("rate")
                lines.append(
                    f"| {variant} | {mode} | "
                    + " | ".join(_pp(quad.get(key)) for key in QUAD_KEYS)
                    + f" | {payload.get('precision')} | "
                    f"{payload.get('normal_false_positives')} | {agreement} |"
                )
        for variant, modes in (t2.get("variants") or {}).items():
            if variant == "baseline":
                continue
            for mode, payload in sorted(modes.items()):
                per_metric = (
                    (payload.get("bootstrap_vs_baseline") or {}).get("per_metric") or {}
                )
                if not per_metric:
                    continue
                lines.append(
                    f"- {variant}/{mode} vs baseline: P(Δ ad_f1>0) = "
                    f"`{per_metric['ad_f1']['p_delta_positive']:.3f}`, "
                    f"P(Δ ati_macro_f1>0) = "
                    f"`{per_metric['ati_macro_f1']['p_delta_positive']:.3f}`."
                )
        two_call = t2.get("two_call") or {}
        if two_call:
            stage1 = (two_call.get("stage1") or {}).get("ad_f1")
            stage2 = (two_call.get("stage2") or {}).get("ad_f1")
            lines.append("")
            lines.append(
                f"- two-call: stage1 self `{_pp(stage1)}` -> stage2 forced "
                f"`{_pp(stage2)}`; model selections "
                f"`{(two_call.get('selection') or {}).get('model')}/"
                f"{(two_call.get('selection') or {}).get('n')}`."
            )
        lines.append("")

    lines.append("## 5. S4 targets and trends")
    lines.append("")
    sft_rounds = [round_artifact for round_artifact in rounds if round_artifact.sft_stats]
    if not sft_rounds:
        lines.append("`not_run`: S4 was never entered (Gate A did not pass).")
    else:
        lines.append(
            "| round | eligible | targets | blind@1 | top-k | gt_fallback | "
            "validation_rejection(blind/gt) |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for round_artifact in sft_rounds:
            stats = round_artifact.sft_stats
            rejection = stats.get("validation_rejection_rate") or {}
            lines.append(
                f"| r{round_artifact.index} | {stats.get('eligible')} | "
                f"{stats.get('n_targets')} | {stats.get('blind_pass_rate_at_1')} | "
                f"{stats.get('topk_pass_rate')} | {stats.get('gt_fallback_rate')} | "
                f"{rejection.get('blind')}/{rejection.get('gt')} |"
            )
        lines.append("")
        lines.append(
            "Production lines are fixed before S5: "
            "`|sft_train| >= 0.6*|D_tr \\ D_probe|` (eligible) and "
            "`gt_fallback_rate <= 0.6`; `target_ratio_d_tr` is a reference column."
        )
        sources = sft_rounds[-1].sft_stats.get("source_counts") or {}
        lines.append(f"- final source counts: `{sources}`")
        branches = sft_rounds[-1].sft_stats.get("branch_counts") or {}
        lines.append(f"- final branch counts: `{branches}`")
        distribution = sft_rounds[-1].sft_stats.get("select_distribution") or {}
        lines.append(f"- select distribution: `{distribution}`")
    lines.append("")

    lines.append("## 6. Rule audit")
    lines.append("")
    rows = rules.get("rows") or []
    if rows:
        lines.append("| rule | role | trigger rate | P(NORMAL|trigger) | success | verdict |")
        lines.append("|---|---|---|---|---|---|")
        for row in rows:
            lines.append(
                f"| {row.get('rule_id')} | {row.get('role')} | "
                f"{row.get('trigger_rate')} | {row.get('normal_precision')} | "
                f"{row.get('success_rate_on_triggered')} | {row.get('verdict')} |"
            )
        lines.append("")
        lines.append(f"- disabled: `{rules.get('disabled')}`")
        lines.append(
            "- The audit is read-only and uses D_probe; disabling a rule does not edit "
            "`rules.json`."
        )
    elif rules.get("markdown"):
        lines.extend(rules["markdown"].strip().splitlines()[:80])
    else:
        lines.append("`not_run`: `rules_audit.json` / `rules_audit.md` is missing.")
    lines.append("")

    lines.append("## 7. Signals (two stages)")
    lines.append("")
    signal_rows = signals.get("signals") or {}
    if signal_rows:
        lines.append("| signal | missing rate | AUC CPU/MEMORY/NETWORK/DISK | p99 |")
        lines.append("|---|---|---|---|")
        for name, payload in signal_rows.items():
            auc = payload.get("univariate_auc") or {}
            auc_text = "/".join(
                f"{auc.get(key)}" for key in ANOMALY_TYPES
            )
            lines.append(
                f"| {name} | {payload.get('missing_rate')} | {auc_text} | "
                f"{payload.get('p99')} |"
            )
        lines.append("")
        verdicts = signals.get("verdicts") or {}
        lines.append(f"- hard failures: `{verdicts.get('hard_failure')}`")
        lines.append(f"- weak univariate: `{verdicts.get('weak_univariate')}`")
        lines.append(f"- action: `{verdicts.get('action')}`")
    else:
        lines.append("`not_run`: `signal_report.json` is missing.")
    lines.append("")

    lines.append("## 8. Routing")
    lines.append("")
    if router:
        lines.append(f"- route target: `{router.get('route_target') or 'coverage_ad'}`")
        lines.append(
            f"- fit scope: `{router.get('fit_scope') or 'D_probe'}`; "
            f"crossfit: `{router.get('crossfit')}`"
        )
        lines.append(
            f"- routed entries: `{router.get('routed_entries')}`; "
            f"min OOF AUC: `{router.get('min_oof_auc')}`; "
            f"degraded to R0: `{router.get('degraded_to_r0')}`"
        )
        if router.get("hypothesis"):
            hypothesis = router["hypothesis"]
            lines.append(f"- hypothesis class AUC: `{hypothesis.get('class_auc')}`")
            lines.append(
                f"- hypothesis admitted: `{hypothesis.get('admitted')}`; "
                f"reasons: {hypothesis.get('reasons')}"
            )
        lines.append(f"- OOF AUC: `{router.get('oof_auc')}`")
        lines.append(f"- OOF variance: `{router.get('oof_variance')}`")
        lines.append(f"- top-1 agreement: `{router.get('top1_agreement')}`")
        lines.append(f"- ECE: `{router.get('ece')}`")
        lines.append(f"- guard: `{router.get('guard')}`")
        lines.append(f"- tau_route: `{router.get('tau_route')}`")
        tau = router.get("tau_scan") or {}
        chosen = tau.get("chosen") or {}
        lines.append(
            f"- abstain rate at the chosen tau: `{chosen.get('abstain_rate')}`; "
            f"scan reason: {tau.get('reason')}"
        )
    else:
        lines.append("`not_run`: `router_summary.json` is missing.")
    lines.append("")
    coverage_notes = []
    for name, summary in (("probe", coverage_probe), ("val", coverage_val)):
        if summary:
            coverage_notes.append(
                f"{name}: cells={summary.get('cells')}, "
                f"coverage_estimation_n={summary.get('coverage_estimation_n')}, "
                f"parse_failures={summary.get('parse_failures')}, "
                f"prefill_miss_rate={summary.get('prefill_miss_rate')}"
            )
    if coverage_notes:
        lines.append("- " + "; ".join(coverage_notes))
        lines.append(
            "- 覆盖矩阵的估计精度由 profile 的 probe_size 决定；不同 profile 的 "
            "strategy AUC 与 top-1 一致率不能当作完全可比。"
        )
    lines.append("")

    lines.append("## 9. Library coverage structure")
    lines.append("")
    structure = coverage_structure(library)
    if structure:
        lines.append(
            "| entry | source | routed share | exclusive | loo Δad_f1 | loo Δati_macro_f1 | AUC |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for row in structure:
            lines.append(
                f"| {row['strategy_id']} | {row['source']} | {row['coverage_share']} | "
                f"{row['exclusive']} | {row['loo_ad_f1']} | {row['loo_ati_macro_f1']} | "
                f"{row['mean_auc']} |"
            )
        lines.append("")
    else:
        lines.append("`not_run`: no library artifact.")
    lines.append(
        "Truncation order: exclusive coverage first, then the two F1 drops, then mean AUC. "
        "AUC never decides on its own."
    )
    lines.append("")

    lines.append("## 10. How much is still not learned")
    lines.append("")
    lines.append(
        "The two segments are reported separately and are not subtracted from each other: "
        "the first is measured under the `cover` prompt shape, the second under `eval`."
    )
    try:
        from library.ablation import attribution

        if ablation.get("groups"):
            attr = attribution(ablation["groups"])
            oracle_delta = None
            if gate_a.get("comparisons", {}).get("H1"):
                oracle_delta = gate_a["comparisons"]["H1"].get("delta")
            if oracle_delta:
                lines.append(
                    "- `R_oracle(sim) - R0(sim)` (coverage upper bound): "
                    + " ".join(
                        f"`{key}={float(oracle_delta[key]) * 100:+.2f}pp`"
                        for key in QUAD_KEYS
                    )
                )
                real = (attr.get("library_net") or {}).get("D-E") or {}
                if real:
                    lines.append(
                        "- `R_full(real) - R0(real)` (routing + library executed): "
                        + " ".join(
                            f"`{key}={float(real[key]) * 100:+.2f}pp`"
                            for key in QUAD_KEYS
                        )
                    )
                lines.append(
                    "- Routing loss is measured with `select_agree` and "
                    "`R_full(forced)` vs `R_full(self)`, not by subtracting the two rows above."
                )
    except Exception:
        pass
    lines.append("")

    lines.append("## 11. Reliability and D_val usage")
    lines.append("")
    lines.append(f"- coverage_estimation_n: probe=`{coverage_probe.get('coverage_estimation_n')}` "
                 f"val=`{coverage_val.get('coverage_estimation_n')}`")
    lines.append(f"- route_oof_variance: `{router.get('oof_variance')}`")
    ci = {
        sid: (coverage_probe.get("strategies", {}).get(sid) or {}).get("ad_success_rate_ci")
        for sid in (coverage_probe.get("strategies") or {})
    }
    lines.append(f"- per_strategy_success_rate_ci: `{ci}`")
    lines.append(f"- evolve history: `{state.get('history')}`")
    lines.append(f"- stop reason: `{state.get('stop_reason') or 'not stopped'}`")
    lines.append(
        "- D_val reads: Gate A (H1/H2/H3), the ablation, and one binary accept/reject "
        "per round. Candidate search is on D_probe; nested CV folds are recorded by the "
        "round procedure when it runs."
    )
    lines.append("")

    lines.append("## 12. P0 verification boundary")
    lines.append("")
    for line in BOUNDARY_LINES:
        lines.append(f"- {line}")
    lines.append("")

    lines.append("## 13. Gate B checklist")
    lines.append("")
    lines.append("| check | status | detail | evidence |")
    lines.append("|---|---|---|---|")
    for item in gate_b.get("checks") or []:
        lines.append(
            f"| {item['name']} | {item['status']} | {item['detail']} | `{item['evidence']}` |"
        )
    lines.append("")
    lines.append(
        f"Gate B: **{'PASS' if gate_b.get('passed') else 'FAIL'}** "
        f"({gate_b.get('n_pass')} pass / {gate_b.get('n_fail')} fail / "
        f"{gate_b.get('n_not_run')} not_run)."
    )
    lines.append("")
    lines.append("## 14. Artifact index")
    lines.append("")
    for name in (
        "split_manifest.json", "split_check.md", "signal_report.json", "library_it*.json",
        "coverage_probe.jsonl", "coverage_val.jsonl", "router.json", "rules.json",
        "rules_audit.json", "ablation.json", "gate_a_verdict.json", "evolve_log.jsonl",
        "sft_stats.json", "metrics_val_self.json", "metrics_val_forced.json",
        "baseline_1440_digest/preds_val.jsonl", "baseline_1440_digest/metrics_val.json",
        "report.md", "gate_b_verdict.json", "test_metrics.json",
    ):
        lines.append(f"- `{name}`")
    lines.append("")
    return "\n".join(lines)


def write_report(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    gate_a = _json(run_dir / "gate_a_verdict.json", {}) or {}
    rounds = collect_rounds(run_dir)
    state = collect_state(run_dir)
    gate_b = gate_b_verdict(run_dir, profile, rounds, state, gate_a)
    report = render_report(run_dir, profile, gate_b)
    (run_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    (run_dir / "gate_b_verdict.json").write_text(
        json.dumps(gate_b, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Gate B",
        "",
        f"- passed: **{gate_b.get('passed')}**",
        f"- pass/fail/not_run: {gate_b.get('n_pass')}/{gate_b.get('n_fail')}/"
        f"{gate_b.get('n_not_run')}",
        "",
        "| check | status | detail |",
        "|---|---|---|",
    ]
    for item in gate_b.get("checks") or []:
        lines.append(f"| {item['name']} | {item['status']} | {item['detail']} |")
    lines.append("")
    (run_dir / "gate_b.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[report] wrote {run_dir / 'report.md'}")
    print(f"[report] wrote {run_dir / 'gate_b_verdict.json'} "
          f"(passed={gate_b.get('passed')})")
    return gate_b


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #


def selftest() -> int:
    """Render a report from synthetic artifacts and check the missing-stage wording."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = pathlib.Path(tmp)
        (run_dir / "run_meta.json").write_text(
            json.dumps({"git_sha": "abc", "run": {"test_eval_calls": 0}}) + "\n",
            encoding="utf-8",
        )
        (run_dir / "split_manifest.json").write_text(
            json.dumps(
                {
                    "normal_weight": 7.452174,
                    "counts": {
                        "train": {"NORMAL": 800, "CPU": 160, "MEMORY": 160,
                                  "NETWORK": 160, "DISK": 160, "total": 1440},
                        "val": {"NORMAL": 200, "CPU": 40, "MEMORY": 40,
                                "NETWORK": 40, "DISK": 40, "total": 360},
                        "test": {"NORMAL": 857, "CPU": 29, "MEMORY": 29,
                                 "NETWORK": 29, "DISK": 28, "total": 972},
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "gate_a_verdict.json").write_text(
            json.dumps({"gate_a_pass": False, "comparisons": {}}) + "\n",
            encoding="utf-8",
        )
        (run_dir / "metrics_val_self.json").write_text(
            json.dumps(
                {
                    "mode": "self",
                    "primary": {
                        "ad_f1": 0.5, "ad_acc": 0.7, "ati_acc": 0.4, "ati_macro_f1": 0.4,
                    },
                    "select_agreement": {"rate": 0.8},
                    "seed_deltas": {
                        "seeds": [1, 2],
                        "reference_seed": 1,
                        "per_metric": {
                            "ad_f1": {
                                "values": [0.5, 0.52],
                                "range": 0.02,
                                "max_abs_delta_vs_first": 0.02,
                            }
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run_dir / "sft_stats.json").write_text(
            json.dumps(
                {
                    "eligible": 960,
                    "n_targets": 700,
                    "blind_pass_rate_at_1": 0.7,
                    "gt_fallback_rate": 0.2,
                    "source_counts": {"blind_success": 700, "gt_rationalization": 200},
                    "production_lines": {
                        "target_ratio": 0.729,
                        "gt_fallback_rate": 0.2,
                        "passed": False,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        from library.profile import load_profile

        profile = load_profile("2gpu")
        gate_b = write_report(run_dir, profile)
        text = (run_dir / "report.md").read_text(encoding="utf-8")
        assert "P0 verification boundary" in text
        assert "not_run" in text
        # The seed spread is part of the report whenever the metrics carry it.
        assert "Decoding variance (D_val)" in text
        assert "2.00pp" in text
        assert gate_b["passed"] is False
        assert (run_dir / "gate_b.md").exists()
    print("library.report selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_dir = pathlib.Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(
            f"[report] missing {run_dir}\n"
            "[report] fix: run the pipeline stages that produce the artifacts first"
        )
    gate_b = write_report(run_dir, profile)
    return 0 if gate_b.get("passed") else 0


if __name__ == "__main__":
    sys.exit(main())
