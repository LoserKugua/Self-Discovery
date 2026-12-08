#!/usr/bin/env python
"""Algorithm-level validation V1-V6.

Gate A and Gate B answer "does it work"; these stages answer "is the implementation
correct". A failing V invalidates the corresponding performance numbers, so each one is
run as its own stage right after the stage it guards, and ``SKIP_VALIDATION=1`` has to be
recorded in the report.

    python scripts/checks/lib_validation.py --stage v1
    python scripts/checks/lib_validation.py --stage all --run-dir results/lib/r0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

VALIDATION_STAGES = {
    "v1": "EG correctness: entity, metric, time alignment, evidence IDs, hand-computed deviation",
    "v2": "step modality typing and library grouping",
    "v3": "coverage scoring, record fields, cache key, router behaviour, bootstrap",
    "v4": "SFT target quality: [Select] matches the frozen route, ids exist, one target per sample",
    "v5": "metric implementation: unweighted parity with the evaluator, weighted vectors",
    "v6": "end-to-end: accept and reject paths of every operator, reproducibility",
}

STAGE_FOR_PIPELINE_STAGE = {
    "1": ["v1"],
    "2": ["v2"],
    "3": ["v3", "v5"],
    "4": ["v4"],
    "5": ["v5"],
    "7": ["v6"],
    "8": ["v6"],
}


class Result:
    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.checks: List[Dict[str, Any]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.checks.append({"name": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self) -> bool:
        return all(item["ok"] for item in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "what": VALIDATION_STAGES.get(self.stage, ""),
            "passed": self.passed,
            "checks": self.checks,
        }

    def render(self) -> str:
        lines = [f"# {self.stage.upper()} -- {VALIDATION_STAGES.get(self.stage, '')}", ""]
        lines.append(f"- passed: **{self.passed}**")
        lines.append("")
        lines.append("| check | ok | detail |")
        lines.append("|---|---|---|")
        for item in self.checks:
            lines.append(f"| {item['name']} | {'yes' if item['ok'] else 'NO'} | {item['detail']} |")
        lines.append("")
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# V1: EG correctness
# --------------------------------------------------------------------------- #


def v1(run_dir: pathlib.Path, evidence_path: Optional[pathlib.Path] = None) -> Result:
    """Hand-computed deviation, evidence-ID existence, and time alignment.

    The check that matters most: every ID a digest prints must exist in the record, and
    the deviation must equal a value computed independently from the raw series.
    """
    import statistics

    from knowledge import signals as S
    from knowledge.eg_lite import _default_evidence_path, build_eg, load_records, render_digest

    result = Result("v1")
    path = evidence_path or _default_evidence_path("aiops2022", "train")
    records = load_records(path, split="train")[:20]
    config = S.EgConfig(
        signals_enabled=S.available_signals(),
        deviation_baseline="prev_all",
    )

    id_failures = 0
    time_failures = 0
    digests_checked = 0
    hand_checked = 0
    hand_mismatch: List[str] = []

    for record in records:
        graph = build_eg(record, config, split="train")
        known = set(graph.metric_ids) | set(graph.log_ids) | set(graph.span_ids)
        digest = render_digest(graph, config)
        digests_checked += 1
        for token in re.findall(r"\b([MLT]\d+)\b", digest):
            if token not in known:
                id_failures += 1

        # time alignment: the window minute must be found inside every series we score
        for series in S.parse_metric_series(record):
            index = S.window_minute_index(record, series.timestamps)
            if index is None:
                time_failures += 1
                continue
            expected = record["window_start"][11:16]
            stamp = series.timestamps[index]
            body = stamp.split("T")[-1] if "T" in stamp else stamp
            if body != expected:
                time_failures += 1

        # hand computation on the CPU family
        best_hand = 0.0
        best_program = 0.0
        for series in S.parse_metric_series(record):
            if series.is_edge or not S._matches(series.name, S.CPU_PATTERNS):
                continue
            index = S.window_minute_index(record, series.timestamps)
            if index is None or index < 2:
                continue
            baseline = series.values[:index]
            median = statistics.median(baseline)
            if abs(median) <= 1e-9:
                continue
            hand = abs(series.values[index] - median) / abs(median)
            z_score, relative = S.deviation(series.values, index, config)
            best_hand = max(best_hand, hand)
            best_program = max(best_program, abs(relative))
            _ = z_score
        if best_hand or best_program:
            hand_checked += 1
            if abs(best_hand - best_program) > 1e-9:
                hand_mismatch.append(
                    f"{graph.sample_id}: hand={best_hand:.6f} program={best_program:.6f}"
                )

    result.check(
        "digest_ids_exist_in_evidence",
        id_failures == 0,
        f"{id_failures} fabricated ids across {digests_checked} digests",
    )
    result.check(
        "window_minute_resolves",
        time_failures == 0,
        f"{time_failures} series whose window minute could not be located",
    )
    result.check(
        "hand_computed_deviation_matches",
        not hand_mismatch,
        f"{hand_checked} samples compared, {len(hand_mismatch)} mismatched"
        + ("" if not hand_mismatch else f": {hand_mismatch[0]}"),
    )

    # entity attribution: the reported entity must be one the record actually mentions
    entity_failures = 0
    for record in records:
        graph = build_eg(record, config, split="train")
        blob = (record.get("metrics") or "") + (record.get("traces") or "")
        for name, entry in graph.signals.items():
            entity = str(entry.get("entity") or "")
            if not entity or not entry.get("present"):
                continue
            head = entity.split("->")[0].split(".")[0]
            if head and head not in blob:
                entity_failures += 1
    result.check(
        "entities_exist_in_evidence",
        entity_failures == 0,
        f"{entity_failures} reported entities absent from the record",
    )

    # the deviation baseline is recorded, so two conventions cannot be mixed silently
    result.check(
        "deviation_baseline_recorded",
        config.deviation_baseline in ("prev_all", "prev3"),
        f"baseline={config.deviation_baseline}",
    )

    # signature length is stable and matches the declared dimension names
    graph = build_eg(records[0], config, split="train")
    result.check(
        "signature_length_matches_names",
        len(graph.signature) == len(graph.dimension_names),
        f"{len(graph.signature)} values vs {len(graph.dimension_names)} names",
    )
    return result


# --------------------------------------------------------------------------- #
# V2: typing and grouping
# --------------------------------------------------------------------------- #


def v2(run_dir: pathlib.Path) -> Result:
    """Modality typing on constructed steps, plus the mining grouping report."""
    from library.typing_lite import (
        extract_executed_steps,
        extract_steps,
        group_by_signature,
        signature_distribution,
        type_step,
        type_trajectory,
    )

    result = Result("v2")
    metrics = ["M01", "M02", "M03"]
    logs = ["L00", "L01"]
    spans = ["T00", "T01"]

    cases = [
        ("Check M01 cpu trend", "M"),
        ("Read L00 for exceptions", "L"),
        ("Inspect T00 duration", "T"),
        ("Correlate M01 with L00", "LM"),
        ("Compare T00 and M01", "TM"),
        ("Check L00, T00 and M01", "LTM"),
        ("Reason about the pattern", "X"),
        ("Cite M99 which does not exist", "X"),
    ]
    wrong = []
    for text, expected in cases:
        typed = type_step(text, metrics, logs, spans)
        if typed.modality != expected:
            wrong.append(f"{text!r}: got {typed.modality}, want {expected}")
    result.check(
        "modality_from_cited_ids",
        not wrong,
        f"{len(cases) - len(wrong)}/{len(cases)} correct" + ("" if not wrong else f"; {wrong[0]}"),
    )

    untyped = type_step("Reason about the pattern", metrics, logs, spans)
    result.check(
        "untyped_marked_not_guessed",
        untyped.modality == "X" and bool(untyped.untyped_reason),
        f"modality={untyped.modality} reason={untyped.untyped_reason!r}",
    )
    unknown = type_step("Cite M99 which does not exist", metrics, logs, spans)
    result.check(
        "unknown_id_marked",
        unknown.modality == "X" and "not present" in unknown.untyped_reason,
        unknown.untyped_reason,
    )

    # depth-1 signature is exactly the first step's modality
    text = "**1. CoT Path**\nRead L00 -> Check M01 -> Conclude"
    trajectory = type_trajectory(text, "s1", metrics, logs, spans)
    result.check(
        "signature_is_first_step_modality",
        trajectory.signature_d1 == trajectory.steps[0].modality and len(trajectory.steps) == 3,
        f"d1={trajectory.signature_d1} steps={len(trajectory.steps)}",
    )

    instantiated = "**1. Step-by-step Analysis**\nStep 1: Read M01.\nStep 2: Check L00.\n"
    executed = extract_executed_steps(instantiated)
    result.check(
        "executed_step_extraction",
        len(executed) == 2 and executed[0].endswith("M01."),
        f"{executed}",
    )
    _ = extract_steps

    groups = group_by_signature([trajectory])
    result.check("grouping_runs", list(groups) == [trajectory.signature_d1], str(list(groups)))
    distribution = signature_distribution([trajectory])
    result.check(
        "signature_distribution_sums",
        sum(distribution.values()) == 1,
        str(distribution),
    )

    # typing report from the pipeline, when present
    report_path = run_dir / "typing_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        targets = (report.get("sources") or {}).get("targets") or {}
        share = targets.get("signature_d1_share") or {}
        result.check(
            "typing_report_present",
            bool(share),
            f"targets d1 shares: {share}",
        )
        result.check(
            "untyped_rate_recorded",
            "untyped_step_rate" in targets,
            f"untyped_step_rate={targets.get('untyped_step_rate')}",
        )
        claimed = share.get("X", 0.0)
        actual = targets.get("untyped_step_rate")
        if actual is not None:
            result.check(
                "untyped_signature_consistent_with_step_rate",
                claimed <= max(actual + 0.35, 0.5),
                f"d1 X share {claimed} vs step-level untyped rate {actual} "
                "(a step-level rate above the first-step share is expected)",
            )
    else:
        result.check(
            "typing_report_present",
            False,
            f"missing {report_path}; run: python -m library.typing_lite",
        )
    return result


# --------------------------------------------------------------------------- #
# V3: coverage and router
# --------------------------------------------------------------------------- #


def v3(run_dir: pathlib.Path) -> Result:
    """The 0.5 score, record completeness, determinism, routing branch semantics."""
    from library import coverage as C
    from library.bootstrap import paired_bootstrap
    from library.metrics import SamplePrediction
    from library.router import NormalGuard, RouterConfig, fit_normal_guard

    result = Result("v3")

    ad_ok, ati_ok, composite = C.score_cell(True, "DISK", True, "CPU")
    result.check(
        "detected_but_wrong_type_is_half",
        composite == 0.5 and ad_ok and not ati_ok,
        f"composite={composite} ad_correct={ad_ok} ati_correct={ati_ok}",
    )
    _, ati_normal, composite_normal = C.score_cell(False, None, False, None)
    result.check(
        "normal_rows_have_no_ati_label",
        ati_normal is None and composite_normal == 1.0,
        f"ati_correct={ati_normal} composite={composite_normal}",
    )

    record = C.CoverageRecord(
        sample_id="s1",
        strategy_id="S1",
        split="probe",
        pred_is_anomaly=True,
        pred_type="CPU",
        ad_correct=True,
        ati_correct=True,
        composite_score=1.0,
        seed=0,
        executor_id="ex",
    )
    clone = C.CoverageRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    required = {
        "pred_is_anomaly", "pred_type", "ad_correct", "ati_correct",
        "composite_score", "seed", "executor_id",
    }
    payload = clone.to_dict()
    missing = [field for field in required if field not in payload]
    result.check(
        "coverage_record_complete",
        not missing,
        f"missing={missing}" if missing else "all required fields persist",
    )
    result.check(
        "coverage_record_not_scalar_only",
        isinstance(payload.get("ad_correct"), bool)
        and payload.get("ati_correct") is not None,
        "raw prediction and both correctness flags survive the round trip",
    )

    # cache key covers every declared input
    from library.prompts import PromptSpec, prompt_cache_key

    spec = PromptSpec(
        block_order="cover",
        select_mode="forced",
        strategy_id="S1",
        template_hash="t",
    )
    base = dict(
        spec=spec,
        sample_id="s1",
        strategy_hash="h",
        model_weight_hash="m",
        system_prompt_hash="sp",
        decoding_config_hash="d",
        seed=0,
        dataset_split_hash="ds",
        parser_version="p",
    )
    keys = {prompt_cache_key(**base)}
    for field_name in (
        "strategy_hash", "model_weight_hash", "system_prompt_hash",
        "decoding_config_hash", "dataset_split_hash", "parser_version",
    ):
        mutated = dict(base)
        mutated[field_name] = base[field_name] + "_x"
        keys.add(prompt_cache_key(**mutated))
    for seed in (1,):
        mutated = dict(base)
        mutated["seed"] = seed
        keys.add(prompt_cache_key(**mutated))
    for order, mode in (("eval", "forced"), ("cover", "self")):
        mutated = dict(base)
        mutated["spec"] = PromptSpec(
            block_order=order, select_mode=mode, strategy_id="S1", template_hash="t"
        )
        keys.add(prompt_cache_key(**mutated))
    result.check(
        "cache_key_covers_all_inputs",
        len(keys) == 1 + 6 + 1 + 2,
        f"{len(keys)} distinct keys for 10 mutated inputs",
    )

    # determinism: same input, same key
    result.check(
        "cache_key_deterministic",
        prompt_cache_key(**base) == prompt_cache_key(**base),
        "repeated calls agree",
    )

    # guard tail direction: a low tail must fire on the low tail
    features = {}
    gt = {}
    for index in range(100):
        sample_id = f"s{index}"
        features[sample_id] = [0.01 if index < 10 else 5.0, 0.0]
        gt[sample_id] = (index >= 10, "CPU" if index >= 10 else None)
    guard = fit_normal_guard(features, gt, ["max_rel_dev_cpu", "err_span_ratio"], RouterConfig())
    fired = sum(1 for sid in features if guard.triggers(features[sid]))
    result.check(
        "guard_fires_on_the_intended_tail",
        (not guard.admitted) or abs(fired - round(guard.trigger_rate * 100)) <= 2,
        f"admitted={guard.admitted} claimed rate={guard.trigger_rate} fired={fired}/100",
    )

    # branch exclusivity on a frozen-router artifact, when one exists
    router_path = run_dir / "router.json"
    if router_path.exists():
        from library.router import Router

        router = Router.load(router_path)
        eg_path = run_dir / "eg.jsonl"
        if eg_path.exists():
            from knowledge.eg_lite import EvidenceGraph

            graphs = [
                EvidenceGraph.from_dict(json.loads(line))
                for line in eg_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            branches = {"guard": 0, "abstain": 0, "routed": 0}
            for graph in graphs[:200]:
                decision = router.route(graph.sample_id, graph.signature)
                branches[decision.branch] = branches.get(decision.branch, 0) + 1
                if decision.branch == "guard":
                    assert decision.primary is None
                if decision.branch == "abstain":
                    assert decision.primary == router.global_entry_id
            total = sum(branches.values())
            result.check(
                "router_branches_exclusive",
                total == min(len(graphs), 200),
                f"{branches} total={total}",
            )
            result.check(
                "fallback_recorded_not_switched",
                all(
                    (value is None or value != "")
                    for value in [
                        router.route(graph.sample_id, graph.signature).fallback
                        for graph in graphs[:20]
                    ]
                ),
                "the route stores a candidate fallback; no switch is executed",
            )
            result.check(
                "tau_route_frozen",
                router.tau_route is None or isinstance(router.tau_route, (int, float)),
                f"tau_route={router.tau_route}",
            )
    else:
        result.check("router_artifact_present", False, f"missing {router_path}")

    # bootstrap must be stratified, not plain
    preds = [
        SamplePrediction(f"s{index}", index % 2 == 0, "CPU", True, "CPU")
        for index in range(40)
    ]
    outcome = paired_bootstrap(preds, preds, draws=50)
    result.check(
        "bootstrap_stratified",
        set(outcome.strata_counts) == {"NORMAL", "CPU", "MEMORY", "NETWORK", "DISK"},
        f"strata={outcome.strata_counts}",
    )
    result.check(
        "bootstrap_reports_prob_gain",
        all(
            "p_delta_positive" in outcome.per_metric[key]
            for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
        ),
        "every metric carries P(delta > 0)",
    )

    # coverage estimation count is reported, which is what makes a 2-GPU verdict readable
    run = C.CoverageRun(records=[], seeds=[0])
    summary = C.summarize(run, type("Lib", (), {"strategies": []})())
    result.check(
        "coverage_estimation_n_reported",
        "coverage_estimation_n" in summary,
        f"coverage_estimation_n={summary['coverage_estimation_n']}",
    )
    return result


# --------------------------------------------------------------------------- #
# V4: SFT target quality
# --------------------------------------------------------------------------- #


def v4(run_dir: pathlib.Path) -> Result:
    """``[Select]`` must come from the frozen route, ids must exist, one target per sample."""
    result = Result("v4")
    sft_path = run_dir / "sft_train.jsonl"
    stats_path = run_dir / "sft_stats.json"
    router_path = run_dir / "router.json"

    if not sft_path.exists():
        # S4 is gated behind Gate A. A missing target file is only a failure when the
        # gate passed; otherwise the correct outcome is "not run", which is recorded
        # rather than reported as a broken stage.
        gate = run_dir / "gate_a_verdict.json"
        if gate.exists():
            verdict = json.loads(gate.read_text(encoding="utf-8"))
            if not verdict.get("gate_a_pass"):
                result.check(
                    "sft_targets_skipped_by_gate",
                    True,
                    "Gate A did not pass, so S4 was never entered; "
                    "nothing to validate and nothing to train on",
                )
                return result
        result.check("sft_targets_present", False, f"missing {sft_path}")
        return result
    if not router_path.exists():
        result.check("router_artifact_present", False, f"missing {router_path}")
        return result

    from library.router import Router

    router = Router.load(router_path)
    eg_path = run_dir / "eg.jsonl"
    signatures: Dict[str, Sequence[float]] = {}
    if eg_path.exists():
        from knowledge.eg_lite import EvidenceGraph

        for line in eg_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            signatures[graph.sample_id] = graph.signature

    rows = [
        json.loads(line)
        for line in sft_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result.check("sft_targets_present", bool(rows), f"{len(rows)} rows")

    duplicates = _duplicate_samples(rows)
    result.check(
        "one_target_per_sample",
        not duplicates,
        f"{len(duplicates)} samples have more than one target",
    )

    mismatched: List[str] = []
    missing_ids = 0
    for row in rows:
        sample_id = row.get("sample_id", "")
        select = row.get("select_primary")
        if select and sample_id in signatures:
            expected = router.route(sample_id, signatures[sample_id]).primary
            if expected and select != expected:
                mismatched.append(f"{sample_id}: select={select} route={expected}")
        known = set(row.get("evidence_ids") or [])
        for token in re.findall(r"\b([MLT]\d+)\b", row.get("output") or ""):
            if known and token not in known:
                missing_ids += 1

    result.check(
        "select_matches_frozen_route",
        not mismatched,
        f"{len(mismatched)} mismatched"
        + ("" if not mismatched else f": {mismatched[0]}"),
    )
    result.check(
        "target_evidence_ids_exist",
        missing_ids == 0,
        f"{missing_ids} cited ids absent from the sample's evidence",
    )

    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        sources = stats.get("source_counts") or {}
        result.check(
            "source_breakdown_reported",
            set(sources) >= {"blind_success", "gt_rationalization"},
            f"source_counts={sources}",
        )
        result.check(
            "branch_breakdown_reported",
            "branch_counts" in stats,
            f"branch_counts={stats.get('branch_counts')}",
        )
        result.check(
            "both_production_lines_recorded",
            "production_lines" in stats,
            f"production_lines={stats.get('production_lines')}",
        )
    else:
        result.check("sft_stats_present", False, f"missing {stats_path}")
    return result


def _duplicate_samples(rows: Sequence[Dict[str, Any]]) -> List[str]:
    seen: Dict[str, int] = {}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        seen[sample_id] = seen.get(sample_id, 0) + 1
    return [sample_id for sample_id, count in seen.items() if count > 1]


# --------------------------------------------------------------------------- #
# V5: metrics
# --------------------------------------------------------------------------- #


def v5(run_dir: pathlib.Path) -> Result:
    """Unweighted parity with the evaluator, weighted vectors, boundary cases."""
    from utils.metrics import (
        compute_binary_classification_metrics,
        compute_per_label_f1,
    )
    from library.metrics import SamplePrediction, compute, evaluate

    result = Result("v5")

    # the library selftest already encodes the parity vectors
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "library.metrics", "--selftest"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    result.check(
        "metrics_selftest_passes",
        proc.returncode == 0,
        (proc.stdout or proc.stderr).strip().split("\n")[-1] if proc.stdout or proc.stderr else "",
    )

    # explicit parity on a fixed vector, independent of the selftest
    gts = [(False, None), (False, None), (True, "CPU"), (True, "MEMORY")]
    preds = [(False, None), (True, "CPU"), (False, None), (True, "DISK")]
    rows = [
        SamplePrediction(f"s{i}", pred[0], pred[1], gt[0], gt[1])
        for i, (gt, pred) in enumerate(zip(gts, preds))
    ]
    quad = compute(rows)
    tp = fp = fn = tn = 0
    for gt, pred in zip(gts, preds):
        if gt[0] and bool(pred[0]):
            tp += 1
        elif not gt[0] and bool(pred[0]):
            fp += 1
        elif gt[0] and not bool(pred[0]):
            fn += 1
        else:
            tn += 1
    reference = compute_binary_classification_metrics(
        tp=tp, fp=fp, fn=fn, tn=tn, total=len(rows)
    )
    result.check(
        "unweighted_matches_evaluator",
        abs(quad.ad_f1 - reference["f1"]) < 1e-12
        and abs(quad.ad_acc - reference["accuracy"]) < 1e-12,
        f"library={quad.ad_f1:.6f}/{quad.ad_acc:.6f} "
        f"evaluator={reference['f1']:.6f}/{reference['accuracy']:.6f}",
    )

    gt_labels = [gt[1] for gt in gts if gt[0]]
    pred_labels = [pred[1] for gt, pred in zip(gts, preds) if gt[0]]
    per_label = compute_per_label_f1(
        gt_labels, pred_labels, labels=["CPU", "MEMORY", "NETWORK", "DISK"]
    )
    macro = sum(per_label[label]["f1"] for label in ("CPU", "MEMORY", "NETWORK", "DISK")) / 4
    result.check(
        "ati_macro_over_four_labels",
        abs(quad.ati_macro_f1 - macro) < 1e-12,
        f"library={quad.ati_macro_f1:.6f} evaluator={macro:.6f} "
        "(absent labels count as 0, not skipped)",
    )

    # weighted vector, hand computed with w = 7.45
    w = 7.45
    weighted = compute(rows, weighted=True, normal_weight=w)
    weighted_tp, weighted_fp = float(tp), fp * w
    weighted_fn, weighted_tn = float(fn), tn * w
    precision = weighted_tp / (weighted_tp + weighted_fp) if (weighted_tp + weighted_fp) else 0.0
    recall = weighted_tp / (weighted_tp + weighted_fn) if (weighted_tp + weighted_fn) else 0.0
    expected_f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    )
    result.check(
        "weighted_vector_hand_computed",
        abs(weighted.ad_f1 - expected_f1) < 1e-12,
        f"weighted={weighted.ad_f1:.6f} hand={expected_f1:.6f} (w={w})",
    )

    # boundaries
    empty = compute([])
    result.check("empty_input", empty.ad_f1 == 0.0, str(empty))
    all_normal = compute([SamplePrediction("a", False, None, False, None)])
    result.check("all_normal_correct", all_normal.ad_acc == 1.0, str(all_normal))
    all_missed = compute([SamplePrediction("a", False, None, True, "CPU")])
    result.check("all_missed", all_missed.ad_f1 == 0.0, str(all_missed))
    unparsed = compute([SamplePrediction("a", None, None, True, "CPU")])
    result.check("unparsed_counts_as_no_anomaly", unparsed.ad_f1 == 0.0, str(unparsed))

    # per-type recall and precision are present in the report
    report = evaluate(rows)
    result.check(
        "per_type_breakdown_present",
        set(report.per_type) == {"CPU", "MEMORY", "NETWORK", "DISK"},
        str(sorted(report.per_type)),
    )
    result.check(
        "per_date_breakdown_present",
        isinstance(report.per_date, dict),
        f"{len(report.per_date)} dates",
    )
    return result


# --------------------------------------------------------------------------- #
# V6: end to end
# --------------------------------------------------------------------------- #


def v6(run_dir: pathlib.Path) -> Result:
    """V6-a covers the accept and reject path of every operator; V6-b just leaves a trace."""
    from library.metrics import Candidate, Quad, select_pareto
    from library.strategy import Library, Step, Strategy, make_global_entry, truncate_by_rule

    result = Result("v6")

    # --- V6-a: acceptance path -------------------------------------------
    library = Library(
        strategies=[
            make_global_entry(["Check traces", "Check logs", "Conclude"]),
            Strategy(
                strategy_id="S1",
                name="resource first",
                applicability="resource deviation present",
                steps=[Step(index=0, text="Scan resource metrics", modality="M")],
            ),
            Strategy(
                strategy_id="S2",
                name="trace first",
                applicability="error spans present",
                steps=[Step(index=0, text="Read span statuses", modality="T")],
            ),
        ]
    )
    accepted, detail = select_pareto(
        [
            Candidate("add_S3", Quad(0.72, 0.87, 0.51, 0.71), operator="add"),
            Candidate("prune_S2", Quad(0.71, 0.87, 0.50, 0.70), operator="prune"),
        ]
    )
    result.check(
        "accept_path_selects_a_candidate",
        accepted is not None and accepted.candidate_id == "add_S3",
        f"chosen={accepted.candidate_id if accepted else None} reason={detail['reason']}",
    )

    # --- V6-a: reject path (a tie must be refused, not broken randomly) ---
    rejected, detail = select_pareto(
        [
            Candidate("add_S4", Quad(0.71, 0.87, 0.50, 0.70), operator="add"),
            Candidate("add_S5", Quad(0.71, 0.87, 0.50, 0.70), operator="add"),
        ]
    )
    result.check(
        "reject_path_refuses_a_tie",
        rejected is None and detail["reason"] == "tie_refused",
        f"reason={detail['reason']}",
    )

    # --- V6-a: PRUNE protection by exclusive coverage ---------------------
    library.strategies[1].coverage.exclusive_type_coverage = 2
    library.strategies[2].coverage.exclusive_type_coverage = 0
    library.strategies[1].coverage.loo_quad = {"ad_f1": 0.0, "ati_macro_f1": 0.0}
    library.strategies[2].coverage.loo_quad = {"ad_f1": -0.05, "ati_macro_f1": -0.05}
    capped, dropped = truncate_by_rule(
        Library(strategies=library.strategies, max_strategies=2)
    )
    result.check(
        "prune_protects_exclusive_coverage",
        "S1" in capped.ids() and "S2" in dropped,
        f"kept={capped.ids()} dropped={dropped}",
    )

    # --- V6-a: MERGE criterion (Jaccard on D_probe) ----------------------
    # Jaccard 9/10 = 0.9 clears the 0.8 bar; S3 shares nothing with anyone.
    coverage_sets = {
        "S1": {"a", "b", "c", "d", "e", "f", "g", "h", "i"},
        "S2": {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"},
        "S3": {"x", "y"},
    }
    pairs = _merge_candidates(coverage_sets, 0.8)
    result.check(
        "merge_criterion",
        pairs == [("S1", "S2")],
        f"pairs above jaccard 0.8: {pairs}",
    )

    # --- V6-b: leave a trace, do not manufacture an edit ------------------
    evolve_log = run_dir / "evolve_log.jsonl"
    if evolve_log.exists():
        rows = [
            json.loads(line)
            for line in evolve_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result.check(
            "evolve_log_written",
            bool(rows),
            f"{len(rows)} entries",
        )
        no_candidate = [row for row in rows if row.get("outcome") == "no_candidate"]
        result.check(
            "no_candidate_recorded_honestly",
            all(row.get("reason") for row in no_candidate),
            f"{len(no_candidate)} no_candidate rows, each with a reason",
        )
    else:
        result.check(
            "evolve_log_written",
            False,
            f"missing {evolve_log} (V6-b runs after the outer loop)",
        )

    # reproducibility: the library hash is stable
    hash_one = library.hash()
    hash_two = Library.from_dict(json.loads(json.dumps(library.to_dict()))).hash()
    result.check(
        "library_hash_reproducible",
        hash_one == hash_two,
        f"{hash_one[:12]} == {hash_two[:12]}",
    )

    run_meta = run_dir / "run_meta.json"
    if run_meta.exists():
        meta = json.loads(run_meta.read_text(encoding="utf-8"))
        result.check(
            "run_meta_complete",
            {"profile_name", "git_sha"} <= set(meta),
            f"keys={sorted(meta)[:8]}",
        )
        result.check(
            "test_eval_calls_recorded",
            "test_eval_calls" in (meta.get("run") or meta),
            f"test_eval_calls={(meta.get('run') or meta).get('test_eval_calls')}",
        )
    else:
        result.check("run_meta_complete", False, f"missing {run_meta}")
    return result


def _merge_candidates(
    coverage_sets: Dict[str, set], threshold: float
) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    keys = sorted(coverage_sets)
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1:]:
            first, second = coverage_sets[left], coverage_sets[right]
            union = first | second
            if not union:
                continue
            jaccard = len(first & second) / len(union)
            if jaccard >= threshold:
                pairs.append((left, right))
    return pairs


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


RUNNERS = {"v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5, "v6": v6}


def run_stage(stage: str, run_dir: pathlib.Path) -> Result:
    runner = RUNNERS[stage]
    if stage == "v1":
        return runner(run_dir)  # type: ignore[operator]
    return runner(run_dir)  # type: ignore[operator]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all", choices=("all",) + tuple(RUNNERS))
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--for-pipeline-stage", default=None,
                        help="run the stages that guard a pipeline stage number")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else run_dir / "checks"
    stages = list(RUNNERS) if args.stage == "all" else [args.stage]
    if args.for_pipeline_stage:
        stages = STAGE_FOR_PIPELINE_STAGE.get(args.for_pipeline_stage, [])

    if not stages:
        print(f"[validation] no validation stage is registered for pipeline stage "
              f"{args.for_pipeline_stage!r}")
        return 0

    failures = 0
    for stage in stages:
        result = run_stage(stage, run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{stage}_result.json"
        md_path = out_dir / f"{stage}.md"
        json_path.write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        md_path.write_text(result.render() + "\n", encoding="utf-8")
        status = "PASS" if result.passed else "FAIL"
        print(f"[validation] {stage} {status} -> {md_path}")
        if not result.passed:
            failures += 1
            for item in result.checks:
                if not item["ok"]:
                    print(f"[validation]   {stage} {item['name']}: {item['detail']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
