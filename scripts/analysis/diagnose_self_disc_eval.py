#!/usr/bin/env python
"""Diagnose a Self-Discovery evaluation run (CPU only, no GPU, no LLM).

Consumes `generated_answer.json` written by evaluation/evaluate_qwen_models.py and
answers: "why are anomalies / anomaly types not identified?" in three layers.

    python scripts/analysis/diagnose_self_disc_eval.py --run results/zero-shot/<exp>
    python scripts/analysis/diagnose_self_disc_eval.py --run temp --out analysis/aiops2022_self_disc

Layers
------
L2 format        : <class>/<type> missing, thinking truncated
L1 prediction    : detection / type confusion matrix, per slice
L0 evidence      : is the signal even present in what the model was shown?

Two facts this script exists to expose, both of which silently invalidate a
naive read of result.json:

  * The test split is pos1_neg6, so only ~14% of rows are positive and each type
    has ~28 rows. Any per-type number has a huge confidence interval.
  * Negatives may come from a different set of DAYS than the positives (the
    sampler round-robins by date x topology, so a day with many negative traces
    donates all the negatives). A per-day breakdown reveals whether precision was
    measured on the same distribution as recall.

Evidence-layer features (all computed from the prompt text alone):
    metric_peak_z  : |value - median(prior minutes)| / stdev(prior minutes), using
                     the minute that the window start falls in (not the last point,
                     which is the +lookahead minute)
    trace_peak_ms  : max span duration; trace_bad_status : non-2xx/0/Ok spans
    log_hits       : keyword hits for the direct signals of each anomaly type

Outputs (under --out):
    error_cases.jsonl   one row per sample, all derived features
    summary.md          human-readable report
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# --- parser: keep byte-identical to evaluation/evaluate_qwen_models.py ---------
FINAL_CLASS_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?\s*2\.\s*"
    r"(?:\*\*)?\s*Anomaly\s+Detection\s*:?\s*(?:\*\*)?"
    r".*?<class>\s*([AB])\.",
    flags=re.IGNORECASE | re.DOTALL,
)
FINAL_TYPE_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?\s*3\.\s*"
    r"(?:\*\*)?\s*Anomaly\s+Type\s+Identification\s*:?\s*(?:\*\*)?"
    r".*?<type>\s*([^<>\n]+?)\s*</type>",
    flags=re.IGNORECASE | re.DOTALL,
)

# Metric names that carry a *direct* signature of each anomaly type.
# Matched against the `metric_name=` field, case-insensitive, full-string where ^$ is used.
DIRECT_SIGNAL_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "CPU": (r"^pct_usage$", r"container_cpu_usage", r"^system\.load\.1$"),
    "MEMORY": (
        r"^usage_MB$",
        r"^working_set_MB$",
        r"^max_usage_MB$",
        r"^system\.mem\.pct_usage$",
    ),
    "DISK": (
        r"^util$",
        r"^await$",
        r"^w_await$",
        r"^avg_q_sz$",
        r"^iowait$",
        r"^system\.disk\.pct_usage$",
    ),
    "NETWORK": (
        r"retrans_segs",
        r"^receive_MB$",
        r"^transmit_MB$",
        r"^bytes_rcvd$",
        r"^bytes_sent$",
    ),
    # POD_FAILURE has no direct metric: it shows up as an activity collapse or a
    # restart/termination log line. We therefore score it with the lifecycle logs.
    "POD_FAILURE": (r"container_cpu_usage", r"^working_set_MB$"),
}
LIFECYCLE_LOG_KEYWORDS = (
    "terminat",
    "killed",
    "evicted",
    "restart",
    "exit code",
    "exit status",
    "sigkill",
    "sigterm",
    "oomkill",
    "crash",
    "panic",
    "fatal",
    "shutdown",
    "starting",
)
WINDOW_START_PATTERN = re.compile(r"- start: (\d{4}-\d\d-\d\d) (\d\d):(\d\d):")
METRICS_BLOCK_PATTERN = re.compile(r"Metrics:\n(.*?)\n\nLogs:", re.DOTALL)
LOGS_BLOCK_PATTERN = re.compile(r"\nLogs:\n(.*?)<\|im_end\|>", re.DOTALL)
TIMESTAMP_LIST_PATTERN = re.compile(r"timestamps=[^\[]+\[([^\]]+)\]")
ENTITY_PATTERN = re.compile(r"(?:pod_name|node_name|service_name)=([^,\s]+)")
NAMED_SERIES_PATTERN = re.compile(r"(M\d+)\s+([^:\[]+?):\s*\[([-\d.,eE\s]+)\]")
SINGLE_SERIES_PATTERN = re.compile(
    r"\[(M\d+)\][^\n]*metric_name=([^,]+),[^\n]*values=\[([-\d.,eE\s]+)\]"
)
SPAN_DURATION_PATTERN = re.compile(r"duration_ms=([\d.]+)")
SPAN_STATUS_PATTERN = re.compile(r"status_code=([^,\s]+)")
CITED_METRIC_PATTERN = re.compile(r"\bM\d+\b")
CITED_LOG_PATTERN = re.compile(r"\bL\d+\b")

# This script is read-only and may read the test split for historical comparison. Every
# artifact it writes carries this marker, and nothing in library/ models/ evaluation/ may
# import it or consume its output for a gate, a threshold or a selection decision.
diagnostic_only = True

# A robust z-score above this cannot plausibly be ordinary workload jitter.
HIGH_SIGNAL_Z = 50.0


def strip_think(text: Any) -> str:
    """Same rule as evaluation.normalize_reasoning_output."""
    value = str(text or "")
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[-1]
    return value.strip()


def parse_prediction(raw_response: str) -> Tuple[Optional[bool], Optional[str], Dict[str, Any]]:
    body = strip_think(raw_response)
    class_match = FINAL_CLASS_PATTERN.search(body)
    type_match = FINAL_TYPE_PATTERN.search(body)
    predicted_has_anomaly = (
        class_match.group(1).upper() == "A" if class_match else None
    )
    predicted_type: Optional[str] = None
    if type_match:
        value = type_match.group(1).strip().rstrip(".").strip().upper()
        predicted_type = "None" if value in ("", "NONE") else value
    diagnostics = {
        "format_missing_class": class_match is None,
        "format_missing_type": type_match is None,
        "think_unclosed": (
            "<think>" in body.lower() or "</think>" not in str(raw_response).lower()
        ),
        "body_chars": len(body),
    }
    return predicted_has_anomaly, predicted_type, diagnostics


def window_start_minute(prompt: str) -> Optional[int]:
    match = WINDOW_START_PATTERN.search(prompt)
    if not match:
        return None
    return int(match.group(2)) * 60 + int(match.group(3))


def window_date(prompt: str) -> str:
    match = WINDOW_START_PATTERN.search(prompt)
    return match.group(1) if match else "unknown"


def parse_metric_series(prompt: str) -> List[Dict[str, Any]]:
    """Extract every (metric_id, name, entity, values) from the Metrics block."""
    block_match = METRICS_BLOCK_PATTERN.search(prompt)
    if not block_match:
        return []
    series: List[Dict[str, Any]] = []
    for line in block_match.group(1).split("\n"):
        if "values" not in line:
            continue
        entity_match = ENTITY_PATTERN.search(line.split("metric_name=")[0])
        entity = entity_match.group(1) if entity_match else ""
        for match in NAMED_SERIES_PATTERN.finditer(line):
            values = [float(x) for x in match.group(3).split(",") if x.strip()]
            if len(values) >= 3:
                series.append(
                    {
                        "metric_id": match.group(1),
                        "name": match.group(2).strip(),
                        "entity": entity,
                        "values": values,
                    }
                )
        single = SINGLE_SERIES_PATTERN.match(line)
        if single:
            values = [float(x) for x in single.group(3).split(",") if x.strip()]
            if len(values) >= 3:
                series.append(
                    {
                        "metric_id": single.group(1),
                        "name": single.group(2).strip(),
                        "entity": entity,
                        "values": values,
                    }
                )
    return series


def window_minute_index(prompt: str, series: Dict[str, Any]) -> Optional[int]:
    """Index of the window's own minute inside a series.

    The metric block is rendered with 3 lookback + window + 1 lookahead minute,
    so evaluating the *last* point measures the minute AFTER the window. Reading
    the window's own point is what the label refers to.
    """
    start = window_start_minute(prompt)
    ts_match = TIMESTAMP_LIST_PATTERN.search(prompt)
    if start is None or not ts_match:
        return None
    tokens = [token.strip() for token in ts_match.group(1).split(",")]
    for index, token in enumerate(tokens):
        if ":" not in token:
            continue
        hour, minute = token.split(":")[:2]
        try:
            if int(hour) * 60 + int(minute) == start:
                return index
        except ValueError:
            continue
    return None


def peak_zscore(values: Sequence[float], index: Optional[int]) -> float:
    """Robust deviation of values[index] from the preceding points."""
    if index is None or index < 1 or index >= len(values):
        return 0.0
    baseline = list(values[:index])
    if len(baseline) < 2:
        return 0.0
    median = statistics.median(baseline)
    stdev = statistics.pstdev(baseline)
    if stdev <= 1e-12:
        return 0.0
    return abs(values[index] - median) / stdev


def peak_relative_change(values: Sequence[float], index: Optional[int]) -> float:
    """Relative move of values[index] against the median of the preceding points.

    Needed alongside the z-score: when the baseline is flat and small, the stdev is
    ~0 and the z-score collapses to 0 even for a real jump. Memory headroom is the
    typical victim (a 10 MB pool growing to 60 MB is invisible to a z-score but
    obvious as a relative change).
    """
    if index is None or index < 1 or index >= len(values):
        return 0.0
    baseline = list(values[:index])
    if len(baseline) < 2:
        return 0.0
    median = abs(statistics.median(baseline))
    if median <= 1e-9:
        return 0.0
    return abs(values[index] - statistics.median(baseline)) / median


def series_peak(
    series: Sequence[Dict[str, Any]],
    patterns: Iterable[str],
    index_by_series: Dict[int, Optional[int]],
) -> Tuple[float, float]:
    """Best (z-score, relative change) among series matching any pattern."""
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    best_z = best_rel = 0.0
    for item in series:
        if not any(pattern.search(item["name"]) for pattern in compiled):
            continue
        index = index_by_series[id(item)]
        best_z = max(best_z, peak_zscore(item["values"], index))
        best_rel = max(best_rel, peak_relative_change(item["values"], index))
    return best_z, best_rel


def direct_signal_strength(prompt: str, anomaly_type: Optional[str]) -> float:
    patterns = DIRECT_SIGNAL_PATTERNS.get(anomaly_type or "")
    if not patterns:
        patterns = tuple(p for group in DIRECT_SIGNAL_PATTERNS.values() for p in group)
    compiled = [re.compile(p, re.IGNORECASE) for p in patterns]
    best = 0.0
    for series in parse_metric_series(prompt):
        if not any(p.search(series["name"]) for p in compiled):
            continue
        best = max(best, peak_zscore(series["values"], window_minute_index(prompt, series)))
    return best


def all_type_signals(prompt: str) -> Dict[str, Dict[str, float]]:
    """Signal strength for every anomaly type, so negatives can be scored the same way.

    Scoring negatives with a single pooled pattern set inflates their baseline and
    makes every per-type AUC look worse than it is. Always compare like with like.

    Returns `{type: {"z": ..., "rel": ...}}`.
    """
    series = parse_metric_series(prompt)
    index_by_series = {id(item): window_minute_index(prompt, item) for item in series}
    signals: Dict[str, Dict[str, float]] = {}
    for anomaly_type, patterns in DIRECT_SIGNAL_PATTERNS.items():
        z_score, relative = series_peak(series, patterns, index_by_series)
        signals[anomaly_type] = {"z": round(z_score, 3), "rel": round(relative, 4)}
    return signals


def trace_features(prompt: str) -> Dict[str, float]:
    durations = [float(x) for x in SPAN_DURATION_PATTERN.findall(prompt)]
    statuses = SPAN_STATUS_PATTERN.findall(prompt)
    bad = [s for s in statuses if s not in ("0", "200", "Ok", "OK", "None")]
    return {
        "trace_spans": float(len(durations)),
        "trace_peak_ms": max(durations) if durations else 0.0,
        "trace_bad_status": float(len(bad)),
        "trace_bad_status_ratio": (len(bad) / len(statuses)) if statuses else 0.0,
    }


def evidence_features(prompt: str) -> Dict[str, Any]:
    logs_match = LOGS_BLOCK_PATTERN.search(prompt)
    logs = logs_match.group(1).lower() if logs_match else ""
    features: Dict[str, Any] = {
        "n_metrics": len(parse_metric_series(prompt)),
        "n_logs": len(re.findall(r"\[L\d+\]", prompt)),
        "prompt_chars": len(prompt),
        "log_lifecycle_hits": sum(logs.count(k) for k in LIFECYCLE_LOG_KEYWORDS),
        "logs_is_none": logs.strip() == "none",
        "traces_is_none": "Traces:\nNone" in prompt,
    }
    features.update(trace_features(prompt))
    return features


def citation_features(raw_response: str, prompt: str) -> Dict[str, Any]:
    """Did the model cite metric/log IDs that actually exist in the prompt?"""
    body = strip_think(raw_response)
    cited_metrics = set(CITED_METRIC_PATTERN.findall(body))
    cited_logs = set(CITED_LOG_PATTERN.findall(body))
    existing_metrics = set(re.findall(r"\bM\d+\b", prompt))
    existing_logs = set(re.findall(r"\bL\d+\b", prompt))
    return {
        "cited_metrics": len(cited_metrics),
        "cited_logs": len(cited_logs),
        "hallucinated_metrics": len(cited_metrics - existing_metrics),
        "hallucinated_logs": len(cited_logs - existing_logs),
        "citation_grounding": (
            len((cited_metrics & existing_metrics) | (cited_logs & existing_logs))
            / max(1, len(cited_metrics | cited_logs))
        ),
    }


def auc(positives: Sequence[float], negatives: Sequence[float]) -> Optional[float]:
    if not positives or not negatives:
        return None
    wins = sum(
        (1.0 if p > n else 0.5 if p == n else 0.0)
        for p in positives
        for n in negatives
    )
    return wins / (len(positives) * len(negatives))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    phat = successes / total
    denominator = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5)
    return (
        max(0.0, (centre - margin) / denominator),
        min(1.0, (centre + margin) / denominator),
    )


def load_answers(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open("rt", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"expected a JSON array in {path}")
    return records


def build_cases(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for record in records:
        label = record.get("label") or {}
        has_anomaly = bool(label.get("has_anomaly"))
        gt_type = label.get("anomaly_type")
        raw = str(record.get("raw_response") or record.get("response") or "")
        prompt = str(record.get("question_text") or "")
        predicted_has_anomaly, predicted_type, format_diag = parse_prediction(raw)

        if predicted_has_anomaly is None:
            detection = "unparsed"
        elif has_anomaly and predicted_has_anomaly:
            detection = "TP"
        elif has_anomaly:
            detection = "FN"
        elif predicted_has_anomaly:
            detection = "FP"
        else:
            detection = "TN"

        # The official metric counts MISSES as type errors: it takes all
        # has_anomaly rows as the denominator (result.json's anomaly_type_accuracy
        # is type_correct / n_positive, e.g. 83/143 = 0.5804). Keep that rule so the
        # numbers here reconcile with result.json.
        type_correct: Optional[bool] = None
        if has_anomaly:
            type_correct = bool(
                predicted_has_anomaly
                and predicted_type is not None
                and predicted_type == str(gt_type or "").upper()
            )

        case = {
            "idx": record.get("idx"),
            "date": window_date(prompt),
            "gt_has_anomaly": has_anomaly,
            "gt_type": gt_type,
            "gt_failure_type": label.get("failure_type"),
            "pred_has_anomaly": predicted_has_anomaly,
            "pred_type": predicted_type,
            "detection": detection,
            "type_correct": type_correct,
            "num_tokens": record.get("num_tokens"),
            "attempt_count": record.get("attempt_count"),
        }
        case.update(format_diag)
        case.update(citation_features(raw, prompt))
        case.update(evidence_features(prompt))
        # Signal strength per type; the diagnosis compares type T's own column across
        # positives and negatives so the two sides are scored identically.
        signals = all_type_signals(prompt)
        case["signals"] = signals
        gt_key = str(gt_type or "")
        case["signal_gt_type"] = signals.get(gt_key, {}).get("z", 0.0)
        case["rel_gt_type"] = signals.get(gt_key, {}).get("rel", 0.0)
        case["signal_max"] = max((v["z"] for v in signals.values()), default=0.0)
        case["rel_max"] = max((v["rel"] for v in signals.values()), default=0.0)
        case["signal_max_type"] = (
            max(signals, key=lambda name: signals[name]["z"]) if signals else None
        )
        cases.append(case)
    return cases


def detection_confusion(cases: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = Counter(case["detection"] for case in cases)
    return {
        "tp": counts.get("TP", 0),
        "fp": counts.get("FP", 0),
        "fn": counts.get("FN", 0),
        "tn": counts.get("TN", 0),
        "unparsed": counts.get("unparsed", 0),
    }


def format_confusion(cases: Sequence[Dict[str, Any]]) -> List[str]:
    gt_types = sorted({str(c["gt_type"]) for c in cases if c["gt_has_anomaly"]})
    pred_types = sorted(
        {str(c["pred_type"]) for c in cases if c["pred_has_anomaly"] and c["pred_type"]}
    )
    corner = "gt \\ pred"
    header = f"{corner:>14s}" + "".join(f"{p[:12]:>14s}" for p in pred_types) + f'{"none/B":>10s}'
    lines = [header]
    for gt in gt_types:
        row_counts: Counter = Counter()
        for case in cases:
            if not case["gt_has_anomaly"] or str(case["gt_type"]) != gt:
                continue
            if case["pred_has_anomaly"]:
                row_counts[str(case["pred_type"] or "?")] += 1
            else:
                row_counts["none/B"] += 1
        lines.append(
            f"{gt[:14]:>14s}"
            + "".join(f"{row_counts.get(p, 0):>14d}" for p in pred_types)
            + f'{row_counts.get("none/B", 0):>10d}'
        )
    return lines


def slice_report(cases: Sequence[Dict[str, Any]], key: str) -> List[str]:
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for case in cases:
        buckets[str(case.get(key))].append(case)
    lines = [f'{"value":>12s} {"n":>5s} {"pos":>4s} {"TP":>4s} {"FP":>4s} {"FN":>3s} {"R":>7s} {"type_acc":>16s}']
    for value in sorted(buckets):
        rows = buckets[value]
        positives = [r for r in rows if r["gt_has_anomaly"]]
        tp = sum(1 for r in rows if r["detection"] == "TP")
        fp = sum(1 for r in rows if r["detection"] == "FP")
        fn = sum(1 for r in rows if r["detection"] == "FN")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        typed = [r for r in positives if r["type_correct"] is not None]
        correct = sum(1 for r in typed if r["type_correct"])
        low, high = wilson_interval(correct, len(typed))
        type_text = (
            f"{correct}/{len(typed)} [{low:.0%},{high:.0%}]" if typed else "n/a"
        )
        lines.append(
            f"{value[:12]:>12s} {len(rows):5d} {len(positives):4d} {tp:4d} {fp:4d} {fn:3d} "
            f"{recall:7.3f} {type_text:>16s}"
        )
    return lines


def auc_table(cases: Sequence[Dict[str, Any]]) -> List[str]:
    anomaly_types = sorted({str(c["gt_type"]) for c in cases if c["gt_has_anomaly"]})
    lines = [
        f'{"type":>12s} {"n_pos":>6s} {"AUC_z":>7s} {"AUC_rel":>8s} '
        f'{"z_pos":>8s} {"z_neg":>8s} {"rel_pos":>8s} {"rel_neg":>8s} {"argmax_z":>9s}'
    ]
    for anomaly_type in anomaly_types:
        def column(field: str, selector) -> List[float]:
            return [
                float(c["signals"].get(anomaly_type, {}).get(field, 0.0))
                for c in cases
                if selector(c)
            ]

        is_type = lambda c: c["gt_has_anomaly"] and str(c["gt_type"]) == anomaly_type
        positives_z = column("z", is_type)
        negatives_z = column("z", lambda c: not c["gt_has_anomaly"])
        positives_rel = column("rel", is_type)
        negatives_rel = column("rel", lambda c: not c["gt_has_anomaly"])
        auc_z = auc(positives_z, negatives_z)
        auc_rel = auc(positives_rel, negatives_rel)
        argmax = sum(
            1 for c in cases if is_type(c) and c["signal_max_type"] == anomaly_type
        )
        lines.append(
            f"{anomaly_type[:12]:>12s} {len(positives_z):6d} "
            f"{(f'{auc_z:.3f}' if auc_z is not None else 'n/a'):>7s} "
            f"{(f'{auc_rel:.3f}' if auc_rel is not None else 'n/a'):>8s} "
            f"{statistics.median(positives_z) if positives_z else 0:8.1f} "
            f"{statistics.median(negatives_z) if negatives_z else 0:8.1f} "
            f"{statistics.median(positives_rel) if positives_rel else 0:8.3f} "
            f"{statistics.median(negatives_rel) if negatives_rel else 0:8.3f} "
            f"{f'{argmax}/{len(positives_z)}':>9s}"
        )
    return lines


def build_summary(cases: Sequence[Dict[str, Any]], out_dir: pathlib.Path) -> str:
    confusion = detection_confusion(cases)
    tp, fp, fn, tn = confusion["tp"], confusion["fp"], confusion["fn"], confusion["tn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    typed = [c for c in cases if c["type_correct"] is not None]
    type_correct = sum(1 for c in typed if c["type_correct"])
    type_low, type_high = wilson_interval(type_correct, len(typed))

    lines: List[str] = []
    add = lines.append
    add("# Self-Discovery evaluation diagnosis")
    add("")
    add(f"- samples: {len(cases)}")
    add(f"- positives: {tp + fn} (each type ~{(tp + fn) // 5})")
    add(f"- detection: TP={tp} FP={fp} FN={fn} TN={tn} -> P={precision:.4f} R={recall:.4f} F1={f1:.4f}")
    add(
        f"- type accuracy: {type_correct}/{len(typed)} = "
        f"{type_correct / len(typed) if typed else 0:.4f} "
        f"(95% CI {type_low:.3f}-{type_high:.3f})"
    )
    add(f"- format failures: {confusion['unparsed']}")
    add("")

    add("## 1. L2 format layer")
    add("")
    missing_class = sum(1 for c in cases if c["format_missing_class"])
    missing_type = sum(1 for c in cases if c["format_missing_type"])
    tokens = [int(c["num_tokens"] or 0) for c in cases]
    add(f"- rows without `<class>`: {missing_class}")
    add(f"- rows without `<type>`: {missing_type}")
    add(f"- attempts > 1: {sum(1 for c in cases if (c['attempt_count'] or 1) > 1)}")
    add(
        f"- output tokens: min={min(tokens) if tokens else 0} "
        f"median={statistics.median(tokens) if tokens else 0:.0f} "
        f"max={max(tokens) if tokens else 0}"
    )
    add("")

    add("## 2. L1 prediction layer")
    add("")
    add("### detection by date")
    add("")
    lines.extend("    " + line for line in slice_report(cases, "date"))
    add("")
    add("### detection by ground-truth type")
    add("")
    lines.extend("    " + line for line in slice_report(cases, "gt_type"))
    add("")
    add("### type confusion")
    add("")
    lines.extend("    " + line for line in format_confusion(cases))
    add("")
    fn_by_type = Counter(str(c["gt_type"]) for c in cases if c["detection"] == "FN")
    fp_by_type = Counter(str(c["pred_type"]) for c in cases if c["detection"] == "FP")
    add(f"- misses (FN) by gt type: {dict(fn_by_type)}")
    add(f"- false alarms (FP) by predicted type: {dict(fp_by_type)}")
    add("")

    add("## 3. L0 evidence layer")
    add("")
    add(
        "`signal` = robust z-score of the window's own minute against the 3 preceding "
        "minutes, on the direct metric of the type. Type T is always scored with T's own "
        "pattern set, on positives and negatives alike. If AUC is low the evidence does "
        "not separate the class, so no prompt/SFT change can fix it."
    )
    add("")
    lines.extend("    " + line for line in auc_table(cases))
    add("")
    high_signal_negatives = [
        c
        for c in cases
        if not c["gt_has_anomaly"] and float(c["signal_max"]) > HIGH_SIGNAL_Z
    ]
    add(
        f"- negatives with any type's signal > {HIGH_SIGNAL_Z:g} z: {len(high_signal_negatives)} "
        f"({len(high_signal_negatives) / max(1, tn + fp):.1%} of negatives) "
        "-> contaminated negative, or a real anomaly labelled normal"
    )
    if high_signal_negatives:
        by_type = Counter(c["signal_max_type"] for c in high_signal_negatives)
        add(f"  - by strongest type: {dict(by_type)}")
        flagged = sum(1 for c in cases if not c["gt_has_anomaly"] and c["detection"] == "FP")
        overlap = sum(
            1
            for c in cases
            if not c["gt_has_anomaly"]
            and c["detection"] == "FP"
            and float(c["signal_max"]) > HIGH_SIGNAL_Z
        )
        add(
            f"  - of the {flagged} false alarms, {overlap} have signal > {HIGH_SIGNAL_Z:g} z "
            f"({overlap / max(1, flagged):.0%}); the remaining {flagged - overlap} fired on "
            "weak evidence, which is a threshold/prior problem rather than an evidence problem"
        )
    pod_cases = [c for c in cases if str(c["gt_type"]) == "POD_FAILURE"]
    pod_with_logs = sum(1 for c in pod_cases if c["log_lifecycle_hits"] > 0)
    add(
        f"- POD_FAILURE rows with a lifecycle log signal: {pod_with_logs}/{len(pod_cases)} "
        "-> without it the type is unidentifiable from the shown evidence"
    )
    hallucinated = sum(1 for c in cases if c["hallucinated_metrics"] > 0)
    add(
        f"- rows citing a non-existent metric ID: {hallucinated} "
        f"(median grounding {statistics.median([c['citation_grounding'] for c in cases]):.2f})"
    )
    add("")

    add("## 4. What to fix first")
    add("")
    weakest = min(
        (
            (
                anomaly_type,
                auc(
                    [
                        float(c["signals"].get(anomaly_type, {}).get("rel", 0.0))
                        for c in cases
                        if c["gt_has_anomaly"] and str(c["gt_type"]) == anomaly_type
                    ],
                    [
                        float(c["signals"].get(anomaly_type, {}).get("rel", 0.0))
                        for c in cases
                        if not c["gt_has_anomaly"]
                    ],
                ),
            )
            for anomaly_type in {str(c["gt_type"]) for c in cases if c["gt_has_anomaly"]}
        ),
        key=lambda pair: (pair[1] if pair[1] is not None else 1.0),
    )
    if weakest[1] is not None and weakest[1] < 0.65:
        add(
            f"- **{weakest[0]}** has evidence AUC {weakest[1]:.3f} (relative-change column): the "
            "direct metric barely separates positives from negatives. Fix the evidence "
            "(metric selection / window alignment / negative filtering) before touching "
            "prompts or SFT."
        )
    if len(fp_by_type) > 0 and len({str(c['date']) for c in cases if not c['gt_has_anomaly']}) == 1:
        add(
            "- all negatives come from a single date: precision is measured on a different "
            "distribution than recall, so the F1 is not comparable across days. Balance the "
            "split by date before drawing conclusions."
        )
    if type_correct / max(1, len(typed)) < 0.7:
        add(
            f"- type accuracy {type_correct / len(typed):.1%} with only ~{len(typed) // 5} rows per "
            "type: differences under ~10 points between types are noise. Report the CI."
        )
    add("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="directory with generated_answer.json, or the file itself")
    parser.add_argument("--out", default=None, help="output directory (default: <run>/analysis)")
    parser.add_argument(
        "--exclude-types",
        default=None,
        help=(
            "comma separated ground-truth types to drop before scoring, e.g. "
            "POD_FAILURE. Use this to score an old 5-class run on the same sample "
            "subset as a new 4-class run, so the two numbers are comparable. "
            "Negatives are always kept."
        ),
    )
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    run = pathlib.Path(args.run)
    answers = run if run.is_file() else run / "generated_answer.json"
    if not answers.is_file():
        print(f"missing {answers}", file=sys.stderr)
        return 1
    out_dir = pathlib.Path(args.out) if args.out else (
        answers.parent if run.is_file() else run
    ) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_answers(answers)

    excluded = tuple(
        name.strip().upper()
        for name in (args.exclude_types or "").split(",")
        if name.strip()
    )
    if excluded:
        def has_excluded_label(record: Dict[str, Any]) -> bool:
            label = record.get("label") or {}
            return bool(label.get("has_anomaly")) and str(
                label.get("anomaly_type") or ""
            ).upper() in excluded

        removed = sum(1 for record in records if has_excluded_label(record))
        records = [record for record in records if not has_excluded_label(record)]
        print(
            f"[info] --exclude-types {', '.join(excluded)}: "
            f"dropped {removed} sample(s), scoring {len(records)}",
            file=sys.stderr,
        )

    cases = build_cases(records)

    with (out_dir / "error_cases.jsonl").open("wt", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")

    summary = build_summary(cases, out_dir)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nwrote {out_dir / 'error_cases.jsonl'}")
    print(f"wrote {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
