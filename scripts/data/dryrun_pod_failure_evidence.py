#!/usr/bin/env python
"""Dry-run: how much POD_FAILURE evidence survives an evidence-sufficiency filter?

Read-only. Writes nothing except an optional report. Safe to run on production data.

    # on the sampled split (fast, always available once stage 2 ran)
    python scripts/data/dryrun_pod_failure_evidence.py \
        --glob "temp/aiops2022_trace_evidence_sample_*.jsonl"

    # on the full evidence pool (the number that actually decides whether to filter)
    python scripts/data/dryrun_pod_failure_evidence.py \
        --glob "dataset/data/context_evidence/aiops2022/*.jsonl"

    # explicit files
    python scripts/data/dryrun_pod_failure_evidence.py \
        --files temp/a_train.jsonl temp/a_test.jsonl

Background
----------
AIOps2022 labels POD_FAILURE at pod granularity ("Kubernetes Container Process
Termination"), but 167 of the 200 POD_FAILURE windows in the sampled train split
carry a SERVICE-level affected_entity, and the shown metrics contain no
pod-scoped series for that service. A window like that has no evidence a model
could use to infer "the process stopped", so training on it teaches
    no visible CPU/MEM signal  ->  POD_FAILURE
which is exactly the confusion we measure (POD_FAILURE -> CPU 5, -> MEMORY 5).

This script counts, per anomaly type and per split:

    windows                  - rows with this label
    entity_in_metrics        - the affected entity appears as pod_name=/node_name=
                               somewhere in the rendered Metrics block
    has_direct_series        - a *direct* series for this type exists on that entity
                               (CPU: container_cpu_usage_seconds, etc.)
    has_signal               - that series actually moves at the window minute
                               (relative change > 1.5x or < 0.67x vs the median of
                               the preceding minutes)

`has_direct_series` is the filter criterion; `has_signal` is the stricter one that
also requires the signature to be present. Both are reported so you can choose.

Decision rule printed at the end:
    POD_FAILURE / other types with < MIN_WINDOWS has_direct_series windows on the
    training side cannot be learned; filtering only shrinks an already thin class,
    so the class should be dropped instead.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import pathlib
import re
import statistics
import sys
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# Below this many usable training windows a class cannot be learned by SFT.
MIN_WINDOWS = 100
# Below this many independent injections a per-type metric is not comparable.
MIN_INJECTIONS = 10
# A series "moves" when the window minute deviates from the baseline by this factor.
SIGNAL_UP = 1.5
SIGNAL_DOWN = 0.67

TIMESERIES_PLACEHOLDER = "<ts><ts/>"

# metric_name patterns that carry a direct signature of each type.
DIRECT_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "CPU": (r"container_cpu_usage", r"^pct_usage$", r"^system\.load\.1$"),
    "MEMORY": (r"^usage_MB$", r"^working_set_MB$", r"^max_usage_MB$", r"^system\.mem\.pct_usage$"),
    "DISK": (r"^util$", r"^await$", r"^w_await$", r"^avg_q_sz$", r"^iowait$", r"^system\.disk\.pct_usage$"),
    "NETWORK": (r"retrans_segs", r"^receive_MB$", r"^transmit_MB$", r"^bytes_rcvd$", r"^bytes_sent$"),
    "POD_FAILURE": (
        r"container_cpu_usage",
        r"^usage_MB$",
        r"^working_set_MB$",
        r"^receive_MB$",
        r"^transmit_MB$",
    ),
}

POD_NAME_PATTERN = re.compile(r"pod_name=([^,\s]+)")
NODE_NAME_PATTERN = re.compile(r"node_name=([^,\s]+)")
SERVICE_NAME_PATTERN = re.compile(r"service_name=([^,\s]+)")
METRIC_ID_PATTERN = re.compile(r"(M\d+)")
NAMED_SLOT_PATTERN = re.compile(r"(M\d+)\s+([^:]+?):\s*(?:<ts><ts/>|\[)")
SINGLE_SLOT_PATTERN = re.compile(r"^\[(M\d+)\]")
METRIC_NAME_BLOCK_PATTERN = re.compile(r"metric_name=(.*?),\s*(?:values|timestamps)")
INLINE_VALUES_PATTERN = re.compile(r"\[([-\d.,eE\s]+)\]")


def iter_records(paths: Iterable[pathlib.Path]) -> Iterator[Tuple[pathlib.Path, Dict[str, Any]]]:
    for path in paths:
        with path.open("rt", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    yield path, json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc


def metric_slots(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten the Metrics block into [{metric_id, name, entity, values}].

    The Metrics block uses `<ts><ts/>` placeholders and the numbers live in the
    parallel `timeseries` array, so slot order must be reconstructed exactly.
    Already-filled blocks (the evaluation prompt) are parsed inline as a fallback.
    """
    metrics_text = str(record.get("metrics") or "")
    timeseries = record.get("timeseries") or []
    placeholders = metric_name_has_placeholder = TIMESERIES_PLACEHOLDER in metrics_text

    slots: List[Dict[str, Any]] = []
    for line in metrics_text.split("\n"):
        if not line.strip() or "metric_name=" not in line:
            continue
        head = line.split("metric_name=")[0]
        pod = POD_NAME_PATTERN.search(head)
        node = NODE_NAME_PATTERN.search(head)
        service = SERVICE_NAME_PATTERN.search(head)
        entities = {
            "pod": pod.group(1) if pod else None,
            "node": node.group(1) if node else None,
            "service": service.group(1) if service else None,
        }
        # dispatch table: metric_id -> name
        names: Dict[str, str] = {}
        for match in NAMED_SLOT_PATTERN.finditer(line):
            names[match.group(1)] = match.group(2).strip()
        if not names:
            single = SINGLE_SLOT_PATTERN.match(line)
            block = METRIC_NAME_BLOCK_PATTERN.search(line)
            if single and block:
                names[single.group(1)] = block.group(1).strip()

        for metric_id, name in names.items():
            if placeholders:
                values: Optional[List[float]] = None
            else:
                # already materialized: the value array is the next [..] after the id
                tail = line.split(metric_id, 1)[-1]
                inline = INLINE_VALUES_PATTERN.search(tail)
                values = (
                    [float(x) for x in inline.group(1).split(",") if x.strip()]
                    if inline
                    else None
                )
            slots.append(
                {
                    "metric_id": metric_id,
                    "name": name,
                    "entities": entities,
                    "values": values,
                }
            )

    if placeholders:
        # assign numbers by slot order
        for index, slot in enumerate(slots):
            if index < len(timeseries):
                series = timeseries[index]
                if isinstance(series, (list, tuple)):
                    slot["values"] = [float(v) for v in series if v is not None]
    return slots


def entity_matches(slot: Dict[str, Any], entity: str, level: str) -> str:
    """How this metric slot relates to `entity`: "exact", "replica", or "" (unrelated).

    The distinction matters. A pod-level label names ONE pod, so only that pod's
    series is evidence. A service-level label names a service and the metrics carry
    every replica ("checkoutservice-0", "-1", "-2" ...), so matching a replica is a
    *guess* about which pod failed - with 15 replicas shown, the model cannot tell
    which one terminated.

    "exact"  - the slot's pod/node/service name equals the label entity
    "replica" - service-level label and the slot is one of its replicas
    """
    if not entity:
        return ""
    entities = slot.get("entities") or {}
    for value in entities.values():
        if value == entity:
            return "exact"
    if level == "service":
        pod = entities.get("pod") or ""
        if pod.startswith(entity + "-"):
            return "replica"
    return ""


def change_ratio(values: Sequence[float], window_index: int = 3) -> Optional[float]:
    """window-minute value divided by the median of the preceding minutes."""
    if window_index < 1 or window_index >= len(values):
        return None
    baseline = [v for v in values[:window_index] if v is not None]
    if len(baseline) < 2:
        return None
    median = statistics.median(baseline)
    current = values[window_index]
    if abs(median) <= 1e-12:
        # a move away from zero is a real change; report it as a large ratio
        return float("inf") if abs(current) > 1e-12 else 1.0
    return current / median


def evaluate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    label = record.get("label") or {}
    has_anomaly = bool(label.get("has_anomaly"))
    anomaly_type = str(label.get("anomaly_type") or "").upper() if has_anomaly else ""
    entity = str(label.get("affected_entity") or "")
    level = str(label.get("affected_entity_level") or "")

    result = {
        "has_anomaly": has_anomaly,
        "anomaly_type": anomaly_type or "NO_ANOMALY",
        "date": str(record.get("window_start") or "")[:10] or "unknown",
        "failure_type": label.get("failure_type"),
        "entity": entity,
        "level": level,
        "entity_in_metrics": False,
        # exact = the label's own pod/node has a series; replica = only a sibling
        # pod of the same service has one (the model cannot attribute the fault).
        "exact_direct_series": 0,
        "replica_direct_series": 0,
        "has_direct_series": False,
        "direct_ratios": [],
        "n_direct_series": 0,
        "n_slots": 0,
        "n_replicas": 0,
    }
    if not has_anomaly:
        return result

    slots = metric_slots(record)
    result["n_slots"] = len(slots)
    patterns = DIRECT_PATTERNS.get(anomaly_type)
    compiled = [re.compile(p, re.IGNORECASE) for p in (patterns or ())]

    replicas = set()
    for slot in slots:
        match = entity_matches(slot, entity, level)
        if not match:
            continue
        result["entity_in_metrics"] = True
        pod = (slot.get("entities") or {}).get("pod") or ""
        if match == "replica" and pod:
            replicas.add(pod)
        if not any(pattern.search(slot["name"]) for pattern in compiled):
            continue
        values = slot.get("values")
        if not values or len(values) < 4:
            continue
        ratio = change_ratio(values)
        if match == "exact":
            result["exact_direct_series"] += 1
        else:
            result["replica_direct_series"] += 1
        if ratio is not None:
            result["direct_ratios"].append(ratio)
    result["n_replicas"] = len(replicas)
    # Only an exact match is real evidence. A replica match is ambiguous by design.
    result["has_direct_series"] = result["exact_direct_series"] > 0
    return result


def has_signal(result: Dict[str, Any]) -> bool:
    for ratio in result["direct_ratios"]:
        if ratio > SIGNAL_UP or ratio < SIGNAL_DOWN:
            return True
    return False


def summarize(results: Sequence[Dict[str, Any]], split: str) -> List[str]:
    lines: List[str] = []
    add = lines.append
    add(f"### {split}")
    add("")
    by_type: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for result in results:
        if result["has_anomaly"]:
            by_type[result["anomaly_type"]].append(result)

    add("`exact` = the label's own pod/node has a direct series (real evidence).")
    add("`replica` = only a sibling pod of the same service does (ambiguous, not evidence).")
    add("")
    add("| type | windows | exact series | replica-only | has_signal | injections |")
    add("|---|---|---|---|---|---|")
    total_window = total_exact = total_replica = total_signal = 0
    total_injections = 0
    for anomaly_type in sorted(by_type):
        rows = by_type[anomaly_type]
        exact = sum(1 for r in rows if r["exact_direct_series"] > 0)
        replica_only = sum(
            1
            for r in rows
            if r["exact_direct_series"] == 0 and r["replica_direct_series"] > 0
        )
        signal = sum(1 for r in rows if r["has_direct_series"] and has_signal(r))
        injections = len({(r["date"], r["failure_type"], r["entity"]) for r in rows})
        total_window += len(rows)
        total_exact += exact
        total_replica += replica_only
        total_signal += signal
        total_injections += injections
        add(
            f"| {anomaly_type} | {len(rows)} | {exact} ({exact / len(rows):.0%}) "
            f"| {replica_only} | {signal} | {injections} |"
        )
    add(
        f"| **total** | **{total_window}** | **{total_exact}** | **{total_replica}** "
        f"| **{total_signal}** | **{total_injections}** |"
    )
    add("")
    return lines


def detail_pod_failure(results: Sequence[Dict[str, Any]]) -> List[str]:
    rows = [r for r in results if r["anomaly_type"] == "POD_FAILURE"]
    if not rows:
        return []
    lines: List[str] = []
    add = lines.append
    add("#### POD_FAILURE detail")
    add("")
    by_reason: collections.Counter = collections.Counter()
    for row in rows:
        if not row["entity_in_metrics"]:
            by_reason["entity absent from Metrics block"] += 1
        elif row["exact_direct_series"] == 0:
            by_reason[
                f"only replicas shown, label entity has no own series "
                f"(median {row['n_replicas']} replicas visible)"
            ] += 1
        elif not has_signal(row):
            by_reason["own series present but flat at window minute"] += 1
        else:
            by_reason["usable (own series with a move)"] += 1
    add("| outcome | windows |")
    add("|---|---|")
    for reason, count in by_reason.most_common():
        add(f"| {reason} | {count} |")
    add("")

    add("target entity level: " + ", ".join(
        f"{k}={v}" for k, v in collections.Counter(r["level"] for r in rows).most_common()
    ))
    add("")

    usable = [r for r in rows if r["has_direct_series"] and has_signal(r)]
    if usable:
        up = sum(1 for r in usable if any(x > SIGNAL_UP for x in r["direct_ratios"]))
        down = sum(1 for r in usable if any(x < SIGNAL_DOWN for x in r["direct_ratios"]))
        ratios = [x for r in usable for x in r["direct_ratios"] if x != float("inf")]
        add(
            f"signature direction among usable windows: up={up} down={down}"
            + (f" (ratio median {statistics.median(ratios):.2f})" if ratios else "")
        )
        if up > down * 2:
            add(
                "- **most usable POD_FAILURE windows show activity RISING, not collapsing.**"
                " That contradicts a process termination and explains the"
                " POD_FAILURE -> CPU/MEMORY confusion."
            )
        elif down > up * 2:
            add("- most usable windows show the expected activity collapse.")
        add("")
    injections = len({(r["date"], r["failure_type"], r["entity"]) for r in rows})
    add(f"independent injections: **{injections}** (date x failure_type x entity)")
    add("")
    return lines


def verdict(per_split: Dict[str, Sequence[Dict[str, Any]]]) -> List[str]:
    lines: List[str] = []
    add = lines.append
    add("## verdict")
    add("")

    for split in ("train", "test"):
        if split not in per_split:
            continue
        rows = [r for r in per_split[split] if r["anomaly_type"] == "POD_FAILURE"]
        if not rows:
            add(f"- {split}: no POD_FAILURE windows")
            continue
        direct = sum(1 for r in rows if r["has_direct_series"])
        signal = sum(1 for r in rows if r["has_direct_series"] and has_signal(r))
        add(f"- {split}: POD_FAILURE {len(rows)} windows -> {direct} with a direct series"
            f" -> {signal} with a move")

    train_rows = [r for r in per_split.get("train", ()) if r["anomaly_type"] == "POD_FAILURE"]
    if not train_rows:
        return lines

    direct_train = sum(1 for r in train_rows if r["has_direct_series"])
    add("")

    if direct_train >= MIN_WINDOWS:
        add(f"- **filter is viable**: {direct_train} usable training windows "
            f">= {MIN_WINDOWS}. Proceed with the evidence filter, then re-sample.")
    else:
        add(f"- **filter alone will NOT fix POD_FAILURE**: {direct_train} usable training "
            f"windows < {MIN_WINDOWS}.")
        add("  Filtering removes the unlearnable windows but leaves too few to train on,")
        add("  so the class should be dropped (5 types -> 4) OR the evidence extraction")
        add("  must be changed to pull pod-scoped series / k8s lifecycle events for"
            " POD_FAILURE windows.")

    usable_train = [r for r in train_rows if r["has_direct_series"] and has_signal(r)]
    injections = len({(r["date"], r["failure_type"], r["entity"]) for r in usable_train})
    if injections < MIN_INJECTIONS:
        add(f"- usable training injections = {injections} < {MIN_INJECTIONS}: even the"
            " remaining windows are repeats of a handful of faults.")

    dates = sorted({r["date"] for r in usable_train})
    add(f"- usable training windows span dates: {dates}")
    add("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--glob", default=None, help="shell glob of context-evidence jsonl files")
    parser.add_argument("--files", nargs="*", default=None, help="explicit jsonl files")
    parser.add_argument("--split-regex", default=None,
                        help="derive the split name from the filename (default: _train/_test)")
    parser.add_argument("--out", default=None, help="write the markdown report here")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    paths: List[pathlib.Path] = []
    if args.files:
        paths = [pathlib.Path(p) for p in args.files]
    elif args.glob:
        paths = [pathlib.Path(p) for p in sorted(glob.glob(args.glob))]
    if not paths:
        parser.error("give --glob or --files")
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        print(f"[error] missing: {missing}", file=sys.stderr)
        return 1

    split_pattern = re.compile(args.split_regex) if args.split_regex else re.compile(r"_(train|test)")
    per_split: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    counts: Dict[str, int] = collections.Counter()

    print(f"[info] scanning {len(paths)} file(s)", file=sys.stderr)
    for path in paths:
        match = split_pattern.search(path.name)
        split = match.group(1) if match else path.stem
        for _path, record in iter_records([path]):
            per_split[split].append(evaluate_record(record))
            counts[split] += 1
        print(f"[info] {path.name}: cumulative {dict(counts)}", file=sys.stderr)

    lines: List[str] = ["# POD_FAILURE evidence dry-run", ""]
    lines.append("### files")
    lines.append("")
    for path in paths:
        lines.append(f"- `{path}`")
    lines.append("")

    for split in sorted(per_split):
        lines.extend(summarize(per_split[split], split))

    for split in sorted(per_split):
        detail = detail_pod_failure(per_split[split])
        if detail:
            lines.extend([f"### {split}", ""])
            lines.extend(detail)

    lines.extend(verdict(per_split))
    report = "\n".join(lines) + "\n"

    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(report, encoding="utf-8")
        print(f"[info] wrote {args.out}", file=sys.stderr)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
