#!/usr/bin/env python
"""Report the label/evidence distributions of a sampled context-evidence split.

Inputs are the stage-2 artifacts written by preprocessing/<dataset>_extract_context_evidence.py:

    dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/
        aiops2022_trace_evidence_sample_2000_train.jsonl
        aiops2022_trace_evidence_sample_1000_test.jsonl

    python scripts/data/analyze_dataset_distribution.py --dataset aiops2022
    python scripts/data/analyze_dataset_distribution.py \
        --train temp/aiops2022_trace_evidence_sample_2000_train.jsonl \
        --test  temp/aiops2022_trace_evidence_sample_1000_test.jsonl

Why this exists
---------------
`has_anomaly` alone is not a sufficient description of a split. Three properties
decide whether a metric computed on the split means anything:

  * class balance          - a pos1_neg6 split puts ~14% positives, so each of the
                             5 anomaly types gets ~28 rows and any per-type number
                             carries a ~±18pp confidence interval
  * independent injections - N windows clustered on one (date, failure_type) are
                             ONE fault injection sampled several times, not N
                             independent examples of that anomaly type
  * date coverage of both  - if all negatives come from one date while positives
                             come from five, precision and recall are measured on
                             two different telemetry distributions

It also cross-checks train/test for leakage: the same trace_id, window, case
(date x failure_type x entity) or topology signature appearing on both sides.

Outputs a markdown report (stdout + --out) so it can be pasted into a bug report.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re
import statistics
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

WINDOW_START_PATTERN = re.compile(r"^(\d{4}-\d\d-\d\d) (\d\d):(\d\d):(\d\d)")
METRIC_ID_PATTERN = re.compile(r"\bM\d+\b")
LOG_ID_PATTERN = re.compile(r"\bL\d+\b")
TRACE_ID_PATTERN = re.compile(r"\[T\d+\]")
TIMESTAMP_LIST_PATTERN = re.compile(r"timestamps=[^\[]+\[([^\]]+)\]")

# AIOps2022 hourly node-level cadence; used only to sanity-check window granularity.
DEFAULT_VARIANT = "pos1_neg6"


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records


def parse_window(window_start: Any) -> Tuple[str, int]:
    """Return (date, minute_of_day) from a `YYYY-MM-DD HH:MM:SS.mmm` stamp."""
    match = WINDOW_START_PATTERN.match(str(window_start or ""))
    if not match:
        return "unknown", -1
    date = match.group(1)
    minute = int(match.group(2)) * 60 + int(match.group(3))
    return date, minute


def window_duration_seconds(record: Dict[str, Any]) -> Optional[float]:
    from datetime import datetime

    def parse(value: Any) -> Optional[datetime]:
        text = str(value or "").strip().rstrip(".")
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return None

    start, end = parse(record.get("window_start")), parse(record.get("window_end"))
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def evidence_counts(record: Dict[str, Any]) -> Dict[str, int]:
    traces = str(record.get("traces") or "")
    metrics = str(record.get("metrics") or "")
    logs = str(record.get("logs") or "")
    return {
        "spans": len(TRACE_ID_PATTERN.findall(traces)),
        "metric_ids": len(set(METRIC_ID_PATTERN.findall(metrics))),
        "log_ids": len(set(LOG_ID_PATTERN.findall(logs))),
        "series": len(record.get("timeseries") or ()),
        "services": len(record.get("services") or ()),
        "traces_is_none": int(traces.strip() == "None"),
        "metrics_is_none": int(metrics.strip() == "None"),
        "logs_is_none": int(logs.strip() == "None"),
    }


def case_key(record: Dict[str, Any]) -> Tuple[str, str, str]:
    """One injected fault = (date, failure_type, affected entity)."""
    label = record.get("label") or {}
    date, _minute = parse_window(record.get("window_start"))
    return (
        date,
        str(label.get("failure_type") or ""),
        str(label.get("affected_entity") or ""),
    )


def anomaly_type_of(record: Dict[str, Any]) -> str:
    label = record.get("label") or {}
    if not label.get("has_anomaly"):
        return "NO_ANOMALY"
    return str(label.get("anomaly_type") or "UNKNOWN").upper()


def hash_body(record: Dict[str, Any]) -> str:
    body = "|".join(
        str(record.get(key) or "")
        for key in ("traces", "metrics", "logs", "window_start")
    )
    return hashlib.md5(body.encode("utf-8", "replace")).hexdigest()


def counter_table(counts: collections.Counter, total: int, limit: int = 40) -> List[str]:
    lines = []
    for key, value in counts.most_common(limit):
        share = value / total if total else 0.0
        lines.append(f"| {key} | {value} | {share:.1%} |")
    if len(counts) > limit:
        lines.append(f"| ... ({len(counts) - limit} more) | | |")
    return lines


def section(title: str, level: int = 2) -> List[str]:
    return ["", "#" * level + f" {title}", ""]


def describe_split(name: str, records: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    add = lines.append
    total = len(records)
    positives = [r for r in records if (r.get("label") or {}).get("has_anomaly")]
    negatives = [r for r in records if not (r.get("label") or {}).get("has_anomaly")]

    add(f"**{name}**: {total} windows = {len(positives)} positive + {len(negatives)} negative"
        f" (positive rate {len(positives) / total:.1%})")
    add("")

    # --- class balance ---------------------------------------------------------
    add("#### class balance")
    add("")
    type_counts = collections.Counter(anomaly_type_of(r) for r in records)
    add("| anomaly_type | n | share of all | share of positives |")
    add("|---|---|---|---|")
    for key, value in type_counts.most_common():
        share_all = value / total if total else 0.0
        share_pos = value / len(positives) if positives and key != "NO_ANOMALY" else 0.0
        add(f"| {key} | {value} | {share_all:.1%} | "
            f"{(f'{share_pos:.1%}' if key != 'NO_ANOMALY' else '-')} |")
    add("")

    # --- date coverage ---------------------------------------------------------
    add("#### date coverage")
    add("")
    by_date_pos = collections.Counter(parse_window(r.get("window_start"))[0] for r in positives)
    by_date_neg = collections.Counter(parse_window(r.get("window_start"))[0] for r in negatives)
    dates = sorted(set(by_date_pos) | set(by_date_neg))
    add("| date | positive | negative |")
    add("|---|---|---|")
    for date in dates:
        add(f"| {date} | {by_date_pos.get(date, 0)} | {by_date_neg.get(date, 0)} |")
    add("")
    only_neg = [d for d in by_date_neg if by_date_neg[d] > 0 and by_date_pos.get(d, 0) == 0]
    only_pos = [d for d in by_date_pos if by_date_pos[d] > 0 and by_date_neg.get(d, 0) == 0]
    if only_neg:
        add(f"- dates with negatives but no positives: {only_neg}")
    if only_pos:
        add(f"- dates with positives but no negatives: {only_pos}")
    if only_neg and only_pos:
        add("- **precision and recall are measured on disjoint days** -> the merged P/R is a"
            " mixture of two different telemetry distributions")
    add("")

    # --- independent injections ------------------------------------------------
    add("#### independent fault injections (date x failure_type x entity)")
    add("")
    injection_counts: Dict[str, List[int]] = collections.defaultdict(list)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for record in positives:
        grouped[case_key(record)].append(record)
    for (date, failure_type, entity), rows in grouped.items():
        injection_counts[anomaly_type_of(rows[0])].append(len(rows))
    add("| anomaly_type | injections | windows | windows/injection (max) |")
    add("|---|---|---|---|")
    for anomaly_type in sorted(injection_counts):
        sizes = injection_counts[anomaly_type]
        add(f"| {anomaly_type} | {len(sizes)} | {sum(sizes)} | {max(sizes)} |")
    total_injections = sum(len(v) for v in injection_counts.values())
    add(f"| **total** | **{total_injections}** | **{len(positives)}** | |")
    add("")
    if positives:
        add(f"- {len(positives)} positive windows collapse into {total_injections} independent"
            f" injections (avg {len(positives) / max(1, total_injections):.1f} windows each)")
    thin = sorted(
        (anomaly_type, len(sizes)) for anomaly_type, sizes in injection_counts.items()
    )
    thin = [pair for pair in thin if pair[1] <= 8]
    if thin:
        add(f"- **types with <=8 injections (per-type accuracy is not comparable):** "
            + ", ".join(f"{t}={n}" for t, n in thin))
    add("")

    # --- failure_type ----------------------------------------------------------
    add("#### failure_type")
    add("")
    failure_counts = collections.Counter(
        str((r.get("label") or {}).get("failure_type")) for r in positives
    )
    add("| failure_type | n |")
    add("|---|---|")
    for key, value in failure_counts.most_common():
        add(f"| {key} | {value} |")
    add("")

    # --- entity level ----------------------------------------------------------
    add("#### affected entity")
    add("")
    level_counts = collections.Counter(
        str((r.get("label") or {}).get("affected_entity_level")) for r in positives
    )
    add("level: " + ", ".join(f"{k}={v}" for k, v in level_counts.most_common()))
    entity_counts = collections.Counter(
        str((r.get("label") or {}).get("affected_entity")) for r in positives
    )
    add("")
    add(f"distinct entities: {len(entity_counts)} of {len(positives)} positives")
    add("")
    add("| entity | n |")
    add("|---|---|")
    for key, value in entity_counts.most_common(25):
        add(f"| {key} | {value} |")
    add("")
    entity_by_type: Dict[str, set] = collections.defaultdict(set)
    for record in positives:
        entity_by_type[anomaly_type_of(record)].add(
            str((record.get("label") or {}).get("affected_entity"))
        )
    add("distinct entities per type: "
        + ", ".join(f"{t}={len(e)}" for t, e in sorted(entity_by_type.items())))
    add("")

    # --- evidence volume -------------------------------------------------------
    add("#### evidence volume per window")
    add("")
    features = [evidence_counts(r) for r in records]
    durations = [d for d in (window_duration_seconds(r) for r in records) if d is not None]
    add("| feature | min | median | p90 | max |")
    add("|---|---|---|---|---|")
    for key in ("spans", "metric_ids", "log_ids", "series", "services"):
        values = sorted(f[key] for f in features)
        if not values:
            continue
        p90 = values[min(len(values) - 1, int(len(values) * 0.9))]
        add(f"| {key} | {values[0]} | {statistics.median(values):.0f} | {p90} | {values[-1]} |")
    if durations:
        ordered = sorted(durations)
        p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
        add(f"| window_seconds | {ordered[0]:.3f} | {statistics.median(ordered):.3f} | "
            f"{p90:.3f} | {ordered[-1]:.3f} |")
    add("")
    empty = collections.Counter()
    for feature in features:
        for key in ("traces_is_none", "metrics_is_none", "logs_is_none"):
            if feature[key]:
                empty[key] += 1
    if empty:
        add("windows with an empty modality: " + ", ".join(f"{k}={v}" for k, v in empty.items()))
    else:
        add("windows with an empty modality: none")
    add("")

    # --- diversity -------------------------------------------------------------
    add("#### diversity")
    add("")
    topology_counts = collections.Counter(
        str(r.get("trace_topology_signature") or "") for r in records
    )
    add(f"- distinct topology signatures: {len(topology_counts)} "
        f"(largest group {topology_counts.most_common(1)[0][1] if topology_counts else 0} windows)")
    body_hashes = collections.Counter(hash_body(r) for r in records)
    duplicated = sum(v - 1 for v in body_hashes.values() if v > 1)
    add(f"- duplicated evidence bodies: {duplicated} "
        f"({duplicated / total:.1%}) across {sum(1 for v in body_hashes.values() if v > 1)} groups")
    trace_ids = collections.Counter(str(r.get("trace_id") or "") for r in records)
    add(f"- distinct trace_id: {len(trace_ids)}")
    add("")
    return lines


def leakage_report(train: Sequence[Dict[str, Any]], test: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    add = lines.append
    add("")
    add("## train/test leakage checks")
    add("")

    train_trace = {str(r.get("trace_id") or "") for r in train}
    test_trace = {str(r.get("trace_id") or "") for r in test}
    shared_trace = train_trace & test_trace
    add(f"- identical trace_id in both splits: {len(shared_trace)}")

    train_body = {hash_body(r) for r in train}
    shared_body = sum(1 for r in test if hash_body(r) in train_body)
    add(f"- identical evidence body in both splits: {shared_body}")

    train_topo = {str(r.get("trace_topology_signature") or "") for r in train}
    test_topo = {str(r.get("trace_topology_signature") or "") for r in test}
    add(f"- topology signatures: train={len(train_topo)} test={len(test_topo)} "
        f"shared={len(train_topo & test_topo)} "
        f"({len(train_topo & test_topo) / max(1, len(test_topo)):.0%} of test topologies "
        "also occur in train)")

    # The important one: is the SAME injected fault sampled into both splits?
    train_cases = {case_key(r) for r in train if (r.get("label") or {}).get("has_anomaly")}
    test_cases = {case_key(r) for r in test if (r.get("label") or {}).get("has_anomaly")}
    shared_cases = train_cases & test_cases
    add(f"- positive injections: train={len(train_cases)} test={len(test_cases)} "
        f"shared={len(shared_cases)} "
        f"({len(shared_cases) / max(1, len(test_cases)):.0%} of test injections also in train)")
    if shared_cases:
        add("")
        add("  test injections that also appear in train (the model has seen the same fault):")
        add("")
        for date, failure_type, entity in sorted(shared_cases)[:15]:
            add(f"  - {date} | {failure_type} | {entity}")
        if len(shared_cases) > 15:
            add(f"  - ... ({len(shared_cases) - 15} more)")

    # Same date on both sides is weaker than the same case, but still matters.
    train_dates = {parse_window(r.get("window_start"))[0] for r in train}
    test_dates = {parse_window(r.get("window_start"))[0] for r in test}
    add("")
    add(f"- dates: train={sorted(train_dates)}")
    add(f"- dates: test ={sorted(test_dates)}")
    add("")
    return lines


def cross_tab(
    records: Sequence[Dict[str, Any]],
    row_key,
    col_key,
    row_name: str,
    col_name: str,
    limit: int = 30,
) -> List[str]:
    rows: collections.Counter = collections.Counter()
    columns: collections.Counter = collections.Counter()
    cells: Dict[Tuple[str, str], int] = collections.Counter()
    for record in records:
        row = str(row_key(record))
        col = str(col_key(record))
        rows[row] += 1
        columns[col] += 1
        cells[(row, col)] += 1
    row_order = [r for r, _ in rows.most_common(limit)]
    col_order = [c for c, _ in columns.most_common(limit)]
    lines = [
        f"| {row_name} \\ {col_name} | " + " | ".join(col_order) + " | total |",
        "|---" * (len(col_order) + 2) + "|",
    ]
    for row in row_order:
        values = [cells.get((row, col), 0) for col in col_order]
        lines.append(
            f"| {row} | " + " | ".join(str(v) for v in values) + f" | {rows[row]} |"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", default=None, help="train context-evidence jsonl")
    parser.add_argument("--test", default=None, help="test context-evidence jsonl")
    parser.add_argument("--dataset", default=None,
                        help="dataset tag; resolves the default pos1_neg6 paths")
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--out", default=None, help="write the markdown report here")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    train_path = pathlib.Path(args.train) if args.train else None
    test_path = pathlib.Path(args.test) if args.test else None
    if args.dataset:
        base = pathlib.Path("dataset/data/context_evidence") / f"{args.dataset}_sampled" / args.variant
        train_path = train_path or base / f"{args.dataset}_trace_evidence_sample_2000_train.jsonl"
        test_path = test_path or base / f"{args.dataset}_trace_evidence_sample_1000_test.jsonl"
    if train_path is None and test_path is None:
        parser.error("give --train/--test, or --dataset")

    lines: List[str] = ["# Sampled context-evidence distribution report"]
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for name, path in (("train", train_path), ("test", test_path)):
        if path is None:
            continue
        if not path.is_file():
            print(f"[warn] missing {path}, skipping {name}", file=sys.stderr)
            continue
        records = load_jsonl(path)
        splits[name] = records
        lines.extend(section(f"{name} split"))
        lines.append(f"source: `{path}`")
        lines.append("")
        lines.extend(describe_split(name, records))

    if "train" in splits and "test" in splits:
        lines.extend(leakage_report(splits["train"], splits["test"]))

    for name, records in splits.items():
        lines.extend(section(f"{name}: anomaly_type x date", 3))
        lines.extend(
            cross_tab(
                records,
                lambda r: anomaly_type_of(r),
                lambda r: parse_window(r.get("window_start"))[0],
                "type",
                "date",
            )
        )
        lines.extend(section(f"{name}: anomaly_type x affected_entity_level", 3))
        lines.extend(
            cross_tab(
                records,
                lambda r: anomaly_type_of(r),
                lambda r: (r.get("label") or {}).get("affected_entity_level") or "none",
                "type",
                "level",
            )
        )

    report = "\n".join(lines) + "\n"
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(report, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
