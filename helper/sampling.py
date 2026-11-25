import json
import math
import os
import random
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from dataclasses import dataclass
from types import FunctionType, SimpleNamespace
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

from tqdm import tqdm

def clean_text(text: Any) -> str:
    return "" if text is None else str(text)

SPLIT_CASE_KEYS_FIELD = "_split_case_keys"
ANOMALY_TYPES: Tuple[str, ...] = ()
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SAMPLE_TRAIN_BALANCED_STRATA = (NO_ANOMALY_STRATUM, *ANOMALY_TYPES)

DATASET_NAME = "dataset"
CASE_KEY_MIN_PARTS = 4
REQUIRE_CASE_ID_PREFIX = False
MISSING_DATE_IS_ERROR = False

def adapt_sampling_label(label: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "has_anomaly": bool(label.get("has_anomaly")),
        "anomaly_type": clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN",
        "failure_type": clean_text(label.get("failure_type") or "UNKNOWN") or "UNKNOWN",
        "affected_balance_key": clean_text(label.get("affected_balance_key") or "UNKNOWN") or "UNKNOWN",
        "case_id": clean_text(label.get("case_id") or ""),
    }

def load_consistency_validate_batch():
    raise RuntimeError("Sampling consistency validator is not configured.")


def iter_full_context_paths(context_dir: Path) -> List[Path]:
    if not context_dir.exists():
        raise FileNotFoundError(f"Full context evidence directory does not exist: {context_dir}")
    paths = sorted(
        path
        for path in context_dir.rglob("*.jsonl")
        if path.is_file() and "_consistency" not in path.name
    )
    if not paths:
        raise FileNotFoundError(f"No full context evidence JSONL files found under {context_dir}")
    return paths


def iter_full_context_record_refs(paths: Sequence[Path]) -> Iterator[Dict[str, Any]]:
    """Yield lightweight references for sampled mode without retaining full evidence records."""
    seen_keys: Set[Tuple[str, str]] = set()
    for path in paths:
        with path.open("rt", encoding="utf-8") as file_handle:
            for line_no, line in enumerate(file_handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Expected object record in {path}:{line_no}")
                trace_id = clean_text(record.get("trace_id", ""))
                date_name = record_date_name(record)
                key = (date_name, trace_id)
                if trace_id and key in seen_keys:
                    continue
                if trace_id:
                    seen_keys.add(key)
                label = record.get("label") or {}
                yield {
                    "trace_id": trace_id,
                    "window_start": clean_text(record.get("window_start", "")),
                    "label": adapt_sampling_label(label),
                    "trace_topology_signature": record_topology_signature(record),
                    SPLIT_CASE_KEYS_FIELD: list(record.get(SPLIT_CASE_KEYS_FIELD, ())),
                    "_source_path": str(path),
                    "_source_line": line_no,
                }


def load_selected_full_context_records(selected_refs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Load full evidence records for the lightweight references selected by sampled mode."""
    wanted_lines_by_path: Dict[str, Set[int]] = defaultdict(set)
    for ref in selected_refs:
        path_text = clean_text(ref.get("_source_path", ""))
        line_no = int(ref.get("_source_line", 0))
        if path_text and line_no > 0:
            wanted_lines_by_path[path_text].add(line_no)

    records_by_ref: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for path_text in sorted(wanted_lines_by_path):
        wanted_lines = wanted_lines_by_path[path_text]
        found_for_path = 0
        with Path(path_text).open("rt", encoding="utf-8") as file_handle:
            for line_no, line in enumerate(file_handle, start=1):
                if line_no not in wanted_lines:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path_text}:{line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Expected object record in {path_text}:{line_no}")
                records_by_ref[(path_text, line_no)] = record
                found_for_path += 1
                if found_for_path >= len(wanted_lines):
                    break

    selected_records = []
    missing_refs = []
    for ref in selected_refs:
        key = (clean_text(ref.get("_source_path", "")), int(ref.get("_source_line", 0)))
        record = records_by_ref.get(key)
        if record is None:
            missing_refs.append(key)
            continue
        selected_record = dict(record)
        split_name = clean_text(ref.get("split", ""))
        if split_name:
            selected_record["split"] = split_name
        selected_records.append(selected_record)
    if missing_refs:
        raise FileNotFoundError(f"Could not reload {len(missing_refs)} selected context evidence records.")
    return selected_records


def record_date_name(record: Mapping[str, Any]) -> str:
    window_start = clean_text(record.get("window_start", ""))
    return window_start[:10] if len(window_start) >= 10 else "unknown"


def record_has_anomaly(record: Mapping[str, Any]) -> bool:
    return bool((record.get("label") or {}).get("has_anomaly"))


def record_anomaly_type(record: Mapping[str, Any]) -> str:
    label = record.get("label") or {}
    return clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN"


def record_topology_signature(record: Mapping[str, Any]) -> str:
    signature = clean_text(record.get("trace_topology_signature", ""))
    if not signature:
        trace_id = clean_text(record.get("trace_id", ""))
        raise ValueError(
            "Full context evidence record is missing `trace_topology_signature`. "
            f"Regenerate full evidence with the updated extractor before sampled mode. trace_id={trace_id}"
        )
    return signature


def record_sampling_key(record: Mapping[str, Any]) -> Tuple[str, str]:
    return (record_date_name(record), record_topology_signature(record))


def allocate_even_counts(target_total: int, strata_order: Sequence[str]) -> Dict[str, int]:
    """Split a count evenly over an ordered set of strata."""
    strata = list(strata_order)
    if not strata:
        return {}
    target_total = max(0, int(target_total))
    base = target_total // len(strata)
    remainder = target_total % len(strata)
    return {
        stratum: base + (1 if index < remainder else 0)
        for index, stratum in enumerate(strata)
    }


def build_final_split_targets(
    train_size: int,
    test_size: int,
    test_positive_weight: int,
    test_negative_weight: int,
    train_positive_weight: int = 1,
    train_negative_weight: int = 1,
) -> Dict[str, Dict[str, int]]:
    """Build the single source of truth for sampled train/test targets."""
    train_total_weight = max(1, train_positive_weight + train_negative_weight)
    train_positive_target = int(round(train_size * train_positive_weight / train_total_weight))
    train_negative_target = max(0, train_size - train_positive_target)
    train_targets = {stratum: 0 for stratum in SAMPLE_TRAIN_BALANCED_STRATA}
    train_targets[NO_ANOMALY_STRATUM] = train_negative_target
    train_targets.update(allocate_even_counts(train_positive_target, ANOMALY_TYPES))

    total_weight = max(1, test_positive_weight + test_negative_weight)
    test_positive_target = int(round(test_size * test_positive_weight / total_weight))
    test_negative_target = max(0, test_size - test_positive_target)
    test_targets = {stratum: 0 for stratum in SAMPLE_TRAIN_BALANCED_STRATA}
    test_targets[NO_ANOMALY_STRATUM] = test_negative_target
    test_targets.update(allocate_even_counts(test_positive_target, ANOMALY_TYPES))

    return {"train": train_targets, "test": test_targets}


def build_positive_case_targets(
    split_targets: Mapping[str, Mapping[str, int]],
    case_groups_by_type: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> Dict[str, Dict[str, int]]:
    """Allocate every available case using square-root train/test target weights."""
    case_targets: Dict[str, Dict[str, int]] = {"train": {}, "test": {}}
    for anomaly_type in ANOMALY_TYPES:
        case_groups = case_groups_by_type.get(anomaly_type, {})
        case_count = len(case_groups)
        train_target = max(0, int(split_targets["train"].get(anomaly_type, 0)))
        test_target = max(0, int(split_targets["test"].get(anomaly_type, 0)))
        if not train_target or not test_target:
            case_targets["train"][anomaly_type] = case_count if train_target else 0
            case_targets["test"][anomaly_type] = case_count if test_target else 0
            continue
        if case_count < 2:
            raise ValueError(
                f"{anomaly_type} has only {case_count} validated injection case; "
                "train/test case separation requires at least 2."
            )

        cases_by_date = Counter(record_date_name(case_refs[0]) for case_refs in case_groups.values())
        shared_date_count = sum(case_count_for_date >= 2 for case_count_for_date in cases_by_date.values())
        test_weight = math.sqrt(test_target)
        train_weight = math.sqrt(train_target)
        test_case_target = math.ceil(case_count * test_weight / (train_weight + test_weight))
        min_test_cases = max(1, shared_date_count)
        max_test_cases = min(test_target, case_count - max(1, shared_date_count))
        test_case_target = min(max_test_cases, max(min_test_cases, test_case_target))
        case_targets["test"][anomaly_type] = test_case_target
        case_targets["train"][anomaly_type] = case_count - test_case_target
    return case_targets


def split_targets_total(split_targets: Mapping[str, Mapping[str, int]]) -> int:
    return sum(int(count) for stratum_targets in split_targets.values() for count in stratum_targets.values())


def split_targets_by_stratum(split_targets: Mapping[str, Mapping[str, int]]) -> Dict[str, int]:
    totals: Dict[str, int] = defaultdict(int)
    for stratum_targets in split_targets.values():
        for stratum, count in stratum_targets.items():
            totals[stratum] += int(count)
    return dict(totals)


def record_stratum(record: Mapping[str, Any]) -> str:
    return record_anomaly_type(record) if record_has_anomaly(record) else NO_ANOMALY_STRATUM


def record_ref_key(record_ref: Mapping[str, Any]) -> Tuple[str, int]:
    return (clean_text(record_ref.get("_source_path", "")), int(record_ref.get("_source_line", 0)))


def record_case_key(record_ref: Mapping[str, Any]) -> str:
    if not record_has_anomaly(record_ref):
        return ""
    label = record_ref.get("label") or {}
    case_id = clean_text(label.get("case_id") or "")
    case_keys = tuple(
        clean_text(item)
        for item in record_ref.get(SPLIT_CASE_KEYS_FIELD, ())
        if clean_text(item)
    )
    if len(case_keys) != 1 or (REQUIRE_CASE_ID_PREFIX and not case_id):
        source_path, source_line = record_ref_key(record_ref)
        raise ValueError(
            f"Positive {DATASET_NAME} records must map to exactly one injection case; "
            f"case_keys={len(case_keys)} at {source_path}:{source_line}."
        )
    if REQUIRE_CASE_ID_PREFIX and not case_keys[0].startswith(case_id + "|"):
        raise ValueError(f"Case ID/key mismatch: {case_id!r}, {case_keys[0]!r}")
    return case_keys[0]


def record_case_start_ms(record_ref: Mapping[str, Any]) -> int:
    case_parts = record_case_key(record_ref).split("|")
    if len(case_parts) < CASE_KEY_MIN_PARTS:
        raise ValueError(f"Invalid {DATASET_NAME} injection case key: {record_case_key(record_ref)}")
    try:
        return int(case_parts[-2])
    except ValueError as exc:
        raise ValueError(f"Invalid injection start in case key: {record_case_key(record_ref)}") from exc


def record_fault_phase_bin(
    record_ref: Mapping[str, Any],
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
) -> int:
    window_start = clean_text(record_ref.get("window_start", ""))
    try:
        window_start_dt = datetime.strptime(window_start, "%Y-%m-%d %H:%M:%S.%f").replace(
            tzinfo=display_timezone
        )
    except ValueError as exc:
        raise ValueError(f"Invalid formatted window_start: {window_start!r}") from exc
    phase_ms = int(window_start_dt.timestamp() * 1000) - record_case_start_ms(record_ref)
    for index, boundary_ms in enumerate(fault_phase_boundaries_ms):
        if phase_ms < boundary_ms:
            return index
    return len(fault_phase_boundaries_ms)


def positive_record_sampling_key(
    record_ref: Mapping[str, Any],
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
) -> Tuple[int, str]:
    return (
        record_fault_phase_bin(record_ref, display_timezone, fault_phase_boundaries_ms),
        record_topology_signature(record_ref),
    )


def sorted_record_refs(record_refs: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        (dict(record_ref) for record_ref in record_refs),
        key=lambda record_ref: (
            clean_text(record_ref.get("window_start", "")),
            clean_text(record_ref.get("trace_id", "")),
            clean_text(record_ref.get("_source_path", "")),
            int(record_ref.get("_source_line", 0)),
        ),
    )


def refs_by_sampling_key(record_refs: Iterable[Mapping[str, Any]]) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    grouped_refs: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for record_ref in record_refs:
        grouped_refs[record_sampling_key(record_ref)].append(dict(record_ref))
    return grouped_refs


def sample_record_refs_round_robin(record_refs: Sequence[Mapping[str, Any]], target_count: int, seed: int) -> List[Dict[str, Any]]:
    if target_count <= 0:
        return []

    rng = random.Random(seed)
    groups: List[List[Dict[str, Any]]] = []
    grouped_refs = refs_by_sampling_key(record_refs)
    for group_key in sorted(grouped_refs):
        group_items = sorted_record_refs(grouped_refs[group_key])
        rng.shuffle(group_items)
        if group_items:
            groups.append(group_items)

    offsets = [0] * len(groups)
    active_group_indexes = list(range(len(groups)))
    selected_refs: List[Dict[str, Any]] = []
    while active_group_indexes and len(selected_refs) < target_count:
        next_active_group_indexes = []
        for group_index in active_group_indexes:
            offset = offsets[group_index]
            group = groups[group_index]
            if offset >= len(group):
                continue
            selected_refs.append(dict(group[offset]))
            offsets[group_index] = offset + 1
            if offsets[group_index] < len(group):
                next_active_group_indexes.append(group_index)
            if len(selected_refs) >= target_count:
                break
        active_group_indexes = next_active_group_indexes
    return selected_refs


def interleave_ref_groups(groups: Sequence[Sequence[Mapping[str, Any]]]) -> List[Dict[str, Any]]:
    ordered_refs: List[Dict[str, Any]] = []
    offsets = [0] * len(groups)
    active_group_indexes = list(range(len(groups)))
    while active_group_indexes:
        next_active_group_indexes = []
        for group_index in active_group_indexes:
            group = groups[group_index]
            offset = offsets[group_index]
            if offset >= len(group):
                continue
            ordered_refs.append(dict(group[offset]))
            offsets[group_index] += 1
            if offsets[group_index] < len(group):
                next_active_group_indexes.append(group_index)
        active_group_indexes = next_active_group_indexes
    return ordered_refs


def order_positive_case_refs(
    case_refs: Sequence[Mapping[str, Any]],
    seed: int,
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
) -> List[Dict[str, Any]]:
    refs_by_phase_topology: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for record_ref in case_refs:
        phase_bin, topology_signature = positive_record_sampling_key(
            record_ref,
            display_timezone,
            fault_phase_boundaries_ms,
        )
        refs_by_phase_topology[phase_bin][topology_signature].append(dict(record_ref))

    rng = random.Random(seed)
    ordered_phase_groups: List[List[Dict[str, Any]]] = []
    for phase_bin in sorted(refs_by_phase_topology):
        topology_groups: List[List[Dict[str, Any]]] = []
        for topology_signature in sorted(refs_by_phase_topology[phase_bin]):
            group_items = sorted_record_refs(refs_by_phase_topology[phase_bin][topology_signature])
            rng.shuffle(group_items)
            topology_groups.append(group_items)
        ordered_phase_groups.append(interleave_ref_groups(topology_groups))

    return interleave_ref_groups(ordered_phase_groups)


def sample_case_groups_round_robin(
    case_groups: Mapping[str, Sequence[Mapping[str, Any]]],
    target_count: int,
    seed: int,
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
) -> List[Dict[str, Any]]:
    """Take one trace per case per pass, balancing phase and topology inside each case."""
    if target_count <= 0:
        return []

    case_keys = sorted(case_groups)
    random.Random(seed).shuffle(case_keys)
    ordered_case_refs = [
        order_positive_case_refs(
            case_groups[case_key],
            seed + index * 1009,
            display_timezone,
            fault_phase_boundaries_ms,
        )
        for index, case_key in enumerate(case_keys)
    ]

    selected_refs: List[Dict[str, Any]] = []
    offsets = [0] * len(ordered_case_refs)
    active_case_indexes = list(range(len(ordered_case_refs)))
    while active_case_indexes and len(selected_refs) < target_count:
        next_active_case_indexes = []
        for case_index in active_case_indexes:
            case_refs = ordered_case_refs[case_index]
            offset = offsets[case_index]
            if offset >= len(case_refs):
                continue
            selected_refs.append(dict(case_refs[offset]))
            offsets[case_index] += 1
            if offsets[case_index] < len(case_refs):
                next_active_case_indexes.append(case_index)
            if len(selected_refs) >= target_count:
                break
        active_case_indexes = next_active_case_indexes
    return selected_refs


def add_split_to_refs(record_refs: Iterable[Mapping[str, Any]], split_name: str) -> List[Dict[str, Any]]:
    split_refs = []
    for record_ref in record_refs:
        split_ref = dict(record_ref)
        split_ref["split"] = split_name
        split_refs.append(split_ref)
    return split_refs


def count_refs_by_stratum(record_refs: Iterable[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record_ref in record_refs:
        counts[record_stratum(record_ref)] += 1
    return counts


def group_positive_refs_by_case(
    record_refs: Iterable[Mapping[str, Any]],
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for record_ref in record_refs:
        if not record_has_anomaly(record_ref):
            continue
        anomaly_type = record_anomaly_type(record_ref)
        if anomaly_type not in ANOMALY_TYPES:
            raise ValueError(f"Unsupported positive anomaly type: {anomaly_type}")
        groups[anomaly_type][record_case_key(record_ref)].append(dict(record_ref))
    return {anomaly_type: dict(case_groups) for anomaly_type, case_groups in groups.items()}


def positive_case_metadata(case_refs: Sequence[Mapping[str, Any]]) -> Tuple[str, str, str]:
    if not case_refs:
        return ("unknown", "UNKNOWN", "UNKNOWN")
    record_ref = case_refs[0]
    label = record_ref.get("label") or {}
    return (
        record_date_name(record_ref),
        clean_text(label.get("failure_type") or "UNKNOWN") or "UNKNOWN",
        clean_text(label.get("affected_balance_key") or "UNKNOWN") or "UNKNOWN",
    )


def select_balanced_case_keys(
    case_groups: Mapping[str, Sequence[Mapping[str, Any]]],
    target_count: int,
    seed: int,
    target_records: int,
    max_cases_by_date: Optional[Mapping[str, int]] = None,
) -> List[str]:
    min_case_records = max(1, target_records // max(1, target_count))
    larger_case_count = target_records % max(1, target_count)
    eligible_keys = [
        case_key
        for case_key, case_refs in case_groups.items()
        if len(case_refs) >= min_case_records
    ]
    if len(eligible_keys) < target_count:
        raise ValueError(
            f"Need {target_count} injection cases with at least {min_case_records} records, "
            f"but only {len(eligible_keys)} are available."
        )

    shuffled_keys = sorted(eligible_keys)
    random.Random(seed).shuffle(shuffled_keys)
    random_rank = {case_key: index for index, case_key in enumerate(shuffled_keys)}
    date_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    remaining_keys = set(eligible_keys)
    selected_keys: List[str] = []

    while remaining_keys and len(selected_keys) < target_count:
        remaining_slots = target_count - len(selected_keys)
        selected_larger_count = sum(
            len(case_groups[case_key]) > min_case_records
            for case_key in selected_keys
        )
        larger_needed = max(0, larger_case_count - selected_larger_count)
        larger_available = sum(
            len(case_groups[case_key]) > min_case_records
            for case_key in remaining_keys
        )
        candidate_keys = {
            case_key
            for case_key in remaining_keys
            if max_cases_by_date is None
            or date_counts[positive_case_metadata(case_groups[case_key])[0]]
            < int(max_cases_by_date.get(positive_case_metadata(case_groups[case_key])[0], target_count))
        }
        if larger_needed and (larger_available == larger_needed or remaining_slots == larger_needed):
            candidate_keys &= {
                case_key
                for case_key in remaining_keys
                if len(case_groups[case_key]) > min_case_records
            }
        if not candidate_keys:
            raise ValueError("Case date/capacity constraints cannot satisfy the requested split.")

        def balance_key(case_key: str) -> Tuple[int, int, int, int, int]:
            date_name, failure_type, affected_entity = positive_case_metadata(case_groups[case_key])
            return (
                date_counts[date_name],
                len(case_groups[case_key]),
                failure_counts[failure_type],
                service_counts[affected_entity],
                random_rank[case_key],
            )

        case_key = min(candidate_keys, key=balance_key)
        selected_keys.append(case_key)
        remaining_keys.remove(case_key)
        date_name, failure_type, affected_entity = positive_case_metadata(case_groups[case_key])
        date_counts[date_name] += 1
        failure_counts[failure_type] += 1
        service_counts[affected_entity] += 1
    return selected_keys


def split_positive_case_groups(
    record_refs: Sequence[Mapping[str, Any]],
    split_targets: Mapping[str, Mapping[str, int]],
    seed: int,
) -> Tuple[Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]], Dict[str, Any]]:
    all_case_groups = group_positive_refs_by_case(record_refs)
    positive_case_targets = build_positive_case_targets(split_targets, all_case_groups)
    case_splits: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {
        "train": {},
        "test": {},
    }
    for type_index, anomaly_type in enumerate(ANOMALY_TYPES):
        case_groups = all_case_groups.get(anomaly_type, {})
        train_case_target = int(positive_case_targets["train"][anomaly_type])
        test_case_target = int(positive_case_targets["test"][anomaly_type])
        test_record_target = int(split_targets["test"].get(anomaly_type, 0))
        test_case_keys = select_balanced_case_keys(
            case_groups,
            test_case_target,
            seed + type_index * 1009,
            target_records=test_record_target,
            max_cases_by_date={
                date_name: case_count - 1 if case_count >= 2 else case_count
                for date_name, case_count in Counter(
                    record_date_name(case_refs[0]) for case_refs in case_groups.values()
                ).items()
            },
        )
        train_case_keys = sorted(set(case_groups) - set(test_case_keys))
        train_capacity = sum(len(case_groups[case_key]) for case_key in train_case_keys)
        train_record_target = int(split_targets["train"].get(anomaly_type, 0))
        if len(train_case_keys) != train_case_target or train_capacity < train_record_target:
            raise ValueError(
                f"{anomaly_type} validated train cases provide {train_capacity} records "
                f"for target {train_record_target}."
            )

        case_splits["test"][anomaly_type] = {
            case_key: case_groups[case_key]
            for case_key in test_case_keys
        }
        case_splits["train"][anomaly_type] = {
            case_key: case_groups[case_key]
            for case_key in train_case_keys
        }

    train_case_keys = {
        case_key
        for type_groups in case_splits["train"].values()
        for case_key in type_groups
    }
    test_case_keys = {
        case_key
        for type_groups in case_splits["test"].values()
        for case_key in type_groups
    }
    overlap = train_case_keys & test_case_keys
    if overlap:
        raise ValueError(f"Train/test injection case overlap detected: {sorted(overlap)[:5]}")

    return case_splits, {"positive_case_targets": positive_case_targets}


def build_candidate_refs(
    record_refs: Sequence[Mapping[str, Any]],
    split_targets: Mapping[str, Mapping[str, int]],
    oversample_factor: int,
    seed: int,
    sample_positive_refs: bool,
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
    oversample_factors: Optional[Mapping[str, int]] = None,
) -> List[Dict[str, Any]]:
    factor = max(1, int(oversample_factor))
    factor_overrides = oversample_factors or {}
    selected_refs: List[Dict[str, Any]] = []

    positive_case_groups = group_positive_refs_by_case(record_refs)
    for type_index, anomaly_type in enumerate(ANOMALY_TYPES):
        case_groups = positive_case_groups.get(anomaly_type, {})
        if sample_positive_refs:
            anomaly_factor = max(1, int(factor_overrides.get(anomaly_type, factor)))
            target_count = sum(
                int(split_targets[split_name].get(anomaly_type, 0))
                for split_name in ("train", "test")
            ) * anomaly_factor
            picked_refs = sample_case_groups_round_robin(
                case_groups,
                target_count,
                seed + type_index * 1009,
                display_timezone,
                fault_phase_boundaries_ms,
            )
        else:
            picked_refs = [
                dict(record_ref)
                for case_refs in case_groups.values()
                for record_ref in case_refs
            ]
        selected_refs.extend(picked_refs)

    negative_refs = [dict(record_ref) for record_ref in record_refs if not record_has_anomaly(record_ref)]
    used_negative_keys: Set[Tuple[str, int]] = set()
    for split_index, split_name in enumerate(("test", "train")):
        target_count = int(split_targets[split_name].get(NO_ANOMALY_STRATUM, 0)) * factor
        available_refs = [
            record_ref
            for record_ref in negative_refs
            if record_ref_key(record_ref) not in used_negative_keys
        ]
        picked_refs = sample_record_refs_round_robin(
            available_refs,
            target_count,
            seed + 500_009 + split_index,
        )
        used_negative_keys.update(record_ref_key(record_ref) for record_ref in picked_refs)
        selected_refs.extend(add_split_to_refs(picked_refs, split_name))

    selected_refs.sort(
        key=lambda record_ref: (
            clean_text(record_ref.get("split", "")),
            clean_text(record_ref.get("window_start", "")),
            clean_text(record_ref.get("trace_id", "")),
        )
    )
    return selected_refs


def sample_fixed_split_refs(
    record_refs: Sequence[Mapping[str, Any]],
    split_targets: Mapping[str, Mapping[str, int]],
    seed: int,
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    refs_by_split_stratum: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for record_ref in record_refs:
        split_name = clean_text(record_ref.get("split", ""))
        if split_name not in split_targets:
            raise ValueError(f"Candidate record has invalid or missing split: {split_name!r}")
        refs_by_split_stratum[(split_name, record_stratum(record_ref))].append(dict(record_ref))

    selected_refs: List[Dict[str, Any]] = []
    selected_by_split_stratum: Dict[str, Dict[str, int]] = {
        split_name: {stratum: 0 for stratum in SAMPLE_TRAIN_BALANCED_STRATA}
        for split_name in split_targets
    }
    shortage_messages: List[str] = []

    for split_index, split_name in enumerate(("test", "train")):
        for stratum_index, stratum in enumerate(SAMPLE_TRAIN_BALANCED_STRATA):
            target_count = int(split_targets[split_name].get(stratum, 0))
            available_refs = refs_by_split_stratum.get((split_name, stratum), [])
            if stratum in ANOMALY_TYPES:
                case_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for record_ref in available_refs:
                    case_groups[record_case_key(record_ref)].append(record_ref)
                picked_refs = sample_case_groups_round_robin(
                    case_groups,
                    target_count,
                    seed + split_index * 100_003 + stratum_index * 1009,
                    display_timezone,
                    fault_phase_boundaries_ms,
                )
            else:
                picked_refs = sample_record_refs_round_robin(
                    available_refs,
                    target_count,
                    seed + split_index * 100_003 + stratum_index * 1009,
                )

            selected_refs.extend(add_split_to_refs(picked_refs, split_name))
            selected_by_split_stratum[split_name][stratum] = len(picked_refs)
            if len(picked_refs) < target_count:
                shortage_messages.append(
                    f"{split_name}/{stratum}: selected {len(picked_refs)} of target {target_count}"
                )

    selected_refs.sort(
        key=lambda record_ref: (
            clean_text(record_ref.get("split", "")),
            clean_text(record_ref.get("window_start", "")),
            clean_text(record_ref.get("trace_id", "")),
        )
    )
    selected_counts: Counter[str] = Counter()
    selected_date_counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    for record_ref in selected_refs:
        split_name = clean_text(record_ref.get("split", ""))
        stratum = record_stratum(record_ref)
        selected_counts[stratum] += 1
        selected_date_counts[(split_name, stratum)][record_date_name(record_ref)] += 1
    target_by_stratum = split_targets_by_stratum(split_targets)
    stats = {
        "selected_by_split_stratum": selected_by_split_stratum,
        "selected_dates_by_split_stratum": {
            split_name: {
                stratum: dict(sorted(selected_date_counts[(split_name, stratum)].items()))
                for stratum in split_targets[split_name]
            }
            for split_name in split_targets
        },
        "positive_target": sum(target_by_stratum.get(anomaly_type, 0) for anomaly_type in ANOMALY_TYPES),
        "negative_target": int(target_by_stratum.get(NO_ANOMALY_STRATUM, 0)),
        "positive_selected": sum(selected_counts.get(anomaly_type, 0) for anomaly_type in ANOMALY_TYPES),
        "negative_selected": selected_counts.get(NO_ANOMALY_STRATUM, 0),
        "shortage_messages": shortage_messages,
    }
    return selected_refs, stats


def reassign_validated_positive_splits(
    record_refs: Sequence[Mapping[str, Any]],
    split_targets: Mapping[str, Mapping[str, int]],
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """Choose positive train/test cases after validation, using their valid capacity."""
    reassigned_refs = [
        dict(record_ref)
        for record_ref in record_refs
        if not record_has_anomaly(record_ref)
    ]
    validated_positive_refs = [
        dict(record_ref)
        for record_ref in record_refs
        if record_has_anomaly(record_ref)
    ]

    positive_case_splits, case_split_stats = split_positive_case_groups(
        validated_positive_refs,
        split_targets,
        seed,
    )
    for split_name in ("test", "train"):
        for anomaly_type in ANOMALY_TYPES:
            for case_refs in positive_case_splits[split_name][anomaly_type].values():
                reassigned_refs.extend(add_split_to_refs(case_refs, split_name))
    return reassigned_refs, case_split_stats, validated_positive_refs


def validate_selected_case_distribution(
    selected_refs: Sequence[Mapping[str, Any]],
    split_targets: Mapping[str, Mapping[str, int]],
    available_positive_refs: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    available_case_groups = group_positive_refs_by_case(available_positive_refs)
    positive_case_targets = build_positive_case_targets(split_targets, available_case_groups)
    case_counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    date_counts: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
    for record_ref in selected_refs:
        if not record_has_anomaly(record_ref):
            continue
        split_name = clean_text(record_ref.get("split", ""))
        anomaly_type = record_anomaly_type(record_ref)
        case_counts[(split_name, anomaly_type)][record_case_key(record_ref)] += 1
        date_counts[(split_name, anomaly_type)][record_date_name(record_ref)] += 1

    available_case_dates: Dict[str, Counter[str]] = defaultdict(Counter)
    for anomaly_type, case_groups in available_case_groups.items():
        for case_refs in case_groups.values():
            available_case_dates[anomaly_type][record_date_name(case_refs[0])] += 1

    distribution: Dict[str, Dict[str, Dict[str, Any]]] = {"train": {}, "test": {}}
    train_case_keys: Set[str] = set()
    test_case_keys: Set[str] = set()
    for split_name in ("train", "test"):
        for anomaly_type in ANOMALY_TYPES:
            counts = case_counts[(split_name, anomaly_type)]
            expected_case_count = int(positive_case_targets[split_name][anomaly_type])
            if len(counts) < expected_case_count:
                raise ValueError(
                    f"{split_name}/{anomaly_type} uses only {len(counts)} injection cases; "
                    f"expected at least {expected_case_count}."
                )
            total = sum(counts.values())
            max_share = max(counts.values(), default=0) / max(1, total)
            required_dates = {
                date_name
                for date_name, case_count in available_case_dates[anomaly_type].items()
                if case_count >= 2
            }
            missing_dates = required_dates - set(date_counts[(split_name, anomaly_type)])
            if missing_dates and MISSING_DATE_IS_ERROR:
                raise ValueError(
                    f"{split_name}/{anomaly_type} does not cover validated injection dates: "
                    f"{sorted(missing_dates)}."
                )
            if missing_dates:
                target_records = int(split_targets[split_name].get(anomaly_type, 0))
                min_case_records = max(1, target_records // max(1, expected_case_count))
                capacity_limited_dates = {
                    date_name
                    for date_name in missing_dates
                    if not any(
                        len(case_refs) >= min_case_records
                        for case_refs in available_case_groups[anomaly_type].values()
                        if record_date_name(case_refs[0]) == date_name
                    )
                }
                if capacity_limited_dates:
                    warnings.warn(
                        f"{split_name}/{anomaly_type} cannot cover validated injection dates "
                        f"after consistency filtering because no case has the required "
                        f"{min_case_records} records: {sorted(capacity_limited_dates)}.",
                        stacklevel=2,
                    )
                missing_dates -= capacity_limited_dates
            if missing_dates:
                warnings.warn(
                    f"{split_name}/{anomaly_type} does not cover validated injection dates: "
                    f"{sorted(missing_dates)}.",
                    stacklevel=2,
                )
            effective_case_count = (
                1.0 / sum((count / total) ** 2 for count in counts.values())
                if total
                else 0.0
            )
            distribution[split_name][anomaly_type] = {
                "case_count": len(counts),
                "max_case_share": max_share,
                "effective_case_count": effective_case_count,
                "date_counts": dict(sorted(date_counts[(split_name, anomaly_type)].items())),
            }
            if split_name == "train":
                train_case_keys.update(counts)
            else:
                test_case_keys.update(counts)

    overlap = train_case_keys & test_case_keys
    if overlap:
        raise ValueError(f"Train/test injection case overlap after validation: {sorted(overlap)[:5]}")
    return distribution


def validate_selected_trace_separation(selected_refs: Sequence[Mapping[str, Any]]) -> None:
    """Ensure traces are unique within and across final train/test splits."""
    trace_ids_by_split: Dict[str, Set[str]] = {"train": set(), "test": set()}
    for record_ref in selected_refs:
        split_name = clean_text(record_ref.get("split", ""))
        trace_id = clean_text(record_ref.get("trace_id", ""))
        if split_name not in trace_ids_by_split or not trace_id:
            raise ValueError(f"Selected record has invalid split or trace_id: {split_name!r}, {trace_id!r}")
        if trace_id in trace_ids_by_split[split_name]:
            raise ValueError(f"Duplicate {split_name} trace_id after sampling: {trace_id}")
        trace_ids_by_split[split_name].add(trace_id)
    overlap = trace_ids_by_split["train"] & trace_ids_by_split["test"]
    if overlap:
        raise ValueError(f"Train/test trace_id overlap after sampling: {sorted(overlap)[:5]}")


def build_date_topology_stats_from_refs(record_refs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    positive_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    negative_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for record_ref in record_refs:
        if record_has_anomaly(record_ref):
            positive_groups[record_sampling_key(record_ref)].append(dict(record_ref))
        else:
            negative_groups[record_sampling_key(record_ref)].append(dict(record_ref))

    date_names = sorted({date_name for date_name, _ in positive_groups} | {date_name for date_name, _ in negative_groups})
    date_topology_stats = []
    for date_name in date_names:
        positive_signatures = {signature for group_date, signature in positive_groups if group_date == date_name}
        negative_signatures = {signature for group_date, signature in negative_groups if group_date == date_name}
        date_topology_stats.append(
            {
                "date": date_name,
                "topology_count": len(positive_signatures | negative_signatures),
                "positive_topology_count": len(positive_signatures),
                "negative_topology_count": len(negative_signatures),
                "positive_trace_count": sum(len(positive_groups[(date_name, signature)]) for signature in positive_signatures),
                "negative_trace_count": sum(len(negative_groups[(date_name, signature)]) for signature in negative_signatures),
            }
        )
    return date_topology_stats


def iter_loaded_ref_records(
    refs: Sequence[Mapping[str, Any]],
) -> Iterator[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Stream selected evidence once per source shard while retaining only one LLM batch."""
    wanted_by_path: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for ref in refs:
        path_text, line_no = record_ref_key(ref)
        wanted_by_path[path_text][line_no] = dict(ref)
    expected = sum(len(items) for items in wanted_by_path.values())
    yielded = 0
    for path_text, wanted in sorted(wanted_by_path.items()):
        with Path(path_text).open("rt", encoding="utf-8") as file_handle:
            for line_no, line in enumerate(file_handle, 1):
                ref = wanted.get(line_no)
                if ref is None:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path_text}:{line_no}: {exc}") from exc
                yielded += 1
                yield ref, record
                if yielded == expected:
                    return
    if yielded != expected:
        raise FileNotFoundError(f"Could not stream {expected - yielded} candidate records.")


def revalidate_candidate_consistency_refs(
    candidate_refs: Sequence[Dict[str, Any]],
    consistency_filter_path: Union[str, Path],
    validation_llm_path: str,
    revalidate_anomaly_types: Sequence[str],
) -> Tuple[Set[Tuple[str, int]], Dict[str, Any]]:
    """Revalidate selected anomaly types and merge them into an existing cache."""
    consistency_filter_path = Path(consistency_filter_path)
    revalidate_type_set = {
        clean_text(anomaly_type)
        for anomaly_type in revalidate_anomaly_types
        if clean_text(anomaly_type)
    }
    unsupported_types = revalidate_type_set - set(ANOMALY_TYPES)
    if unsupported_types:
        raise ValueError(
            f"Unsupported consistency revalidation anomaly types: {sorted(unsupported_types)}"
        )
    if not revalidate_type_set:
        raise ValueError("At least one anomaly type is required for selective revalidation.")
    if not consistency_filter_path.exists():
        raise FileNotFoundError(
            "Selective consistency revalidation requires an existing cache: "
            f"{consistency_filter_path}"
        )

    cached_results: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with consistency_filter_path.open("rt", encoding="utf-8") as file_handle:
        for line_no, line in enumerate(file_handle, start=1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
                key = (clean_text(result["source_path"]), int(result["line_no"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid consistency cache record at line {line_no}."
                ) from exc
            cached_results[key] = result

    candidate_keys = {record_ref_key(record_ref) for record_ref in candidate_refs}
    merged_results = {
        key: result
        for key, result in cached_results.items()
        if key in candidate_keys
    }
    refs_to_validate = []
    for record_ref in candidate_refs:
        key = record_ref_key(record_ref)
        if (
            key not in merged_results
            or record_anomaly_type(record_ref) in revalidate_type_set
        ):
            refs_to_validate.append(record_ref)
            merged_results.pop(key, None)
    cached_count = len(merged_results)

    newly_validated_count = 0
    temporary_validation_path = consistency_filter_path.with_suffix(
        consistency_filter_path.suffix + ".revalidate.tmp"
    )
    try:
        if refs_to_validate:
            validate_candidate_consistency_refs(
                refs_to_validate,
                temporary_validation_path,
                validation_llm_path,
            )
            with temporary_validation_path.open("rt", encoding="utf-8") as file_handle:
                for line_no, line in enumerate(file_handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        result = json.loads(line)
                        key = (
                            clean_text(result["source_path"]),
                            int(result["line_no"]),
                        )
                    except (
                        json.JSONDecodeError,
                        KeyError,
                        TypeError,
                        ValueError,
                    ) as exc:
                        raise ValueError(
                            "Invalid newly generated consistency result at "
                            f"line {line_no}."
                        ) from exc
                    merged_results[key] = result
                    newly_validated_count += 1
    finally:
        temporary_validation_path.unlink(missing_ok=True)

    missing_keys = candidate_keys - set(merged_results)
    if missing_keys:
        raise ValueError(
            f"Consistency validation produced no result for {len(missing_keys)} candidates."
        )

    merge_path = consistency_filter_path.with_suffix(
        consistency_filter_path.suffix + ".merge.tmp"
    )
    with merge_path.open("wt", encoding="utf-8") as file_handle:
        for idx, record_ref in enumerate(candidate_refs):
            result = dict(merged_results[record_ref_key(record_ref)])
            result["idx"] = idx
            file_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    os.replace(merge_path, consistency_filter_path)

    accepted_keys = {
        key
        for key, result in merged_results.items()
        if result.get("llm_response_valid") is True
        and result.get("evidence_consistent_with_label") is True
    }
    return accepted_keys & candidate_keys, {
        "consistency_output_path": str(consistency_filter_path),
        "consistency_candidate_count": len(candidate_refs),
        "consistency_cached_count": cached_count,
        "consistency_newly_validated_count": newly_validated_count,
        "consistency_revalidated_anomaly_types": sorted(revalidate_type_set),
        "consistent_candidate_count": len(accepted_keys & candidate_keys),
    }


def validate_candidate_consistency_refs(
    candidate_refs: Sequence[Dict[str, Any]],
    consistency_filter_path: Union[str, Path],
    validation_llm_path: str,
    revalidate_anomaly_types: Sequence[str] = (),
) -> Tuple[Set[Tuple[str, int]], Dict[str, Any]]:
    if revalidate_anomaly_types:
        return revalidate_candidate_consistency_refs(
            candidate_refs,
            consistency_filter_path,
            validation_llm_path,
            revalidate_anomaly_types,
        )

    consistency_filter_path = Path(consistency_filter_path)
    consistency_filter_path.parent.mkdir(parents=True, exist_ok=True)
    validation_results: Dict[Tuple[str, int], Dict[str, Any]] = {}
    newly_validated_count = 0
    if candidate_refs:
        validate_batch = load_consistency_validate_batch()
        from utils.llm_utils import BATCH_SIZE, LLMClient
        llm_client = LLMClient(model_path=validation_llm_path, engine="vllm")
        try:
            with consistency_filter_path.open("wt", encoding="utf-8") as file_handle:
                with tqdm(total=len(candidate_refs), desc="Validating sampled candidates", unit="record") as progress:
                    pending: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                    for record_ref, record in iter_loaded_ref_records(candidate_refs):
                        pending.append((record_ref, record))
                        if len(pending) < BATCH_SIZE:
                            continue
                        batch = [
                            (newly_validated_count + offset, Path(record_ref["_source_path"]), int(record_ref["_source_line"]), record)
                            for offset, (record_ref, record) in enumerate(pending)
                        ]
                        results = validate_batch(batch, llm_client)
                        for (record_ref, _record), result in zip(pending, results):
                            file_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                            validation_results[record_ref_key(record_ref)] = result
                            newly_validated_count += 1
                            progress.update(1)
                        file_handle.flush()
                        pending = []
                    if pending:
                        batch = [
                            (newly_validated_count + offset, Path(record_ref["_source_path"]), int(record_ref["_source_line"]), record)
                            for offset, (record_ref, record) in enumerate(pending)
                        ]
                        results = validate_batch(batch, llm_client)
                        for (record_ref, _record), result in zip(pending, results):
                            file_handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                            validation_results[record_ref_key(record_ref)] = result
                            newly_validated_count += 1
                            progress.update(1)
                        file_handle.flush()
        finally:
            llm_client.kill()
    accepted_keys = {
        key for key, result in validation_results.items()
        if result.get("llm_response_valid") is True
        and result.get("evidence_consistent_with_label") is True
    }
    candidate_keys = {record_ref_key(record_ref) for record_ref in candidate_refs}
    accepted_candidate_keys = accepted_keys & candidate_keys
    return accepted_candidate_keys, {
        "consistency_output_path": str(consistency_filter_path),
        "consistency_candidate_count": len(candidate_refs),
        "consistency_newly_validated_count": newly_validated_count,
        "consistent_candidate_count": len(accepted_candidate_keys),
    }


def select_sampled_context_records(
    full_context_dir: Union[str, Path],
    train_size: int,
    test_size: int,
    test_positive_weight: int,
    test_negative_weight: int,
    seed: int,
    filter_by_consistency: bool,
    consistency_oversample_factor: int,
    consistency_filter_path: Union[str, Path],
    validation_llm_path: str,
    display_timezone: Any,
    fault_phase_boundaries_ms: Sequence[int],
    consistency_oversample_factors: Optional[Mapping[str, int]] = None,
    consistency_revalidate_anomaly_types: Sequence[str] = (),
    consistency_promote_case_types: Sequence[str] = (),
    train_positive_weight: int = 1,
    train_negative_weight: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    context_paths = iter_full_context_paths(Path(full_context_dir))
    all_record_refs = [
        record_ref
        for record_ref in iter_full_context_record_refs(context_paths)
        if clean_text(record_ref.get("trace_id", ""))
    ]
    available_counts = count_refs_by_stratum(all_record_refs)
    positive_available = sum(available_counts.get(stratum, 0) for stratum in ANOMALY_TYPES)
    negative_available = available_counts.get(NO_ANOMALY_STRATUM, 0)
    final_split_targets = build_final_split_targets(
        train_size,
        test_size,
        test_positive_weight,
        test_negative_weight,
        train_positive_weight,
        train_negative_weight,
    )
    final_target_total = split_targets_total(final_split_targets)
    date_topology_stats = build_date_topology_stats_from_refs(all_record_refs)
    consistency_stats: Dict[str, Any] = {
        "consistency_output_path": str(consistency_filter_path),
        "consistency_candidate_count": 0,
        "consistency_newly_validated_count": 0,
        "consistent_candidate_count": 0,
    }
    consistency_filtered_positive_count = 0
    consistency_filtered_negative_count = 0

    oversample_factor = consistency_oversample_factor if filter_by_consistency else 1
    candidate_record_refs = build_candidate_refs(
        all_record_refs,
        final_split_targets,
        oversample_factor,
        seed,
        sample_positive_refs=filter_by_consistency,
        display_timezone=display_timezone,
        fault_phase_boundaries_ms=fault_phase_boundaries_ms,
        oversample_factors=consistency_oversample_factors,
    )

    if filter_by_consistency:
        validation_kwargs = {}
        if consistency_revalidate_anomaly_types:
            validation_kwargs["revalidate_anomaly_types"] = (
                consistency_revalidate_anomaly_types
            )
        accepted_candidate_keys, latest_consistency_stats = validate_candidate_consistency_refs(
            candidate_record_refs,
            consistency_filter_path,
            validation_llm_path,
            **validation_kwargs,
        )
        promote_case_types = {
            clean_text(anomaly_type)
            for anomaly_type in consistency_promote_case_types
            if clean_text(anomaly_type)
        }
        if promote_case_types:
            accepted_cases = {
                (
                    record_anomaly_type(record_ref),
                    record_case_key(record_ref),
                )
                for record_ref in candidate_record_refs
                if record_has_anomaly(record_ref)
                and record_anomaly_type(record_ref) in promote_case_types
                and record_ref_key(record_ref) in accepted_candidate_keys
            }
            accepted_candidate_keys |= {
                record_ref_key(record_ref)
                for record_ref in candidate_record_refs
                if record_has_anomaly(record_ref)
                and record_anomaly_type(record_ref) in promote_case_types
                and (
                    record_anomaly_type(record_ref),
                    record_case_key(record_ref),
                ) in accepted_cases
            }
            latest_consistency_stats["consistent_candidate_count"] = len(
                accepted_candidate_keys
            )
        consistency_stats.update(latest_consistency_stats)
        accepted_record_refs = [
            record_ref
            for record_ref in candidate_record_refs
            if record_ref_key(record_ref) in accepted_candidate_keys
        ]
        for record_ref in candidate_record_refs:
            if record_ref_key(record_ref) in accepted_candidate_keys:
                continue
            if record_has_anomaly(record_ref):
                consistency_filtered_positive_count += 1
            else:
                consistency_filtered_negative_count += 1
    else:
        accepted_record_refs = candidate_record_refs

    accepted_record_refs, case_split_stats, validated_positive_refs = reassign_validated_positive_splits(
        accepted_record_refs,
        final_split_targets,
        seed,
    )
    selected_record_refs, selection_stats = sample_fixed_split_refs(
        accepted_record_refs,
        final_split_targets,
        seed,
        display_timezone,
        fault_phase_boundaries_ms,
    )
    if selection_stats.get("shortage_messages"):
        raise ValueError(
            f"Validated {DATASET_NAME} candidates cannot satisfy final targets: "
            + "; ".join(selection_stats["shortage_messages"])
        )
    if len(selected_record_refs) != final_target_total:
        raise ValueError(
            f"Validated {DATASET_NAME} candidates produced "
            f"{len(selected_record_refs)} records for target {final_target_total}."
        )
    validate_selected_trace_separation(selected_record_refs)
    case_distribution_stats = validate_selected_case_distribution(
        selected_record_refs,
        final_split_targets,
        validated_positive_refs,
    )
    selected_records = load_selected_full_context_records(selected_record_refs)

    stats = {
        "target_total": final_target_total,
        "positive_available": positive_available,
        "negative_available": negative_available,
        "positive_target": selection_stats.get("positive_target", 0),
        "negative_target": selection_stats.get("negative_target", 0),
        "positive_selected": selection_stats.get("positive_selected", 0),
        "negative_selected": selection_stats.get("negative_selected", 0),
        "selected_dates_by_split_stratum": selection_stats.get(
            "selected_dates_by_split_stratum", {}
        ),
        "final_split_targets": final_split_targets,
        "selected_by_split_stratum": selection_stats.get("selected_by_split_stratum", {}),
        "case_distribution_by_split_type": case_distribution_stats,
        "consistency_oversample_factor": oversample_factor,
        "consistency_oversample_factors": dict(consistency_oversample_factors or {}),
        "consistency_filtered_positive_count": consistency_filtered_positive_count,
        "consistency_filtered_negative_count": consistency_filtered_negative_count,
        "date_topology_stats": date_topology_stats,
        "full_context_file_count": len(context_paths),
        **case_split_stats,
        **consistency_stats,
    }
    return selected_records, stats


def drop_internal_split_fields(record: Dict[str, Any]) -> Dict[str, Any]:
    clean_record = dict(record)
    clean_record.pop(SPLIT_CASE_KEYS_FIELD, None)
    return clean_record


def write_jsonl_records(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    temp_path = path.with_suffix(".jsonl.tmp")
    with temp_path.open("wt", encoding="utf-8") as file_handle:
        for record in records:
            file_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp_path, path)


def print_sample_split_label_stats(split_name: str, records: Sequence[Dict[str, Any]]) -> None:
    positive_count = 0
    anomaly_type_counts: Counter[str] = Counter()
    for record in records:
        label = record.get("label") or {}
        if not label.get("has_anomaly"):
            continue
        positive_count += 1
        anomaly_type = clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN"
        anomaly_type_counts[anomaly_type] += 1

    negative_count = len(records) - positive_count
    type_text = ", ".join(
        f"{anomaly_type}={anomaly_type_counts.get(anomaly_type, 0)}"
        for anomaly_type in ANOMALY_TYPES
    )
    extra_types = sorted(set(anomaly_type_counts) - set(ANOMALY_TYPES))
    if extra_types:
        type_text = f"{type_text}, " + ", ".join(
            f"{anomaly_type}={anomaly_type_counts[anomaly_type]}" for anomaly_type in extra_types
        )
    print(
        f"{split_name} label stats: positive={positive_count}, negative={negative_count}; "
        f"anomaly_types: {type_text}"
    )


def write_sampled_context_records(
    records: Sequence[Dict[str, Any]],
    output_dir: Union[str, Path],
    train_path: Union[str, Path],
    test_path: Union[str, Path],
    print_stats: bool = True,
) -> Path:
    """Write sampled context evidence using split labels assigned during sampling."""
    output_dir = Path(output_dir)
    train_path = Path(train_path)
    test_path = Path(test_path)
    os.makedirs(output_dir, exist_ok=True)
    missing_split_count = sum(1 for record in records if clean_text(record.get("split", "")) not in {"train", "test"})
    if missing_split_count:
        raise ValueError(f"{missing_split_count} sampled records are missing train/test split labels.")

    train_records = [drop_internal_split_fields(record) for record in records if record.get("split") == "train"]
    test_records = [drop_internal_split_fields(record) for record in records if record.get("split") == "test"]

    write_jsonl_records(train_path, train_records)
    write_jsonl_records(test_path, test_records)
    if print_stats:
        print_sample_split_label_stats("Train", train_records)
        print_sample_split_label_stats("Test", test_records)
    return train_path


@dataclass(frozen=True)
class SamplingSpec:
    dataset_name: str
    anomaly_types: Tuple[str, ...]
    clean_text_fn: Any
    label_adapter: Any
    consistency_validator_loader: Any
    case_key_min_parts: int = 4
    require_case_id_prefix: bool = False
    missing_date_is_error: bool = False


def create_sampling_api(spec: SamplingSpec) -> SimpleNamespace:
    """Create an isolated sampling API configured for one dataset."""
    namespace = dict(globals())
    function_items = [
        (name, value)
        for name, value in globals().items()
        if isinstance(value, FunctionType)
        and value.__module__ == __name__
        and name not in {"create_sampling_api"}
    ]
    for name, value in function_items:
        cloned = FunctionType(
            value.__code__, namespace, name, value.__defaults__, value.__closure__
        )
        cloned.__kwdefaults__ = value.__kwdefaults__
        cloned.__annotations__ = dict(value.__annotations__)
        cloned.__dict__.update(value.__dict__)
        namespace[name] = cloned

    anomaly_types = tuple(spec.anomaly_types)
    namespace.update(
        ANOMALY_TYPES=anomaly_types,
        SAMPLE_TRAIN_BALANCED_STRATA=(NO_ANOMALY_STRATUM, *anomaly_types),
        DATASET_NAME=spec.dataset_name,
        CASE_KEY_MIN_PARTS=spec.case_key_min_parts,
        REQUIRE_CASE_ID_PREFIX=spec.require_case_id_prefix,
        MISSING_DATE_IS_ERROR=spec.missing_date_is_error,
        clean_text=spec.clean_text_fn,
        adapt_sampling_label=spec.label_adapter,
        load_consistency_validate_batch=spec.consistency_validator_loader,
    )
    api = SimpleNamespace(
        **{name: namespace[name] for name, _value in function_items},
        NO_ANOMALY_STRATUM=NO_ANOMALY_STRATUM,
        SAMPLE_TRAIN_BALANCED_STRATA=namespace["SAMPLE_TRAIN_BALANCED_STRATA"],
    )
    api._namespace = namespace
    return api
