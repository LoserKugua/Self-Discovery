import ast
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Pattern, Sequence, Set, Tuple, Union

import numpy as np

from helper.aiops2025_io import (
    KPI_DISPLAY_NAMES,
    LOG_DURATION_PATTERN,
    LOG_HEX_PATTERN,
    LOG_IMPORTANCE_KEYWORDS,
    LOG_UUID_PATTERN,
    LOW_VARIATION_METRIC_REGEXES,
    STATIC_LOW_SIGNAL_METRIC_REGEXES,
    ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES,
    build_log_row_indexes,
    build_metric_row_indexes,
    build_trace_topology_name,
    build_trace_topology_signature,
    clean_log_text,
    clean_text,
    collect_date_metric_log_rows,
    collect_date_trace_requests,
    compact_timestamp_list,
    entity_match_keys,
    format_timestamp,
    get_trace_window_records,
    load_aiops_2025_groundtruth,
    metric_context_window_ms,
    normalize_entity_name_for_match,
    slice_rows_by_time,
    split_case_keys,
    timestamp_to_second_key,
    trace_span_direct_metric_keys,
    trace_span_service_keys,
)
from helper.trace_rendering import metric_entity_fields, render_trace_spans, semantic_entity_fields
from utils.encoding_utils import timeseries_encoding, timeseries_to_list

SPLIT_CASE_KEYS_FIELD = "_split_case_keys"

STRUCTURED_LOG_SEVERITY_KEYS = ("severity", "level", "log.level", "log_level")
STRUCTURED_LOG_MESSAGE_KEYS = ("message", "msg", "logEvent", "event")
STRUCTURED_LOG_METHOD_KEYS = ("method", "http.method", "http.req.method", "request.method")
STRUCTURED_LOG_PATH_KEYS = ("path", "url", "uri", "http.path", "http.req.path", "request.path")
STRUCTURED_LOG_STATUS_KEYS = ("status", "status_code", "http.status", "http.res.status", "http.resp.status", "response.status")
STRUCTURED_LOG_VOLATILE_KEYS = {
    "@timestamp", "timestamp", "time", "datetime", "date", "pid", "hostname", "host",
    "name", "v", "version", "id", "session", "request_id", "requestid", "req_id", "trace_id", "traceid",
    "span_id", "spanid", "parent_span_id", "correlation_id", "http.req.id",
    "took_ms", "duration_ms", "latency_ms", "elapsed_ms", "http.resp.took_ms",
}
STRUCTURED_LOG_ID_KEY_PATTERN = re.compile(r"(?:^|[._-])(request|req|trace|span|correlation)[._-]?id$", re.I)
PRODUCT_IDS_PATTERN = re.compile(r"product_ids?\s*[:=]\s*\[(?P<ids>[^\]]*)\]", re.I)
ITEM_QUANTITY_PATTERN = re.compile(r"quantity\s*[:=]\s*(?P<quantity>\d+)", re.I)
HTTP_METHOD_PATTERN = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(?P<path>/\S*)", re.I)
HTTP_STATUS_PATTERN = re.compile(r"\b(?:status|status_code|code)\s*[:=]\s*(?P<status>[1-5]\d\d)\b", re.I)

# Metric filtering and rendering helpers
def format_metric_name_for_prompt(metric_name: Any) -> str:
    """Expand short KPI names for evidence text."""
    normalized_name = clean_text(metric_name).strip()
    return KPI_DISPLAY_NAMES.get(normalized_name.lower(), normalized_name)


def metric_entry_name(metric_entry: Dict[str, Any]) -> str:
    """Return the cleaned metric name."""
    return clean_text(metric_entry.get("metric_name", ""))


def metric_entry_values(metric_entry: Dict[str, Any]) -> List[float]:
    """Return numeric values for one metric entry."""
    return [float(value) for value in metric_entry.get("values", ()) if value not in (None, "")]


def metric_entry_name_matches(metric_entry: Dict[str, Any], regexes: Sequence[Pattern]) -> bool:
    """Check whether the metric name matches any regex."""
    metric_name = metric_entry_name(metric_entry)
    return any(regex.search(metric_name) for regex in regexes)


def metric_entry_is_all_zero(metric_entry: Dict[str, Any]) -> bool:
    values = metric_entry_values(metric_entry)
    return bool(values) and all(abs(value) <= 1e-12 for value in values)


def metric_entry_is_near_constant(
    metric_entry: Dict[str, Any],
    low_variation_relative_range: float,
) -> bool:
    values = metric_entry_values(metric_entry)
    if len(values) <= 1:
        return True
    min_value = min(values)
    max_value = max(values)
    scale = max(1.0, abs(min_value), abs(max_value))
    return (max_value - min_value) <= low_variation_relative_range * scale


def metric_entry_has_error_or_failure_signal(metric_entry: Dict[str, Any]) -> bool:
    metric_name = metric_entry_name(metric_entry).lower()
    return any(keyword in metric_name for keyword in ("error", "fail", "timeout", "unhealth", "down"))


def metric_entry_has_high_filesystem_usage(metric_entry: Dict[str, Any]) -> bool:
    """Keep saturated filesystem usage even when it is nearly constant."""
    if metric_entry_name(metric_entry).lower() != "node_filesystem_usage_rate":
        return False
    values = metric_entry_values(metric_entry)
    return bool(values) and max(values) >= 85.0


def metric_entry_has_critical_level(metric_entry: Dict[str, Any]) -> bool:
    """Keep stable values that already indicate a likely AIOps2025 fault."""
    metric_name = metric_entry_name(metric_entry).lower()
    values = metric_entry_values(metric_entry)
    if not values:
        return False

    if metric_name.endswith("server_is_up"):
        return min(values) <= 0.0
    if metric_name == "pod_processes":
        return min(values) <= 0.0
    if metric_name == "node_cpu_usage_rate":
        return max(values) >= 70.0
    if metric_name == "pod_cpu_usage":
        return max(values) >= 0.10
    if metric_name == "node_memory_usage_rate":
        return max(values) >= 80.0
    if metric_name == "node_memory_memavailable_bytes":
        return min(values) <= 1024 ** 3
    if metric_name == "io_util":
        return max(values) >= 0.80
    if metric_name == "rrt":
        return max(values) >= 10_000.0
    if metric_name == "rrt_max":
        return max(values) >= 200_000.0
    return False


def metric_entry_is_raw_network_counter(metric_entry: Dict[str, Any]) -> bool:
    """Drop traffic-volume counters that do not diagnose loss, delay, or corruption."""
    return bool(re.search(
        r"^(?:node|pod)_network_(?:receive|transmit)_(?:bytes|packets)(?:_total)?$",
        metric_entry_name(metric_entry),
        re.I,
    ))


def metric_entry_is_monotonic_uptime(metric_entry: Dict[str, Any]) -> bool:
    """Drop normal monotonic uptime while retaining resets as restart evidence."""
    metric_name = metric_entry_name(metric_entry).lower()
    if not (metric_name.endswith("uptime") or metric_name.endswith("uptime_seconds")):
        return False
    values = metric_entry_values(metric_entry)
    return len(values) > 1 and all(
        current >= previous
        for previous, current in zip(values, values[1:])
    )


def metric_entry_should_keep(
    metric_entry: Dict[str, Any],
    low_variation_relative_range: float,
) -> bool:
    """Apply conservative AIOps2025 metric filtering rules."""
    values = metric_entry_values(metric_entry)
    if len(values) <= 1 or len(metric_entry.get("value_timestamps", ())) <= 1:
        return False
    has_critical_level = metric_entry_has_critical_level(metric_entry)
    if metric_entry_name_matches(metric_entry, STATIC_LOW_SIGNAL_METRIC_REGEXES) and not has_critical_level:
        return False
    if metric_entry_is_raw_network_counter(metric_entry):
        return False
    if metric_entry_is_monotonic_uptime(metric_entry):
        return False
    if metric_entry_is_all_zero(metric_entry) and (
        not metric_entry.get("_is_service_kpi")
        or metric_entry_name_matches(metric_entry, ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES)
    ) and not has_critical_level:
        return False
    if (
        metric_entry_is_near_constant(metric_entry, low_variation_relative_range)
        and metric_entry_name_matches(metric_entry, LOW_VARIATION_METRIC_REGEXES)
        and not metric_entry_has_error_or_failure_signal(metric_entry)
        and not metric_entry_has_high_filesystem_usage(metric_entry)
        and not has_critical_level
    ):
        return False
    return True


def metric_entry_entity_names(metric_entry: Dict[str, Any]) -> Set[str]:
    names = {
        clean_text(member)
        for member in metric_entry.get("entity_members", ())
        if clean_text(member)
    }
    entity_name = clean_text(metric_entry.get("entity_name", ""))
    if entity_name:
        names.add(entity_name)
    return names


def metric_entry_qualifier_items(metric_entry: Mapping[str, Any]) -> Tuple[Tuple[str, str], ...]:
    """Return normalized qualifier items for identity and prompt display."""
    return tuple(sorted(
        (clean_text(key), clean_text(value))
        for key, value in (metric_entry.get("metric_qualifiers", {}) or {}).items()
        if clean_text(key) and clean_text(value)
    ))


def metric_entry_exact_duplicate_key(metric_entry: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        metric_entry_name(metric_entry),
        metric_entry_qualifier_items(metric_entry),
        bool(metric_entry.get("_is_service_kpi")),
        tuple(int(timestamp_ms) for timestamp_ms in metric_entry.get("value_timestamps", ())),
        tuple(round(float(value), 12) for value in metric_entry.get("values", ())),
    )


def merge_metric_entity_members(target_entry: Dict[str, Any], source_entry: Dict[str, Any]) -> None:
    members = sorted(metric_entry_entity_names(target_entry) | metric_entry_entity_names(source_entry))
    target_entry["entity_members"] = members
    if len(members) == 1:
        target_entry["entity_name"] = members[0]


def group_exact_duplicate_metric_candidates(metric_entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for entry in metric_entries:
        copied = dict(entry)
        duplicate_key = metric_entry_exact_duplicate_key(copied)
        existing = grouped.get(duplicate_key)
        if existing is None:
            grouped[duplicate_key] = copied
        else:
            merge_metric_entity_members(existing, copied)
    compacted = list(grouped.values())
    compacted.sort(
        key=lambda entry: (
            build_metric_entity_label(entry),
            build_metric_name_label(entry),
            clean_text(entry.get("metric_key", "")),
        )
    )
    return compacted


def build_metric_entity_label(metric_entry: Dict[str, Any]) -> str:
    """Render one metric entity label for prompt display."""
    members = [
        clean_text(member)
        for member in metric_entry.get("entity_members", ())
        if clean_text(member)
    ]
    if len(members) > 6:
        return f"{', '.join(members[:6])}, ... (+{len(members) - 6} more)"
    if len(members) > 1:
        return ", ".join(members)
    if members:
        return members[0]
    return clean_text(metric_entry.get("entity_name", "")) or "unknown"


def build_metric_name_label(metric_entry: Dict[str, Any]) -> str:
    """Render one metric name label for prompt display."""
    metric_name = format_metric_name_for_prompt(metric_entry_name(metric_entry))
    qualifier_items = metric_entry_qualifier_items(metric_entry)
    if not qualifier_items:
        return metric_name
    qualifier_text = ", ".join(f"{key}={value}" for key, value in qualifier_items)
    return f"{metric_name} ({qualifier_text})"


# Evidence selection helpers
def build_pod_node_map(metric_rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Build a date-local exact pod -> node map from metric labels only."""
    pod_node_counts: Dict[str, Counter] = defaultdict(Counter)
    for row in metric_rows:
        if clean_text(row.get("_metric_scope", "")) != "pod":
            continue
        pod_key = normalize_entity_name_for_match(row.get("_pod_key", ""))
        node_key = normalize_entity_name_for_match(row.get("_node_key", ""))
        if pod_key and node_key:
            pod_node_counts[pod_key][node_key] += 1
    return {
        pod_key: node_counts.most_common(1)[0][0]
        for pod_key, node_counts in pod_node_counts.items()
        if node_counts
    }


def collect_span_metric_candidates(
    metric_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_entity: Mapping[str, Sequence[int]],
    metric_rows_by_service: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_service: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
    pod_node_map: Mapping[str, str],
    low_variation_relative_range: float,
) -> List[Dict[str, Any]]:
    """Collect pod/service metrics around spans; add node context only via exact pod->node."""
    metric_map: Dict[str, Dict[str, Any]] = {}
    seen_points: Set[Any] = set()

    def append_metric_row(row: Dict[str, Any]) -> None:
        timestamp_ms = int(row["timestamp_ms"])
        value = float(row["value"])
        point_key = (row["metric_key"], timestamp_ms, value)
        if point_key in seen_points:
            return
        seen_points.add(point_key)

        metric_entry = metric_map.setdefault(
            row["metric_key"],
            {
                "metric_key": row["metric_key"],
                "entity_name": row["entity_name"],
                "metric_name": row["metric_name"],
                "metric_qualifiers": dict(row.get("metric_qualifiers", {})),
                "values": [],
                "value_timestamps": [],
                "latest_timestamp_ms": timestamp_ms,
                "_is_service_kpi": bool(row["_is_service_kpi"]),
                "_metric_scope": clean_text(row.get("_metric_scope", "")),
            },
        )
        metric_entry["values"].append(value)
        metric_entry["value_timestamps"].append(timestamp_ms)
        metric_entry["latest_timestamp_ms"] = max(int(metric_entry.get("latest_timestamp_ms", timestamp_ms)), timestamp_ms)

    for span in trace_spans:
        span_timestamp_ms = int(span.get("timestamp_ms", 0))
        window_start_ms, window_end_ms = metric_context_window_ms(span_timestamp_ms)

        for span_entity in sorted(trace_span_direct_metric_keys(span)):
            entity_rows = metric_rows_by_entity.get(span_entity, ())
            entity_timestamps = metric_timestamps_by_entity.get(span_entity, ())
            for row in slice_rows_by_time(entity_rows, entity_timestamps, window_start_ms, window_end_ms):
                append_metric_row(row)

        node_entity = normalize_entity_name_for_match(span.get("node_name", ""))
        if not node_entity:
            pod_key = normalize_entity_name_for_match(span.get("pod_name", ""))
            node_entity = pod_node_map.get(pod_key, "") if pod_key else ""
        if node_entity:
            node_rows = metric_rows_by_entity.get(node_entity, ())
            node_timestamps = metric_timestamps_by_entity.get(node_entity, ())
            for row in slice_rows_by_time(node_rows, node_timestamps, window_start_ms, window_end_ms):
                append_metric_row(row)

        for service_key in sorted(trace_span_service_keys(span)):
            service_rows = metric_rows_by_service.get(service_key, ())
            service_timestamps = metric_timestamps_by_service.get(service_key, ())
            for row in slice_rows_by_time(service_rows, service_timestamps, window_start_ms, window_end_ms):
                append_metric_row(row)

    for metric_entry in metric_map.values():
        ordered_points = sorted(
            zip(metric_entry["value_timestamps"], metric_entry["values"]),
            key=lambda point: (point[0], point[1]),
        )
        metric_entry["value_timestamps"] = [timestamp for timestamp, _ in ordered_points]
        metric_entry["values"] = [value for _, value in ordered_points]

    metric_candidates = sorted(
        (dict(entry) for entry in metric_map.values()),
        key=lambda entry: (
            build_metric_entity_label(entry),
            build_metric_name_label(entry),
            clean_text(entry.get("metric_key", "")),
        ),
    )
    kept_metrics = [
        dict(entry)
        for entry in metric_candidates
        if metric_entry_should_keep(entry, low_variation_relative_range)
    ]
    return group_exact_duplicate_metric_candidates(kept_metrics)


def log_aggregation_bucket_start(timestamp_ms: int, bucket_ms: int) -> int:
    if bucket_ms <= 0:
        return timestamp_ms
    return timestamp_ms - (timestamp_ms % bucket_ms)


def _structured_log_value(fields: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = fields.get(key.lower())
        if value not in (None, ""):
            return value
    return ""


def normalize_log_message_for_grouping(message: Any) -> str:
    """Normalize volatile identifiers while retaining anomaly-relevant values."""
    normalized = clean_log_text(message)

    def replace_product_ids(match: Any) -> str:
        product_ids = [
            item.strip().strip("'\\\"")
            for item in match.group("ids").split(",")
            if item.strip().strip("'\\\"")
        ]
        return f"product_ids_count={len(product_ids)}"

    quantities = [int(match.group("quantity")) for match in ITEM_QUANTITY_PATTERN.finditer(normalized)]
    normalized = PRODUCT_IDS_PATTERN.sub(replace_product_ids, normalized)
    if quantities and ("items" in normalized.lower() or len(quantities) > 1):
        normalized = ITEM_QUANTITY_PATTERN.sub("quantity=<quantity>", normalized)
        normalized += f"; items_count={len(quantities)}; total_quantity={sum(quantities)}"
    normalized = re.sub(
        r"\b(?P<kind>user|product|order)id\s*=\s*[a-z0-9_-]+",
        lambda match: f"{match.group('kind')}Id=<id>",
        normalized,
        flags=re.I,
    )
    normalized = LOG_UUID_PATTERN.sub("<uuid>", normalized)
    normalized = LOG_HEX_PATTERN.sub("@<hex>", normalized)
    normalized = LOG_DURATION_PATTERN.sub("<duration>", normalized)
    return normalized


def parse_structured_log_fields(
    log_entry: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Parse JSON-like Filebeat messages and discard volatile envelope fields."""
    log_value = clean_log_text(log_entry.get("value", ""))
    if not (log_value.startswith("{") and log_value.endswith("}")):
        return None
    try:
        payload = json.loads(log_value)
    except json.JSONDecodeError:
        try:
            payload = ast.literal_eval(log_value)
        except (SyntaxError, ValueError):
            return None
    if not isinstance(payload, Mapping):
        return None

    fields = {clean_text(key).lower(): value for key, value in payload.items()}
    severity = clean_text(_structured_log_value(fields, STRUCTURED_LOG_SEVERITY_KEYS)).upper()
    message = normalize_log_message_for_grouping(
        _structured_log_value(fields, STRUCTURED_LOG_MESSAGE_KEYS),
    )
    method = clean_text(_structured_log_value(fields, STRUCTURED_LOG_METHOD_KEYS)).upper()
    path = clean_text(_structured_log_value(fields, STRUCTURED_LOG_PATH_KEYS)).split("?", 1)[0]
    status = clean_text(_structured_log_value(fields, STRUCTURED_LOG_STATUS_KEYS))
    if not message:
        stable_parts = []
        excluded_keys = {
            *(key.lower() for key in STRUCTURED_LOG_SEVERITY_KEYS),
            *(key.lower() for key in STRUCTURED_LOG_MESSAGE_KEYS),
            *(key.lower() for key in STRUCTURED_LOG_METHOD_KEYS),
            *(key.lower() for key in STRUCTURED_LOG_PATH_KEYS),
            *(key.lower() for key in STRUCTURED_LOG_STATUS_KEYS),
        }
        for key, value in sorted(fields.items()):
            if (
                key in excluded_keys
                or key in STRUCTURED_LOG_VOLATILE_KEYS
                or STRUCTURED_LOG_ID_KEY_PATTERN.search(key)
            ):
                continue
            stable_parts.append(f"{key}={normalize_log_message_for_grouping(value)}")
        message = "; ".join(stable_parts) or "structured log"

    http_parts = []
    if method:
        http_parts.append(f"method={method}")
    if path:
        http_parts.append(f"path={path}")
    if status:
        http_parts.append(f"status={status}")
    if http_parts:
        message = f"{message}; http " + "; ".join(http_parts)

    return {
        "severity": severity,
        "message": message,
        "method": method,
        "path": path,
        "status": status,
    }


def log_entry_is_important(
    log_entry: Mapping[str, Any],
    message: str = "",
    severity: str = "",
) -> bool:
    """Keep abnormal logs separate without matching volatile JSON field names."""
    normalized_severity = clean_text(severity).lower()
    if normalized_severity in {"warn", "warning", "error", "severe", "fatal", "critical", "panic"}:
        return True
    text = message or f"{clean_text(log_entry.get('log_name', ''))} {clean_text(log_entry.get('value', ''))}"
    return any(keyword in text.lower() for keyword in LOG_IMPORTANCE_KEYWORDS)


def new_compacted_log_entry(
    row: Dict[str, Any],
    value: str,
    severity: str = "",
) -> Dict[str, Any]:
    timestamp_ms = int(row["timestamp_ms"])
    compacted = dict(row)
    compacted["timestamp_end_ms"] = timestamp_ms
    compacted["repeat_count"] = 0
    compacted["value"] = value
    if severity:
        compacted["severity"] = severity
    return compacted


def add_log_to_compacted_entry(
    compacted: Dict[str, Any],
    row: Dict[str, Any],
) -> None:
    timestamp_ms = int(row["timestamp_ms"])
    compacted["timestamp_ms"] = min(int(compacted["timestamp_ms"]), timestamp_ms)
    compacted["timestamp_end_ms"] = max(int(compacted.get("timestamp_end_ms", timestamp_ms)), timestamp_ms)
    compacted["repeat_count"] = int(compacted.get("repeat_count", 0)) + 1


def compact_span_log_candidates(
    log_entries: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> List[Dict[str, Any]]:
    """Aggregate structured routine logs by stable templates; retain abnormal rows."""
    grouped_entries: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in log_entries:
        timestamp_ms = int(row["timestamp_ms"])
        entity_name = clean_text(row.get("cmdb_id", ""))
        log_name = clean_text(row.get("log_name", ""))
        structured = parse_structured_log_fields(row)

        if structured:
            normalized_message = structured["message"]
            severity = structured["severity"]
            status = structured["status"]
            template_parts = (
                structured["method"],
                structured["path"],
                status,
            )
        else:
            normalized_message = normalize_log_message_for_grouping(row.get("value", ""))
            severity = ""
            status = ""
            method_match = HTTP_METHOD_PATTERN.search(normalized_message)
            status_match = HTTP_STATUS_PATTERN.search(normalized_message)
            template_parts = (
                method_match.group(1).upper() if method_match else "",
                method_match.group("path").split("?", 1)[0] if method_match else "",
                status_match.group("status") if status_match else "",
            )

        important = log_entry_is_important(row, normalized_message, severity)
        bucket_start_ms = timestamp_ms if important else log_aggregation_bucket_start(
            timestamp_ms,
            log_aggregation_bucket_ms,
        )
        group_key = (
            "important" if important else "routine",
            entity_name,
            log_name,
            bucket_start_ms,
            severity,
            normalized_message,
            *template_parts,
        )
        grouped_entry = grouped_entries.setdefault(
            group_key,
            new_compacted_log_entry(row, normalized_message, severity),
        )
        add_log_to_compacted_entry(grouped_entry, row)

    compacted_entries = list(grouped_entries.values())
    compacted_entries.sort(
        key=lambda entry: (
            int(entry.get("timestamp_ms", 0)),
            clean_text(entry.get("cmdb_id", "")),
            clean_text(entry.get("log_name", "")),
            clean_text(entry.get("severity", "")),
            clean_text(entry.get("value", "")),
        )
    )
    return compacted_entries


def collect_span_log_candidates(
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> List[Dict[str, Any]]:
    """Collect same-entity logs within each span's wall-clock seconds."""
    selected_logs = []
    selected_log_keys: Set[Any] = set()

    for span in trace_spans:
        span_keys = set(span.get("_entity_keys", ())) or entity_match_keys(span.get("cmdb_id", ""), span.get("service_name", ""))
        if not span_keys:
            continue

        span_start_second = timestamp_to_second_key(span.get("timestamp_ms", 0))
        span_end_second = timestamp_to_second_key(
            max(
                int(span.get("timestamp_ms", 0)),
                int(span.get("span_end_ms", span.get("timestamp_ms", 0))),
            )
        )
        if span_end_second < span_start_second:
            span_start_second, span_end_second = span_end_second, span_start_second

        window_start_ms = span_start_second * 1000
        window_end_ms = span_end_second * 1000 + 999
        span_namespace_key = normalize_entity_name_for_match(span.get("namespace", "")) or clean_text(span.get("_namespace_key", ""))

        for span_entity in sorted(span_keys):
            entity_logs = log_rows_by_entity.get(span_entity, ())
            entity_timestamps = log_timestamps_by_entity.get(span_entity, ())
            for row in slice_rows_by_time(entity_logs, entity_timestamps, window_start_ms, window_end_ms):
                row_namespace_key = clean_text(row.get("_namespace_key", ""))
                if span_namespace_key and row_namespace_key and span_namespace_key != row_namespace_key:
                    continue

                log_key = row.get("_row_index")
                if log_key in selected_log_keys:
                    continue
                selected_log_keys.add(log_key)
                selected_logs.append(dict(row))

    selected_logs.sort(
        key=lambda entry: (
            int(entry.get("timestamp_ms", 0)),
            clean_text(entry.get("cmdb_id", "")),
            clean_text(entry.get("log_name", "")),
            clean_text(entry.get("value", "")),
        ),
    )
    return compact_span_log_candidates(
        selected_logs,
        log_aggregation_bucket_ms,
    )


def format_log_timestamp(log_entry: Dict[str, Any]) -> str:
    """Render a single timestamp or compacted timestamp range for logs."""
    start_ms = int(log_entry["timestamp_ms"])
    end_ms = int(log_entry.get("timestamp_end_ms", start_ms))
    start_text = format_timestamp(start_ms)
    if end_ms <= start_ms:
        return start_text
    return f"{start_text} to {format_timestamp(end_ms)}"


def format_log_rows(log_rows: Sequence[Dict[str, Any]]) -> str:
    """Render selected logs into a stable multi-line block."""
    if not log_rows:
        return "None"

    lines = []
    for idx, row in enumerate(log_rows):
        row["log_id"] = f"L{idx:02d}"
        entity_name = clean_text(row.get("cmdb_id", "")) or "unknown"
        log_name = clean_text(row.get("log_name", ""))
        severity = clean_text(row.get("severity", ""))
        severity_text = f", severity={severity}" if severity else ""
        count_text = ""
        repeat_count = int(row.get("repeat_count", 1) or 1)
        if repeat_count > 1:
            count_text = f", count={repeat_count}"
        lines.append(
            f"[{row['log_id']}] timestamp={format_log_timestamp(row)}, "
            f"{semantic_entity_fields(dataset='aiops2025', entity_name=entity_name, service_name=row.get('service_name', ''), pod_name=row.get('pod_name', ''), node_name=row.get('node_name', ''))}, "
            f"log_name={log_name}{severity_text}{count_text}, "
            f"message={row['value']}"
        )
    return "\n".join(lines)


# Metric prompt rendering helpers
AIOPS2025_METRIC_FOLD_DEFINITIONS: Dict[str, Tuple[str, str, int]] = {
    # Service request health. Keep counts, ratios, and latency in separate families.
    "request": ("ServiceTraffic", "Request", 0),
    "response": ("ServiceTraffic", "Response", 1),
    "error": ("ServiceTraffic", "Error", 2),
    "client_error": ("ServiceTraffic", "ClientError", 3),
    "server_error": ("ServiceTraffic", "ServerError", 4),
    "timeout": ("ServiceTraffic", "Timeout", 5),
    "error_ratio": ("ServiceErrorRatio", "ErrorRatio", 0),
    "client_error_ratio": ("ServiceErrorRatio", "ClientErrorRatio", 1),
    "server_error_ratio": ("ServiceErrorRatio", "ServerErrorRatio", 2),
    "rrt": ("ServiceLatency", "RRT", 0),
    "rrt_max": ("ServiceLatency", "RRTMax", 1),
    # Pod/container resource families.
    "pod_cpu_usage": ("PodResource", "CPUUsage", 0),
    "pod_memory_working_set_bytes": ("PodResource", "MemoryWorkingSetBytes", 1),
    "pod_processes": ("PodResource", "Processes", 2),
    "pod_network_receive_bytes": ("PodNetwork", "ReceiveBytes", 0),
    "pod_network_receive_packets": ("PodNetwork", "ReceivePackets", 1),
    "pod_network_transmit_bytes": ("PodNetwork", "TransmitBytes", 2),
    "pod_network_transmit_packets": ("PodNetwork", "TransmitPackets", 3),
    "pod_fs_reads_bytes": ("PodFilesystem", "ReadsBytes", 0),
    "pod_fs_writes_bytes": ("PodFilesystem", "WritesBytes", 1),
    # Node families. Qualifiers such as device and mountpoint are part of the group key.
    "node_memory_usage_rate": ("NodeMemory", "UsageRate", 0),
    "node_memory_memavailable_bytes": ("NodeMemory", "MemAvailableBytes", 1),
    "node_filesystem_usage_rate": ("NodeFilesystem", "UsageRate", 0),
    "node_filesystem_free_bytes": ("NodeFilesystem", "FreeBytes", 1),
    "io_util": ("NodeDiskIO", "IOUtil", 0),
    "node_disk_read_bytes_total": ("NodeDiskIO", "ReadBytesTotal", 1),
    "node_disk_written_bytes_total": ("NodeDiskIO", "WrittenBytesTotal", 2),
    "node_disk_read_time_seconds_total": ("NodeDiskIO", "ReadTimeSecondsTotal", 3),
    "node_disk_write_time_seconds_total": ("NodeDiskIO", "WriteTimeSecondsTotal", 4),
    "node_network_receive_bytes_total": ("NodeNetwork", "ReceiveBytesTotal", 0),
    "node_network_receive_packets_total": ("NodeNetwork", "ReceivePacketsTotal", 1),
    "node_network_transmit_bytes_total": ("NodeNetwork", "TransmitBytesTotal", 2),
    "node_network_transmit_packets_total": ("NodeNetwork", "TransmitPacketsTotal", 3),
}


def metric_family_fold_info(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str, int]]:
    """Return the explicit AIOps2025 family, member name, and display order."""
    return AIOPS2025_METRIC_FOLD_DEFINITIONS.get(metric_entry_name(metric_entry).lower())


def metric_family_fold_sort_key(metric_entry: Dict[str, Any]) -> Tuple[int, str, str]:
    fold_info = metric_family_fold_info(metric_entry)
    if fold_info is None:
        return (99, metric_entry_name(metric_entry), clean_text(metric_entry.get("metric_id", "")))
    _, member_name, order = fold_info
    return (order, member_name, clean_text(metric_entry.get("metric_id", "")))


def metric_timestamp_text(metric_entry: Mapping[str, Any]) -> str:
    """Render one metric's timestamps with full millisecond precision."""
    metric_timestamps = metric_entry.get("value_timestamps", [])
    return compact_timestamp_list(metric_timestamps)


def metric_fold_identity(metric_entry: Dict[str, Any], family_name: str) -> Tuple[Any, ...]:
    """Keep folding inside one exact entity set, qualifier set, and metric family."""
    return (
        tuple(sorted(metric_entry_entity_names(metric_entry))),
        metric_entry_qualifier_items(metric_entry),
        family_name,
    )


def metric_fold_name(family_name: str, metric_entry: Dict[str, Any]) -> str:
    """Hoist shared qualifiers to the folded family label without dropping them."""
    qualifiers = metric_entry_qualifier_items(metric_entry)
    if not qualifiers:
        return family_name
    qualifier_text = ", ".join(f"{key}={value}" for key, value in qualifiers)
    return f"{family_name}[{qualifier_text}]"


def order_metrics_for_prompt(
    selected_metrics: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Order entries exactly as their placeholders will appear in the folded prompt."""
    fold_groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for entry in selected_metrics:
        fold_info = metric_family_fold_info(entry)
        if fold_info is None:
            continue
        family_name, _, _ = fold_info
        fold_groups[metric_fold_identity(entry, family_name)].append(entry)

    ordered: List[Dict[str, Any]] = []
    emitted_groups: Set[Tuple[Any, ...]] = set()
    for entry in selected_metrics:
        fold_info = metric_family_fold_info(entry)
        if fold_info is None:
            ordered.append(entry)
            continue
        family_name, _, _ = fold_info
        group_key = metric_fold_identity(entry, family_name)
        group = fold_groups[group_key]
        if len(group) <= 1:
            ordered.append(entry)
        elif group_key not in emitted_groups:
            ordered.extend(sorted(group, key=metric_family_fold_sort_key))
            emitted_groups.add(group_key)
    return ordered


def build_metric_prompt_lines(
    selected_metrics: Sequence[Dict[str, Any]],
) -> List[str]:
    """Render metric evidence with safe family folding and absolute timestamps."""
    fold_groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    lines: List[str] = []

    for entry in selected_metrics:
        fold_info = metric_family_fold_info(entry)
        if fold_info is None:
            continue
        family_name, _, _ = fold_info
        fold_groups[metric_fold_identity(entry, family_name)].append(entry)

    used_ids: Set[str] = set()
    for entry in selected_metrics:
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id in used_ids:
            continue

        entity_name = build_metric_entity_label(entry)
        fold_info = metric_family_fold_info(entry)
        if fold_info is not None:
            family_name, _, _ = fold_info
            group = fold_groups.get(metric_fold_identity(entry, family_name), [])
            if len(group) > 1:
                group = sorted(group, key=metric_family_fold_sort_key)
                ids = ",".join(clean_text(item.get("metric_id", "")) for item in group)
                member_names = ", ".join(metric_family_fold_info(item)[1] for item in group)
                timestamp_parts = [metric_timestamp_text(item) for item in group]
                shared_timestamps = all(part == timestamp_parts[0] for part in timestamp_parts)
                values = []
                for item, timestamp_text in zip(group, timestamp_parts):
                    _, member_name, _ = metric_family_fold_info(item)
                    prefix = f"{clean_text(item.get('metric_id', ''))} {member_name}"
                    if not shared_timestamps:
                        prefix += f" timestamps={timestamp_text}"
                    values.append(f"{prefix}: {clean_text(item.get('value_prompt', '<ts><ts/>'))}")
                family_label = metric_fold_name(family_name, entry)
                line = f"[{ids}] {metric_entity_fields(entry, dataset='aiops2025', display_entity_name=entity_name)}, metric_name={family_label}({member_names})"
                if shared_timestamps:
                    line += f", timestamps={timestamp_parts[0]}"
                line += ", values={" + "; ".join(values) + "}"
                lines.append(line)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue

        timestamp_text = metric_timestamp_text(entry)
        metric_name_text = build_metric_name_label(entry)
        value_prompt = clean_text(entry.get("value_prompt", "<ts><ts/>"))
        lines.append(f"[{metric_id}] timestamp={timestamp_text}, {metric_entity_fields(entry, dataset='aiops2025', display_entity_name=entity_name)}, metric_name={metric_name_text}, values={value_prompt}")
        used_ids.add(metric_id)

    return lines


def build_metric_prompt_and_timeseries(
    selected_metrics: Sequence[Dict[str, Any]],
    encoding_method: str,
) -> Tuple[str, List[np.ndarray]]:
    """Encode selected metrics and serialize them into a stable multi-line prompt block."""
    encoded_timeseries = []
    ordered_metrics = order_metrics_for_prompt(selected_metrics)

    for idx, metric_entry in enumerate(ordered_metrics):
        values = np.array(metric_entry["values"], dtype=float)
        scaled_timeseries, cur_ts_prompt, _ = timeseries_encoding(values, encoding_method)
        encoded_timeseries.append(scaled_timeseries)
        metric_entry["metric_id"] = f"M{idx:02d}"
        metric_entry["value_prompt"] = cur_ts_prompt

    metric_prompt_parts = build_metric_prompt_lines(ordered_metrics)
    return "\n".join(metric_prompt_parts) if metric_prompt_parts else "None", encoded_timeseries


# JSONL persistence helpers
def load_existing_jsonl_progress(path: Union[str, Path]) -> Tuple[int, Set[str]]:
    """Load complete JSONL progress and drop any partial trailing line."""
    path = Path(path)
    if not path.exists():
        return 0, set()

    valid_count = 0
    valid_offset = 0
    trace_ids = set()
    with path.open("rb") as file_handle:
        while True:
            line = file_handle.readline()
            if not line:
                break
            if not line.strip():
                valid_offset = file_handle.tell()
                continue
            try:
                record = json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                break
            valid_count += 1
            valid_offset = file_handle.tell()
            trace_id = clean_text(record.get("trace_id", ""))
            if trace_id:
                trace_ids.add(trace_id)

    current_size = path.stat().st_size
    if valid_offset < current_size:
        print(f"Truncating incomplete trailing JSONL data in {path} at byte offset {valid_offset}.")
        with path.open("ab") as file_handle:
            file_handle.truncate(valid_offset)

    return valid_count, trace_ids


# Main pipeline
def context_evidence_shard_path(
    record: Dict[str, Any],
    date_text: Optional[str],
    base_dir: Path,
    dataset_tag: str,
    shard_hours: int,
) -> Path:
    """Route one record to a date/hour JSONL shard."""
    window_start = clean_text(record["window_start"])
    date_text = date_text or window_start[:10]
    hour = int(window_start[11:13])
    shard_start = (hour // shard_hours) * shard_hours
    shard_end = shard_start + shard_hours - 1
    filename = f"{dataset_tag}_trace_evidence_{date_text}_{shard_start:02d}-{shard_end:02d}.jsonl"
    return base_dir / date_text / filename


def build_trace_sample(
    trace_request: Dict[str, Any],
    metric_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_entity: Mapping[str, Sequence[int]],
    metric_rows_by_service: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_service: Mapping[str, Sequence[int]],
    pod_node_map: Mapping[str, str],
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    date_records: Sequence[Dict[str, Any]],
    low_variation_relative_range: float,
    log_aggregation_bucket_ms: int,
) -> Optional[Dict[str, Any]]:
    """Collect one complete request trace plus its same-entity metrics/logs."""
    window_start_ms = int(trace_request["window_start_ms"])
    window_end_ms = int(trace_request["window_end_ms"])
    trace_services = list(trace_request.get("trace_services", ()))
    trace_spans = list(trace_request.get("trace_spans", ()))
    window_records = get_trace_window_records(
        date_records,
        window_start_ms,
        window_end_ms,
        trace_spans,
    )
    log_candidates = collect_span_log_candidates(
        log_rows_by_entity,
        log_timestamps_by_entity,
        trace_spans,
        log_aggregation_bucket_ms,
    )
    metric_candidates = collect_span_metric_candidates(
        metric_rows_by_entity,
        metric_timestamps_by_entity,
        metric_rows_by_service,
        metric_timestamps_by_service,
        trace_spans,
        pod_node_map,
        low_variation_relative_range,
    )
    if not metric_candidates and not log_candidates:
        return None

    return {
        "trace_id": trace_request["trace_id"],
        "trace_services": trace_services,
        "trace_entities": list(trace_request.get("trace_entities", ())),
        "trace_spans": trace_spans,
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "window_records": list(window_records),
        "metric_candidates": metric_candidates,
        "log_candidates": log_candidates,
        "trace_topology_signature": build_trace_topology_signature(trace_spans),
        "trace_topology_name": build_trace_topology_name(trace_spans),
    }


def serialize_label_list(items: Iterable[str]) -> Optional[str]:
    """Serialize unique label values in stable order."""
    values = sorted({clean_text(item) for item in items if clean_text(item)})
    if not values:
        return None
    return ", ".join(values)


def serialize_label_observations(records: Sequence[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """Serialize unique groundtruth key observations without inventing missing fields."""
    observations: List[Dict[str, Any]] = []
    seen = set()
    for record in records:
        for observation in record.get("key_observations", ()):
            if not observation:
                continue
            key = json.dumps(observation, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            observations.append(observation)
            seen.add(key)
    return observations or None


def build_label_payload(
    window_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
) -> Dict[str, Any]:
    """Build the fixed 2025 label saved with context evidence."""
    if not window_records:
        return {
            "has_anomaly": False,
            "groundtruth_id": None,
            "instance_type": None,
            "instance": None,
            "affected_entity_level": None,
            "affected_entity": None,
            "anomaly_type": None,
            "failure_type": None,
            "fault_category": None,
            "anomaly_start": None,
            "anomaly_end": None,
            "service": None,
            "source": None,
            "destination": None,
            "fault_description": None,
            "key_observations": None,
            "key_metrics": None,
        }

    groundtruth_ids = {
        clean_text(record.get("groundtruth_id", "") or record.get("id", ""))
        for record in window_records
        if clean_text(record.get("groundtruth_id", "") or record.get("id", ""))
    }
    anomaly_types = {
        clean_text(record.get("anomaly_type", ""))
        for record in window_records
        if clean_text(record.get("anomaly_type", ""))
    }
    if len(groundtruth_ids) > 1 or len(anomaly_types) > 1:
        raise ValueError(
            "One trace matched multiple AIOps2025 fault cases/types: "
            f"groundtruth_ids={sorted(groundtruth_ids)}, anomaly_types={sorted(anomaly_types)}"
        )
    groundtruth_id = next(iter(groundtruth_ids), None)
    instance_type = serialize_label_list(record.get("instance_type", "") or record.get("entity_level", "") for record in window_records)
    instance = serialize_label_list(record.get("instance", "") or record.get("entity_id", "") for record in window_records)
    affected_entity = serialize_label_list(record["entity_id"] for record in window_records)
    affected_entity_level = serialize_label_list(record["entity_level"] for record in window_records)
    anomaly_type = serialize_label_list(record["anomaly_type"] for record in window_records)
    failure_type = serialize_label_list(record.get("failure_type") or record.get("anomaly_display", "") for record in window_records)
    fault_category = serialize_label_list(record.get("fault_category", "") for record in window_records)
    anomaly_start = serialize_label_list(
        format_timestamp(max(int(record["st_ms"]), window_start_ms))
        for record in window_records
    )
    anomaly_end = serialize_label_list(
        format_timestamp(min(int(record["ed_ms"]), window_end_ms))
        for record in window_records
    )
    service = serialize_label_list(record.get("service", "") for record in window_records)
    source = serialize_label_list(record.get("source", "") for record in window_records)
    destination = serialize_label_list(record.get("destination", "") for record in window_records)
    fault_description = serialize_label_list(
        description
        for record in window_records
        for description in record.get("fault_description_candidates", ())
    )
    key_observations = serialize_label_observations(window_records)
    key_metrics = serialize_label_list(
        metric
        for record in window_records
        for metric in record.get("key_metrics", ())
    )
    return {
        "has_anomaly": True,
        "groundtruth_id": groundtruth_id,
        "instance_type": instance_type,
        "instance": instance,
        "affected_entity_level": affected_entity_level,
        "affected_entity": affected_entity,
        "anomaly_type": anomaly_type,
        "failure_type": failure_type,
        "fault_category": fault_category,
        "anomaly_start": anomaly_start,
        "anomaly_end": anomaly_end,
        "service": service,
        "source": source,
        "destination": destination,
        "fault_description": fault_description,
        "key_observations": key_observations,
        "key_metrics": key_metrics,
    }


def build_context_evidence_record(
    window_sample: Dict[str, Any],
    encoding_method: str,
) -> Dict[str, Any]:
    """Render one lightweight trace evidence record for downstream AD/ATI builders."""
    selected_metrics = list(window_sample["metric_candidates"])
    selected_logs = list(window_sample["log_candidates"])
    window_start_ms = int(window_sample["window_start_ms"])
    window_end_ms = int(window_sample["window_end_ms"])

    metric_text, encoded_timeseries = (
        build_metric_prompt_and_timeseries(
            selected_metrics,
            encoding_method,
        )
        if selected_metrics
        else ("None", [])
    )
    log_text = format_log_rows(selected_logs)
    record = {
        "trace_id": window_sample["trace_id"],
        "window_start": format_timestamp(window_start_ms),
        "window_end": format_timestamp(window_end_ms),
        "services": list(window_sample.get("trace_services", ())),
        "traces": render_trace_spans(
            list(window_sample.get("trace_spans", ())),
            dataset="aiops2025",
            trace_id=window_sample["trace_id"],
            format_timestamp=format_timestamp,
        ),
        "metrics": metric_text if metric_text else "None",
        "logs": log_text if log_text else "None",
        "timeseries": timeseries_to_list(encoded_timeseries) if encoded_timeseries else [],
        "label": build_label_payload(window_sample["window_records"], window_start_ms, window_end_ms),
        "trace_topology_signature": window_sample["trace_topology_signature"],
        "trace_topology_name": window_sample["trace_topology_name"],
    }
    case_keys = split_case_keys(window_sample["window_records"])
    if case_keys:
        record[SPLIT_CASE_KEYS_FIELD] = case_keys
    return record


def trace_request_has_anomaly(
    trace_request: Mapping[str, Any],
    date_records: Sequence[Dict[str, Any]],
) -> bool:
    """Return whether the exact trace window overlaps a matching anomaly."""
    return bool(
        get_trace_window_records(
            date_records,
            int(trace_request["window_start_ms"]),
            int(trace_request["window_end_ms"]),
            trace_request.get("trace_spans", ()),
        )
    )


def trace_metric_context_has_anomaly(
    trace_request: Mapping[str, Any],
    date_records: Sequence[Dict[str, Any]],
) -> bool:
    """Return whether the displayed per-span metric context overlaps an anomaly."""
    trace_spans = list(trace_request.get("trace_spans", ()))
    if not trace_spans:
        return False
    windows = [
        metric_context_window_ms(int(span.get("timestamp_ms", 0)))
        for span in trace_spans
    ]
    context_start_ms = min(start_ms for start_ms, _ in windows)
    context_end_ms = max(end_ms for _, end_ms in windows)
    return bool(
        get_trace_window_records(
            date_records,
            context_start_ms,
            context_end_ms,
            trace_spans,
        )
    )


def process_date_dir(
    date_dir: Union[str, Path],
    groundtruth_path: Union[str, Path],
    context_evidence_dir: Union[str, Path],
    dataset_tag: str,
    shard_hours: int,
    flush_every: int,
    encoding_method: str,
    low_variation_relative_range: float,
    log_aggregation_bucket_ms: int,
) -> Tuple[str, int]:
    """Extract one date directory and write two-hour evidence shards."""
    date_dir = Path(date_dir)
    date_records = load_aiops_2025_groundtruth(groundtruth_path).get(date_dir.name, [])
    context_evidence_dir = Path(context_evidence_dir)
    output_dir = context_evidence_dir / date_dir.name
    existing_trace_ids = set()
    file_handles: Dict[Path, Any] = {}
    temp_paths: Set[Path] = set()
    write_count = 0

    for temp_path in sorted(output_dir.glob("*.jsonl.tmp")):
        _, trace_ids = load_existing_jsonl_progress(temp_path)
        existing_trace_ids.update(trace_ids)
        temp_paths.add(temp_path)

    def write_record(record: Dict[str, Any]) -> None:
        nonlocal write_count
        temp_path = context_evidence_shard_path(
            record,
            date_dir.name,
            context_evidence_dir,
            dataset_tag,
            shard_hours,
        ).with_suffix(".jsonl.tmp")
        if temp_path not in file_handles:
            os.makedirs(temp_path.parent, exist_ok=True)
            file_handles[temp_path] = temp_path.open("at" if temp_path.exists() else "wt", encoding="utf-8")
            temp_paths.add(temp_path)
        file_handles[temp_path].write(json.dumps(record, ensure_ascii=False) + "\n")
        write_count += 1
        if write_count % flush_every == 0:
            for file_handle in file_handles.values():
                file_handle.flush()

    try:
        trace_requests = []
        for trace_request in collect_date_trace_requests(date_dir):
            trace_id = clean_text(trace_request.get("trace_id", ""))
            if trace_id in existing_trace_ids:
                continue
            has_anomaly = trace_request_has_anomaly(trace_request, date_records)
            if not has_anomaly and trace_metric_context_has_anomaly(trace_request, date_records):
                continue
            trace_requests.append(trace_request)
        if trace_requests:
            metric_rows, log_rows = collect_date_metric_log_rows(date_dir)
            metric_rows_by_entity, metric_timestamps_by_entity, metric_rows_by_service, metric_timestamps_by_service = build_metric_row_indexes(metric_rows)
            pod_node_map = build_pod_node_map(metric_rows)
            log_rows_by_entity, log_timestamps_by_entity = build_log_row_indexes(log_rows)

            for trace_request in trace_requests:
                sample = build_trace_sample(
                    trace_request=trace_request,
                    metric_rows_by_entity=metric_rows_by_entity,
                    metric_timestamps_by_entity=metric_timestamps_by_entity,
                    metric_rows_by_service=metric_rows_by_service,
                    metric_timestamps_by_service=metric_timestamps_by_service,
                    pod_node_map=pod_node_map,
                    log_rows_by_entity=log_rows_by_entity,
                    log_timestamps_by_entity=log_timestamps_by_entity,
                    date_records=date_records,
                    low_variation_relative_range=low_variation_relative_range,
                    log_aggregation_bucket_ms=log_aggregation_bucket_ms,
                )
                if sample is not None:
                    write_record(build_context_evidence_record(sample, encoding_method))
    finally:
        for file_handle in file_handles.values():
            file_handle.flush()
            file_handle.close()

    # Commit one clean date snapshot so removed/filtered traces cannot survive
    # from an older extraction format.
    for final_path in sorted(output_dir.glob("*.jsonl")):
        final_path.unlink()
    for temp_path in sorted(temp_paths):
        if temp_path.exists():
            os.replace(temp_path, temp_path.with_suffix(""))
    return date_dir.name, write_count


