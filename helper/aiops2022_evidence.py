import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Pattern, Sequence, Set, Tuple, Union

import numpy as np

from helper.aiops2022_io import (
    ACCESS_LOG_REQUEST_PATTERN,
    ALWAYS_DROP_METRIC_REGEXES,
    APPLICATION_LOG_FIELD_PATTERN,
    CONTAINER_METRIC_FOLD_KIND_ORDER,
    DUPLICATE_METRIC_REGEXES,
    DURATION_MS_PATTERN,
    HEX_OBJECT_PATTERN,
    INLINE_SEVERITY_PATTERN,
    JAVA_STACK_FRAME_PATTERN,
    JVM_RUNTIME_METRIC_FOLD_KIND_ORDER,
    KPI_DISPLAY_NAMES,
    LOG_ANOMALY_MESSAGE_PATTERN,
    LOG_CURRENCY_PATTERN,
    LOG_ITEM_QUANTITY_PATTERN,
    LOW_VARIATION_METRIC_REGEXES,
    LOW_VARIATION_RELATIVE_RANGE,
    NODE_PROMPT_METRIC_ALLOWLIST,
    PRODUCT_IDS_PATTERN,
    PROMPT_BUDGET_DROP_METRIC_REGEXES,
    PROTOCOL_METRIC_PROTOCOLS,
    RUNTIME_CONTEXT_SPAN_TYPES,
    STATIC_CONFIG_METRIC_REGEXES,
    STATIC_OR_IDENTITY_METRIC_REGEXES,
    SYSTEM_METRIC_FOLD_KIND_ORDER,
    TRACE_PROTOCOLS_BY_SPAN_TYPE,
    UUID_PATTERN,
    ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES,
    build_log_row_indexes,
    build_metric_row_indexes,
    build_trace_topology_name,
    build_trace_topology_signature,
    clean_text,
    collect_date_metric_log_rows,
    collect_date_trace_requests,
    compact_timestamp_list,
    format_timestamp,
    get_trace_window_records,
    metric_context_window_ms,
    normalize_entity_name_for_match,
    service_match_names_from_operation,
    slice_rows_by_time,
    split_container_entity,
    strip_service_instance_suffix,
    timestamp_to_second_key,
    trace_metric_context_has_anomaly,
    trace_request_has_anomaly,
    trace_span_service_match_names,
)
from helper.trace_rendering import metric_entity_fields, render_trace_spans, semantic_entity_fields
from utils.encoding_utils import reindex_metric_prompt, timeseries_encoding, timeseries_to_list

SPLIT_CASE_KEYS_FIELD = "_split_case_keys"

# Metric filtering and folding helpers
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
    """Identify all-zero metric windows."""
    values = metric_entry_values(metric_entry)
    return bool(values) and all(value == 0.0 for value in values)


def metric_entry_is_near_constant(metric_entry: Dict[str, Any], tolerance: float = 1e-9) -> bool:
    """Identify static metric windows while allowing genuinely changed restart/process signals."""
    values = metric_entry_values(metric_entry)
    if len(values) <= 1:
        return bool(values)
    return max(values) - min(values) <= tolerance


def metric_entry_relative_range(metric_entry: Dict[str, Any]) -> float:
    """Return max-min variation normalized by local magnitude."""
    values = metric_entry_values(metric_entry)
    if not values:
        return 0.0
    scale = max(1.0, max(abs(value) for value in values))
    return (max(values) - min(values)) / scale


def metric_entry_is_low_variation(metric_entry: Dict[str, Any]) -> bool:
    """Identify locally flat low-signal metric windows."""
    return metric_entry_relative_range(metric_entry) <= LOW_VARIATION_RELATIVE_RANGE


def metric_entry_is_stable_container_memory(metric_entry: Dict[str, Any]) -> bool:
    """Drop container memory gauges that are locally flat background context."""
    metric_name = metric_entry_name(metric_entry)
    if not re.match(r"^container_memory_(usage_MB|working_set_MB)$", metric_name, re.I):
        return False
    return metric_entry_is_low_variation(metric_entry)


def metric_entry_has_error_or_failure_signal(metric_entry: Dict[str, Any]) -> bool:
    """Keep nonzero failure/status counters even when short-window variation is small."""
    metric_name = metric_entry_name(metric_entry).lower()
    return bool(re.search(r"(error|fail|failure|timeout|reset|refused|unavailable|http\.5\d\d|grpc\.[1-9])", metric_name))


def metric_entry_should_keep(metric_entry: Dict[str, Any]) -> bool:
    """Apply AIOps2022 metric filtering rules tuned for AD/ATI prompts."""
    values = metric_entry_values(metric_entry)
    metric_name = metric_entry_name(metric_entry)
    entity_name = clean_text(metric_entry.get("entity_name", ""))
    metric_name_lower = metric_name.lower()

    if "jaeger-collector" in entity_name.lower():
        return False
    if clean_text(metric_entry.get("_metric_scope", "")) == "node" and metric_name_lower not in NODE_PROMPT_METRIC_ALLOWLIST:
        return False
    if ".http.202" in metric_name_lower or metric_name_lower.endswith("http.202."):
        return False
    if re.search(r"^container_fs_usage_MB\.", metric_name, re.I):
        return False

    if metric_entry.get("_is_service_kpi"):
        if metric_name in {"rr", "sr"} and metric_entry_is_near_constant(metric_entry):
            return bool(values) and values[0] != 100.0
        return len(values) > 1 and len(metric_entry.get("value_timestamps", ())) > 1

    if len(values) <= 1 or len(metric_entry.get("value_timestamps", ())) <= 1:
        return False

    if metric_entry_is_all_zero(metric_entry):
        return False

    if metric_entry_name_matches(metric_entry, ALWAYS_DROP_METRIC_REGEXES):
        return False
    if metric_entry_name_matches(metric_entry, STATIC_CONFIG_METRIC_REGEXES):
        return False
    if metric_entry_name_matches(metric_entry, DUPLICATE_METRIC_REGEXES):
        return False
    if metric_entry_name_matches(metric_entry, ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES):
        return False
    if metric_entry_name_matches(metric_entry, PROMPT_BUDGET_DROP_METRIC_REGEXES):
        return False
    if metric_entry_is_stable_container_memory(metric_entry):
        return False

    if metric_entry_is_near_constant(metric_entry) and metric_entry_name_matches(
        metric_entry,
        STATIC_OR_IDENTITY_METRIC_REGEXES,
    ):
        return False

    if (
        metric_entry_is_low_variation(metric_entry)
        and metric_entry_name_matches(metric_entry, LOW_VARIATION_METRIC_REGEXES)
        and not metric_entry_has_error_or_failure_signal(metric_entry)
    ):
        return False

    return True

def build_metric_entity_label(metric_entry: Dict[str, Any]) -> str:
    """Render one metric entity label for prompt display."""
    entity_members = [
        clean_text(member)
        for member in metric_entry.get("entity_members", [])
        if clean_text(member)
    ]
    entity_name = clean_text(metric_entry.get("entity_name", ""))
    if len(entity_members) > 6:
        return ", ".join(entity_members[:6]) + f", ... (+{len(entity_members) - 6} more)"
    if len(entity_members) > 1:
        return ", ".join(entity_members)
    if entity_members:
        return entity_members[0]
    return entity_name or "unknown"


def build_metric_name_label(metric_entry: Dict[str, Any]) -> str:
    """Render one metric name label for prompt display."""
    metric_name_members = [
        clean_text(member)
        for member in metric_entry.get("metric_name_members", [])
        if clean_text(member)
    ]
    metric_name = metric_entry_name(metric_entry)
    if len(metric_name_members) <= 1:
        return metric_name

    common_prefix = os.path.commonprefix(metric_name_members)
    if common_prefix:
        split_idx = max(common_prefix.rfind(token) for token in ("_", "-", ".", "/"))
        if split_idx >= 0:
            common_prefix = common_prefix[: split_idx + 1]

    if common_prefix:
        suffixes = [member[len(common_prefix):] for member in metric_name_members]
        if all(suffixes):
            return common_prefix + "(" + ", ".join(suffixes) + ")"
    return " / ".join(metric_name_members)


def parse_container_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """Parse AIOps2022 container metric family, qualifier, and kind for folding."""
    metric_name = metric_entry_name(metric_entry)
    for family, pattern in (
        ("ContainerCPU", r"^container_cpu_(?P<kind>.+)$"),
        ("ContainerMemory", r"^container_memory_(?P<kind>.+)$"),
    ):
        match = re.match(pattern, metric_name, re.I)
        if match:
            return family, "", match.group("kind")

    for family, pattern in (
        ("ContainerNetwork", r"^container_network_(?P<kind>[^.]+)\.(?P<qualifier>.+)$"),
        ("ContainerFS", r"^container_fs_(?P<kind>[^.]+)\.(?P<qualifier>.+)$"),
    ):
        match = re.match(pattern, metric_name, re.I)
        if match:
            return family, match.group("qualifier"), match.group("kind")

    process_match = re.match(r"^container_(?P<kind>threads|file_descriptors|start_time_seconds)$", metric_name, re.I)
    if process_match:
        return "ContainerProcess", "", process_match.group("kind")
    return None



# Evidence selection helpers
def trace_span_type(span: Mapping[str, Any]) -> str:
    """Return the normalized Jaeger span type."""
    return normalize_entity_name_for_match(span.get("span_type", ""))


def metric_row_matches_span_type(row: Mapping[str, Any], span: Mapping[str, Any]) -> bool:
    """Use span type to keep protocol-specific metrics on the right layer only."""
    metric_protocol = clean_text(row.get("_metric_protocol", "")).lower()
    if metric_protocol in PROTOCOL_METRIC_PROTOCOLS:
        return metric_protocol in TRACE_PROTOCOLS_BY_SPAN_TYPE.get(trace_span_type(span), set())
    if metric_protocol == "runtime":
        return trace_span_type(span) in RUNTIME_CONTEXT_SPAN_TYPES
    return True


def build_pod_node_map(metric_rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Build one date-local exact pod -> node map from container metric entity names."""
    pod_node_counts: Dict[str, Counter] = defaultdict(Counter)
    for row in metric_rows:
        if clean_text(row.get("_metric_scope", "")) != "pod":
            continue
        node_name, pod_name = split_container_entity(row.get("entity_name", ""))
        node_key = normalize_entity_name_for_match(node_name)
        pod_key = normalize_entity_name_for_match(pod_name)
        if node_key and pod_key:
            pod_node_counts[pod_key][node_key] += 1
    return {
        pod_name: node_counts.most_common(1)[0][0]
        for pod_name, node_counts in pod_node_counts.items()
        if node_counts
    }


def infer_trace_nodes_from_pod_map(
    pod_node_map: Mapping[str, str],
    trace_spans: Sequence[Dict[str, Any]],
) -> List[str]:
    """Infer trace-level nodes only from exact trace pod ids and the date-local pod map."""
    trace_nodes = {
        pod_node_map[span_entity]
        for span in trace_spans
        for span_entity in [normalize_entity_name_for_match(span.get("cmdb_id", ""))]
        if span_entity in pod_node_map
    }
    return sorted(trace_nodes)


def metric_entry_exact_duplicate_key(metric_entry: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
    """Merge exact duplicate pod/container metrics with identical timestamps and values."""
    if clean_text(metric_entry.get("_metric_scope", "")) not in {"pod", "node"}:
        return None
    return (
        metric_entry_name(metric_entry),
        clean_text(metric_entry.get("_metric_scope", "")),
        tuple(int(timestamp_ms) for timestamp_ms in metric_entry.get("value_timestamps", ())),
        tuple(float(value) for value in metric_entry.get("values", ())),
    )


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


def merge_metric_entity_members(target_entry: Dict[str, Any], source_entry: Dict[str, Any]) -> None:
    members = sorted(metric_entry_entity_names(target_entry) | metric_entry_entity_names(source_entry))
    target_entry["entity_members"] = members
    if len(members) == 1:
        target_entry["entity_name"] = members[0]


def metric_entry_entity_window_key(metric_entry: Dict[str, Any]) -> Tuple[str, Tuple[int, ...]]:
    return (
        clean_text(metric_entry.get("entity_name", "")),
        tuple(int(timestamp_ms) for timestamp_ms in metric_entry.get("value_timestamps", ())),
    )


def metric_entry_values_nearly_match(left: Dict[str, Any], right: Dict[str, Any], relative_tolerance: float = 0.001) -> bool:
    left_values = metric_entry_values(left)
    right_values = metric_entry_values(right)
    if len(left_values) != len(right_values) or not left_values:
        return False
    for left_value, right_value in zip(left_values, right_values):
        scale = max(1.0, abs(left_value), abs(right_value))
        if abs(left_value - right_value) > relative_tolerance * scale:
            return False
    return True


def prune_system_covered_metric_candidates(metric_entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop lower-information system metrics covered by a better same-window metric."""
    entries_by_entity_window: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for entry in metric_entries:
        entries_by_entity_window[metric_entry_entity_window_key(entry)][metric_entry_name(entry).lower()] = entry

    drop_ids: Set[int] = set()
    for metrics_by_name in entries_by_entity_window.values():
        covered_pairs = (
            ("system.disk.used", "system.disk.pct_usage"),
            ("system.mem.used", "system.mem.pct_usage"),
            ("system.load.5", "system.load.1"),
        )
        for covered_name, covering_name in covered_pairs:
            covered_entry = metrics_by_name.get(covered_name)
            if covered_entry is not None and covering_name in metrics_by_name:
                drop_ids.add(id(covered_entry))

        await_entry = metrics_by_name.get("system.io.await")
        write_await_entry = metrics_by_name.get("system.io.w_await")
        if await_entry is not None and write_await_entry is not None:
            if metric_entry_values_nearly_match(await_entry, write_await_entry):
                drop_ids.add(id(write_await_entry))

    return [dict(entry) for entry in metric_entries if id(entry) not in drop_ids]


def group_exact_duplicate_metric_candidates(metric_entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    compacted: List[Dict[str, Any]] = []
    for entry in metric_entries:
        copied = dict(entry)
        duplicate_key = metric_entry_exact_duplicate_key(copied)
        if duplicate_key is None:
            compacted.append(copied)
            continue
        existing = grouped.get(duplicate_key)
        if existing is None:
            grouped[duplicate_key] = copied
        else:
            merge_metric_entity_members(existing, copied)
    compacted.extend(grouped.values())
    compacted.sort(
        key=lambda entry: (
            build_metric_entity_label(entry),
            build_metric_name_label(entry),
            clean_text(entry.get("metric_key", "")),
        )
    )
    return compacted


def collect_span_metric_candidates(
    metric_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_entity: Mapping[str, Sequence[int]],
    metric_rows_by_service: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_service: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
    pod_node_map: Mapping[str, str],
) -> List[Dict[str, Any]]:
    """Collect pod, node, and service-layer metrics around spans."""
    metric_map: Dict[str, Dict[str, Any]] = {}
    seen_points: Set[Tuple[str, int, float]] = set()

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
                "values": [],
                "value_timestamps": [],
                "_is_service_kpi": bool(row["_is_service_kpi"]),
                "_metric_scope": clean_text(row.get("_metric_scope", "")),
            },
        )
        metric_entry["values"].append(value)
        metric_entry["value_timestamps"].append(timestamp_ms)

    for span in trace_spans:
        span_entity = normalize_entity_name_for_match(span.get("cmdb_id", ""))
        if not span_entity:
            continue
        window_start_ms, window_end_ms = metric_context_window_ms(int(span.get("timestamp_ms", 0)))

        entity_rows = metric_rows_by_entity.get(span_entity, ())
        entity_timestamps = metric_timestamps_by_entity.get(span_entity, ())
        direct_rows = slice_rows_by_time(entity_rows, entity_timestamps, window_start_ms, window_end_ms)

        for row in direct_rows:
            if not metric_row_matches_span_type(row, span):
                continue
            append_metric_row(row)

        node_entity = pod_node_map.get(span_entity, "")
        if node_entity:
            node_rows = metric_rows_by_entity.get(node_entity, ())
            node_timestamps = metric_timestamps_by_entity.get(node_entity, ())
            for row in slice_rows_by_time(node_rows, node_timestamps, window_start_ms, window_end_ms):
                append_metric_row(row)

        for service_name in sorted(trace_span_service_match_names(span)):
            service_rows = metric_rows_by_service.get(service_name, ())
            service_timestamps = metric_timestamps_by_service.get(service_name, ())
            for row in slice_rows_by_time(service_rows, service_timestamps, window_start_ms, window_end_ms):
                if metric_row_matches_span_type(row, span):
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
            clean_text(entry.get("entity_name", "")),
            clean_text(entry.get("metric_name", "")),
            clean_text(entry.get("metric_key", "")),
        ),
    )
    metric_candidates.sort(
        key=lambda entry: (
            build_metric_entity_label(entry),
            build_metric_name_label(entry),
            clean_text(entry.get("metric_key", "")),
        )
    )
    kept_metrics = [dict(entry) for entry in metric_candidates if metric_entry_should_keep(entry)]
    kept_metrics = prune_system_covered_metric_candidates(kept_metrics)
    return group_exact_duplicate_metric_candidates(kept_metrics)




def log_aggregation_bucket_start(timestamp_ms: int, bucket_ms: int) -> int:
    """Return the start timestamp for compact log aggregation buckets."""
    if bucket_ms <= 0:
        return timestamp_ms
    return timestamp_ms - (timestamp_ms % bucket_ms)


def render_key_value_summary(name: str, parts: Sequence[str]) -> str:
    return name + "{" + ",".join(parts) + "}"


def summarize_item_quantity_payload(name: str, message: str, extra_parts: Sequence[str] = ()) -> Optional[str]:
    quantities = [int(match.group("quantity")) for match in LOG_ITEM_QUANTITY_PATTERN.finditer(message)]
    if not quantities:
        return None
    parts = [f"items_count={len(quantities)}", f"total_quantity={sum(quantities)}"]
    parts.extend(extra_parts)
    return render_key_value_summary(name, parts)


def summarize_online_boutique_application_message(message: str) -> str:
    """Summarize verbose Online Boutique payloads while preserving anomaly-useful fields."""
    lower_message = message.lower()

    if " cart items:" in lower_message:
        return summarize_item_quantity_payload("GetUserCart", message) or message
    if lower_message.startswith("start query cost of products"):
        return summarize_item_quantity_payload("StartQueryProductCost", message) or message
    if lower_message.startswith("query cost of products"):
        return summarize_item_quantity_payload("QueryProductCost", message, ("success=true",)) or message
    if lower_message.startswith("quote shipping with items"):
        return summarize_item_quantity_payload("QuoteShipping", message) or message

    currency_match = LOG_CURRENCY_PATTERN.search(message)
    currency_part = [f"currency={currency_match.group('currency').upper()}"] if currency_match else []
    if lower_message.startswith("start placeorder"):
        return render_key_value_summary("StartPlaceOrder", currency_part) if currency_part else "StartPlaceOrder"
    if lower_message.startswith("placeorder") and "success" in lower_message:
        return render_key_value_summary("PlaceOrder", currency_part + ["success=true"])
    if lower_message.startswith("get shipping cost"):
        return render_key_value_summary("GetShippingCost", currency_part) if currency_part else message
    if lower_message.startswith("start prepare order of user"):
        return "StartPrepareOrder"
    if lower_message.startswith("prepare order of user") and "success" in lower_message:
        return render_key_value_summary("PrepareOrder", ["success=true"])
    if lower_message.startswith("get orderid"):
        return "GetOrderID"
    if lower_message.startswith("query cart of user"):
        return "QueryCart"
    if lower_message.startswith("start charge card"):
        return "StartChargeCard"
    if lower_message.startswith("charge successfully"):
        return render_key_value_summary("Charge", ["success=true"])
    if lower_message.startswith("payment went through"):
        return render_key_value_summary("Payment", ["success=true"])
    if lower_message.startswith("start ship order to address"):
        return render_key_value_summary("StartShipOrder", ["address_present=true"])
    if lower_message.startswith("ship order to address") and "success" in lower_message:
        return render_key_value_summary("ShipOrder", ["address_present=true", "success=true"])
    if lower_message.startswith("start empty the cart of user"):
        return "StartEmptyCart"
    if lower_message.startswith("empty the cart of user") and "success" in lower_message:
        return render_key_value_summary("EmptyCart", ["success=true"])
    if lower_message.startswith("start send order confirmation"):
        return "StartSendOrderConfirmation"
    if lower_message.startswith("order confirmation email sent"):
        return render_key_value_summary("OrderConfirmationEmail", ["sent=true"])
    if lower_message.startswith("getcartasync called with userid"):
        return "GetCartAsync"
    if lower_message.startswith("emptycartasync called with userid"):
        return "EmptyCartAsync"
    if lower_message.startswith("paymentservice#charge invoked"):
        return render_key_value_summary("PaymentServiceCharge", currency_part + ["card_present=true"])
    if lower_message.startswith("transaction processed:"):
        card_type = message.split(":", 1)[1].strip().split(" ", 1)[0].lower() if ":" in message else "unknown"
        return render_key_value_summary("PaymentTransaction", [f"card_type={card_type}", "success=true"])

    return message


def normalize_application_log_message(message: Any) -> str:
    """Normalize volatile fields inside application log messages."""
    normalized = summarize_online_boutique_application_message(clean_text(message))

    def replace_product_ids(match: Any) -> str:
        product_ids = [
            item.strip().strip("'\"")
            for item in match.group("ids").split(",")
            if item.strip().strip("'\"")
        ]
        return f"product_ids_count={len(product_ids)}"

    normalized = PRODUCT_IDS_PATTERN.sub(replace_product_ids, normalized)
    normalized = UUID_PATTERN.sub("<uuid>", normalized)
    normalized = HEX_OBJECT_PATTERN.sub("@<hex>", normalized)
    normalized = DURATION_MS_PATTERN.sub("<duration_ms>", normalized)
    return normalized


def parse_application_log_fields(log_entry: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Parse service application logs into severity plus normalized message text."""
    log_name = clean_text(log_entry.get("log_name", "")).lower()
    if "service_application" not in log_name:
        return None

    log_value = clean_text(log_entry.get("value", ""))
    match = APPLICATION_LOG_FIELD_PATTERN.match(log_value)
    if match:
        return {
            "severity": clean_text(match.group("severity")).upper(),
            "message": normalize_application_log_message(match.group("message")),
        }
    inline_match = INLINE_SEVERITY_PATTERN.match(log_value)
    if inline_match:
        severity = clean_text(inline_match.group("severity")).upper()
        if severity == "EVERE":
            severity = "SEVERE"
        return {
            "severity": severity,
            "message": normalize_application_log_message(inline_match.group("message")),
        }
    return {"severity": "", "message": normalize_application_log_message(log_value)}


def normalize_access_path(path: str) -> str:
    """Strip query strings from access-log request paths."""
    return clean_text(path).split("?", 1)[0]


def infer_access_target(path: str, log_value: str) -> str:
    """Infer the target service from request paths or Envoy cluster names."""
    service_names = service_match_names_from_operation(path)
    if service_names:
        return sorted(service_names)[0]

    cluster_match = re.search(r"\b(?:inbound|outbound)[^\s]*\|\|(?P<target>[a-z0-9.-]+)", log_value, re.I)
    if not cluster_match:
        return ""
    target = clean_text(cluster_match.group("target"))
    if not target or target == "-":
        return ""
    return strip_service_instance_suffix(target.split(".", 1)[0].split(":", 1)[0])


def infer_access_direction(log_value: str) -> str:
    """Infer inbound/outbound direction from Envoy cluster tokens."""
    for direction in ("inbound", "outbound"):
        if re.search(rf"\b{direction}\|", log_value, re.I):
            return direction
    return ""


def parse_access_log_signature(log_entry: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Parse stable fields from AIOps2022 Envoy access logs."""
    log_name = clean_text(log_entry.get("log_name", "")).lower()
    if "envoy_gateway" not in log_name:
        return None

    log_value = clean_text(log_entry.get("value", ""))
    match = ACCESS_LOG_REQUEST_PATTERN.match(log_value)
    if not match:
        return None

    request = clean_text(match.group("request"))
    request_parts = request.split()
    method = request_parts[0] if len(request_parts) >= 1 else ""
    path = normalize_access_path(request_parts[1]) if len(request_parts) >= 2 else ""
    protocol = request_parts[2] if len(request_parts) >= 3 else ""
    if method == "-":
        path = "-"
        protocol = ""

    return {
        "method": method,
        "path": path,
        "protocol": protocol,
        "status": clean_text(match.group("status")),
        "response_flags": clean_text(match.group("response_flags")),
        "direction": infer_access_direction(log_value),
        "target": infer_access_target(path, log_value),
    }


def access_log_is_telemetry(signature: Mapping[str, str]) -> bool:
    """Identify routine trace-export access logs that duplicate trace context."""
    path = clean_text(signature.get("path", ""))
    status = clean_text(signature.get("status", ""))
    return path.startswith("/api/traces") and status in {"200", "202"}


def build_access_log_summary(signature: Mapping[str, str]) -> str:
    """Render an aggregated access-log message while keeping fields inside message=."""
    parts = ["access"]
    for field_name in ("method", "path", "status", "direction", "target"):
        value = clean_text(signature.get(field_name, ""))
        if value and value != "-":
            parts.append(f"{field_name}={value}")
    response_flags = clean_text(signature.get("response_flags", ""))
    if response_flags and response_flags != "-":
        parts.append(f"flags={response_flags}")
    return "; ".join(parts)


def new_compacted_log_entry(row: Dict[str, Any], value: str, severity: str = "") -> Dict[str, Any]:
    """Create one compacted log row seeded from a raw log row."""
    timestamp_ms = int(row["timestamp_ms"])
    compacted = dict(row)
    compacted["timestamp_end_ms"] = timestamp_ms
    compacted["repeat_count"] = 0
    compacted["value"] = value
    if severity:
        compacted["severity"] = severity
    return compacted


def add_log_to_compacted_entry(compacted: Dict[str, Any], row: Dict[str, Any]) -> None:
    """Update count and timestamp span for one compacted log row."""
    timestamp_ms = int(row["timestamp_ms"])
    compacted["timestamp_ms"] = min(int(compacted["timestamp_ms"]), timestamp_ms)
    compacted["timestamp_end_ms"] = max(int(compacted["timestamp_end_ms"]), timestamp_ms)
    compacted["repeat_count"] = int(compacted.get("repeat_count", 0)) + 1


def log_entry_should_keep_separate(severity: str, message: str) -> bool:
    """Keep abnormal application logs as their own evidence rows."""
    normalized_severity = clean_text(severity).lower()
    normalized_message = clean_text(message)
    return normalized_severity in {"warn", "warning", "error", "severe", "fatal"} or bool(
        LOG_ANOMALY_MESSAGE_PATTERN.search(normalized_message)
    )


def compact_span_log_candidates(
    log_entries: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> List[Dict[str, Any]]:
    """Aggregate routine access/application logs and keep abnormal logs separate."""
    grouped_entries: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for row in log_entries:
        timestamp_ms = int(row["timestamp_ms"])
        bucket_start_ms = log_aggregation_bucket_start(timestamp_ms, log_aggregation_bucket_ms)
        entity_name = clean_text(row.get("cmdb_id", ""))
        log_name = clean_text(row.get("log_name", ""))

        access_signature = parse_access_log_signature(row)
        if access_signature:
            if access_log_is_telemetry(access_signature):
                continue
            group_key = (
                "access",
                entity_name,
                log_name,
                bucket_start_ms,
                access_signature["method"],
                access_signature["path"],
                access_signature["status"],
                access_signature["direction"],
                access_signature["target"],
                access_signature["response_flags"],
            )
            grouped_entry = grouped_entries.setdefault(
                group_key,
                new_compacted_log_entry(row, build_access_log_summary(access_signature)),
            )
            add_log_to_compacted_entry(grouped_entry, row)
            continue

        application_fields = parse_application_log_fields(row)
        if application_fields:
            severity = application_fields["severity"]
            message = application_fields["message"]
            message_key = "stack trace frames" if JAVA_STACK_FRAME_PATTERN.match(message) else message
            group_kind = "application_abnormal" if log_entry_should_keep_separate(severity, message_key) else "application"
            group_bucket = timestamp_ms if group_kind == "application_abnormal" else bucket_start_ms
            group_key = (
                group_kind,
                entity_name,
                log_name,
                group_bucket,
                severity,
                message_key,
            )
            grouped_entry = grouped_entries.setdefault(
                group_key,
                new_compacted_log_entry(row, message_key, severity),
            )
            add_log_to_compacted_entry(grouped_entry, row)
            continue

        raw_value = clean_text(row.get("value", ""))
        group_key = ("raw", entity_name, log_name, bucket_start_ms, raw_value)
        grouped_entry = grouped_entries.setdefault(group_key, new_compacted_log_entry(row, raw_value))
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


def render_compacted_log_message(log_entry: Dict[str, Any]) -> str:
    message = clean_text(log_entry.get("value", ""))
    repeat_count = int(log_entry.get("repeat_count", 1) or 1)
    return f"{message} (count={repeat_count})" if repeat_count > 1 else message


def fold_log_rows_by_display_context(
    log_rows: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> List[Dict[str, Any]]:
    """Fold routine same-context log summaries into one display row."""
    folded_rows: List[Dict[str, Any]] = []
    groups: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    for row in log_rows:
        severity = clean_text(row.get("severity", ""))
        message = clean_text(row.get("value", ""))
        if log_entry_should_keep_separate(severity, message):
            folded_rows.append(dict(row))
            continue

        timestamp_ms = int(row.get("timestamp_ms", 0))
        bucket_start_ms = log_aggregation_bucket_start(timestamp_ms, log_aggregation_bucket_ms)
        group_key = (
            bucket_start_ms,
            clean_text(row.get("cmdb_id", "")),
            clean_text(row.get("log_name", "")),
            severity,
        )
        grouped_entry = groups.get(group_key)
        if grouped_entry is None:
            grouped_entry = dict(row)
            grouped_entry["_message_parts"] = [render_compacted_log_message(row)]
            groups[group_key] = grouped_entry
            folded_rows.append(grouped_entry)
        else:
            grouped_entry["timestamp_ms"] = min(int(grouped_entry["timestamp_ms"]), timestamp_ms)
            grouped_entry["timestamp_end_ms"] = max(
                int(grouped_entry.get("timestamp_end_ms", grouped_entry["timestamp_ms"])),
                int(row.get("timestamp_end_ms", timestamp_ms)),
            )
            grouped_entry["_message_parts"].append(render_compacted_log_message(row))

    for row in folded_rows:
        parts = row.pop("_message_parts", None)
        if parts and len(parts) > 1:
            row["value"] = "[" + "; ".join(parts) + "]"
            row["repeat_count"] = 1
    return folded_rows


def collect_span_log_candidates(
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> List[Dict[str, Any]]:
    """Collect same-entity logs inside each span duration at 10-digit second precision."""
    selected_logs = []
    selected_log_keys: Set[Any] = set()

    for span in trace_spans:
        span_entity = normalize_entity_name_for_match(span.get("cmdb_id", ""))
        if not span_entity:
            continue

        span_start_second = timestamp_to_second_key(span.get("timestamp_ms", 0))
        span_end_second = timestamp_to_second_key(
            max(int(span.get("timestamp_ms", 0)), int(span.get("span_end_ms", span.get("timestamp_ms", 0))))
        )
        if span_end_second < span_start_second:
            span_start_second, span_end_second = span_end_second, span_start_second

        window_start_ms = span_start_second * 1000
        window_end_ms = span_end_second * 1000 + 999
        entity_logs = log_rows_by_entity.get(span_entity, ())
        entity_timestamps = log_timestamps_by_entity.get(span_entity, ())
        for row in slice_rows_by_time(entity_logs, entity_timestamps, window_start_ms, window_end_ms):
            row_second = int(row["_second_key"])
            if row_second < span_start_second or row_second > span_end_second:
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
    return compact_span_log_candidates(selected_logs, log_aggregation_bucket_ms)


def format_log_timestamp(log_entry: Dict[str, Any]) -> str:
    """Render a single timestamp or compacted timestamp range for logs."""
    start_ms = int(log_entry["timestamp_ms"])
    end_ms = int(log_entry.get("timestamp_end_ms", start_ms))
    start_text = format_timestamp(start_ms, mode="second")
    if end_ms <= start_ms:
        return start_text
    return f"{start_text} to {format_timestamp(end_ms, mode='second')}"


def format_log_value_fields(log_entry: Dict[str, Any]) -> str:
    """Render log value fields while keeping parsed details in stable fields."""
    log_value = clean_text(log_entry.get("value", ""))
    severity = clean_text(log_entry.get("severity", "")).upper()
    if severity:
        return f"severity={severity}, message={log_value}"

    log_name = clean_text(log_entry.get("log_name", "")).lower()
    if "service_application" not in log_name:
        return f"message={log_value}"
    match = APPLICATION_LOG_FIELD_PATTERN.match(log_value)
    if not match:
        return f"message={normalize_application_log_message(log_value)}"
    severity = clean_text(match.group("severity")).upper()
    message = normalize_application_log_message(match.group("message"))
    return f"severity={severity}, message={message}"


def format_log_rows(
    log_rows: Sequence[Dict[str, Any]],
    log_aggregation_bucket_ms: int,
) -> str:
    """Render selected logs into a stable multi-line block."""
    if not log_rows:
        return "None"

    lines = []
    for idx, row in enumerate(
        fold_log_rows_by_display_context(log_rows, log_aggregation_bucket_ms)
    ):
        row["log_id"] = f"L{idx:02d}"
        entity_name = clean_text(row.get("cmdb_id", "")) or "unknown"
        log_name = clean_text(row.get("log_name", ""))
        repeat_count = int(row.get("repeat_count", 1) or 1)
        value_fields = format_log_value_fields(row)
        if repeat_count > 1 and value_fields.startswith("severity=") and ", message=" in value_fields:
            severity_text, message_text = value_fields.split(", message=", 1)
            value_fields = f"{severity_text}, count={repeat_count}, message={message_text}"
        elif repeat_count > 1:
            value_fields = f"count={repeat_count}, {value_fields}"
        lines.append(
            f"[{row['log_id']}] timestamp={format_log_timestamp(row)}, "
            f"{semantic_entity_fields(dataset='aiops2022', entity_name=entity_name)}, "
            f"log_name={log_name}, {value_fields}"
        )
    return "\n".join(lines)


# Metric prompt rendering helpers
def metric_family_fold_info(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str, int]]:
    """Return family name, display member name, and order for folded metric rendering."""
    metric_name = metric_entry_name(metric_entry)
    normalized_name = metric_name.lower()

    if metric_entry.get("_is_service_kpi"):
        order = {"rr": 0, "cnt": 1, "sr": 2, "mrt": 3}
        return "ServiceKPI", format_metric_name_for_prompt(metric_name), order.get(normalized_name, 99)

    container_info = parse_container_metric_for_fold(metric_entry)
    if container_info is not None:
        family, qualifier, kind = container_info
        group_name = f"{family}_{qualifier}" if qualifier else family
        kind_key = clean_text(kind).lower()
        order = CONTAINER_METRIC_FOLD_KIND_ORDER.get(family, ())
        return group_name, clean_text(kind), order.index(kind_key) if kind_key in order else len(order)

    istio_match = re.match(r"^istio_(?P<kind>request_bytes|request_duration_milliseconds|request_messages|requests|response_bytes|response_messages|tcp_.+?)(?P<tail>\..+)?$", metric_name, re.I)
    if istio_match:
        order = {
            "requests": 0,
            "request_messages": 1,
            "request_bytes": 2,
            "request_duration_milliseconds": 3,
            "response_messages": 4,
            "response_bytes": 5,
        }
        kind = clean_text(istio_match.group("kind"))
        tail = clean_text(istio_match.group("tail") or "")
        display_name = f"{kind}{tail}"
        return "IstioTraffic", display_name, order.get(kind.lower(), 50)

    system_match = re.match(r"^system\.(?P<family>cpu|disk|io|load|mem|net)\.(?P<kind>.+)$", metric_name, re.I)
    if system_match:
        family = clean_text(system_match.group("family")).lower()
        kind = clean_text(system_match.group("kind"))
        group_name = {
            "cpu": "SystemCPU",
            "disk": "SystemDisk",
            "io": "SystemIO",
            "load": "SystemLoad",
            "mem": "SystemMemory",
            "net": "SystemNetwork",
        }[family]
        order = SYSTEM_METRIC_FOLD_KIND_ORDER.get(group_name, ())
        kind_key = kind.lower()
        return group_name, kind, order.index(kind_key) if kind_key in order else len(order)

    java_match = re.match(r"^java_lang_(?P<family>[^_]+)_(?P<rest>.+)$", metric_name, re.I)
    if java_match:
        family = clean_text(java_match.group("family"))
        rest = clean_text(java_match.group("rest"))
        family_key = family.lower()
        if family_key in {"memorypool", "garbagecollector"} and "_" in rest:
            subgroup = f"{family}.{rest.split('_', 1)[0]}"
            return f"JVM{subgroup}", rest, 0
        if family_key in {"memory", "operatingsystem", "threading"}:
            display_name = f"{family}.{rest}"
            return (
                "JVMRuntime",
                display_name,
                JVM_RUNTIME_METRIC_FOLD_KIND_ORDER.index(display_name)
                if display_name in JVM_RUNTIME_METRIC_FOLD_KIND_ORDER
                else len(JVM_RUNTIME_METRIC_FOLD_KIND_ORDER),
            )
        return f"JVM{family}", rest, 0

    java_nio_match = re.match(r"^java_nio_BufferPool_(?P<kind>[^.]+)\.(?P<pool>.+)$", metric_name, re.I)
    if java_nio_match:
        kind = clean_text(java_nio_match.group("kind"))
        pool = clean_text(java_nio_match.group("pool"))
        display_name = f"BufferPool.{pool}.{kind}"
        return (
            "JVMRuntime",
            display_name,
            JVM_RUNTIME_METRIC_FOLD_KIND_ORDER.index(display_name)
            if display_name in JVM_RUNTIME_METRIC_FOLD_KIND_ORDER
            else len(JVM_RUNTIME_METRIC_FOLD_KIND_ORDER),
        )

    jvm_memory_match = re.match(r"^jvm_memory(?:_pool)?_MB_used\.(?P<area>.+)$", metric_name, re.I)
    if jvm_memory_match:
        area = clean_text(jvm_memory_match.group("area"))
        display_name = f"MemoryPool.used.{area}" if metric_name.lower().startswith("jvm_memory_pool_") else f"Memory.used.{area}"
        return (
            "JVMRuntime",
            display_name,
            JVM_RUNTIME_METRIC_FOLD_KIND_ORDER.index(display_name)
            if display_name in JVM_RUNTIME_METRIC_FOLD_KIND_ORDER
            else len(JVM_RUNTIME_METRIC_FOLD_KIND_ORDER),
        )

    return None


def metric_family_fold_sort_key(metric_entry: Dict[str, Any]) -> Tuple[int, str, str]:
    fold_info = metric_family_fold_info(metric_entry)
    if fold_info is None:
        return (99, metric_entry_name(metric_entry), clean_text(metric_entry.get("metric_id", "")))
    _, display_name, order = fold_info
    return (order, display_name, clean_text(metric_entry.get("metric_id", "")))


def build_metric_prompt_lines(selected_metrics: Sequence[Dict[str, Any]]) -> List[str]:
    """Render metric evidence lines with family folding and shared timestamp display."""
    fold_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    lines: List[str] = []

    def fold_value(entry: Dict[str, Any]) -> str:
        return clean_text(entry.get("value_prompt", "<ts><ts/>"))

    def folded_timestamps(entries: Sequence[Dict[str, Any]]) -> str:
        parts = [compact_timestamp_list(entry.get("value_timestamps", [])) for entry in entries]
        if not parts:
            return "[]"
        if all(part == parts[0] for part in parts):
            return parts[0]
        return "{" + "; ".join(parts) + "}"

    def have_shared_timestamps(entries: Sequence[Dict[str, Any]]) -> bool:
        parts = [compact_timestamp_list(entry.get("value_timestamps", [])) for entry in entries]
        return bool(parts) and all(part == parts[0] for part in parts)

    def folded_values(entries: Sequence[Dict[str, Any]]) -> str:
        shared_timestamps = have_shared_timestamps(entries)
        values = []
        for entry in entries:
            fold_info = metric_family_fold_info(entry)
            member_name = fold_info[1] if fold_info is not None else build_metric_name_label(entry)
            metric_id = clean_text(entry.get("metric_id", ""))
            prefix = f"{metric_id} {member_name}" if metric_id else member_name
            if not shared_timestamps:
                prefix = f"{prefix} timestamps={compact_timestamp_list(entry.get('value_timestamps', []))}"
            values.append(f"{prefix}: {fold_value(entry)}")
        return "{" + "; ".join(values) + "}"

    for entry in selected_metrics:
        fold_info = metric_family_fold_info(entry)
        if fold_info is None:
            continue
        group_name, _, _ = fold_info
        fold_groups[(build_metric_entity_label(entry), group_name)].append(entry)

    used_ids: Set[str] = set()
    for entry in selected_metrics:
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id in used_ids:
            continue

        entity_name = build_metric_entity_label(entry)
        fold_info = metric_family_fold_info(entry)
        if fold_info is not None:
            group_name, _, _ = fold_info
            group = fold_groups.get((entity_name, group_name), [])
            if len(group) > 1:
                group = sorted(group, key=metric_family_fold_sort_key)
                ids = ",".join(clean_text(item.get("metric_id", "")) for item in group)
                member_names = ", ".join(metric_family_fold_info(item)[1] for item in group)
                timestamps = folded_timestamps(group)
                values = folded_values(group)
                if have_shared_timestamps(group):
                    lines.append(f"[{ids}] {metric_entity_fields(entry, dataset='aiops2022', display_entity_name=entity_name)}, metric_name={group_name}({member_names}), timestamps={timestamps}, values={values}")
                else:
                    lines.append(f"[{ids}] {metric_entity_fields(entry, dataset='aiops2022', display_entity_name=entity_name)}, metric_name={group_name}({member_names}), values={values}")
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue

        metric_timestamps = compact_timestamp_list(entry.get("value_timestamps", []))
        metric_name_text = build_metric_name_label(entry)
        value_prompt = fold_value(entry)
        lines.append(f"[{metric_id}] timestamp={metric_timestamps}, {metric_entity_fields(entry, dataset='aiops2022', display_entity_name=entity_name)}, metric_name={metric_name_text}, values={value_prompt}")
        used_ids.add(metric_id)

    return lines


def build_metric_prompt_and_timeseries(
    selected_metrics: Sequence[Dict[str, Any]],
    encoding_method: str,
) -> Tuple[str, List[np.ndarray]]:
    """Encode selected metrics and serialize them into a stable multi-line prompt block."""
    encoded_timeseries = []

    for idx, metric_entry in enumerate(selected_metrics):
        values = np.array(metric_entry["values"], dtype=float)
        scaled_timeseries, cur_ts_prompt, _ = timeseries_encoding(values, encoding_method)
        encoded_timeseries.append(scaled_timeseries)
        metric_entry["metric_id"] = f"M{idx:02d}"
        metric_entry["value_prompt"] = cur_ts_prompt

    metric_prompt_parts = build_metric_prompt_lines(selected_metrics)
    metric_text = "\n".join(metric_prompt_parts) if metric_prompt_parts else "None"
    return reindex_metric_prompt(metric_text, encoded_timeseries)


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
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    date_records: Sequence[Dict[str, Any]],
    pod_node_map: Mapping[str, str],
    log_aggregation_bucket_ms: int,
) -> Optional[Dict[str, Any]]:
    """Collect one complete request trace plus its same-entity metrics/logs."""
    window_start_ms = int(trace_request["window_start_ms"])
    window_end_ms = int(trace_request["window_end_ms"])
    trace_services = list(trace_request.get("trace_services", ()))
    trace_nodes = list(trace_request.get("trace_nodes", ()))
    trace_spans = list(trace_request.get("trace_spans", ()))
    window_records = get_trace_window_records(
        date_records,
        window_start_ms,
        window_end_ms,
        trace_services,
        trace_nodes,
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
    )
    if not metric_candidates or not log_candidates:
        return None

    sample = {
        "trace_id": trace_request["trace_id"],
        "trace_services": trace_services,
        "trace_nodes": trace_nodes,
        "trace_spans": trace_spans,
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "window_records": list(window_records),
        "metric_candidates": metric_candidates,
        "log_candidates": log_candidates,
    }
    for key in ("trace_topology_signature", "trace_topology_name"):
        if key in trace_request:
            sample[key] = trace_request[key]
    return sample


def split_case_keys(window_records: Sequence[Dict[str, Any]]) -> List[str]:
    """Build the one stable injection ID required by sampled split logic."""
    if not window_records:
        return []
    case_keys = {
        "|".join(
            (
                clean_text(record.get("partition_key") or record.get("date", "")),
                clean_text(record.get("entity_level", "")).lower(),
                clean_text(record.get("entity_id", "")).lower(),
                clean_text(record.get("anomaly_type", "")).lower(),
                clean_text(record.get("failure_type", "")).lower(),
                str(int(record["st_ms"])),
                str(int(record["ed_ms"])),
            )
        )
        for record in window_records
    }
    if len(case_keys) != 1:
        raise ValueError(
            "One trace matched multiple AIOps2022 fault cases: "
            f"{sorted(case_keys)}"
        )
    return sorted(case_keys)


def serialize_label_list(items: Iterable[str]) -> Optional[str]:
    """Serialize unique label values in stable order."""
    values = sorted({clean_text(item) for item in items if clean_text(item)})
    if not values:
        return None
    return ", ".join(values)


def build_label_payload(
    window_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
) -> Dict[str, Any]:
    """Build the fixed 2022 interval label saved with context evidence."""
    if not window_records:
        return {
            "has_anomaly": False,
            "affected_entity_level": None,
            "affected_entity": None,
            "anomaly_type": None,
            "failure_type": None,
            "anomaly_start": None,
            "anomaly_end": None,
        }

    affected_entity = serialize_label_list(record["entity_id"] for record in window_records)
    affected_entity_level = serialize_label_list(record["entity_level"] for record in window_records)
    anomaly_type = serialize_label_list(record["anomaly_type"] for record in window_records)
    failure_type = serialize_label_list(record["failure_type"] for record in window_records)
    starts = [max(int(record["st_ms"]), window_start_ms) for record in window_records]
    ends = [min(int(record["ed_ms"]), window_end_ms) for record in window_records]
    return {
        "has_anomaly": True,
        "affected_entity_level": affected_entity_level,
        "affected_entity": affected_entity,
        "anomaly_type": anomaly_type,
        "failure_type": failure_type,
        "anomaly_start": format_timestamp(min(starts)),
        "anomaly_end": format_timestamp(max(ends)),
    }


def build_context_evidence_record(
    window_sample: Dict[str, Any],
    encoding_method: str,
    log_aggregation_bucket_ms: int,
) -> Dict[str, Any]:
    """Render one lightweight trace evidence record for downstream AD/ATI builders."""
    selected_metrics = list(window_sample["metric_candidates"])
    selected_logs = list(window_sample["log_candidates"])
    window_start_ms = int(window_sample["window_start_ms"])
    window_end_ms = int(window_sample["window_end_ms"])
    metric_text, encoded_timeseries = (
        build_metric_prompt_and_timeseries(selected_metrics, encoding_method)
        if selected_metrics
        else ("None", [])
    )
    log_text = format_log_rows(selected_logs, log_aggregation_bucket_ms)
    record = {
        "trace_id": window_sample["trace_id"],
        "window_start": format_timestamp(window_start_ms),
        "window_end": format_timestamp(window_end_ms),
        "services": list(window_sample.get("trace_services", ())),
        "traces": render_trace_spans(
            list(window_sample.get("trace_spans", ())),
            dataset="aiops2022",
            trace_id=window_sample["trace_id"],
            format_timestamp=format_timestamp,
        ),
        "metrics": metric_text if metric_text else "None",
        "logs": log_text if log_text else "None",
        "timeseries": timeseries_to_list(encoded_timeseries, digits=4) if encoded_timeseries else [],
        "label": build_label_payload(window_sample["window_records"], window_start_ms, window_end_ms),
    }
    for key in ("trace_topology_signature", "trace_topology_name"):
        if key in window_sample:
            record[key] = window_sample[key]
    case_keys = split_case_keys(window_sample["window_records"])
    if case_keys:
        record[SPLIT_CASE_KEYS_FIELD] = case_keys
    return record


def iter_date_context_records(
    date_dir: Union[str, Path],
    date_records: Sequence[Dict[str, Any]],
    encoding_method: str,
    filter_metric_context_contaminated_negatives: bool,
    log_aggregation_bucket_ms: int,
    skip_trace_ids: Optional[Set[str]] = None,
) -> Iterator[Dict[str, Any]]:
    """Build context records for one date, optionally restricted to selected traces."""
    date_dir = Path(date_dir)
    skip_trace_ids = skip_trace_ids or set()
    trace_requests = [
        trace_request
        for trace_request in collect_date_trace_requests(date_dir)
        if clean_text(trace_request.get("trace_id", "")) not in skip_trace_ids
    ]
    if not trace_requests:
        return

    metric_rows, log_rows = collect_date_metric_log_rows(date_dir)
    (
        metric_rows_by_entity,
        metric_timestamps_by_entity,
        metric_rows_by_service,
        metric_timestamps_by_service,
    ) = build_metric_row_indexes(metric_rows)
    log_rows_by_entity, log_timestamps_by_entity = build_log_row_indexes(log_rows)
    pod_node_map = build_pod_node_map(metric_rows)

    for trace_request in trace_requests:
        trace_request["trace_nodes"] = infer_trace_nodes_from_pod_map(
            pod_node_map,
            trace_request.get("trace_spans", ()),
        )
        has_anomaly = trace_request_has_anomaly(trace_request, date_records)
        if (
            filter_metric_context_contaminated_negatives
            and not has_anomaly
            and trace_metric_context_has_anomaly(trace_request, date_records)
        ):
            continue
        trace_request["trace_topology_signature"] = build_trace_topology_signature(trace_request)
        trace_request["trace_topology_name"] = build_trace_topology_name(trace_request)
        sample = build_trace_sample(
            trace_request=trace_request,
            metric_rows_by_entity=metric_rows_by_entity,
            metric_timestamps_by_entity=metric_timestamps_by_entity,
            metric_rows_by_service=metric_rows_by_service,
            metric_timestamps_by_service=metric_timestamps_by_service,
            log_rows_by_entity=log_rows_by_entity,
            log_timestamps_by_entity=log_timestamps_by_entity,
            date_records=date_records,
            pod_node_map=pod_node_map,
            log_aggregation_bucket_ms=log_aggregation_bucket_ms,
        )
        if sample is not None:
            yield build_context_evidence_record(
                sample,
                encoding_method,
                log_aggregation_bucket_ms,
            )


def process_date_dir(
    date_dir: Union[str, Path],
    date_records: Sequence[Dict[str, Any]],
    context_evidence_dir: Union[str, Path],
    dataset_tag: str,
    shard_hours: int,
    flush_every: int,
    encoding_method: str,
    filter_metric_context_contaminated_negatives: bool,
    log_aggregation_bucket_ms: int,
) -> Tuple[str, int]:
    """Extract one date directory and write two-hour evidence shards."""
    date_dir = Path(date_dir)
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
        for record in iter_date_context_records(
            date_dir,
            date_records,
            encoding_method,
            filter_metric_context_contaminated_negatives,
            log_aggregation_bucket_ms,
            skip_trace_ids=existing_trace_ids,
        ):
            write_record(record)
    finally:
        for file_handle in file_handles.values():
            file_handle.flush()
            file_handle.close()

    # Commit one clean date snapshot so removed or newly invalid traces cannot
    # survive from an older extraction format.
    for final_path in sorted(output_dir.glob("*.jsonl")):
        final_path.unlink()
    for temp_path in sorted(temp_paths):
        if temp_path.exists():
            os.replace(temp_path, temp_path.with_suffix(""))
    return date_dir.name, write_count


