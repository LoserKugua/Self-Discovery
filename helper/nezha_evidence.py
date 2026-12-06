import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import *

import numpy as np
from helper.nezha_io import (
    LEFT_TICKET_INFO_START,
    LEFT_TICKET_ROUTE_PATTERN,
    LOG_ANOMALY_MESSAGE_PATTERN,
    LOG_CONVERT_CURRENCY_PATTERN,
    LOG_CURRENCY_CODE_PATTERN,
    LOG_ITEM_QUANTITY_PATTERN,
    LOG_PRODUCT_ID_PATTERN,
    LOG_RECOMMENDATION_PRODUCTS_PATTERN,
    LOG_USER_CURRENCY_PATTERN,
    LOG_UUID_PATTERN,
    NEZHA_ALWAYS_DROP_METRIC_NAMES,
    NEZHA_DROP_IF_LOW_VARIATION_METRIC_NAMES,
    NEZHA_FRONTEND_LATENCY_METRIC_NAMES,
    NEZHA_FRONTEND_POD_SERVER_LATENCY_METRIC_NAMES,
    NEZHA_LOW_VARIATION_RELATIVE_RANGE,
    NEZHA_METRIC_FOLD_DEFINITIONS,
    NEZHA_RATE_METRIC_NAMES,
    TRAIN_TICKET_FIELD_PATTERNS,
    TRAIN_TICKET_ROUTE_PATTERN,
    TRAIN_TICKET_ROUTE_STATIONS_PATTERN,
    TRAIN_TICKET_TRAVEL_RESULT_TRAIN_TYPE_PATTERN,
    build_log_indexes,
    build_metric_indexes,
    build_trace_topology_name,
    build_trace_topology_signature,
    clean_text,
    collect_log_rows,
    collect_metric_rows,
    collect_trace_requests,
    compact_timestamp_list,
    format_timestamp,
    get_trace_window_records,
    metric_context_window_ms,
    normalize_pod_name,
    slice_rows_by_time,
    span_metric_entity_keys,
    trace_metric_lookahead_has_anomaly,
    trace_request_has_anomaly,
)
from helper.trace_rendering import (
    alias_nezha_name,
    alias_nezha_records,
    build_nezha_pod_aliases,
    metric_entity_fields,
    render_trace_spans,
    semantic_entity_fields,
)
from utils.encoding_utils import reindex_metric_prompt, timeseries_encoding, timeseries_to_list

SPLIT_CASE_KEYS_FIELD = "_split_case_keys"


def metric_entry_values(metric_entry: Dict[str, Any]) -> List[float]:
    """Return finite metric values as floats for filtering rules."""
    values = []
    for raw_value in metric_entry.get("values", ()):
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    return values


def metric_entry_name(metric_entry: Dict[str, Any]) -> str:
    """Return the cleaned metric name."""
    return clean_text(metric_entry.get("metric_name", ""))


def metric_entry_is_all_zero(metric_entry: Dict[str, Any]) -> bool:
    """Return whether all finite values are effectively zero."""
    values = metric_entry_values(metric_entry)
    return bool(values) and all(abs(value) <= 1e-12 for value in values)


def metric_entry_relative_range(metric_entry: Dict[str, Any]) -> float:
    """Compute normalized max-min variation for a metric."""
    values = metric_entry_values(metric_entry)
    if not values:
        return 0.0
    scale = max(1.0, max(abs(value) for value in values))
    return (max(values) - min(values)) / scale


def metric_entry_is_constant_100_rate(metric_entry: Dict[str, Any]) -> bool:
    """Drop service rate metrics that stay at 100 in the local window."""
    values = metric_entry_values(metric_entry)
    return bool(values) and all(abs(value - 100.0) <= 1e-12 for value in values)


def metric_entry_is_low_variation(metric_entry: Dict[str, Any]) -> bool:
    """Identify near-constant local windows for Nezha low-signal metrics."""
    return metric_entry_relative_range(metric_entry) <= NEZHA_LOW_VARIATION_RELATIVE_RANGE


def metric_entry_entity_names(metric_entry: Dict[str, Any]) -> Set[str]:
    """Return every entity represented by one metric entry."""
    entity_names = {
        clean_text(member)
        for member in metric_entry.get("entity_members", ())
        if clean_text(member)
    }
    entity_name = clean_text(metric_entry.get("entity_name", ""))
    if entity_name:
        entity_names.add(entity_name)
    return entity_names


def build_metric_entity_label(metric_entry: Dict[str, Any]) -> str:
    """Render one metric entity label, preserving merged pod membership."""
    entity_names = sorted(metric_entry_entity_names(metric_entry))
    if len(entity_names) > 1:
        return ", ".join(entity_names)
    if entity_names:
        return entity_names[0]
    return "unknown"


def metric_entry_exact_duplicate_key(metric_entry: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
    """Build an exact-match key for pod metrics that can be safely merged."""
    entity_level = clean_text(metric_entry.get("entity_level", ""))
    if entity_level != "pod":
        return None
    return (
        metric_entry_name(metric_entry),
        entity_level,
        tuple(int(timestamp_ms) for timestamp_ms in metric_entry.get("value_timestamps", ())),
        tuple(float(value) for value in metric_entry.get("values", ())),
    )


def merge_metric_entity_members(
    target_entry: Dict[str, Any],
    source_entry: Dict[str, Any],
) -> None:
    """Merge represented entity names from source_entry into target_entry."""
    merged_members = sorted(metric_entry_entity_names(target_entry) | metric_entry_entity_names(source_entry))
    target_entry["entity_members"] = merged_members
    if len(merged_members) == 1:
        target_entry["entity_name"] = merged_members[0]
    target_entry["latest_timestamp_ms"] = max(
        int(target_entry.get("latest_timestamp_ms", 0)),
        int(source_entry.get("latest_timestamp_ms", 0)),
    )


def group_exact_duplicate_metric_candidates(
    metric_entries: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge pod metrics that have exactly identical names, timestamps, and values."""
    grouped_entries: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    compacted_entries: List[Dict[str, Any]] = []

    for entry in metric_entries:
        copied_entry = dict(entry)
        duplicate_key = metric_entry_exact_duplicate_key(copied_entry)
        if duplicate_key is None:
            compacted_entries.append(copied_entry)
            continue

        grouped_entry = grouped_entries.get(duplicate_key)
        if grouped_entry is None:
            grouped_entries[duplicate_key] = copied_entry
            continue

        merge_metric_entity_members(grouped_entry, copied_entry)

    compacted_entries.extend(grouped_entries.values())
    compacted_entries.sort(key=metric_entry_prompt_sort_key)
    return compacted_entries


def metric_entry_should_keep_nezha(metric_entry: Dict[str, Any]) -> bool:
    """Apply conservative Nezha metric filtering rules."""
    metric_name = metric_entry_name(metric_entry)
    values = metric_entry_values(metric_entry)
    if metric_name in NEZHA_ALWAYS_DROP_METRIC_NAMES:
        return False
    if len(values) <= 1 or len(metric_entry.get("value_timestamps", ())) <= 1:
        return False
    if metric_name in NEZHA_RATE_METRIC_NAMES and metric_entry_is_constant_100_rate(metric_entry):
        return False
    if metric_name in NEZHA_DROP_IF_LOW_VARIATION_METRIC_NAMES:
        if metric_entry_is_all_zero(metric_entry) or metric_entry_is_low_variation(metric_entry):
            return False
    return True


def prune_frontend_duplicate_latency_metrics(metric_entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    has_frontend_latency = any(
        metric_entry_name(entry) in NEZHA_FRONTEND_LATENCY_METRIC_NAMES
        and clean_text(entry.get("entity_name", "")).lower() == "frontend"
        for entry in metric_entries
    )
    if not has_frontend_latency:
        return [dict(entry) for entry in metric_entries]
    return [
        dict(entry)
        for entry in metric_entries
        if not (
            metric_entry_name(entry) in NEZHA_FRONTEND_POD_SERVER_LATENCY_METRIC_NAMES
            and normalize_pod_name(entry.get("entity_name", "")).lower() == "frontend"
        )
    ]


def metric_fold_info(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str, int]]:
    """Return Nezha fold group, display name, and sort order for one metric."""
    return NEZHA_METRIC_FOLD_DEFINITIONS.get(metric_entry_name(metric_entry))


def metric_entry_prompt_sort_key(metric_entry: Dict[str, Any]) -> Tuple[str, str, int, str, str, str]:
    fold_info = metric_fold_info(metric_entry)
    if fold_info is None:
        group_name = metric_entry_name(metric_entry)
        display_name = group_name
        display_order = 0
    else:
        group_name, display_name, display_order = fold_info
    return (
        build_metric_entity_label(metric_entry),
        group_name,
        display_order,
        display_name,
        metric_entry_name(metric_entry),
        clean_text(metric_entry.get("metric_key", "")),
    )


def folded_metric_timestamps(
    metric_entries: Sequence[Dict[str, Any]],
    display_timezone: Any,
) -> str:
    """Render folded metric timestamps in the same member order as values."""
    parts = [
        compact_timestamp_list(entry.get("value_timestamps", []), display_timezone)
        for entry in metric_entries
    ]
    if not parts:
        return "[]"
    if all(part == parts[0] for part in parts):
        return parts[0]
    return "{" + "; ".join(parts) + "}"


def folded_metric_values(
    metric_entries: Sequence[Dict[str, Any]],
    display_timezone: Any,
) -> str:
    """Render folded values as explicit metric-id/name to series mappings."""
    timestamp_parts = [
        compact_timestamp_list(entry.get("value_timestamps", []), display_timezone)
        for entry in metric_entries
    ]
    has_shared_timestamps = bool(timestamp_parts) and all(part == timestamp_parts[0] for part in timestamp_parts)

    values = []
    for entry, timestamp_text in zip(metric_entries, timestamp_parts):
        value_prompt = clean_text(entry.get("value_prompt", "<ts><ts/>"))
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id and value_prompt.startswith(f"{metric_id}="):
            value_prompt = value_prompt[len(metric_id) + 1 :]

        fold_info = metric_fold_info(entry)
        metric_name = fold_info[1] if fold_info is not None else metric_entry_name(entry)
        prefix = f"{metric_id} {metric_name}" if metric_id else metric_name
        if not has_shared_timestamps:
            prefix = f"{prefix} timestamps={timestamp_text}"
        values.append(f"{prefix}: {value_prompt}")

    return "{" + ", ".join(values) + "}"


def build_folded_metric_text_lines(
    selected_metrics: Sequence[Dict[str, Any]],
    display_timezone: Any,
) -> List[str]:
    """Render Nezha metric evidence lines with lightweight family folding."""
    fold_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for entry in selected_metrics:
        fold_info = metric_fold_info(entry)
        if fold_info is None:
            continue
        group_name, _, _ = fold_info
        entity_name = build_metric_entity_label(entry)
        fold_groups[(entity_name, group_name)].append(entry)

    used_ids: Set[str] = set()
    lines: List[str] = []
    for entry in selected_metrics:
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id in used_ids:
            continue

        entity_name = build_metric_entity_label(entry)
        fold_info = metric_fold_info(entry)
        if fold_info is not None:
            group_name, _, _ = fold_info
            group = fold_groups.get((entity_name, group_name), [])
            if len(group) > 1:
                group = sorted(group, key=lambda item: (metric_fold_info(item)[2], clean_text(item.get("metric_id", ""))))
                ids = ", ".join(clean_text(item.get("metric_id", "")) for item in group)
                metric_names = ", ".join(metric_fold_info(item)[1] for item in group)
                timestamps = folded_metric_timestamps(group, display_timezone)
                values = folded_metric_values(group, display_timezone)
                if all(
                    compact_timestamp_list(item.get("value_timestamps", []), display_timezone) == timestamps
                    for item in group
                ):
                    lines.append(
                        f"[{ids}] {metric_entity_fields(entry, dataset='nezha', display_entity_name=entity_name)}, metric_name={group_name}({metric_names}), "
                        f"timestamps={timestamps}, values={values}"
                    )
                else:
                    lines.append(f"[{ids}] {metric_entity_fields(entry, dataset='nezha', display_entity_name=entity_name)}, metric_name={group_name}({metric_names}), values={values}")
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue

        timestamps = compact_timestamp_list(entry.get("value_timestamps", []), display_timezone)
        value_prompt = clean_text(entry.get("value_prompt", "<ts><ts/>"))
        metric_name = metric_entry_name(entry)
        lines.append(f"[{metric_id}] timestamp={timestamps}, {metric_entity_fields(entry, dataset='nezha', display_entity_name=entity_name)}, metric_name={metric_name}, values={value_prompt}")
        used_ids.add(metric_id)

    return lines


def collect_span_metric_candidates(
    metric_rows_by_key: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_key: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
    metric_lookback_minutes: int,
    metric_lookahead_minutes: int,
) -> List[Dict[str, Any]]:
    """Collect metrics around each span window from the span pod/service context."""
    metric_map: Dict[str, Dict[str, Any]] = {}
    seen_points: Set[Tuple[str, int, float]] = set()
    trace_service_keys = {
        clean_text(span.get("service_name", "")).lower()
        for span in trace_spans
        if clean_text(span.get("service_name", ""))
    }

    for span in trace_spans:
        span_start_ms = int(span["timestamp_ms"])
        window_start_ms, window_end_ms = metric_context_window_ms(
            span_start_ms,
            metric_lookback_minutes,
            metric_lookahead_minutes,
        )
        for key in span_metric_entity_keys(span):
            rows = metric_rows_by_key.get(key, ())
            timestamps = metric_timestamps_by_key.get(key, ())
            for row in slice_rows_by_time(rows, timestamps, window_start_ms, window_end_ms):
                if row.get("entity_level") == "edge":
                    endpoints = [clean_text(part).lower() for part in clean_text(row.get("entity_name", "")).split("_", 1)]
                    if len(endpoints) != 2 or not all(endpoint in trace_service_keys for endpoint in endpoints):
                        continue
                point_key = (row["metric_key"], row["timestamp_ms"], row["value"])
                if point_key in seen_points:
                    continue
                seen_points.add(point_key)
                entry = metric_map.setdefault(
                    row["metric_key"],
                    {
                        "metric_key": row["metric_key"],
                        "entity_name": row["entity_name"],
                        "entity_level": row["entity_level"],
                        "metric_name": row["metric_name"],
                        "values": [],
                        "value_timestamps": [],
                        "latest_timestamp_ms": row["timestamp_ms"],
                    },
                )
                entry["values"].append(row["value"])
                entry["value_timestamps"].append(row["timestamp_ms"])
                entry["latest_timestamp_ms"] = max(int(entry.get("latest_timestamp_ms", row["timestamp_ms"])), int(row["timestamp_ms"]))

    for entry in metric_map.values():
        points = sorted(zip(entry["value_timestamps"], entry["values"]), key=lambda item: (item[0], item[1]))
        entry["value_timestamps"] = [timestamp for timestamp, _ in points]
        entry["values"] = [value for _, value in points]

    metric_candidates = sorted((dict(entry) for entry in metric_map.values()), key=metric_entry_prompt_sort_key)
    metric_candidates = [dict(entry) for entry in metric_candidates if metric_entry_should_keep_nezha(entry)]
    metric_candidates = prune_frontend_duplicate_latency_metrics(metric_candidates)
    return group_exact_duplicate_metric_candidates(metric_candidates)


def collect_span_log_candidates(log_rows_by_trace: Mapping[str, Sequence[Dict[str, Any]]], trace_request: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect logs that match the current TraceID and SpanID."""
    trace_id = trace_request["trace_id"]
    trace_span_ids = {
        clean_text(span.get("span_id", ""))
        for span in trace_request.get("trace_spans", ())
        if clean_text(span.get("span_id", ""))
    }
    selected = [
        dict(row)
        for row in log_rows_by_trace.get(trace_id, ())
        if clean_text(row.get("span_id", "")) in trace_span_ids
    ]
    return sorted(selected, key=lambda row: (row["timestamp_ms"], row["entity_name"], row["span_id"], row["value"]))


def build_metric_text_and_timeseries(
    selected_metrics: Sequence[Dict[str, Any]],
    encoding_method: str,
    display_timezone: Any,
) -> Tuple[str, List[Any]]:
    """Encode metric series and render folded metric evidence lines."""
    if not selected_metrics:
        return "None", []

    selected_metrics = sorted((dict(metric_entry) for metric_entry in selected_metrics), key=metric_entry_prompt_sort_key)
    encoded_timeseries = []
    for idx, metric_entry in enumerate(selected_metrics):
        values = np.array(metric_entry["values"], dtype=float)
        encoded_series, value_prompt, _ = timeseries_encoding(values, encoding_method)
        encoded_timeseries.append(encoded_series)
        metric_entry["metric_id"] = f"M{idx:02d}"
        metric_entry["value_prompt"] = clean_text(value_prompt)

    metric_lines = build_folded_metric_text_lines(selected_metrics, display_timezone)
    metric_text = "\n".join(metric_lines) if metric_lines else "None"
    return reindex_metric_prompt(metric_text, encoded_timeseries)


def build_left_ticket_info_summary(tickets_text: str, truncated: bool = False) -> str:
    ticket_count = tickets_text.count("Ticket(")
    count_key = "soldTickets_count_observed" if truncated else "soldTickets_count"
    parts = [f"{count_key}={ticket_count}"]
    route_match = LEFT_TICKET_ROUTE_PATTERN.search(tickets_text)
    if route_match:
        start_station = clean_text(route_match.group("start"))
        dest_station = clean_text(route_match.group("dest"))
        if start_station and dest_station:
            parts.append(f"route={start_station}->{dest_station}")
    if truncated:
        parts.append("truncated=true")
    return "LeftTicketInfo{" + ", ".join(parts) + "}"


def summarize_left_ticket_info(message: str) -> str:
    """Replace complete or truncated ticket dumps with compact route and count evidence."""
    parts = []
    cursor = 0
    while True:
        start = message.find(LEFT_TICKET_INFO_START, cursor)
        if start < 0:
            parts.append(message[cursor:])
            break

        parts.append(message[cursor:start])
        tickets_start = start + len(LEFT_TICKET_INFO_START)
        tickets_end = message.find("]}", tickets_start)
        if tickets_end >= 0:
            parts.append(build_left_ticket_info_summary(message[tickets_start:tickets_end]))
            cursor = tickets_end + 2
        else:
            next_part = message.find("; [", tickets_start)
            if next_part >= 0:
                parts.append(build_left_ticket_info_summary(message[tickets_start:next_part], truncated=True))
                cursor = next_part
            else:
                parts.append(build_left_ticket_info_summary(message[tickets_start:], truncated=True))
                cursor = len(message)

    return "".join(parts)


def render_key_value_summary(name: str, parts: Sequence[str]) -> str:
    return f"{name}" + "{" + ",".join(parts) + "}"


def summarize_item_quantity_payload(name: str, message: str, extra_parts: Sequence[str] = ()) -> Optional[str]:
    quantities = [int(match.group("quantity")) for match in LOG_ITEM_QUANTITY_PATTERN.finditer(message)]
    if not quantities:
        return None
    parts = [f"items_count={len(quantities)}", f"total_quantity={sum(quantities)}"]
    parts.extend(extra_parts)
    return render_key_value_summary(name, parts)


def summarize_online_boutique_order_log(message: str) -> str:
    """Replace verbose Online Boutique order payloads with anomaly-useful summaries."""
    lower_message = message.lower()

    if " cart items:" in lower_message:
        return summarize_item_quantity_payload("GetUserCart", message) or message
    if lower_message.startswith("start query cost of products"):
        return summarize_item_quantity_payload("StartQueryProductCost", message) or message
    if lower_message.startswith("query cost of products"):
        return summarize_item_quantity_payload("QueryProductCost", message, ("success=true",)) or message
    if lower_message.startswith("quote shipping with items"):
        return summarize_item_quantity_payload("QuoteShipping", message) or message

    currency_match = LOG_CONVERT_CURRENCY_PATTERN.match(message)
    if currency_match:
        summary_name = "StartConvertCurrency" if currency_match.group("start") else "ConvertCurrency"
        parts = [f"from={currency_match.group('source').upper()}", f"to={currency_match.group('target').upper()}"]
        if currency_match.group("success"):
            parts.append("success=true")
        return render_key_value_summary(summary_name, parts)

    if lower_message.startswith("get shipping cost"):
        currency_match = LOG_CURRENCY_CODE_PATTERN.search(message)
        return render_key_value_summary("GetShippingCost", [f"currency={currency_match.group('currency').upper()}"]) if currency_match else message

    user_currency_match = LOG_USER_CURRENCY_PATTERN.search(message)
    if lower_message.startswith("start placeorder"):
        return render_key_value_summary("StartPlaceOrder", [f"currency={user_currency_match.group('currency').upper()}"]) if user_currency_match else "StartPlaceOrder"
    if lower_message.startswith("placeorder") and "successfully" in lower_message:
        parts = [f"currency={user_currency_match.group('currency').upper()}"] if user_currency_match else []
        parts.append("success=true")
        return render_key_value_summary("PlaceOrder", parts)

    if lower_message.startswith("start prepare order of user"):
        return "StartPrepareOrder"
    if lower_message.startswith("prepare order of user") and "successfully" in lower_message:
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
    if lower_message.startswith("ship order to address") and "successfully" in lower_message:
        return render_key_value_summary("ShipOrder", ["address_present=true", "success=true"])
    if lower_message.startswith("start empty the cart of user"):
        return "StartEmptyCart"
    if lower_message.startswith("empty the cart of user") and "successfully" in lower_message:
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
        currency_match = LOG_CURRENCY_CODE_PATTERN.search(message)
        parts = [f"currency={currency_match.group('currency').upper()}"] if currency_match else []
        parts.append("card_present=true")
        return render_key_value_summary("PaymentServiceCharge", parts)
    if lower_message.startswith("transaction processed:"):
        card_type = message.split(":", 1)[1].strip().split(" ", 1)[0].lower() if ":" in message else "unknown"
        return render_key_value_summary("PaymentTransaction", [f"card_type={card_type}", "success=true"])

    recommendation_match = LOG_RECOMMENDATION_PRODUCTS_PATTERN.match(message)
    if recommendation_match:
        product_count = len(re.findall(r"'[^']+'", recommendation_match.group("products")))
        return render_key_value_summary("ListRecommendations", [f"product_count={product_count}"])

    return message


def first_regex_value(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return clean_text(match.group("value")) if match else ""


def station_count_from_list(text: str) -> int:
    match = TRAIN_TICKET_ROUTE_STATIONS_PATTERN.search(text)
    if not match:
        return 0
    return len([station.strip() for station in match.group("stations").split(",") if station.strip()])


def train_ticket_route_part(text: str) -> str:
    match = TRAIN_TICKET_ROUTE_PATTERN.search(text)
    if not match:
        return ""
    start_station = clean_text(match.group("start"))
    end_station = clean_text(match.group("end"))
    return f"route={start_station}->{end_station}" if start_station and end_station else ""


def find_balanced_object_end(text: str, start: int) -> Tuple[int, bool]:
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return index + 1, False
    next_part = text.find("; [", start)
    return (next_part, True) if next_part >= 0 else (len(text), True)


def replace_balanced_objects(text: str, object_name: str, build_summary: Callable[[str, bool], str]) -> str:
    marker = f"{object_name}("
    parts = []
    cursor = 0
    while True:
        start = text.find(marker, cursor)
        if start < 0:
            parts.append(text[cursor:])
            break
        parts.append(text[cursor:start])
        end, truncated = find_balanced_object_end(text, start)
        parts.append(build_summary(text[start:end], truncated))
        cursor = end
    return "".join(parts)


def summarize_travel_result_object(object_text: str, truncated: bool = False) -> str:
    parts = []
    for key, label in (("status", "status"), ("percent", "percent")):
        value = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS[key], object_text)
        if value:
            parts.append(f"{label}={value}")
    train_type = first_regex_value(TRAIN_TICKET_TRAVEL_RESULT_TRAIN_TYPE_PATTERN, object_text)
    if train_type:
        parts.append(f"train_type={train_type}")
    route = train_ticket_route_part(object_text)
    if route:
        parts.append(route)
    stations_count = station_count_from_list(object_text)
    if stations_count:
        parts.append(f"stations_count={stations_count}")
    economy_price = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["economy_price"], object_text)
    if economy_price:
        parts.append(f"economy_price={economy_price}")
    confort_price = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["confort_price"], object_text)
    if confort_price:
        parts.append(f"confort_price={confort_price}")
    if truncated:
        parts.append("truncated=true")
    return render_key_value_summary("TravelResult", parts or ["present=true"])


def summarize_trip_object(object_text: str, truncated: bool = False) -> str:
    parts = []
    for key, label in (("trip_id", "trip_id"), ("train_type_name", "train_type")):
        value = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS[key], object_text)
        if value:
            parts.append(f"{label}={value}")

    start_match = re.search(r"\bstartStationName=(?P<start>[^,)]+)", object_text, re.I)
    station_match = re.search(r"\bstationsName=(?P<station>[^,)]+)", object_text, re.I)
    if start_match and station_match:
        parts.append(f"route={clean_text(start_match.group('start'))}->{clean_text(station_match.group('station'))}")

    terminal_match = re.search(r"\bterminalStationName=(?P<terminal>[^,)]+)", object_text, re.I)
    if terminal_match:
        parts.append(f"terminal={clean_text(terminal_match.group('terminal'))}")

    start_time_match = re.search(r"\bstartTime=(?P<value>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", object_text, re.I)
    end_time_match = re.search(r"\bendTime=(?P<value>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", object_text, re.I)
    if start_time_match:
        parts.append(f"start_time={clean_text(start_time_match.group('value'))}")
    if end_time_match:
        parts.append(f"end_time={clean_text(end_time_match.group('value'))}")

    if truncated:
        parts.append("truncated=true")
    return render_key_value_summary("Trip", parts or ["present=true"])


def summarize_travel_query_object(object_text: str, truncated: bool = False) -> str:
    parts = []
    for key, label in (("trip_id", "trip_id"), ("train_type_name", "train_type"), ("departure_time", "departure_date")):
        value = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS[key], object_text)
        if value:
            parts.append(f"{label}={value}")
    route_part = ""
    start_match = re.search(r"\bstartPlace=(?P<start>[^,)]+)", object_text, re.I)
    end_match = re.search(r"\bendPlace=(?P<end>[^,)]+)", object_text, re.I)
    if start_match and end_match:
        route_part = f"route={clean_text(start_match.group('start'))}->{clean_text(end_match.group('end'))}"
    else:
        trip_start_match = re.search(r"\bstartStationName=(?P<start>[^,)]+)", object_text, re.I)
        trip_station_match = re.search(r"\bstationsName=(?P<station>[^,)]+)", object_text, re.I)
        if trip_start_match and trip_station_match:
            route_part = f"route={clean_text(trip_start_match.group('start'))}->{clean_text(trip_station_match.group('station'))}"
    if route_part:
        parts.append(route_part)
    if truncated:
        parts.append("truncated=true")
    return render_key_value_summary("TravelQuery", parts or ["present=true"])


def summarize_seat_object(object_text: str, truncated: bool = False) -> str:
    parts = []
    for key, label in (("travel_date", "travel_date"), ("train_number", "train_number"), ("seat_type", "seat_type")):
        value = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS[key], object_text)
        if value:
            parts.append(f"{label}={value}")
    route = train_ticket_route_part(object_text)
    if route:
        parts.append(route)
    stations_count = station_count_from_list(object_text)
    if stations_count:
        parts.append(f"stations_count={stations_count}")
    if truncated:
        parts.append("truncated=true")
    return render_key_value_summary("SeatRequest", parts or ["present=true"])


def summarize_response_object(object_text: str, truncated: bool = False) -> str:
    if "basicPriceRate=" not in object_text and "firstClassPriceRate=" not in object_text:
        return object_text
    parts = []
    status = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["status"], object_text)
    if status:
        parts.append(f"status={status}")
    train_type = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["train_type_name"], object_text)
    if train_type:
        parts.append(f"train_type={train_type}")
    basic_rate = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["basic_price_rate"], object_text)
    if basic_rate:
        parts.append(f"basic_price_rate={basic_rate}")
    first_class_rate = first_regex_value(TRAIN_TICKET_FIELD_PATTERNS["first_class_price_rate"], object_text)
    if first_class_rate:
        parts.append(f"first_class_price_rate={first_class_rate}")
    if truncated:
        parts.append("truncated=true")
    return render_key_value_summary("PriceConfigResponse", parts or ["present=true"])


def summarize_train_ticket_log(message: str) -> str:
    message = replace_balanced_objects(message, "TravelResult", summarize_travel_result_object)
    message = replace_balanced_objects(message, "Travel", summarize_travel_query_object)
    message = replace_balanced_objects(message, "Trip", summarize_trip_object)
    message = replace_balanced_objects(message, "Seat", summarize_seat_object)
    message = replace_balanced_objects(message, "Response", summarize_response_object)
    return message


def normalize_log_message_for_compaction(message: Any) -> str:
    message = summarize_train_ticket_log(summarize_online_boutique_order_log(summarize_left_ticket_info(clean_text(message))))
    message = LOG_UUID_PATTERN.sub("<uuid>", message)
    if message.lower().startswith("get results:"):
        return "get results: <product_result>"
    return LOG_PRODUCT_ID_PATTERN.sub("<id>", message)


def log_row_should_keep_separate(severity: str, message: str) -> bool:
    return severity in {"warn", "error", "fatal"} or bool(LOG_ANOMALY_MESSAGE_PATTERN.search(message))


def compact_log_rows(log_rows: Sequence[Dict[str, Any]], display_timezone: Any) -> List[Dict[str, Any]]:
    compacted = []
    groups: Dict[Tuple[str, str, str, str, str], Dict[str, Any]] = {}
    for row in log_rows:
        copied = dict(row)
        severity = clean_text(copied.get("severity", "")).lower()
        message = clean_text(copied.get("value", ""))
        if log_row_should_keep_separate(severity, message):
            compacted.append(copied)
            continue
        copied["value"] = normalize_log_message_for_compaction(message)
        pod_name = clean_text(copied.get("entity_id", "")) or clean_text(copied.get("entity_name", ""))
        time_text = format_timestamp(int(copied["timestamp_ms"]), display_timezone)
        key = (time_text, pod_name, clean_text(copied.get("container", "")), severity, copied["value"])
        group = groups.get(key)
        if group is None:
            copied["_count"] = 1
            groups[key] = copied
            compacted.append(copied)
        else:
            group["_count"] += 1
    return compacted


def render_compacted_log_message(row: Dict[str, Any]) -> str:
    message = clean_text(row.get("value", ""))
    count = int(row.get("_count", 1))
    return f"{message} (count={count})" if count > 1 else message


def fold_log_rows_by_display_context(
    log_rows: Sequence[Dict[str, Any]],
    display_timezone: Any,
) -> List[Dict[str, Any]]:
    folded = []
    groups: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for row in log_rows:
        copied = dict(row)
        severity = clean_text(copied.get("severity", "")).lower()
        message = clean_text(copied.get("value", ""))
        if log_row_should_keep_separate(severity, message):
            folded.append(copied)
            continue

        pod_name = clean_text(copied.get("entity_id", "")) or clean_text(copied.get("entity_name", ""))
        time_text = format_timestamp(int(copied["timestamp_ms"]), display_timezone)
        key = (time_text, pod_name, clean_text(copied.get("container", "")), severity)
        group = groups.get(key)
        if group is None:
            copied["_message_parts"] = [render_compacted_log_message(copied)]
            groups[key] = copied
            folded.append(copied)
        else:
            group["_message_parts"].append(render_compacted_log_message(copied))

    for row in folded:
        parts = row.pop("_message_parts", None)
        if parts and len(parts) > 1:
            row["value"] = "[" + "; ".join(parts) + "]"
            row["_count"] = 1
    return folded


def format_log_rows(log_rows: Sequence[Dict[str, Any]], display_timezone: Any) -> str:
    """Render selected logs into compact evidence lines."""
    if not log_rows:
        return "None"
    lines = []
    compacted_rows = compact_log_rows(log_rows, display_timezone)
    for idx, row in enumerate(fold_log_rows_by_display_context(compacted_rows, display_timezone)):
        severity = f", severity={row['severity']}" if row.get("severity") else ""
        count = f", count={row['_count']}" if row.get("_count", 1) > 1 else ""
        pod_name = clean_text(row.get("entity_id", "")) or clean_text(row.get("entity_name", "")) or "unknown"
        lines.append(
            f"[L{idx:02d}] timestamp={format_timestamp(row['timestamp_ms'], display_timezone)}, "
            f"{semantic_entity_fields(dataset='nezha', pod_name=pod_name, node_name=row.get('node_name', ''))}, "
            f"container_name={row['container']}{severity}{count}, message={row['value']}"
        )
    return "\n".join(lines)


def build_label_payload(
    window_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
    display_timezone: Any,
) -> Dict[str, Any]:
    """Build the fixed label saved with each context evidence record."""
    if not window_records:
        return {
            "has_anomaly": False,
            "affected_pod": None,
            "anomaly_type": None,
            "failure_type": None,
            "anomaly_start": None,
            "anomaly_end": None,
        }

    anomaly_type = ", ".join(
        sorted({clean_text(record.get("anomaly_type", "")) for record in window_records if clean_text(record.get("anomaly_type", ""))})
    )
    failure_type = ", ".join(
        sorted({clean_text(record.get("failure_type", "")) for record in window_records if clean_text(record.get("failure_type", ""))})
    )
    anomaly_starts = [max(int(window_start_ms), int(record["start_ms"])) for record in window_records]
    anomaly_ends = [min(int(window_end_ms), int(record["end_ms"])) for record in window_records]

    return {
        "has_anomaly": True,
        "affected_pod": ", ".join(sorted({record["entity_id"] for record in window_records})),
        "anomaly_type": anomaly_type or None,
        "failure_type": failure_type or None,
        "anomaly_start": format_timestamp(min(anomaly_starts), display_timezone),
        "anomaly_end": format_timestamp(max(anomaly_ends), display_timezone),
    }


def split_case_keys(window_records: Sequence[Dict[str, Any]]) -> List[str]:
    """Build stable IDs for groundtruth injections used only by sampled split logic."""
    case_keys = []
    for record in window_records:
        case_keys.append(
            "|".join(
                (
                    clean_text(record.get("entity_id", "")).lower(),
                    clean_text(record.get("anomaly_type", "")).lower(),
                    clean_text(record.get("failure_type", "")).lower(),
                    str(int(record["start_ms"])),
                    str(int(record["end_ms"])),
                )
            )
        )
    return sorted(set(case_keys))


def context_evidence_shard_path(
    record: Dict[str, Any],
    base_dir: Path,
    dataset_tag: str,
    shard_hours: int,
) -> Path:
    """Route one record to a date/hour JSONL shard."""
    window_start = clean_text(record["window_start"])
    date_text = window_start[:10]
    hour = int(window_start[11:13])
    shard_start = (hour // shard_hours) * shard_hours
    shard_end = shard_start + shard_hours - 1
    filename = f"{dataset_tag}_trace_evidence_{date_text}_{shard_start:02d}-{shard_end:02d}.jsonl"
    return base_dir / date_text / filename


def build_context_evidence_record(
    trace_request: Dict[str, Any],
    date_records: Sequence[Dict[str, Any]],
    metric_indexes: Tuple[Mapping[str, Sequence[Dict[str, Any]]], Mapping[str, Sequence[int]]],
    log_indexes: Mapping[str, Sequence[Dict[str, Any]]],
    encoding_method: str,
    display_timezone: Any,
    metric_lookback_minutes: int,
    metric_lookahead_minutes: int,
    node_aliases: Mapping[str, str],
) -> Optional[Dict[str, Any]]:
    """Build one trace-level context evidence record."""
    window_records = get_trace_window_records(date_records, trace_request["window_start_ms"], trace_request["window_end_ms"], trace_request["trace_pods"])
    selected_metrics = collect_span_metric_candidates(
        metric_indexes[0],
        metric_indexes[1],
        trace_request["trace_spans"],
        metric_lookback_minutes,
        metric_lookahead_minutes,
    )
    selected_logs = collect_span_log_candidates(log_indexes, trace_request)
    if not selected_metrics and not selected_logs:
        return None

    alias_inputs = [
        *trace_request.get("trace_pods", ()),
        *(row.get("entity_id", "") or row.get("entity_name", "") for row in selected_metrics),
        *(member for row in selected_metrics for member in row.get("entity_members", ())),
        *(row.get("entity_id", "") or row.get("entity_name", "") for row in selected_logs),
        *(row.get("entity_id", "") for row in window_records),
    ]
    pod_aliases = build_nezha_pod_aliases(alias_inputs)
    selected_metrics = alias_nezha_records(selected_metrics, pod_aliases)
    selected_logs = alias_nezha_records(selected_logs, pod_aliases, node_aliases)
    metric_text, encoded_timeseries = build_metric_text_and_timeseries(
        selected_metrics,
        encoding_method,
        display_timezone,
    )
    label = build_label_payload(
        window_records,
        trace_request["window_start_ms"],
        trace_request["window_end_ms"],
        display_timezone,
    )
    if label.get("affected_pod"):
        label["affected_pod"] = ", ".join(
            alias_nezha_name(value.strip(), pod_aliases)
            for value in label["affected_pod"].split(",")
        )
    record = {
        "trace_id": trace_request["trace_id"],
        "window_start": format_timestamp(trace_request["window_start_ms"], display_timezone),
        "window_end": format_timestamp(trace_request["window_end_ms"], display_timezone),
        "pods": [alias_nezha_name(value, pod_aliases) for value in trace_request.get("trace_pods", ())],
        "traces": render_trace_spans(
            trace_request["trace_spans"],
            dataset="nezha",
            trace_id=trace_request["trace_id"],
            format_timestamp=lambda value: format_timestamp(value, display_timezone),
            pod_aliases=pod_aliases,
        ),
        "metrics": metric_text,
        "logs": format_log_rows(selected_logs, display_timezone),
        "timeseries": timeseries_to_list(encoded_timeseries, digits=4) if encoded_timeseries else [],
        "label": label,
    }
    if trace_request.get("trace_topology_signature"):
        record["trace_topology_signature"] = trace_request["trace_topology_signature"]
        record["trace_topology_name"] = build_trace_topology_name(trace_request, pod_aliases)
    case_keys = split_case_keys(window_records)
    if case_keys:
        record[SPLIT_CASE_KEYS_FIELD] = case_keys
    return record


def iter_date_context_records(
    date_dir: Union[str, Path],
    date_records: Sequence[Dict[str, Any]],
    encoding_method: str,
    display_timezone: Any,
    metric_lookback_minutes: int,
    metric_lookahead_minutes: int,
    node_aliases: Mapping[str, str],
) -> Iterator[Dict[str, Any]]:
    """Build context records for one date."""
    date_dir = Path(date_dir)
    eligible_trace_requests = []
    for trace_request in collect_trace_requests(date_dir):
        has_anomaly = trace_request_has_anomaly(trace_request, date_records)
        if not has_anomaly and trace_metric_lookahead_has_anomaly(
            trace_request,
            date_records,
            metric_lookahead_minutes,
        ):
            continue
        trace_request["trace_topology_signature"] = build_trace_topology_signature(trace_request)
        eligible_trace_requests.append(trace_request)

    if not eligible_trace_requests:
        return

    metric_indexes = build_metric_indexes(collect_metric_rows(date_dir))
    log_indexes = build_log_indexes(collect_log_rows(date_dir))
    for trace_request in eligible_trace_requests:
        record = build_context_evidence_record(
            trace_request,
            date_records,
            metric_indexes,
            log_indexes,
            encoding_method,
            display_timezone,
            metric_lookback_minutes,
            metric_lookahead_minutes,
            node_aliases,
        )
        if record is not None:
            yield record


def process_date_dir(
    date_dir: Union[str, Path],
    date_records: Sequence[Dict[str, Any]],
    output_dir: Union[str, Path],
    dataset_tag: str,
    shard_hours: int,
    flush_every: int,
    encoding_method: str,
    display_timezone: Any,
    metric_lookback_minutes: int,
    metric_lookahead_minutes: int,
    node_aliases: Mapping[str, str],
) -> Tuple[str, int]:
    """Extract one date directory and write two-hour evidence shards."""
    date_dir = Path(date_dir)
    output_dir = Path(output_dir)
    file_handles: Dict[Path, Any] = {}
    temp_paths: Set[Path] = set()
    write_count = 0

    def write_record(record: Dict[str, Any]) -> None:
        nonlocal write_count
        temp_path = context_evidence_shard_path(
            record,
            output_dir,
            dataset_tag,
            shard_hours,
        ).with_suffix(".jsonl.tmp")
        if temp_path not in file_handles:
            os.makedirs(temp_path.parent, exist_ok=True)
            file_handles[temp_path] = temp_path.open("wt", encoding="utf-8")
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
            display_timezone,
            metric_lookback_minutes,
            metric_lookahead_minutes,
            node_aliases,
        ):
            write_record(record)
    finally:
        for file_handle in file_handles.values():
            file_handle.flush()
            file_handle.close()

    for temp_path in sorted(temp_paths):
        os.replace(temp_path, temp_path.with_suffix(""))
    return date_dir.name, write_count
