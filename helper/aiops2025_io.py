import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

with open("config/io_dataset_definitions.json", "rt", encoding="utf-8") as file_handle:
    _IO_CONFIG = json.load(file_handle)
_IO_DEFINITIONS = {
    **_IO_CONFIG["COMMON"], **_IO_CONFIG["AIOPS2025"],
}

GROUNDTRUTH_TIMEZONE_OFFSET = "+08:00"
MINUTE_MS = 60 * 1000
SPAN_METRIC_LOOKBACK_MINUTES = 3
SPAN_METRIC_LOOKAHEAD_MINUTES = 1
MAX_TRACE_SPAN_DURATION_MS = 60 * 1000
TRACE_LOG_TIMESTAMP_DIGITS = 10

AIOPS2025_ANOMALY_TYPES = (
    "CPU", "MEMORY", "NETWORK", "DISK", "POD_FAILURE", "PORT_MISCONFIG",
    "CODE_ERROR", "JVM",
)
NO_ANOMALY_STRATUM = "NO_ANOMALY"

SERVICE_KPI_METRIC_NAMES = set(_IO_DEFINITIONS["SERVICE_KPI_METRIC_NAMES"])
SERVICE_KPI_ALIASES = dict(_IO_DEFINITIONS["SERVICE_KPI_ALIASES"])
KPI_DISPLAY_NAMES = dict(_IO_DEFINITIONS["KPI_DISPLAY_NAMES"])
PARQUET_ENTITY_LABEL_FIELDS = tuple(_IO_DEFINITIONS["PARQUET_ENTITY_LABEL_FIELDS"])
METRIC_QUALIFIER_FIELDS = tuple(_IO_DEFINITIONS["METRIC_QUALIFIER_FIELDS"])
TRACE_ID_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_ID_COLUMNS"])
SPAN_ID_COLUMNS = tuple(_IO_DEFINITIONS["SPAN_ID_COLUMNS"])
PARENT_SPAN_ID_COLUMNS = tuple(_IO_DEFINITIONS["PARENT_SPAN_ID_COLUMNS"])
TRACE_START_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_START_COLUMNS"])
TRACE_OPERATION_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_OPERATION_COLUMNS"])
TRACE_DURATION_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_DURATION_COLUMNS"])
TRACE_PROCESS_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_PROCESS_COLUMNS"])
TRACE_REFERENCE_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_REFERENCE_COLUMNS"])
TRACE_TAG_COLUMNS = tuple(_IO_DEFINITIONS["TRACE_TAG_COLUMNS"])
REMOTE_SERVICE_TAG_KEYS = set(_IO_DEFINITIONS["REMOTE_SERVICE_TAG_KEYS"])
STATIC_LOW_SIGNAL_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["STATIC_LOW_SIGNAL_METRIC_REGEXES"])
ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES"])
LOW_VARIATION_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["LOW_VARIATION_METRIC_REGEXES"])
LOG_IMPORTANCE_KEYWORDS = tuple(_IO_DEFINITIONS["LOG_IMPORTANCE_KEYWORDS"])
LOG_UUID_PATTERN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
LOG_HEX_PATTERN = re.compile(r"@[0-9a-f]{6,}\b", re.I)
LOG_DURATION_PATTERN = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|us|µs)\b", re.I)
ANSI_ESCAPE_PATTERN = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
ANSI_SGR_TOKEN_PATTERN = re.compile(r"\[(?:\d{1,3};)*\d{1,3}m")
IP_ADDRESS_PATTERN = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?$")
NODE_NAME_PATTERN = re.compile(r"^(?:node[-_]?\d+|(?:aiops-)?k8s-(?:master)?\d+)$", re.I)
POD_HASH_PATTERN = re.compile(r"^(?P<base>.+)-[a-z0-9]{8,10}-[a-z0-9]{5}$", re.I)
POD_ORDINAL_PATTERN = re.compile(r"^(?P<base>.+)-\d+$")


timezone_sign = 1 if GROUNDTRUTH_TIMEZONE_OFFSET.startswith("+") else -1
timezone_hours, timezone_minutes = map(int, GROUNDTRUTH_TIMEZONE_OFFSET[1:].split(":"))
GROUNDTRUTH_TIMEZONE = timezone(
    timezone_sign * timedelta(hours=timezone_hours, minutes=timezone_minutes)
)


# Text and time helpers
def clean_text(text: Any) -> str:
    """Normalize whitespace and quote noise in text fields."""
    return " ".join(str(text).split()).replace('"', "'")


def clean_log_text(log_text: Any) -> str:
    """Strip terminal control codes and normalize whitespace without truncation."""
    cleaned = ANSI_ESCAPE_PATTERN.sub("", str(log_text))
    cleaned = ANSI_SGR_TOKEN_PATTERN.sub("", cleaned)
    return " ".join(cleaned.split())


def infer_timestamp_unit(sample_timestamp: Optional[int]) -> Optional[str]:
    """Infer second-level vs millisecond-level timestamps from digit length."""
    if sample_timestamp is None:
        return None
    digits = len(str(abs(sample_timestamp)))
    if digits >= 13:
        return "millisecond"
    if digits >= 10:
        return "second"
    return "unknown"


def parse_iso_timestamp_ms(datetime_str: str) -> int:
    """Parse ISO-8601 datetimes into millisecond timestamps."""
    normalized = clean_text(datetime_str).replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=GROUNDTRUTH_TIMEZONE)
    return int(dt.timestamp() * 1000)


def timestamp_to_ms(raw_timestamp: Union[str, int, float, datetime]) -> int:
    """Convert AIOps2025 ISO/datetime/second/millisecond timestamps to milliseconds."""
    if raw_timestamp in (None, ""):
        raise ValueError("Timestamp is empty.")
    if isinstance(raw_timestamp, datetime):
        dt = raw_timestamp if raw_timestamp.tzinfo is not None else raw_timestamp.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(raw_timestamp, str):
        normalized = raw_timestamp.strip()
        if not normalized:
            raise ValueError("Timestamp string is empty.")
        if "T" in normalized or normalized.endswith("Z") or "+" in normalized:
            return parse_iso_timestamp_ms(normalized)
    timestamp = int(float(raw_timestamp))
    if infer_timestamp_unit(timestamp) == "second":
        return timestamp * 1000
    return timestamp


def trace_duration_to_ms(raw_duration: Any, duration_column: str = "duration") -> float:
    """Convert the raw Duration to milliseconds without discarding sub-ms precision."""
    if raw_duration in (None, ""):
        return 0.0
    value = float(raw_duration)
    if duration_column.lower().endswith("_ms"):
        return max(0.0, value)
    return max(0.0, value / 1000.0)


def timestamp_to_second_key(timestamp_value: Union[str, int, float]) -> int:
    """Compare trace/log/groundtruth timestamps at the shared first-10-digit second scale."""
    timestamp_int = int(float(timestamp_value))
    sign = -1 if timestamp_int < 0 else 1
    digits = str(abs(timestamp_int))
    if len(digits) <= TRACE_LOG_TIMESTAMP_DIGITS:
        return timestamp_int
    return sign * int(digits[:TRACE_LOG_TIMESTAMP_DIGITS])


def format_timestamp(timestamp_ms: int, mode: str = "full") -> str:
    """Format timestamps in the dataset display timezone."""
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=GROUNDTRUTH_TIMEZONE)
    if mode == "minute":
        return dt.strftime("%Y-%m-%d %H:%M")
    if mode == "time":
        return dt.strftime("%H:%M")
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def timestamp_date_text(timestamp_ms: int) -> str:
    """Render the date part for metric timestamp hoisting."""
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=GROUNDTRUTH_TIMEZONE).strftime("%Y-%m-%d")


def metric_context_window_ms(anchor_ms: int) -> Tuple[int, int]:
    """Return the shared metric context window around a span timestamp."""
    current_minute_ms = (int(anchor_ms) // MINUTE_MS) * MINUTE_MS
    start_ms = current_minute_ms - SPAN_METRIC_LOOKBACK_MINUTES * MINUTE_MS
    end_ms = current_minute_ms + (SPAN_METRIC_LOOKAHEAD_MINUTES + 1) * MINUTE_MS - 1
    return start_ms, end_ms


def compact_timestamp_list(
    timestamp_values: Iterable[Any],
    shared_date: Optional[str] = None,
) -> str:
    """Render minute-aligned metric timestamps with a shared date."""
    parts = [
        format_timestamp(int(raw_timestamp), mode="minute")
        for raw_timestamp in timestamp_values
    ]
    dates = {timestamp[:10] for timestamp in parts}
    compact_date = shared_date if shared_date in dates else next(iter(dates), None)
    if len(dates) == 1 and compact_date:
        compact = [timestamp[11:] for timestamp in parts]
        return f"{compact_date}[{', '.join(compact)}]"
    return "[" + ", ".join(parts) + "]"


# Entity helpers
def normalize_entity_name_for_match(entity_name: Any) -> str:
    """Normalize one service/entity name for labels and direct joins."""
    normalized = clean_text(entity_name).strip().lower()
    if normalized in {"", "null", "none", "nan"}:
        return ""
    return normalized


def entity_key_looks_like_node_or_ip(entity_key: str) -> bool:
    """Avoid treating infrastructure node/IP identifiers as pod ordinal names."""
    return bool(NODE_NAME_PATTERN.match(entity_key) or IP_ADDRESS_PATTERN.match(entity_key))


def add_pod_base_key(keys: Set[str], entity_key: str) -> None:
    """Add service-level aliases for Kubernetes pod-like identifiers."""
    if entity_key_looks_like_node_or_ip(entity_key):
        return
    for pattern in (POD_HASH_PATTERN, POD_ORDINAL_PATTERN):
        match = pattern.match(entity_key)
        if match:
            keys.add(match.group("base"))


def entity_match_keys(*entity_names: Any) -> Set[str]:
    """Build exact and service-level lookup keys for metrics/logs/traces."""
    keys: Set[str] = set()
    for raw_name in entity_names:
        entity_key = normalize_entity_name_for_match(raw_name)
        if not entity_key:
            continue
        keys.add(entity_key)
        add_pod_base_key(keys, entity_key)

        split_parts = []
        for token in (" -> ", "/", ".", ","):
            if token in entity_key:
                split_parts.extend(part.strip() for part in entity_key.split(token))
        for part in split_parts:
            if not part:
                continue
            keys.add(part)
            add_pod_base_key(keys, part)
    return keys


def metric_name_is_service_kpi(metric_name: Any) -> bool:
    metric_name = clean_text(metric_name).lower()
    suffix = metric_name.rsplit(".", 1)[-1]
    return metric_name in SERVICE_KPI_METRIC_NAMES or suffix in SERVICE_KPI_METRIC_NAMES


def infer_metric_scope(
    entity_name: Any,
    is_service_kpi: bool,
    service_name: Any = "",
    pod_name: Any = "",
    object_type: Any = "",
) -> str:
    """Classify 2025 metrics so service, pod, and node context do not bleed together."""
    if is_service_kpi:
        return "service"
    normalized_object_type = normalize_entity_name_for_match(object_type)
    if normalized_object_type == "node":
        return "node"
    if normalize_entity_name_for_match(pod_name):
        return "pod"
    if normalize_entity_name_for_match(service_name):
        return "service"
    normalized_entity = normalize_entity_name_for_match(entity_name)
    if NODE_NAME_PATTERN.match(normalized_entity):
        return "node"
    return "entity"


def metric_entity_keys_for_scope(
    entity_name: Any,
    metric_scope: str,
    service_name: Any = "",
    pod_name: Any = "",
    node_name: Any = "",
) -> Set[str]:
    """Return direct lookup keys for the metric scope only."""
    if metric_scope == "pod":
        return entity_match_keys(pod_name or entity_name)
    if metric_scope == "node":
        node_key = normalize_entity_name_for_match(node_name or entity_name)
        return {node_key} if node_key else set()
    if metric_scope == "service":
        return entity_match_keys(service_name or entity_name)
    return entity_match_keys(entity_name)


def trace_span_direct_metric_keys(span: Mapping[str, Any]) -> Set[str]:
    """Use pod/service keys for direct metric context; node is added only via pod->node."""
    pod_name = clean_text(span.get("pod_name", ""))
    if pod_name:
        return entity_match_keys(pod_name)
    return entity_match_keys(span.get("cmdb_id", ""), span.get("service_name", ""))


def trace_span_service_keys(span: Mapping[str, Any]) -> Set[str]:
    """Collect service-level lookup keys for KPI and service-scope metrics."""
    return entity_match_keys(span.get("service_name", ""), span.get("cmdb_id", ""), *span.get("remote_services", ()))


def service_record_matches_trace(entity_id: str, trace_entity_keys: Set[str]) -> bool:
    """Match a service-level 2025 label to service/pod-level trace labels."""
    entity_key = normalize_entity_name_for_match(entity_id)
    if not entity_key:
        return False
    if entity_key in trace_entity_keys:
        return True
    return any(
        trace_key.startswith(entity_key + "-")
        or trace_key.startswith(entity_key + "/")
        or trace_key.endswith("/" + entity_key)
        for trace_key in trace_entity_keys
    )


def groundtruth_record_matches_trace(record: Dict[str, Any], trace_spans: Iterable[Dict[str, Any]]) -> bool:
    """Check whether a 2025 interval fault directly affects the current trace."""
    trace_entity_keys: Set[str] = set()
    for span in trace_spans:
        trace_entity_keys.update(span.get("_entity_keys", ()))
        trace_entity_keys.update(entity_match_keys(span.get("cmdb_id", ""), span.get("service_name", "")))

    if not trace_entity_keys:
        return False

    entity_id = normalize_entity_name_for_match(record.get("entity_id", ""))
    entity_level = normalize_entity_name_for_match(record.get("entity_level", "entity"))
    if entity_level == "service":
        return service_record_matches_trace(entity_id, trace_entity_keys)

    if entity_level == "pod":
        return bool(entity_match_keys(entity_id) & trace_entity_keys)

    if entity_level == "node":
        return entity_id in trace_entity_keys

    source = normalize_entity_name_for_match(record.get("source", ""))
    destination = normalize_entity_name_for_match(record.get("destination", ""))
    if source and destination:
        return source in trace_entity_keys or destination in trace_entity_keys

    return bool(entity_match_keys(entity_id) & trace_entity_keys)


# Groundtruth helpers
def normalize_fault_label(text: Any) -> str:
    """Normalize free-form fault labels into a readable lowercase phrase."""
    return clean_text(text).replace("_", " ").replace("-", " ").lower()


def normalize_prompt_text_list(items: Sequence[Any]) -> Tuple[str, ...]:
    """Normalize one list of prompt-facing strings into a compact lowercase tuple."""
    return tuple(
        clean_text(item).lower()
        for item in (items or [])
        if clean_text(item)
    )


def normalize_trace_subtypes(raw_subtype: Any) -> List[str]:
    """Normalize one trace subtype field into a flat list of strings."""
    if raw_subtype in (None, ""):
        return []
    if isinstance(raw_subtype, list):
        result = []
        for item in raw_subtype:
            result.extend(normalize_trace_subtypes(item))
        return result
    return [normalize_fault_label(str(raw_subtype))]


def normalize_2025_key_observations(key_observations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize 2025 key observations into one consistent internal shape."""
    normalized_observations = []
    for item in key_observations or []:
        keywords = item.get("keyword", [])
        if isinstance(keywords, str):
            keywords = [keywords]
        normalized_observations.append(
            {
                "type": clean_text(item.get("type", "")).lower(),
                "keywords": [
                    clean_text(keyword).lower()
                    for keyword in keywords
                    if clean_text(keyword)
                ],
                "subtypes": normalize_trace_subtypes(item.get("subtype")),
            }
        )
    return normalized_observations


def normalize_2025_fault_type(
    fault_type: Any,
) -> Tuple[str, str, str]:
    """Map AIOps2025 fine-grained fault types onto shared coarse categories."""
    normalized_display = normalize_fault_label(fault_type)
    normalized_lower = normalized_display.lower()

    if normalized_lower.startswith("jvm "):
        anomaly_type = "JVM"
    elif "pod" in normalized_lower and any(keyword in normalized_lower for keyword in ("kill", "failure", "crash")):
        anomaly_type = "POD_FAILURE"
    elif "network" in normalized_lower or any(keyword in normalized_lower for keyword in ("loss", "delay", "corrupt", "dns")):
        anomaly_type = "NETWORK"
    elif "disk" in normalized_lower or "io fault" in normalized_lower:
        anomaly_type = "DISK"
    elif "memory" in normalized_lower:
        anomaly_type = "MEMORY"
    elif "cpu" in normalized_lower:
        anomaly_type = "CPU"
    elif "port" in normalized_lower:
        anomaly_type = "PORT_MISCONFIG"
    elif any(keyword in normalized_lower for keyword in ("exception", "error", "erroneous code")):
        anomaly_type = "CODE_ERROR"
    else:
        anomaly_type = clean_text(fault_type).replace("-", "_").replace(" ", "_").upper()

    return anomaly_type, normalized_display, normalized_display


def iter_2025_entity_ids(record: Dict[str, Any]) -> List[str]:
    """Expand one 2025 fault record into one or more affected entity ids."""
    instance = record.get("instance", "")
    if isinstance(instance, list):
        return [clean_text(item) for item in instance if clean_text(item)]
    normalized_instance = clean_text(instance)
    if normalized_instance:
        return [normalized_instance]
    if record.get("source") and record.get("destination"):
        return [f"{clean_text(record['source'])} -> {clean_text(record['destination'])}"]
    service = clean_text(record.get("service", ""))
    return [service] if service else []


def load_aiops_2025_groundtruth(
    groundtruth_path: Union[str, Path],
) -> Dict[str, List[Dict[str, Any]]]:
    """Load AIOps2025 interval groundtruth from JSONL and group it by local date."""
    groundtruth_by_date = defaultdict(list)

    with Path(groundtruth_path).open("rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw_record = json.loads(line)
            st_ms = parse_iso_timestamp_ms(raw_record["start_time"])
            ed_ms = parse_iso_timestamp_ms(raw_record["end_time"])
            anomaly_type, anomaly_display, anomaly_phrase = normalize_2025_fault_type(
                raw_record["fault_type"],
            )
            fault_descriptions = normalize_prompt_text_list(raw_record.get("fault_description", []))
            entity_ids = iter_2025_entity_ids(raw_record)
            if not entity_ids:
                entity_ids = [clean_text(raw_record.get("service", "")) or clean_text(raw_record.get("uuid", ""))]

            shared_extra_fields = {
                "groundtruth_id": clean_text(raw_record.get("uuid", "")),
                "instance_type": clean_text(raw_record.get("instance_type", "")).lower(),
                "instance": raw_record.get("instance", ""),
                "service": clean_text(raw_record.get("service", "")),
                "source": clean_text(raw_record.get("source", "")),
                "destination": clean_text(raw_record.get("destination", "")),
                "fault_category": normalize_fault_label(raw_record.get("fault_category", "")),
                "fault_description_candidates": fault_descriptions,
                "key_observations": normalize_2025_key_observations(raw_record.get("key_observations", [])),
                "key_metrics": normalize_prompt_text_list(raw_record.get("key_metrics", [])),
                "failure_type": clean_text(raw_record.get("fault_type", "")),
            }

            for entity_id in entity_ids:
                record = {
                    "id": clean_text(raw_record["uuid"]),
                    "entity_level": clean_text(raw_record["instance_type"]).lower(),
                    "entity_id": entity_id,
                    "anomaly_type": anomaly_type,
                    "anomaly_phrase": anomaly_phrase,
                    "anomaly_display": anomaly_display,
                    "time_ms": st_ms,
                    "st_ms": st_ms,
                    "ed_ms": ed_ms,
                    "time_mode": "interval",
                    "date": timestamp_date_text(st_ms),
                    **shared_extra_fields,
                }
                groundtruth_by_date[record["date"]].append(record)

    return groundtruth_by_date


def get_trace_window_records(
    date_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
    trace_spans: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Find interval records that overlap a trace and affect the trace entities."""
    matched_records = []
    for record in date_records:
        if record.get("time_mode") == "interval":
            if record["st_ms"] > window_end_ms or record["ed_ms"] < window_start_ms:
                continue
        else:
            record_second = timestamp_to_second_key(record["time_ms"])
            if record_second < timestamp_to_second_key(window_start_ms) or record_second > timestamp_to_second_key(window_end_ms):
                continue
        if not groundtruth_record_matches_trace(record, trace_spans):
            continue
        matched_records.append(record)
    return matched_records


# Row indexing helpers
def append_metric_entry(
    metric_rows: List[Dict[str, Any]],
    timestamp_ms: int,
    entity_name: str,
    metric_name: str,
    raw_value: Any,
    service_name: Any = "",
    pod_name: Any = "",
    node_name: Any = "",
    object_type: Any = "",
    metric_qualifiers: Optional[Mapping[str, Any]] = None,
) -> None:
    """Append one normalized metric row if its value is valid."""
    if raw_value in (None, "") or not metric_name:
        return
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return
    if not math.isfinite(value):
        return

    metric_name = SERVICE_KPI_ALIASES.get(clean_text(metric_name).lower(), clean_text(metric_name))
    entity_name = clean_text(entity_name.strip())
    service_name = normalize_parquet_label_value(service_name)
    pod_name = normalize_parquet_label_value(pod_name)
    node_name = normalize_parquet_label_value(node_name)
    object_type = normalize_parquet_label_value(object_type)
    is_service_kpi = metric_name_is_service_kpi(metric_name)
    metric_scope = infer_metric_scope(entity_name, is_service_kpi, service_name, pod_name, object_type)
    entity_keys = metric_entity_keys_for_scope(entity_name, metric_scope, service_name, pod_name, node_name)
    service_keys = entity_match_keys(service_name or (entity_name if metric_scope == "service" else ""))
    pod_key = normalize_entity_name_for_match(pod_name)
    node_key = normalize_entity_name_for_match(node_name if node_name else (entity_name if metric_scope == "node" else ""))
    metric_key = f"{entity_name}.{metric_name}" if entity_name else metric_name
    normalized_qualifiers = {
        clean_text(key): normalize_parquet_label_value(value)
        for key, value in (metric_qualifiers or {}).items()
        if clean_text(key) and normalize_parquet_label_value(value)
    }
    qualifier_items = tuple(sorted(normalized_qualifiers.items()))
    if qualifier_items:
        metric_key += "|" + json.dumps(qualifier_items, ensure_ascii=False, separators=(",", ":"))
    metric_rows.append(
        {
            "timestamp_ms": timestamp_ms,
            "metric_key": metric_key,
            "entity_name": entity_name,
            "service_name": service_name,
            "pod_name": pod_name,
            "node_name": node_name,
            "metric_name": metric_name,
            "metric_qualifiers": normalized_qualifiers,
            "value": value,
            "_entity_keys": sorted(entity_keys),
            "_service_keys": sorted(service_keys),
            "_pod_key": pod_key,
            "_node_key": node_key,
            "_metric_scope": metric_scope,
            "_is_service_kpi": is_service_kpi,
        }
    )


def build_row_timestamp_index(rows: Sequence[Dict[str, Any]]) -> List[int]:
    """Extract one sorted timestamp list for fast window slicing."""
    return [int(row["timestamp_ms"]) for row in rows]


def build_metric_row_indexes(
    metric_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]], Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """Index metrics by exact pod/node keys and separate service-level lookups."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rows_by_service: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        metric_scope = clean_text(row.get("_metric_scope", ""))
        if metric_scope == "service" or row.get("_is_service_kpi"):
            for service_key in row.get("_service_keys", ()) or row.get("_entity_keys", ()): 
                rows_by_service[service_key].append(row)
            continue
        for entity_key in row.get("_entity_keys", ()):
            rows_by_entity[entity_key].append(row)

    for entity_rows in rows_by_entity.values():
        entity_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"], row.get("_row_index", 0)))
    for service_rows in rows_by_service.values():
        service_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"], row.get("_row_index", 0)))
    timestamps_by_entity = {
        entity_key: build_row_timestamp_index(entity_rows)
        for entity_key, entity_rows in rows_by_entity.items()
    }
    timestamps_by_service = {
        service_key: build_row_timestamp_index(service_rows)
        for service_key, service_rows in rows_by_service.items()
    }
    return rows_by_entity, timestamps_by_entity, rows_by_service, timestamps_by_service


def build_log_row_indexes(
    log_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """Index log rows by service/pod/node aliases for span-local slicing."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in log_rows:
        for entity_key in row.get("_entity_keys", ()):
            rows_by_entity[entity_key].append(row)
    for entity_rows in rows_by_entity.values():
        entity_rows.sort(key=lambda row: (row["timestamp_ms"], row["cmdb_id"], row["log_name"], row.get("_row_index", 0)))
    timestamps_by_entity = {
        entity_key: build_row_timestamp_index(entity_rows)
        for entity_key, entity_rows in rows_by_entity.items()
    }
    return rows_by_entity, timestamps_by_entity


def slice_rows_by_time(
    rows: Sequence[Dict[str, Any]],
    row_timestamps: Sequence[int],
    window_start_ms: int,
    window_end_ms: int,
) -> Sequence[Dict[str, Any]]:
    """Slice one sorted row list down to the current inclusive time window."""
    left = bisect_left(row_timestamps, window_start_ms)
    right = bisect_right(row_timestamps, window_end_ms)
    return rows[left:right]


# Parquet loading helpers
def detect_timestamp_column(fieldnames: Optional[Sequence[str]]) -> str:
    """Pick the timestamp column from a Parquet schema."""
    if not fieldnames:
        raise ValueError("Parquet schema is empty, cannot detect timestamp column.")
    for column in ("@timestamp", "timestamp", "time", "startTimeMillis"):
        if column in fieldnames:
            return column
    for column in fieldnames:
        if "time" in column.lower():
            return column
    raise ValueError(f"Cannot find timestamp column from schema: {fieldnames}")


def first_existing_column(column_names: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    for column in candidates:
        if column in column_names:
            return column
    return None


def normalize_parquet_label_value(value: Any) -> str:
    """Normalize one parquet label field and drop placeholder null-like values."""
    normalized_value = clean_text(value)
    if normalized_value.lower() in {"", "null", "none", "nan"}:
        return ""
    return normalized_value


def value_looks_like_ip_address(value: Any) -> bool:
    """Return whether a label is an IP or IP:port endpoint rather than a named entity."""
    return bool(IP_ADDRESS_PATTERN.match(clean_text(value)))


def get_parquet_row_label(row: Dict[str, Any], fallback: str) -> str:
    """Choose a stable entity label from one parquet row."""
    for field in PARQUET_ENTITY_LABEL_FIELDS:
        value = normalize_parquet_label_value(row.get(field, ""))
        if value:
            return value
    return clean_text(fallback)


def get_parquet_metric_entity_name(row: Dict[str, Any], fallback: str) -> str:
    """Build a parquet metric entity name, preserving pod/node/service join keys."""
    object_type = normalize_parquet_label_value(row.get("object_type", "")).lower()
    object_id = normalize_parquet_label_value(row.get("object_id", ""))
    instance_name = normalize_parquet_label_value(row.get("instance", ""))
    service_name = normalize_parquet_label_value(row.get("service", ""))
    pod_name = (
        normalize_parquet_label_value(row.get("pod", ""))
        or normalize_parquet_label_value(row.get("k8_pod", ""))
    )
    node_name = (
        normalize_parquet_label_value(row.get("kubernetes_node", ""))
        or normalize_parquet_label_value(row.get("k8_node_name", ""))
    )

    if object_type == "node":
        return node_name or object_id or instance_name or get_parquet_row_label(row, fallback)
    if pod_name:
        if instance_name and not value_looks_like_ip_address(instance_name):
            return f"{instance_name}/{pod_name}"
        return pod_name
    if object_id:
        return object_id
    if service_name:
        return service_name
    if node_name:
        return node_name
    if instance_name:
        return instance_name
    return get_parquet_row_label(row, fallback)


def get_parquet_metric_qualifiers(
    row: Mapping[str, Any],
    entity_name: str,
) -> Dict[str, str]:
    """Return stable series qualifiers that must participate in metric identity."""
    object_type = normalize_parquet_label_value(row.get("object_type", "")).lower()
    qualifiers = {}
    for field in METRIC_QUALIFIER_FIELDS:
        value = normalize_parquet_label_value(row.get(field, ""))
        if not value:
            continue
        if field == "instance" and (object_type == "node" or value == entity_name):
            continue
        qualifiers[field] = value
    return qualifiers


def collect_metric_rows_from_long_parquet(
    parquet_file: Any,
    parquet_path: Path,
    column_names: Sequence[str],
    metric_rows: List[Dict[str, Any]],
) -> bool:
    """Parse long-form metric parquet with `kpi_name`/`value` columns when present."""
    if "value" not in column_names or not ({"kpi_name", "kpi_key"} & set(column_names)):
        return False

    timestamp_column = detect_timestamp_column(column_names)
    metric_name_column = "kpi_name" if "kpi_name" in column_names else "kpi_key"
    label_columns = [
        field
        for field in dict.fromkeys((*PARQUET_ENTITY_LABEL_FIELDS, *METRIC_QUALIFIER_FIELDS))
        if field in column_names
    ]
    read_columns = [timestamp_column, metric_name_column, "value", *label_columns]

    for batch in parquet_file.iter_batches(columns=read_columns):
        batch_data = batch.to_pydict()
        row_count = batch.num_rows
        timestamps = batch_data.get(timestamp_column, [])
        metric_names = batch_data.get(metric_name_column, [""] * row_count)
        values = batch_data.get("value", [None] * row_count)

        for idx, raw_timestamp in enumerate(timestamps):
            if raw_timestamp in (None, ""):
                continue
            label_row = {field: batch_data[field][idx] for field in label_columns}
            entity_name = get_parquet_metric_entity_name(label_row, parquet_path.stem)
            append_metric_entry(
                metric_rows,
                timestamp_to_ms(raw_timestamp),
                entity_name,
                metric_names[idx],
                values[idx],
                service_name=label_row.get("service", ""),
                pod_name=label_row.get("pod", label_row.get("k8_pod", "")),
                node_name=label_row.get("kubernetes_node", label_row.get("k8_node_name", "")),
                object_type=label_row.get("object_type", ""),
                metric_qualifiers=get_parquet_metric_qualifiers(label_row, entity_name),
            )
    return True


def collect_metric_rows_from_parquet(
    parquet_path: Path,
    metric_rows: List[Dict[str, Any]],
) -> None:
    """Parse one 2025 metric parquet into the shared metric row schema."""
    import pyarrow.parquet as pq
    import pyarrow.types as pat

    parquet_file = pq.ParquetFile(parquet_path)
    if parquet_file.metadata is not None and parquet_file.metadata.num_rows == 0:
        return

    schema = parquet_file.schema_arrow
    column_names = schema.names
    if collect_metric_rows_from_long_parquet(parquet_file, parquet_path, column_names, metric_rows):
        return

    timestamp_column = detect_timestamp_column(column_names)
    metadata_columns = {
        timestamp_column,
        *PARQUET_ENTITY_LABEL_FIELDS,
        *METRIC_QUALIFIER_FIELDS,
        "kpi_key",
        "kpi_name",
        "agent_name",
        "source",
        "destination",
    }
    numeric_columns = [
        field.name
        for field in schema
        if field.name not in metadata_columns and (pat.is_integer(field.type) or pat.is_floating(field.type))
    ]
    if not numeric_columns:
        return

    label_columns = [
        field
        for field in dict.fromkeys((*PARQUET_ENTITY_LABEL_FIELDS, *METRIC_QUALIFIER_FIELDS))
        if field in column_names
    ]
    read_columns = [timestamp_column, *label_columns, *numeric_columns]
    for batch in parquet_file.iter_batches(columns=read_columns):
        batch_data = batch.to_pydict()
        timestamps = batch_data.get(timestamp_column, [])
        metric_value_columns = {
            metric_name: batch_data[metric_name]
            for metric_name in numeric_columns
        }

        for idx, raw_timestamp in enumerate(timestamps):
            if raw_timestamp in (None, ""):
                continue
            timestamp_ms = timestamp_to_ms(raw_timestamp)
            label_row = {field: batch_data[field][idx] for field in label_columns}
            entity_name = get_parquet_metric_entity_name(label_row, parquet_path.stem)
            for metric_name, values in metric_value_columns.items():
                append_metric_entry(
                    metric_rows,
                    timestamp_ms,
                    entity_name,
                    metric_name,
                    values[idx],
                    service_name=label_row.get("service", ""),
                    pod_name=label_row.get("pod", label_row.get("k8_pod", "")),
                    node_name=label_row.get("kubernetes_node", label_row.get("k8_node_name", "")),
                    object_type=label_row.get("object_type", ""),
                    metric_qualifiers=get_parquet_metric_qualifiers(label_row, entity_name),
                )


def infer_log_category(log_name: str, log_value: str = "") -> str:
    """Infer a compact log category from name and message keywords."""
    normalized = f"{log_name} {log_value}".lower()
    if any(keyword in normalized for keyword in ("upstream", "downstream", "connection refused", "connection reset", "rpc error", "unavailable")):
        return "network_log"
    if any(keyword in normalized for keyword in ("exception", "panic", "traceback", "fatal", "error")):
        return "error_log"
    if any(keyword in normalized for keyword in ("deadline exceeded", "timeout", "delay", "latency")):
        return "slow_log"
    return "application_log"


def collect_log_rows_from_parquet(
    parquet_path: Path,
    log_rows: List[Dict[str, Any]],
) -> None:
    """Parse one 2025 log parquet into the shared log row schema."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(parquet_path)
    if parquet_file.metadata is not None and parquet_file.metadata.num_rows == 0:
        return

    column_names = parquet_file.schema_arrow.names
    timestamp_column = "@timestamp" if "@timestamp" in column_names else detect_timestamp_column(column_names)
    read_columns = [
        column
        for column in (
            timestamp_column,
            "k8_pod",
            "pod",
            "service",
            "k8_node_name",
            "kubernetes_node",
            "k8_namespace",
            "namespace",
            "agent_name",
            "message",
            "log",
        )
        if column in column_names
    ]
    for batch in parquet_file.iter_batches(columns=read_columns):
        batch_data = batch.to_pydict()
        row_count = batch.num_rows
        timestamps = batch_data.get(timestamp_column, [])
        pod_names = batch_data.get("k8_pod", batch_data.get("pod", [""] * row_count))
        service_names = batch_data.get("service", [""] * row_count)
        node_names = batch_data.get("k8_node_name", batch_data.get("kubernetes_node", [""] * row_count))
        namespaces = batch_data.get("k8_namespace", batch_data.get("namespace", [""] * row_count))
        agent_names = batch_data.get("agent_name", [""] * row_count)
        messages = batch_data.get("message", batch_data.get("log", [""] * row_count))

        for idx, raw_timestamp in enumerate(timestamps):
            if raw_timestamp in (None, ""):
                continue

            timestamp_ms = timestamp_to_ms(raw_timestamp)
            pod_name = normalize_parquet_label_value(pod_names[idx])
            service_name = normalize_parquet_label_value(service_names[idx])
            node_name = normalize_parquet_label_value(node_names[idx])
            namespace_name = normalize_parquet_label_value(namespaces[idx])
            agent_name = normalize_parquet_label_value(agent_names[idx])
            cmdb_id = pod_name or service_name or node_name or namespace_name or agent_name or "unknown"
            log_value = clean_log_text(messages[idx])
            log_name = infer_log_category("application_log", log_value)
            entity_keys = entity_match_keys(pod_name, service_name, node_name)
            log_rows.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "timestamp_raw": timestamp_ms,
                    "cmdb_id": cmdb_id,
                    "service_name": service_name,
                    "pod_name": pod_name,
                    "node_name": node_name,
                    "log_name": log_name,
                    "value": log_value,
                    "_entity_keys": sorted(entity_keys),
                    "_namespace_key": normalize_entity_name_for_match(namespace_name),
                    "_second_key": timestamp_to_second_key(timestamp_ms),
                }
            )


def maybe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def trace_tag_values(tags: Any, wanted_keys: Set[str]) -> List[str]:
    """Extract all matching values from Jaeger-style tag arrays."""
    tags = maybe_json_loads(tags)
    if isinstance(tags, dict):
        tags = [tags]
    if not isinstance(tags, list):
        return []
    normalized_wanted_keys = {clean_text(key).lower() for key in wanted_keys}
    values = []
    seen_values = set()
    for item in tags:
        if not isinstance(item, dict):
            continue
        key = clean_text(item.get("key", item.get("name", ""))).lower()
        if key not in normalized_wanted_keys:
            continue
        value = item.get("value", item.get("stringValue", item.get("vStr", "")))
        normalized = normalize_parquet_label_value(value)
        normalized_key = normalize_entity_name_for_match(normalized)
        if normalized and normalized_key not in seen_values:
            values.append(normalized)
            seen_values.add(normalized_key)
    return values


def trace_tag_value(tags: Any, wanted_keys: Set[str]) -> str:
    """Extract the first matching value from Jaeger-style tag arrays."""
    values = trace_tag_values(tags, wanted_keys)
    return values[0] if values else ""


def normalize_remote_service_name(raw_value: Any) -> str:
    """Normalize trace peer/rpc labels to dataset service names when possible."""
    value = normalize_parquet_label_value(raw_value).strip().strip("/")
    if not value:
        return ""
    if " " in value:
        value = value.rsplit(" ", 1)[-1].strip("/")
    if "/" in value:
        value = value.split("/", 1)[0].strip("/")
    if value.lower().startswith("http://") or value.lower().startswith("https://"):
        value = value.split("//", 1)[-1].split("/", 1)[0]
    if value.endswith(":80") or value.endswith(":443") or re.search(r":[0-9]+$", value):
        value = value.rsplit(":", 1)[0]
    if value_looks_like_ip_address(value):
        return ""
    for suffix in (".svc.cluster.local", ".hipstershop"):
        if value.lower().endswith(suffix):
            value = value[: -len(suffix)]
    if value.lower().startswith("hipstershop."):
        value = value.rsplit(".", 1)[-1]
    elif "." in value:
        parts = [part for part in value.split(".") if part]
        if parts:
            value = parts[-1] if parts[-1].lower().endswith("service") else parts[0]
    if re.search(r"[A-Z]", value):
        value = value.lower()
    return normalize_parquet_label_value(value)


def extract_trace_remote_services(tags: Any, operation_name: Any = "") -> List[str]:
    """Extract downstream service candidates from span tags and operation names."""
    services = []
    seen_keys = set()
    for raw_value in trace_tag_values(tags, REMOTE_SERVICE_TAG_KEYS):
        service_name = normalize_remote_service_name(raw_value)
        service_key = normalize_entity_name_for_match(service_name)
        if service_name and service_key not in seen_keys:
            services.append(service_name)
            seen_keys.add(service_key)

    operation_text = clean_text(operation_name)
    if "hipstershop." in operation_text:
        match = re.search(r"hipstershop\.([A-Za-z0-9]+Service)", operation_text)
        if match:
            service_name = normalize_remote_service_name(match.group(1))
            service_key = normalize_entity_name_for_match(service_name)
            if service_name and service_key not in seen_keys:
                services.append(service_name)
    return services


def extract_trace_process_labels(process: Any) -> Dict[str, str]:
    """Extract service/pod/node labels from one 2025 Jaeger process object."""
    process = maybe_json_loads(process)
    labels = {"service": "", "pod": "", "node": "", "namespace": ""}
    if not isinstance(process, dict):
        return labels

    labels["service"] = normalize_parquet_label_value(process.get("serviceName", ""))
    tags = process.get("tags", []) or []
    labels["pod"] = trace_tag_value(tags, {"pod", "pod_name", "podname", "k8s.pod.name", "k8_pod", "name"})
    labels["node"] = trace_tag_value(tags, {"node", "node_name", "nodename", "k8s.node.name", "k8_node_name", "host.name"})
    labels["namespace"] = trace_tag_value(tags, {"namespace", "k8s.namespace.name", "k8_namespace"})
    if not labels["service"]:
        labels["service"] = trace_tag_value(tags, {"service", "service.name"}) or labels["pod"]
    return labels


def extract_parent_span_id(references: Any) -> str:
    """Extract parent span id from Jaeger-style references."""
    references = maybe_json_loads(references)
    if isinstance(references, dict):
        references = [references]
    if not isinstance(references, list):
        return ""
    for reference in references:
        if not isinstance(reference, dict):
            continue
        ref_type = clean_text(reference.get("refType", reference.get("type", ""))).upper()
        if ref_type and "CHILD" not in ref_type:
            continue
        for key in ("spanID", "spanId", "span_id"):
            value = clean_text(reference.get(key, ""))
            if value:
                return value
    return ""


def extract_trace_status_code(tags: Any) -> str:
    """Extract status/error tag if present."""
    tags = maybe_json_loads(tags)
    if isinstance(tags, dict):
        tags = [tags]
    if not isinstance(tags, list):
        return ""
    for item in tags:
        if not isinstance(item, dict):
            continue
        key = clean_text(item.get("key", item.get("name", ""))).lower()
        if key in {"otel.status_code", "http.status_code", "status.code", "error"}:
            value = item.get("value", item.get("stringValue", item.get("vStr", "")))
            normalized = clean_text(value)
            if normalized:
                return normalized
    return ""


def collect_trace_requests_from_parquet(
    parquet_path: Path,
    trace_requests: Dict[str, Dict[str, Any]],
) -> None:
    """Aggregate 2025 Jaeger spans into complete request traces keyed by trace id."""
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(parquet_path)
    if parquet_file.metadata is not None and parquet_file.metadata.num_rows == 0:
        return

    column_names = parquet_file.schema_arrow.names
    trace_id_column = first_existing_column(column_names, TRACE_ID_COLUMNS)
    start_column = first_existing_column(column_names, TRACE_START_COLUMNS)
    if trace_id_column is None or start_column is None:
        return

    span_id_column = first_existing_column(column_names, SPAN_ID_COLUMNS)
    parent_column = first_existing_column(column_names, PARENT_SPAN_ID_COLUMNS)
    operation_column = first_existing_column(column_names, TRACE_OPERATION_COLUMNS)
    duration_column = first_existing_column(column_names, TRACE_DURATION_COLUMNS)
    process_column = first_existing_column(column_names, TRACE_PROCESS_COLUMNS)
    reference_column = first_existing_column(column_names, TRACE_REFERENCE_COLUMNS)
    tag_column = first_existing_column(column_names, TRACE_TAG_COLUMNS)

    read_columns = [
        column
        for column in (
            trace_id_column,
            start_column,
            span_id_column,
            parent_column,
            operation_column,
            duration_column,
            process_column,
            reference_column,
            tag_column,
        )
        if column
    ]
    read_columns = list(dict.fromkeys(read_columns))

    for batch in parquet_file.iter_batches(columns=read_columns):
        batch_data = batch.to_pydict()
        row_count = batch.num_rows
        trace_ids = batch_data.get(trace_id_column, [])
        start_times = batch_data.get(start_column, [])
        span_ids = batch_data.get(span_id_column, [""] * row_count) if span_id_column else [""] * row_count
        parent_ids = batch_data.get(parent_column, [""] * row_count) if parent_column else [""] * row_count
        operation_names = batch_data.get(operation_column, [""] * row_count) if operation_column else [""] * row_count
        durations = batch_data.get(duration_column, [0] * row_count) if duration_column else [0] * row_count
        processes = batch_data.get(process_column, [None] * row_count) if process_column else [None] * row_count
        references = batch_data.get(reference_column, [None] * row_count) if reference_column else [None] * row_count
        tags = batch_data.get(tag_column, [None] * row_count) if tag_column else [None] * row_count

        for idx, raw_trace_id in enumerate(trace_ids):
            trace_id = clean_text(raw_trace_id)
            if not trace_id or start_times[idx] in (None, ""):
                continue

            timestamp_ms = timestamp_to_ms(start_times[idx])
            duration_ms = trace_duration_to_ms(durations[idx], duration_column or "duration")
            span_end_ms = timestamp_ms + duration_ms
            process_labels = extract_trace_process_labels(processes[idx])
            service_name = process_labels.get("service") or process_labels.get("pod") or process_labels.get("node") or "unknown"
            remote_services = extract_trace_remote_services(tags[idx], operation_names[idx])
            span_entity_keys = entity_match_keys(
                process_labels.get("service", ""),
                process_labels.get("pod", ""),
                process_labels.get("node", ""),
                service_name,
                *remote_services,
            )
            parent_id = clean_text(parent_ids[idx]) or extract_parent_span_id(references[idx])

            request = trace_requests.setdefault(
                trace_id,
                {
                    "trace_id": trace_id,
                    "window_start_ms": timestamp_ms,
                    "window_end_ms": span_end_ms,
                    "trace_services": set(),
                    "trace_entities": set(),
                    "trace_spans": [],
                },
            )
            request["window_start_ms"] = min(int(request["window_start_ms"]), timestamp_ms)
            request["window_end_ms"] = max(int(request["window_end_ms"]), span_end_ms)
            request["trace_entities"].update(span_entity_keys)
            if service_name and service_name != "unknown":
                request["trace_services"].add(service_name)
            for remote_service in remote_services:
                if remote_service:
                    request["trace_services"].add(remote_service)
            request["trace_spans"].append(
                {
                    "timestamp_ms": timestamp_ms,
                    "span_end_ms": span_end_ms,
                    "duration_ms": duration_ms,
                    "cmdb_id": service_name,
                    "service_name": process_labels.get("service", ""),
                    "pod_name": process_labels.get("pod", ""),
                    "node_name": process_labels.get("node", ""),
                    "namespace": process_labels.get("namespace", ""),
                    "remote_services": sorted(remote_services),
                    "parent_id": parent_id,
                    "span_id": clean_text(span_ids[idx]),
                    "operation_name": clean_text(operation_names[idx]),
                    "span_type": "",
                    "status_code": extract_trace_status_code(tags[idx]),
                    "_namespace_key": normalize_entity_name_for_match(process_labels.get("namespace", "")),
                    "_entity_keys": sorted(span_entity_keys),
                }
            )



def normalize_trace_request_window(
    request: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Keep one complete valid trace, matching the AIOps2021 window policy."""
    spans = sorted(
        (dict(span) for span in request.get("trace_spans", ())),
        key=lambda span: (int(span.get("timestamp_ms", 0)), clean_text(span.get("span_id", ""))),
    )
    if not spans:
        return None
    if any(
        int(span.get("duration_ms", 0)) > MAX_TRACE_SPAN_DURATION_MS
        for span in spans
    ):
        return None
    normalized = dict(request)
    normalized["window_start_ms"] = min(int(span.get("timestamp_ms", 0)) for span in spans)
    normalized["window_end_ms"] = max(
        max(int(span.get("timestamp_ms", 0)), int(span.get("span_end_ms", span.get("timestamp_ms", 0))))
        for span in spans
    )
    normalized["trace_spans"] = spans
    normalized["trace_services"] = sorted({
        service
        for span in spans
        for service in (
            clean_text(span.get("service_name", "")),
            clean_text(span.get("cmdb_id", "")),
            *(clean_text(item) for item in span.get("remote_services", ())),
        )
        if service and service != "unknown"
    })
    normalized["trace_entities"] = sorted({
        clean_text(entity)
        for span in spans
        for entity in span.get("_entity_keys", ())
        if clean_text(entity)
    })
    return normalized


def build_trace_topology_edges(
    trace_spans: Sequence[Mapping[str, Any]],
) -> Tuple[Tuple[str, str, str], ...]:
    spans_by_id = {
        clean_text(span.get("span_id", "")): span
        for span in trace_spans
        if clean_text(span.get("span_id", ""))
    }
    edges: List[Tuple[str, str, str]] = []
    for span in trace_spans:
        parent = spans_by_id.get(clean_text(span.get("parent_id", "")))
        if parent is None:
            parent_service = "<root>"
        else:
            parent_service = clean_text(
                parent.get("service_name") or parent.get("cmdb_id") or "unknown"
            )
        child_service = clean_text(span.get("service_name") or span.get("cmdb_id") or "unknown")
        operation = clean_text(span.get("operation_name") or "unknown")
        edges.append((parent_service, child_service, operation))
    return tuple(sorted(edges))


def build_trace_topology_signature(trace_spans: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(build_trace_topology_edges(trace_spans), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_trace_topology_name(trace_spans: Sequence[Mapping[str, Any]]) -> str:
    spans = sorted(
        trace_spans,
        key=lambda span: (int(span.get("timestamp_ms", 0)), clean_text(span.get("span_id", ""))),
    )
    if not spans:
        return "unknown"
    spans_by_id = {
        clean_text(span.get("span_id", "")): span
        for span in spans
        if clean_text(span.get("span_id", ""))
    }
    root_spans = [
        span
        for span in spans
        if not clean_text(span.get("parent_id", "")) or clean_text(span.get("parent_id", "")) not in spans_by_id
    ]
    root_span = root_spans[0] if root_spans else spans[0]
    root_service = clean_text(
        root_span.get("service_name") or root_span.get("cmdb_id") or "unknown"
    )
    entity_count = len({
        clean_text(span.get("service_name") or span.get("cmdb_id") or "")
        for span in spans
        if clean_text(span.get("service_name") or span.get("cmdb_id") or "")
    })
    safe_root = re.sub(r"[^A-Za-z0-9]+", "_", root_service).strip("_").lower() or "unknown"
    signature = build_trace_topology_signature(spans)
    return f"{safe_root}_entities{entity_count}_spans{len(spans)}_{signature[:8]}"


def split_case_keys(window_records: Sequence[Mapping[str, Any]]) -> List[str]:
    if not window_records:
        return []
    groundtruth_ids = {
        clean_text(record.get("groundtruth_id") or record.get("id") or "")
        for record in window_records
        if clean_text(record.get("groundtruth_id") or record.get("id") or "")
    }
    anomaly_types = {
        clean_text(record.get("anomaly_type") or "")
        for record in window_records
        if clean_text(record.get("anomaly_type") or "")
    }
    if len(groundtruth_ids) != 1 or len(anomaly_types) != 1:
        raise ValueError(
            f"Positive trace must map to one 2025 case/type: ids={sorted(groundtruth_ids)}, "
            f"types={sorted(anomaly_types)}"
        )
    start_ms = min(int(record["st_ms"]) for record in window_records)
    end_ms = max(int(record["ed_ms"]) for record in window_records)
    return [f"{next(iter(groundtruth_ids))}|{next(iter(anomaly_types))}|{start_ms}|{end_ms}"]

def collect_date_trace_requests(date_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """Collect complete request traces from all trace parquet files in one date directory."""
    date_dir = Path(date_dir)
    trace_requests: Dict[str, Dict[str, Any]] = {}
    trace_dir = date_dir / "trace-parquet"
    if not trace_dir.exists():
        return []

    for file_path in sorted(path for path in trace_dir.rglob("*.parquet") if path.is_file()):
        collect_trace_requests_from_parquet(file_path, trace_requests)

    normalized_requests = []
    for request in trace_requests.values():
        normalized_request = normalize_trace_request_window(request)
        if normalized_request is not None:
            normalized_requests.append(normalized_request)

    normalized_requests.sort(
        key=lambda request: (
            int(request["window_start_ms"]),
            int(request["window_end_ms"]),
            clean_text(request["trace_id"]),
        )
    )
    return normalized_requests


def collect_date_metric_log_rows(
    date_dir: Union[str, Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Collect raw 2025 metric and log rows for one date directory."""
    date_dir = Path(date_dir)
    metric_rows = []
    log_rows = []

    for file_path in sorted(path for path in date_dir.rglob("*.parquet") if path.is_file()):
        relative_path = file_path.relative_to(date_dir).as_posix()
        if relative_path.startswith("metric-parquet/"):
            collect_metric_rows_from_parquet(file_path, metric_rows)
        elif relative_path.startswith("log-parquet/"):
            collect_log_rows_from_parquet(
                file_path,
                log_rows,
            )

    metric_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    log_rows.sort(key=lambda row: (row["timestamp_ms"], row["cmdb_id"], row["log_name"], row["value"]))
    for row_index, row in enumerate(metric_rows):
        row["_row_index"] = row_index
    for row_index, row in enumerate(log_rows):
        row["_row_index"] = row_index
    return metric_rows, log_rows


