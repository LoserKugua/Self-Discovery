import csv
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Union

with open("config/io_dataset_definitions.json", "rt", encoding="utf-8") as file_handle:
    _IO_CONFIG = json.load(file_handle)
_IO_DEFINITIONS = {
    **_IO_CONFIG["COMMON"], **_IO_CONFIG["AIOPS2022"],
}


GROUNDTRUTH_TIMEZONE_OFFSET = "+08:00"
MINUTE_MS = 60 * 1000
MAX_TRACE_SPAN_DURATION_MS = 60 * 1000
AIOPS2022_FAULT_DURATION_MINUTES = 5
AIOPS2022_FAULT_DURATION_MS = AIOPS2022_FAULT_DURATION_MINUTES * MINUTE_MS
SPAN_METRIC_LOOKBACK_MINUTES = 3
SPAN_METRIC_LOOKAHEAD_MINUTES = 1
TRACE_LOG_TIMESTAMP_DIGITS = 10

AIOPS2022_ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")

# POD_FAILURE ("Kubernetes Container Process Termination") is excluded from the 2022
# task. Evidence, measured on the shipped sample split (scripts/data/dryrun_pod_failure_evidence.py):
#   * 167/200 training windows carry a SERVICE-level label, and no metric row in those
#     windows names that service - up to 15 sibling replicas are shown instead, so the
#     failing pod cannot be attributed to any series.
#   * Of the 33 windows whose own pod does have a series, only 16 move at the window
#     minute, and all 16 move UP. A process termination should show activity collapsing.
#   * All 16 usable windows come from ONE injection on 2022-05-01.
#   * The raw candidate pool holds 3648 POD_FAILURE windows from just 10 injections
#     (SAMPLE_CONSISTENCY_OVERSAMPLE_FACTORS["POD_FAILURE"] = 16 inflated it).
#   * Not one log line in the whole dataset carries a lifecycle signal (terminat /
#     killed / restart / oomkill / probe failed): 0 of 200 + 0 of 28.
# The class is therefore not learnable and not measurable here; it is dropped, and the
# label is filtered at groundtruth load time so it never reaches validation.
DROPPED_ANOMALY_TYPES = ("POD_FAILURE",)
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SERVICE_KPI_METRIC_NAMES = set(_IO_DEFINITIONS["SERVICE_KPI_METRIC_NAMES"])
SERVICE_KPI_ALIASES = dict(_IO_DEFINITIONS["SERVICE_KPI_ALIASES"])
SERVICE_LEVEL_METRIC_SCOPES = set(_IO_DEFINITIONS["SERVICE_LEVEL_METRIC_SCOPES"])
KPI_DISPLAY_NAMES = dict(_IO_DEFINITIONS["KPI_DISPLAY_NAMES"])
STATIC_CONFIG_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["STATIC_CONFIG_METRIC_REGEXES"])
DUPLICATE_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["DUPLICATE_METRIC_REGEXES"])
STATIC_OR_IDENTITY_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["STATIC_OR_IDENTITY_METRIC_REGEXES"])
ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES"])
LOW_VARIATION_RELATIVE_RANGE = 0.001
ALWAYS_DROP_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["ALWAYS_DROP_METRIC_REGEXES"])
LOW_VARIATION_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["LOW_VARIATION_METRIC_REGEXES"])
PROMPT_BUDGET_DROP_METRIC_REGEXES = tuple(re.compile(pattern, re.I) for pattern in _IO_DEFINITIONS["PROMPT_BUDGET_DROP_METRIC_REGEXES"])
CONTAINER_METRIC_FOLD_KIND_ORDER = {
    name: tuple(order)
    for name, order in _IO_DEFINITIONS["CONTAINER_METRIC_FOLD_KIND_ORDER"].items()
}
SYSTEM_METRIC_FOLD_KIND_ORDER = {
    name: tuple(order)
    for name, order in _IO_DEFINITIONS["SYSTEM_METRIC_FOLD_KIND_ORDER"].items()
}
NODE_PROMPT_METRIC_ALLOWLIST = set(_IO_DEFINITIONS["NODE_PROMPT_METRIC_ALLOWLIST"])
JVM_RUNTIME_METRIC_FOLD_KIND_ORDER = tuple(_IO_DEFINITIONS["JVM_RUNTIME_METRIC_FOLD_KIND_ORDER"])
PROTOCOL_METRIC_PROTOCOLS = set(_IO_DEFINITIONS["PROTOCOL_METRIC_PROTOCOLS"])
TRACE_PROTOCOLS_BY_SPAN_TYPE = {
    span_type: set(protocols)
    for span_type, protocols in _IO_DEFINITIONS["TRACE_PROTOCOLS_BY_SPAN_TYPE"].items()
}
RUNTIME_CONTEXT_SPAN_TYPES = set(_IO_DEFINITIONS["RUNTIME_CONTEXT_SPAN_TYPES"])
ANSI_ESCAPE_PATTERN = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
ANSI_SGR_TOKEN_PATTERN = re.compile(r"\[(?:\d{1,3};)*\d{1,3}m")
NODE_ENTITY_PATTERN = re.compile(r"^node-\d+$", re.I)
SERVICE_TRANSPORT_SUFFIX_PATTERN = re.compile(r"-(?:http|grpc)$", re.I)
ISTIO_TRAFFIC_ENTITY_PATTERN = re.compile(r"^(?P<pod>[^.]+)\.(?:source|destination)\.", re.I)
APPLICATION_LOG_FIELD_PATTERN = re.compile(r"^severity:\s*(?P<severity>[^,]+),\s*message:\s*(?P<message>.*)$", re.I)
ACCESS_LOG_REQUEST_PATTERN = re.compile(r"^'(?P<request>[^']*)'\s+(?P<status>\S+)\s+(?P<response_flags>\S+)")
PRODUCT_IDS_PATTERN = re.compile(r"product_ids=\[(?P<ids>[^\]]*)\]")
UUID_PATTERN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
HEX_OBJECT_PATTERN = re.compile(r"@[0-9a-f]{6,}\b", re.I)
DURATION_MS_PATTERN = re.compile(r"\b\d+(?:\.\d+)?ms\b", re.I)
INLINE_SEVERITY_PATTERN = re.compile(r"^(?P<severity>DEBUG|INFO|WARN|WARNING|ERROR|SEVERE|EVERE):\s*(?P<message>.*)$", re.I)
JAVA_STACK_FRAME_PATTERN = re.compile(r"^(?:at |\.{3} \d+ more|Caused by:)", re.I)
LOG_ANOMALY_MESSAGE_PATTERN = re.compile(r"\b(error|exception|fail|failed|failure|timeout|refused|reset|unavailable|panic|warn|nullpointer)\b", re.I)
LOG_ITEM_QUANTITY_PATTERN = re.compile(r"\bquantity[:=]\s*(?P<quantity>\d+)", re.I)
LOG_CURRENCY_PATTERN = re.compile(r"(?:user_currency|currency_code)'?\s*[:=]\s*'?(?P<currency>[A-Z]{3})", re.I)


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
    """Strip terminal control codes and normalize whitespace for logs."""
    cleaned = ANSI_ESCAPE_PATTERN.sub("", str(log_text))
    cleaned = ANSI_SGR_TOKEN_PATTERN.sub("", cleaned)
    return clean_text(cleaned)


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


def timestamp_to_ms(raw_timestamp: Union[str, int, float]) -> int:
    """Convert AIOps2022 second or millisecond timestamps to millisecond resolution."""
    if raw_timestamp in (None, ""):
        raise ValueError("Timestamp is empty.")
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


def trace_duration_to_ms(raw_duration: Any) -> float:
    """Convert the raw microsecond Duration to milliseconds without rounding it away."""
    if raw_duration in (None, ""):
        return 0.0
    return max(0.0, float(raw_duration) / 1000.0)


def timestamp_to_second_key(timestamp_value: Union[str, int, float]) -> int:
    """Compare trace/log/groundtruth timestamps at the shared first-10-digit second scale."""
    timestamp_int = int(float(timestamp_value))
    sign = -1 if timestamp_int < 0 else 1
    digits = str(abs(timestamp_int))
    if len(digits) <= TRACE_LOG_TIMESTAMP_DIGITS:
        return timestamp_int
    return sign * int(digits[:TRACE_LOG_TIMESTAMP_DIGITS])


def format_timestamp(timestamp_ms: int, mode: str = "full") -> str:
    """Format timestamps in the dataset timezone."""
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=GROUNDTRUTH_TIMEZONE)
    if mode == "second":
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    if mode == "minute":
        return dt.strftime("%Y-%m-%d %H:%M")
    if mode == "time":
        return dt.strftime("%H:%M")
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def timestamp_date_text(timestamp_ms: int) -> str:
    """Render the date part for metric timestamp hoisting."""
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=GROUNDTRUTH_TIMEZONE).strftime("%Y-%m-%d")


def metric_context_window_ms(anchor_ms: int) -> Tuple[int, int]:
    """Return the AIOps2021-aligned metric context window around a span timestamp."""
    current_minute_ms = (int(anchor_ms) // MINUTE_MS) * MINUTE_MS
    start_ms = current_minute_ms - SPAN_METRIC_LOOKBACK_MINUTES * MINUTE_MS
    end_ms = current_minute_ms + (SPAN_METRIC_LOOKAHEAD_MINUTES + 1) * MINUTE_MS - 1
    return start_ms, end_ms


def compact_timestamp_list(timestamp_values: Iterable[Any]) -> str:
    """Render minute-aligned metric timestamps with a shared date."""
    timestamps = [
        format_timestamp(int(raw_timestamp), mode="minute")
        for raw_timestamp in timestamp_values
    ]
    dates = {timestamp[:10] for timestamp in timestamps}
    if len(dates) == 1:
        compact = [timestamp[11:] for timestamp in timestamps]
        return f"{next(iter(dates))}[{', '.join(compact)}]"
    return "[" + ", ".join(timestamps) + "]"


# Entity helpers

def split_container_entity(entity_name: Any) -> Tuple[str, str]:
    """Split container metric cmdb_id values like node-5.frontend-1."""
    normalized = clean_text(entity_name)
    if "." not in normalized:
        return "", normalized
    node_name, pod_name = normalized.split(".", 1)
    if node_name.lower().startswith("node-"):
        return node_name, pod_name
    return "", normalized


def istio_traffic_pod_match_name(entity_name: Any) -> str:
    """Return the pod owner from Istio traffic cmdb_id values."""
    match = ISTIO_TRAFFIC_ENTITY_PATTERN.match(normalize_entity_name_for_match(entity_name))
    return match.group("pod") if match else ""


def metric_entity_match_name(entity_name: Any) -> str:
    """Return the metric/log entity name used for direct span cmdb_id matching."""
    istio_pod = istio_traffic_pod_match_name(entity_name)
    if istio_pod:
        return istio_pod
    node_name, pod_name = split_container_entity(entity_name)
    if node_name and pod_name:
        return clean_text(pod_name).lower()
    return clean_text(entity_name).strip().lower()


def normalize_entity_name_for_match(entity_name: Any) -> str:
    """Normalize one service/entity name for labels and direct joins."""
    return clean_text(entity_name).strip().lower()


def strip_service_instance_suffix(service_name: Any) -> str:
    """Infer a parent service/runtime key without erasing service-name digits."""
    normalized = normalize_entity_name_for_match(service_name)
    normalized = re.sub(r"\.ts(?::\d+)?$", "", normalized)
    normalized = SERVICE_TRANSPORT_SUFFIX_PATTERN.sub("", normalized)
    normalized = re.sub(r"-\d+$", "", normalized)
    return normalized.strip(".-")


def service_match_name_from_entity(entity_name: Any) -> str:
    """Infer a service key from metric entity names or trace pod cmdb_id values."""
    normalized = normalize_entity_name_for_match(entity_name)
    if not normalized or NODE_ENTITY_PATTERN.match(normalized):
        return ""
    node_name, pod_name = split_container_entity(normalized)
    if node_name and pod_name:
        normalized = pod_name
    return strip_service_instance_suffix(normalized)


def service_match_names_from_operation(operation_name: Any) -> Set[str]:
    """Infer service keys from Jaeger operation names like hipstershop.CartService/GetCart."""
    normalized = normalize_entity_name_for_match(operation_name).strip("/")
    if not normalized or ("." not in normalized and "/" not in normalized):
        return set()
    service_part = normalized.split("/", 1)[0].strip(".")
    ignored_tokens = {"grpc", "http", "https", "hipstershop"}
    service_names = set()
    for token in reversed([item for item in service_part.split(".") if item]):
        if token in ignored_tokens:
            continue
        service_name = strip_service_instance_suffix(token)
        if service_name and service_name not in ignored_tokens:
            service_names.add(service_name)
            break
    return service_names


def trace_span_service_match_names(span: Mapping[str, Any]) -> Set[str]:
    """Collect parent service/runtime keys from the span cmdb_id only."""
    entity_service_name = service_match_name_from_entity(span.get("cmdb_id", ""))
    return {entity_service_name} if entity_service_name else set()


def infer_metric_scope(entity_name: Any, metric_name: Any, is_service_kpi: bool) -> str:
    """Classify AIOps2022 metrics into pod, node, service, traffic, or generic scopes."""
    if is_service_kpi:
        return "service"
    normalized_entity = normalize_entity_name_for_match(entity_name)
    node_name, pod_name = split_container_entity(normalized_entity)
    if node_name and pod_name:
        return "pod"
    if istio_traffic_pod_match_name(normalized_entity):
        return "traffic"
    if NODE_ENTITY_PATTERN.match(normalized_entity):
        return "node"
    normalized_metric_name = clean_text(metric_name).lower()
    if ".ts" in normalized_entity or normalized_metric_name.startswith("java_"):
        return "service"
    if SERVICE_TRANSPORT_SUFFIX_PATTERN.search(normalized_entity):
        return "service"
    return "entity"


def infer_metric_protocol(entity_name: Any, metric_name: Any) -> str:
    """Infer metric protocol so trace span type can filter service and traffic metrics."""
    normalized_entity = normalize_entity_name_for_match(entity_name)
    normalized_metric = clean_text(metric_name).lower()
    if normalized_entity.endswith("-grpc") or ".grpc." in normalized_metric:
        return "grpc"
    if normalized_entity.endswith("-http") or ".http." in normalized_metric:
        return "http"
    if normalized_metric.startswith("istio_tcp_") or "_tcp_" in normalized_metric:
        return "tcp"
    if normalized_metric.startswith("istio_") and "_messages" in normalized_metric:
        return "grpc"
    if ".ts" in normalized_entity or normalized_metric.startswith("java_"):
        return "runtime"
    return ""


def service_record_matches_span_cmdb(service_name: str, span_cmdb_id: str) -> bool:
    """Match a service-level 2022 label to trace pods without merging service2 into service."""
    service_name = normalize_entity_name_for_match(service_name)
    span_cmdb_id = normalize_entity_name_for_match(span_cmdb_id)
    if span_cmdb_id == service_name:
        return True
    return strip_service_instance_suffix(span_cmdb_id) == service_name


def groundtruth_record_matches_trace(
    record: Dict[str, Any],
    trace_services: Iterable[str],
    trace_nodes: Iterable[str] = (),
) -> bool:
    """Check whether a 2022 pod/service/node event directly affects the trace."""
    entity_id = normalize_entity_name_for_match(record.get("entity_id", ""))
    entity_level = normalize_entity_name_for_match(record.get("entity_level", "entity"))
    if not entity_id:
        return False

    normalized_trace_services = {
        normalize_entity_name_for_match(item)
        for item in trace_services
        if normalize_entity_name_for_match(item)
    }
    normalized_trace_nodes = {
        normalize_entity_name_for_match(item)
        for item in trace_nodes
        if normalize_entity_name_for_match(item)
    }
    if entity_level == "pod":
        return entity_id in normalized_trace_services
    if entity_level == "service":
        return any(service_record_matches_span_cmdb(entity_id, service_name) for service_name in normalized_trace_services)
    if entity_level == "node":
        return entity_id in normalized_trace_nodes or entity_id in normalized_trace_services
    return entity_id in normalized_trace_services or entity_id in normalized_trace_nodes


# Groundtruth matching helpers
def normalize_2022_failure_type(failure_type: str) -> Tuple[str, str]:
    """Map AIOps2022 fine-grained fault labels onto shared coarse categories."""
    normalized_text = clean_text(failure_type)
    normalized_lower = normalized_text.lower()
    anomaly_phrase = normalized_text.replace("Kubernetes Container ", "container ")
    anomaly_phrase = anomaly_phrase.replace("Node ", "node ")
    anomaly_phrase = anomaly_phrase.replace("Network Resource ", "network ")
    anomaly_phrase = " ".join(
        token if token.isupper() or token == "I/O" else token.lower()
        for token in anomaly_phrase.split()
    )

    if "process termination" in normalized_lower:
        return "POD_FAILURE", anomaly_phrase
    if "network" in normalized_lower:
        return "NETWORK", anomaly_phrase
    if "memory" in normalized_lower:
        return "MEMORY", anomaly_phrase
    if "disk" in normalized_lower or "i/o" in normalized_lower:
        return "DISK", anomaly_phrase
    if "cpu" in normalized_lower:
        return "CPU", anomaly_phrase

    return normalized_text.upper().replace(" ", "_"), anomaly_phrase


def load_aiops_2022_groundtruth(
    groundtruth_path: Union[str, Path],
) -> Dict[str, List[Dict[str, Any]]]:
    """Load AIOps2022 injected fault starts as 5-minute intervals grouped by date."""
    groundtruth_by_date = defaultdict(list)

    with Path(groundtruth_path).open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            start_ms = timestamp_to_ms(row["timestamp"])
            end_ms = start_ms + AIOPS2022_FAULT_DURATION_MS - 1
            anomaly_type, _ = normalize_2022_failure_type(row["failure_type"])
            # Keep the normalize mapping (so "process termination" never falls through
            # to an unvalidated synthetic type) and drop the row here instead. Downstream
            # code only ever sees AIOPS2022_ANOMALY_TYPES.
            if anomaly_type in DROPPED_ANOMALY_TYPES:
                continue
            record = {
                "id": str(row_idx),
                "entity_level": clean_text(row["level"]).lower(),
                "entity_id": clean_text(row["cmdb_id"]),
                "anomaly_type": anomaly_type,
                "failure_type": clean_text(row["failure_type"]),
                "st_ms": start_ms,
                "ed_ms": end_ms,
                "date": timestamp_date_text(start_ms),
            }
            groundtruth_by_date[record["date"]].append(record)

    return groundtruth_by_date


def get_trace_window_records(
    date_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
    trace_services: Iterable[str],
    trace_nodes: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Find AIOps2022 fault intervals that overlap a trace/evidence window and affect it."""
    if window_end_ms < window_start_ms:
        window_start_ms, window_end_ms = window_end_ms, window_start_ms

    matched_records = []
    for record in date_records:
        if record["st_ms"] > window_end_ms or record["ed_ms"] < window_start_ms:
            continue
        if not groundtruth_record_matches_trace(record, trace_services, trace_nodes):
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
) -> None:
    """Append one normalized metric row if its value is valid."""
    if raw_value in (None, "") or not metric_name:
        return
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return

    metric_name = SERVICE_KPI_ALIASES.get(clean_text(metric_name).lower(), clean_text(metric_name))
    entity_name = clean_text(entity_name.strip())
    metric_key = f"{entity_name}.{metric_name}" if entity_name else metric_name
    normalized_metric_name = metric_name.lower()
    is_service_kpi = normalized_metric_name in SERVICE_KPI_METRIC_NAMES
    metric_scope = infer_metric_scope(entity_name, metric_name, is_service_kpi)
    metric_rows.append(
        {
            "timestamp_ms": timestamp_ms,
            "metric_key": metric_key,
            "entity_name": entity_name,
            "metric_name": metric_name,
            "value": value,
            "_entity_match": metric_entity_match_name(entity_name),
            "_service_match": service_match_name_from_entity(entity_name),
            "_metric_scope": metric_scope,
            "_metric_protocol": infer_metric_protocol(entity_name, metric_name),
            "_is_service_kpi": is_service_kpi,
        }
    )


def build_row_timestamp_index(rows: Sequence[Dict[str, Any]]) -> List[int]:
    """Extract one sorted timestamp list for fast window slicing."""
    return [int(row["timestamp_ms"]) for row in rows]


def build_metric_row_indexes(
    metric_rows: Sequence[Dict[str, Any]],
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    Dict[str, List[int]],
    Dict[str, List[Dict[str, Any]]],
    Dict[str, List[int]],
]:
    """Index metric rows for pod/entity and service lookups."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    rows_by_service: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        entity_key = row.get("_entity_match")
        if entity_key:
            rows_by_entity[entity_key].append(row)
        service_key = row.get("_service_match")
        if service_key and row.get("_metric_scope") in SERVICE_LEVEL_METRIC_SCOPES:
            rows_by_service[service_key].append(row)
    for entity_rows in rows_by_entity.values():
        entity_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    for service_rows in rows_by_service.values():
        service_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    timestamps_by_entity = {
        entity_key: build_row_timestamp_index(entity_rows)
        for entity_key, entity_rows in rows_by_entity.items()
    }
    timestamps_by_service = {
        service_key: build_row_timestamp_index(service_rows)
        for service_key, service_rows in rows_by_service.items()
    }
    return (
        rows_by_entity,
        timestamps_by_entity,
        rows_by_service,
        timestamps_by_service,
    )


def build_log_row_indexes(
    log_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """Index log rows by direct span cmdb_id match for span-local slicing."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in log_rows:
        entity_key = row.get("_entity_match")
        if entity_key:
            rows_by_entity[entity_key].append(row)
    for entity_rows in rows_by_entity.values():
        entity_rows.sort(key=lambda row: (row["timestamp_ms"], row["cmdb_id"], row["log_name"]))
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


# CSV loading helpers
def detect_timestamp_column(fieldnames: Optional[Sequence[str]]) -> str:
    """Pick the timestamp column from a CSV header."""
    if not fieldnames:
        raise ValueError("CSV header is empty, cannot detect timestamp column.")
    if "timestamp" in fieldnames:
        return "timestamp"
    for column in fieldnames:
        if "time" in column.lower():
            return column
    raise ValueError(f"Cannot find timestamp column from header: {fieldnames}")


def iter_rows_with_timestamp(
    rows: Iterable[Dict[str, Any]],
    timestamp_column: str,
) -> Iterator[Tuple[Dict[str, Any], Any, int]]:
    """Yield rows that contain a usable timestamp plus its normalized ms value."""
    for row in rows:
        raw_timestamp = row.get(timestamp_column)
        if raw_timestamp in (None, ""):
            continue
        yield row, raw_timestamp, timestamp_to_ms(raw_timestamp)


def detect_metric_csv_schema(fieldnames: Set[str]) -> str:
    """Identify which known 2022 metric CSV layout the current file uses."""
    if {"service", "rr", "sr", "mrt"}.issubset(fieldnames) and ("count" in fieldnames or "cnt" in fieldnames):
        return "service_kpi"
    if {"tc", "rr", "sr", "cnt", "mrt"}.issubset(fieldnames):
        return "tc_kpi"
    if {"cmdb_id", "kpi_name", "value"}.issubset(fieldnames):
        return "cmdb_kpi"
    raise ValueError(f"Unsupported metric CSV schema: {sorted(fieldnames)}")


def collect_metric_rows_from_csv(
    csv_path: Path,
    metric_rows: List[Dict[str, Any]],
) -> None:
    """Parse one 2022 metric CSV into the shared metric row schema."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        timestamp_column = detect_timestamp_column(reader.fieldnames)
        schema = detect_metric_csv_schema(fieldnames)

        if schema == "tc_kpi":
            for row, _, timestamp_ms in iter_rows_with_timestamp(reader, timestamp_column):
                entity_name = clean_text(row.get("tc", "").strip())
                for metric_name in ("rr", "sr", "cnt", "mrt"):
                    append_metric_entry(metric_rows, timestamp_ms, entity_name, metric_name, row.get(metric_name))
            return

        if schema == "service_kpi":
            present_metric_names = tuple(
                metric_name
                for metric_name in ("rr", "sr", "count", "cnt", "mrt")
                if metric_name in fieldnames
            )
            for row, _, timestamp_ms in iter_rows_with_timestamp(reader, timestamp_column):
                entity_name = clean_text(row.get("service", "").strip())
                for metric_name in present_metric_names:
                    append_metric_entry(
                        metric_rows,
                        timestamp_ms,
                        entity_name,
                        metric_name,
                        row.get(metric_name),
                    )
            return

        if schema == "cmdb_kpi":
            for row, _, timestamp_ms in iter_rows_with_timestamp(reader, timestamp_column):
                entity_name = clean_text(row.get("cmdb_id", "").strip())
                append_metric_entry(
                    metric_rows,
                    timestamp_ms,
                    entity_name,
                    row.get("kpi_name", "").strip(),
                    row.get("value"),
                )


def collect_log_rows_from_csv(
    csv_path: Path,
    log_rows: List[Dict[str, Any]],
) -> None:
    """Parse one 2022 log CSV into the shared log row schema."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        timestamp_column = detect_timestamp_column(reader.fieldnames)
        for row, _raw_timestamp, timestamp_ms in iter_rows_with_timestamp(reader, timestamp_column):
            cmdb_id = clean_text(row.get("cmdb_id", "").strip())
            log_name = clean_text(row.get("log_name", "").strip())
            log_value = clean_log_text(row.get("value", ""))
            log_rows.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "cmdb_id": cmdb_id,
                    "log_name": log_name,
                    "value": log_value,
                    "_entity_match": metric_entity_match_name(cmdb_id),
                    "_second_key": timestamp_to_second_key(timestamp_ms),
                }
            )


def collect_date_metric_log_rows(
    date_dir: Union[str, Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Collect raw 2022 metric and log rows for one date directory."""
    date_dir = Path(date_dir)
    metric_rows = []
    log_rows = []

    for file_path in sorted(path for path in date_dir.rglob("*.csv") if path.is_file()):
        relative_path = file_path.relative_to(date_dir).as_posix()
        if relative_path.startswith("metric/"):
            collect_metric_rows_from_csv(file_path, metric_rows)
        elif relative_path.startswith("log/") or relative_path.startswith("logs/"):
            collect_log_rows_from_csv(file_path, log_rows)

    metric_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    log_rows.sort(key=lambda row: (row["timestamp_ms"], row["cmdb_id"], row["log_name"], row["value"]))
    for row_index, row in enumerate(log_rows):
        row["_row_index"] = row_index
    return metric_rows, log_rows


def collect_trace_requests_from_csv(
    csv_path: Path,
    trace_requests: Dict[str, Dict[str, Any]],
) -> None:
    """Aggregate Jaeger spans into complete request traces keyed by trace_id."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        timestamp_column = detect_timestamp_column(reader.fieldnames)
        for row, _, timestamp_ms in iter_rows_with_timestamp(reader, timestamp_column):
            trace_id = clean_text(row.get("trace_id", "").strip())
            if not trace_id:
                continue

            cmdb_id = clean_text(row.get("cmdb_id", "").strip())
            duration_ms = trace_duration_to_ms(row.get("duration", 0) or 0)
            span_end_ms = timestamp_ms + duration_ms
            request = trace_requests.setdefault(
                trace_id,
                {
                    "trace_id": trace_id,
                    "window_start_ms": timestamp_ms,
                    "window_end_ms": span_end_ms,
                    "trace_services": set(),
                    "trace_spans": [],
                },
            )
            request["window_start_ms"] = min(int(request["window_start_ms"]), timestamp_ms)
            request["window_end_ms"] = max(int(request["window_end_ms"]), span_end_ms)
            request["trace_spans"].append(
                {
                    "timestamp_ms": timestamp_ms,
                    "span_end_ms": span_end_ms,
                    "duration_ms": duration_ms,
                    "cmdb_id": cmdb_id,
                    "parent_id": clean_text(row.get("parent_span", row.get("parent_id", "")).strip()),
                    "span_id": clean_text(row.get("span_id", "").strip()),
                    "operation_name": clean_text(row.get("operation_name", "").strip()),
                    "span_type": clean_text(row.get("type", "").strip()),
                    "status_code": clean_text(row.get("status_code", "").strip()),
                }
            )
            if cmdb_id:
                request["trace_services"].add(cmdb_id)


def normalize_trace_request_window(
    request: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    """Keep one complete valid trace, matching the AIOps2021 window policy."""
    spans = sorted(
        (dict(span) for span in request.get("trace_spans", ())),
        key=lambda span: (
            int(span.get("timestamp_ms", 0)),
            clean_text(span.get("cmdb_id", "")),
            clean_text(span.get("span_id", "")),
        ),
    )
    if not spans:
        return None
    if any(
        int(span.get("duration_ms", 0)) > MAX_TRACE_SPAN_DURATION_MS
        for span in spans
    ):
        return None
    normalized_request = dict(request)
    normalized_request["window_start_ms"] = min(int(span.get("timestamp_ms", 0)) for span in spans)
    normalized_request["window_end_ms"] = max(
        max(int(span.get("timestamp_ms", 0)), int(span.get("span_end_ms", span.get("timestamp_ms", 0))))
        for span in spans
    )
    normalized_request["trace_spans"] = spans
    normalized_request["trace_services"] = sorted({
        clean_text(span.get("cmdb_id", "")) for span in spans
        if clean_text(span.get("cmdb_id", ""))
    })
    return normalized_request


def collect_date_trace_requests(date_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """Collect complete request traces from all trace CSVs in one date directory."""
    date_dir = Path(date_dir)
    trace_requests: Dict[str, Dict[str, Any]] = {}
    trace_dir = date_dir / "trace"
    if not trace_dir.exists():
        return []

    for file_path in sorted(path for path in trace_dir.rglob("*.csv") if path.is_file()):
        collect_trace_requests_from_csv(file_path, trace_requests)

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


# Trace topology and sampling helpers
def build_trace_topology_edges(trace_request: Mapping[str, Any]) -> Tuple[Tuple[str, str, str], ...]:
    """Build an AIOps2022 service-operation call graph from span parent/child IDs."""
    spans = list(trace_request.get("trace_spans", ()))
    spans_by_id = {
        clean_text(span.get("span_id", "")): span
        for span in spans
        if clean_text(span.get("span_id", ""))
    }
    edges: List[Tuple[str, str, str]] = []
    for span in spans:
        child_service = clean_text(span.get("cmdb_id", "")) or "unknown"
        child_operation = clean_text(span.get("operation_name", "")) or "unknown"
        parent_id = clean_text(span.get("parent_id", ""))
        parent_span = spans_by_id.get(parent_id) if parent_id else None
        parent_service = clean_text(parent_span.get("cmdb_id", "")) if parent_span is not None else "<root>"
        edges.append((parent_service or "unknown", child_service, child_operation))
    return tuple(sorted(edges))


def build_trace_topology_signature(trace_request: Mapping[str, Any]) -> str:
    """Hash the trace topology without TraceID or timing fields."""
    payload = json.dumps(build_trace_topology_edges(trace_request), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_trace_topology_name(trace_request: Mapping[str, Any]) -> str:
    """Render a compact topology name from the root service and span/service counts."""
    spans = sorted(
        trace_request.get("trace_spans", ()),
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
    root_service = clean_text(root_span.get("cmdb_id", "")) or "unknown"
    service_count = len({clean_text(span.get("cmdb_id", "")) for span in spans if clean_text(span.get("cmdb_id", ""))})
    safe_root = re.sub(r"[^A-Za-z0-9]+", "_", root_service).strip("_").lower() or "unknown"
    signature = build_trace_topology_signature(trace_request)
    return f"{safe_root}_entities{service_count}_spans{len(spans)}_{signature[:8]}"


def trace_request_has_anomaly(trace_request: Mapping[str, Any], date_records: Sequence[Dict[str, Any]]) -> bool:
    """Return whether the exact trace window overlaps a labeled AIOps2022 anomaly."""
    return bool(
        get_trace_window_records(
            date_records,
            int(trace_request["window_start_ms"]),
            int(trace_request["window_end_ms"]),
            trace_request.get("trace_services", ()),
            trace_request.get("trace_nodes", ()),
        )
    )


def trace_metric_context_has_anomaly(trace_request: Mapping[str, Any], date_records: Sequence[Dict[str, Any]]) -> bool:
    """Filter negatives whose displayed metric context overlaps an anomaly."""
    trace_spans = list(trace_request.get("trace_spans", ()))
    if not trace_spans:
        context_start_ms, context_end_ms = metric_context_window_ms(trace_request["window_start_ms"])
    else:
        windows = [metric_context_window_ms(int(span.get("timestamp_ms", 0))) for span in trace_spans]
        context_start_ms = min(window_start for window_start, _ in windows)
        context_end_ms = max(window_end for _, window_end in windows)
    return bool(
        get_trace_window_records(
            date_records,
            context_start_ms,
            context_end_ms,
            trace_request.get("trace_services", ()),
            trace_request.get("trace_nodes", ()),
        )
    )



