import csv
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

with open("config/io_dataset_definitions.json", "rt", encoding="utf-8") as file_handle:
    _IO_CONFIG = json.load(file_handle)
_IO_DEFINITIONS = {
    **_IO_CONFIG["COMMON"], **_IO_CONFIG["AIOPS2021"],
}

MINUTE_MS = 60 * 1000
SPAN_METRIC_LOOKBACK_MINUTES = 3
SPAN_METRIC_LOOKAHEAD_MINUTES = 1
MAX_TRACE_SPAN_DURATION_MS = 60 * 1000
TRACE_LOG_TIMESTAMP_DIGITS = 10
GROUNDTRUTH_TIMEZONE_OFFSET = "+08:00"

FAILURE_TYPE_TRANSLATIONS = dict(_IO_DEFINITIONS["FAILURE_TYPE_TRANSLATIONS"])
SERVICE_KPI_METRIC_NAMES = set(_IO_DEFINITIONS["SERVICE_KPI_METRIC_NAMES"])
KPI_DISPLAY_NAMES = dict(_IO_DEFINITIONS["KPI_DISPLAY_NAMES"])
STATIC_CONFIG_METRIC_REGEXES = tuple(
    re.compile(pattern, re.I)
    for pattern in _IO_DEFINITIONS["STATIC_CONFIG_METRIC_REGEXES"]
)
LOW_SIGNAL_METRIC_REGEXES = tuple(
    re.compile(pattern, re.I)
    for pattern in _IO_DEFINITIONS["LOW_SIGNAL_METRIC_REGEXES"]
)
ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES = tuple(
    re.compile(pattern, re.I)
    for pattern in _IO_DEFINITIONS["ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES"]
)
LOCALHOST_ACCESS_LOG_PATTERN = re.compile(
    r"^(?P<caller>\S+)\s+"
    r"(?P<method>[A-Z]+)\s+"
    r"(?P<path>\S+)\s+"
    r"(?P<protocol>HTTP/\S+)\s+"
    r"(?P<status>\d{3})\s+"
    r"(?P<response_size>\S+)\s+"
    r"\S+\s+\S+\s+"
    r"\(api_url\s+(?P<latency_ms>-?\d+(?:\.\d+)?)\s+(?P<latency_s>-?\d+(?:\.\d+)?)",
    re.I,
)

timezone_sign = 1 if GROUNDTRUTH_TIMEZONE_OFFSET.startswith("+") else -1
timezone_hours, timezone_minutes = map(int, GROUNDTRUTH_TIMEZONE_OFFSET[1:].split(":"))
GROUNDTRUTH_TIMEZONE = timezone(
    timezone_sign * timedelta(hours=timezone_hours, minutes=timezone_minutes)
)


# Text and time helpers
def clean_text(text: Any) -> str:
    """Normalize whitespace and quote noise in text fields."""
    return " ".join(str(text).split()).replace('"', "'")


def translate_failure_type(raw_failure_type: Any) -> Optional[str]:
    """Return the English failure-type label used in generated records."""
    failure_type = clean_text(raw_failure_type or "")
    if not failure_type:
        return None
    translated = FAILURE_TYPE_TRANSLATIONS.get(failure_type)
    if translated is None:
        raise ValueError(f"Unknown AIOps2021 failure type: {failure_type}")
    return translated


def timestamp_to_ms(raw_timestamp: Union[str, int, float]) -> int:
    """Convert AIOps2021 numeric timestamps to millisecond resolution."""
    if raw_timestamp in (None, ""):
        raise ValueError("Timestamp is empty.")
    timestamp = int(float(raw_timestamp))
    digits = len(str(abs(timestamp)))
    if 10 <= digits < 13:
        return timestamp * 1000
    return timestamp


def timestamp_to_second_key(timestamp_value: Union[str, int, float]) -> int:
    """Compare trace/log timestamps at the shared first-10-digit second scale."""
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


def metric_context_window_ms(anchor_ms: int) -> Tuple[int, int]:
    """Return the Nezha-aligned metric context window around a span timestamp."""
    current_minute_ms = (int(anchor_ms) // MINUTE_MS) * MINUTE_MS
    start_ms = current_minute_ms - SPAN_METRIC_LOOKBACK_MINUTES * MINUTE_MS
    end_ms = current_minute_ms + (SPAN_METRIC_LOOKAHEAD_MINUTES + 1) * MINUTE_MS - 1
    return start_ms, end_ms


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

    metric_name = clean_text(metric_name.strip())
    entity_name = clean_text(entity_name.strip())
    normalized_metric_name = metric_name.lower()
    metric_key = f"{entity_name}.{metric_name}" if entity_name else metric_name
    metric_rows.append(
        {
            "timestamp_ms": timestamp_ms,
            "metric_key": metric_key,
            "entity_name": entity_name,
            "metric_name": metric_name,
            "value": float(raw_value),
            "_entity_match": entity_name.lower(),
            "_is_service_kpi": normalized_metric_name in SERVICE_KPI_METRIC_NAMES,
        }
    )


def build_row_timestamp_index(rows: Sequence[Dict[str, Any]]) -> List[int]:
    """Extract one sorted timestamp list for fast window slicing."""
    return [int(row["timestamp_ms"]) for row in rows]


def build_metric_row_indexes(
    metric_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]], List[Dict[str, Any]], List[int]]:
    """Index metric rows by entity and isolate ServiceTest KPI rows."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    service_kpi_rows = []
    for row in metric_rows:
        entity_key = row["_entity_match"]
        if entity_key:
            rows_by_entity[entity_key].append(row)
        if row["_is_service_kpi"]:
            service_kpi_rows.append(row)

    timestamps_by_entity = {
        entity_key: build_row_timestamp_index(entity_rows)
        for entity_key, entity_rows in rows_by_entity.items()
    }
    return rows_by_entity, timestamps_by_entity, service_kpi_rows, build_row_timestamp_index(service_kpi_rows)


def build_log_row_indexes(
    log_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """Index log rows by entity for span-local slicing."""
    rows_by_entity: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in log_rows:
        entity_key = row["_entity_match"]
        if entity_key:
            rows_by_entity[entity_key].append(row)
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


def normalize_entity_name_for_match(entity_name: Any) -> str:
    """Normalize service/entity names for trace-to-groundtruth joins."""
    return clean_text(entity_name).strip().lower()


# Groundtruth matching helpers
def get_trace_window_records(
    date_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
    trace_services: Iterable[str],
) -> List[Dict[str, Any]]:
    """Find records that overlap a trace window and affect one of its services."""
    normalized_trace_services = {
        normalized_name
        for normalized_name in (normalize_entity_name_for_match(item) for item in trace_services)
        if normalized_name
    }
    if not normalized_trace_services:
        return []

    matched_records = []
    for record in date_records:
        if record["st_ms"] > window_end_ms or record["ed_ms"] < window_start_ms:
            continue
        if normalize_entity_name_for_match(record.get("entity_id", "")) not in normalized_trace_services:
            continue
        matched_records.append(record)

    return matched_records


# CSV loading helpers
def load_aiops_2021_groundtruth(
    groundtruth_path: Union[str, Path],
) -> Dict[str, List[Dict[str, Any]]]:
    """Load AIOps 2021 interval groundtruth and group it by date."""
    groundtruth_by_date = defaultdict(list)

    with Path(groundtruth_path).open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            anomaly_type = clean_text(row["anomaly_type"]).replace("; ", ";")
            if anomaly_type in {"JVM;CPU", "JVM;MEMORY"}:
                anomaly_type = "JVM"
            failure_type = translate_failure_type(row.get("故障内容") or row.get("failure_type"))
            st_dt = datetime.strptime(row["st_time"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=GROUNDTRUTH_TIMEZONE)
            ed_dt = datetime.strptime(row["ed_time"], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=GROUNDTRUTH_TIMEZONE)
            record = {
                "entity_id": row["service"].strip(),
                "anomaly_type": anomaly_type,
                "failure_type": failure_type,
                "st_ms": int(st_dt.timestamp() * 1000),
                "ed_ms": int(ed_dt.timestamp() * 1000),
            }
            groundtruth_by_date[row["st_time"][:10]].append(record)

    return groundtruth_by_date


def iter_rows_with_timestamp(
    rows: Iterable[Dict[str, Any]],
) -> Iterator[Tuple[Dict[str, Any], int]]:
    """Yield rows that contain a usable AIOps2021 timestamp."""
    for row in rows:
        raw_timestamp = row.get("timestamp")
        if raw_timestamp in (None, ""):
            continue
        yield row, timestamp_to_ms(raw_timestamp)


def collect_metric_rows_from_csv(
    csv_path: Path,
    metric_rows: List[Dict[str, Any]],
) -> None:
    """Parse one metric CSV into the shared metric row schema."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if csv_path.name.startswith("kpi_"):
            for row, timestamp_ms in iter_rows_with_timestamp(reader):
                entity_name = row.get("tc", "").strip()
                for metric_name in ("rr", "sr", "cnt", "mrt"):
                    append_metric_entry(
                        metric_rows=metric_rows,
                        timestamp_ms=timestamp_ms,
                        entity_name=entity_name,
                        metric_name=metric_name,
                        raw_value=row.get(metric_name),
                    )
            return

        for row, timestamp_ms in iter_rows_with_timestamp(reader):
            append_metric_entry(
                metric_rows=metric_rows,
                timestamp_ms=timestamp_ms,
                entity_name=row.get("cmdb_id", "").strip(),
                metric_name=row.get("kpi_name", "").strip(),
                raw_value=row.get("value"),
            )


def collect_log_rows_from_csv(
    csv_path: Path,
    log_rows: List[Dict[str, Any]],
) -> None:
    """Parse one log CSV into the shared log row schema."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row, timestamp_ms in iter_rows_with_timestamp(reader):
            log_name = row.get("log_name", "").strip()
            cmdb_id = clean_text(row.get("cmdb_id", "").strip())
            log_value = clean_text(row.get("value", ""))
            log_rows.append(
                {
                    "timestamp_ms": timestamp_ms,
                    "cmdb_id": cmdb_id,
                    "log_name": clean_text(log_name),
                    "value": log_value,
                    "_entity_match": cmdb_id.lower(),
                    "_second_key": timestamp_to_second_key(timestamp_ms),
                }
            )


def collect_date_metric_log_rows(
    date_dir: Union[str, Path],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Collect raw 2021 metric and log rows for one date directory."""
    date_dir = Path(date_dir)
    metric_rows = []
    log_rows = []

    metric_dir = date_dir / "metric"
    if metric_dir.exists():
        for file_path in sorted(path for path in metric_dir.rglob("*.csv") if path.is_file()):
            collect_metric_rows_from_csv(file_path, metric_rows)

    for log_dir_name in ("log", "logs"):
        log_dir = date_dir / log_dir_name
        if log_dir.exists():
            for file_path in sorted(path for path in log_dir.rglob("*.csv") if path.is_file()):
                collect_log_rows_from_csv(file_path, log_rows)

    metric_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    log_rows.sort(key=lambda row: (row["timestamp_ms"], row["cmdb_id"], row["log_name"]))
    for row_index, row in enumerate(log_rows):
        row["_row_index"] = row_index
    return metric_rows, log_rows


def collect_trace_requests_from_csv(
    csv_path: Path,
    trace_requests: Dict[str, Dict[str, Any]],
) -> None:
    """Aggregate spans into complete request traces keyed by trace_id."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row, timestamp_ms in iter_rows_with_timestamp(reader):
            trace_id = clean_text(row.get("trace_id", "").strip())
            if not trace_id:
                continue

            cmdb_id = clean_text(row.get("cmdb_id", "").strip())
            raw_duration = row.get("duration", 0) or 0
            duration_ms = max(0.0, float(raw_duration))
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
                    "parent_id": clean_text(row.get("parent_id", "").strip()),
                    "span_id": clean_text(row.get("span_id", "").strip()),
                }
            )
            if cmdb_id:
                request["trace_services"].add(cmdb_id)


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
        if any(int(span.get("duration_ms", 0)) > MAX_TRACE_SPAN_DURATION_MS for span in request.get("trace_spans", ())):
            continue
        normalized_request = dict(request)
        normalized_request["trace_services"] = sorted(request.get("trace_services", set()))
        normalized_request["trace_spans"] = sorted(
            request.get("trace_spans", ()),
            key=lambda span: (
                int(span.get("timestamp_ms", 0)),
                clean_text(span.get("cmdb_id", "")),
                clean_text(span.get("span_id", "")),
            ),
        )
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
def build_trace_topology_edges(trace_request: Mapping[str, Any]) -> Tuple[Tuple[str, str], ...]:
    """Build an AIOps2021 service call graph from span parent/child IDs."""
    spans = list(trace_request.get("trace_spans", ()))
    spans_by_id = {
        clean_text(span.get("span_id", "")): span
        for span in spans
        if clean_text(span.get("span_id", ""))
    }
    edges: List[Tuple[str, str]] = []
    for span in spans:
        child_service = clean_text(span.get("cmdb_id", "")) or "unknown"
        parent_id = clean_text(span.get("parent_id", ""))
        parent_span = spans_by_id.get(parent_id) if parent_id else None
        parent_service = clean_text(parent_span.get("cmdb_id", "")) if parent_span is not None else "<root>"
        edges.append((parent_service or "unknown", child_service))
    return tuple(sorted(edges))


def build_trace_topology_signature(trace_request: Mapping[str, Any]) -> str:
    """Hash the AIOps2021 service call graph without TraceID or timing fields."""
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
    """Return whether the exact trace window overlaps a labeled AIOps2021 anomaly."""
    return bool(
        get_trace_window_records(
            date_records,
            int(trace_request["window_start_ms"]),
            int(trace_request["window_end_ms"]),
            trace_request.get("trace_services", ()),
        )
    )


def trace_metric_context_has_anomaly(trace_request: Mapping[str, Any], date_records: Sequence[Dict[str, Any]]) -> bool:
    """Filter negatives whose Nezha-style metric horizon overlaps an anomaly."""
    if SPAN_METRIC_LOOKAHEAD_MINUTES <= 0:
        return False
    current_minute_ms = (int(trace_request["window_start_ms"]) // MINUTE_MS) * MINUTE_MS
    context_start_ms = current_minute_ms
    context_end_ms = current_minute_ms + (SPAN_METRIC_LOOKAHEAD_MINUTES + 1) * MINUTE_MS - 1
    if context_start_ms > context_end_ms:
        return False
    return bool(
        get_trace_window_records(
            date_records,
            context_start_ms,
            context_end_ms,
            trace_request.get("trace_services", ()),
        )
    )
