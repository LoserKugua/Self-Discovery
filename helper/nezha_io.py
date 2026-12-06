import csv
import hashlib
import json
import math
import re
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import *

with open("config/io_dataset_definitions.json", "rt", encoding="utf-8") as file_handle:
    _IO_CONFIG = json.load(file_handle)
_IO_DEFINITIONS = {
    **_IO_CONFIG["COMMON"], **_IO_CONFIG["NEZHA"],
}

MINUTE_MS = 60 * 1000

POD_NAME_PATTERN = re.compile(r"^(?P<base>.+)-[a-z0-9]{9,10}-[a-z0-9]{5}$")
LOG_SEVERITY_PATTERN = re.compile(r"\b(INFO|WARN|WARNING|ERROR|ERR|DEBUG|TRACE|FATAL)\b", re.I)
LOG_TRACE_SPAN_PREFIX_PATTERN = re.compile(
    r"^(?:\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+)?"
    r"(?:(?:INFO|WARN|WARNING|ERROR|ERR|DEBUG|TRACE|FATAL)\s*-?\s*)?"
    r"(?:\S+\s+)?"
    r"TraceID:\s*\S+\s+SpanID:\s*\S+\s*",
    re.I,
)
LOG_ANOMALY_MESSAGE_PATTERN = re.compile(r"\b(error|exception|fail|failed|failure|timeout|refused|reset|unavailable|panic|warn)\b|not found", re.I)
LOG_UUID_PATTERN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
LOG_PRODUCT_ID_PATTERN = re.compile(r"\b[A-Z0-9]{10}\b")
LEFT_TICKET_INFO_START = "LeftTicketInfo{soldTickets=["
LEFT_TICKET_ROUTE_PATTERN = re.compile(
    r"Ticket\(seatNo=[^,)]*,\s*startStation=(?P<start>[^,)]*),\s*destStation=(?P<dest>[^,)]*)\)"
)
LOG_ITEM_QUANTITY_PATTERN = re.compile(r"\bquantity:\s*(?P<quantity>\d+)")
LOG_USER_CURRENCY_PATTERN = re.compile(r"user_currency='(?P<currency>[A-Z]{3})'", re.I)
LOG_CURRENCY_CODE_PATTERN = re.compile(r"currency_code'?\s*:\s*'(?P<currency>[A-Z]{3})'", re.I)
LOG_CONVERT_CURRENCY_PATTERN = re.compile(
    r"^(?P<start>Start\s+)?convert currency from currency_code:'(?P<source>[A-Z]{3})'.*?"
    r"\s+to\s+(?P<target>[A-Z]{3})(?P<success>\s+successfully)?\s*$",
    re.I,
)
LOG_RECOMMENDATION_PRODUCTS_PATTERN = re.compile(r"^List Recommendations product_ids=\[(?P<products>.*)\]$", re.I)
TRAIN_TICKET_ROUTE_STATIONS_PATTERN = re.compile(r"stations=\[(?P<stations>[^\]]*)\]", re.I)
TRAIN_TICKET_ROUTE_PATTERN = re.compile(r"startStation=(?P<start>[^,)]+),\s*(?:destStation|endStation)=(?P<end>[^,)]+)", re.I)
TRAIN_TICKET_TRAVEL_RESULT_TRAIN_TYPE_PATTERN = re.compile(r"trainType=TrainType\([^)]*\bname=(?P<value>[^,)]+)", re.I)
TRAIN_TICKET_FIELD_PATTERNS = {
    "status": re.compile(r"\bstatus=(?P<value>[^,)]+)", re.I),
    "percent": re.compile(r"\bpercent=(?P<value>[^,)]+)", re.I),
    "train_type_name": re.compile(r"\b(?:name|trainTypeName|trainType)=(?P<value>[^,)]+)", re.I),
    "trip_id": re.compile(r"\btripId=(?P<value>[^,)]+)", re.I),
    "departure_time": re.compile(r"\bdepartureTime=(?P<value>\d{4}-\d{2}-\d{2})(?:\s+\d{2}:\d{2}:\d{2})?", re.I),
    "travel_date": re.compile(r"\btravelDate=(?P<value>\d{4}-\d{2}-\d{2})", re.I),
    "train_number": re.compile(r"\btrainNumber=(?P<value>[^,)]+)", re.I),
    "seat_type": re.compile(r"\bseatType=(?P<value>[^,)]+)", re.I),
    "basic_price_rate": re.compile(r"\bbasicPriceRate=(?P<value>[^,})]+)", re.I),
    "first_class_price_rate": re.compile(r"\bfirstClassPriceRate=(?P<value>[^,})]+)", re.I),
    "economy_price": re.compile(r"\beconomyClass=(?P<value>[0-9.]+)", re.I),
    "confort_price": re.compile(r"\bconfortClass=(?P<value>[0-9.]+)", re.I),
}

NEZHA_ALWAYS_DROP_METRIC_NAMES = set(_IO_DEFINITIONS["NEZHA_ALWAYS_DROP_METRIC_NAMES"])
NEZHA_FRONTEND_LATENCY_METRIC_NAMES = set(_IO_DEFINITIONS["NEZHA_FRONTEND_LATENCY_METRIC_NAMES"])
NEZHA_FRONTEND_POD_SERVER_LATENCY_METRIC_NAMES = set(_IO_DEFINITIONS["NEZHA_FRONTEND_POD_SERVER_LATENCY_METRIC_NAMES"])
NEZHA_DROP_IF_LOW_VARIATION_METRIC_NAMES = set(_IO_DEFINITIONS["NEZHA_DROP_IF_LOW_VARIATION_METRIC_NAMES"])
NEZHA_LOW_VARIATION_RELATIVE_RANGE = float(_IO_DEFINITIONS["NEZHA_LOW_VARIATION_RELATIVE_RANGE"])
NEZHA_RATE_METRIC_NAMES = set(_IO_DEFINITIONS["NEZHA_RATE_METRIC_NAMES"])
NEZHA_METRIC_FOLD_DEFINITIONS = {
    name: tuple(definition)
    for name, definition in _IO_DEFINITIONS["NEZHA_METRIC_FOLD_DEFINITIONS"].items()
}
NEZHA_FAULT_TYPE_METADATA = {
    name: tuple(metadata)
    for name, metadata in _IO_DEFINITIONS["NEZHA_FAULT_TYPE_METADATA"].items()
}
NEZHA_ANOMALY_TYPES = ("CPU", "NETWORK", "CODE_ERROR")
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SAMPLE_TRAIN_BALANCED_STRATA = (NO_ANOMALY_STRATUM, *NEZHA_ANOMALY_TYPES)


def parse_timezone_offset(offset: str) -> timezone:
    """Build a fixed-offset timezone from a value such as ``+08:00``."""
    sign = 1 if offset.startswith("+") else -1
    hours, minutes = map(int, offset[1:].split(":"))
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def clean_text(text: Any) -> str:
    """Normalize whitespace and quote noise in text fields."""
    return " ".join(str(text).split()).replace('"', "'")


def timestamp_to_ms(raw_timestamp: Union[str, int, float]) -> int:
    """Convert Nezha second/millisecond/microsecond/nanosecond timestamps to ms."""
    value = int(float(str(raw_timestamp).strip()))
    digits = len(str(abs(value)))
    if digits >= 18:
        return value // 1_000_000
    if digits >= 15:
        return value // 1_000
    if digits >= 13:
        return value
    if digits >= 10:
        return value * 1000
    return value


def parse_nezha_metric_time(row: Dict[str, Any], date_text: str) -> int:
    """Parse metric time, preferring the readable UTC Time field over shifted TimeStamp."""
    raw_time = clean_text(row.get("Time") or row.get("time") or "")
    match = re.match(r"(?P<prefix>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:\.(?P<fraction>\d+))?", raw_time)
    if match:
        fraction = (match.group("fraction") or "")[:6].ljust(6, "0")
        dt = datetime.strptime(f"{match.group('prefix')}.{fraction}", "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)

    raw_timestamp = row.get("TimeStamp") or row.get("timestamp")
    seconds = int(float(raw_timestamp))
    if abs(seconds) >= 1_000_000_000:
        date_start = int(datetime.strptime(date_text, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
        seconds = min((seconds, seconds - 200_000_000, seconds + 200_000_000), key=lambda item: abs(item - date_start))
    return timestamp_to_ms(seconds)


def format_timestamp(
    timestamp_ms: int,
    display_timezone: timezone = timezone.utc,
    mode: str = "full",
) -> str:
    """Format timestamps in the display timezone."""
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=display_timezone)
    if mode == "minute":
        return dt.strftime("%Y-%m-%d %H:%M")
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def compact_timestamp_list(
    timestamp_values: Iterable[Any],
    display_timezone: timezone = timezone.utc,
) -> str:
    """Render jittered metric timestamps precisely with a shared date."""
    timestamps = [
        format_timestamp(int(raw_timestamp), display_timezone)
        for raw_timestamp in timestamp_values
    ]
    dates = {timestamp[:10] for timestamp in timestamps}
    if len(dates) == 1:
        compact = [timestamp[11:] for timestamp in timestamps]
        return f"{next(iter(dates))}[{', '.join(compact)}]"
    return "[" + ", ".join(timestamps) + "]"


def normalize_pod_name(pod_name: Any) -> str:
    """Return the service name behind a Kubernetes pod name."""
    pod_name = clean_text(pod_name)
    match = POD_NAME_PATTERN.match(pod_name)
    return match.group("base") if match else pod_name


def normalize_nezha_fault_type(failure_type: Any) -> Tuple[str, str]:
    """Map raw Nezha inject_type to a coarse anomaly type and display text."""
    failure_type = clean_text(failure_type).lower()
    metadata = NEZHA_FAULT_TYPE_METADATA.get(failure_type)
    if metadata is None:
        raise ValueError(f"Unknown Nezha fault type: {failure_type!r}")
    return metadata


def entity_keys(*names: Any) -> Set[str]:
    """Build exact entity lookup keys."""
    keys = set()
    for name in names:
        text = clean_text(name).lower()
        if text:
            keys.add(text)
    return keys


def span_metric_entity_keys(span: Mapping[str, Any]) -> Set[str]:
    """Lookup pod metrics by PodName and service/edge metrics by service name."""
    return entity_keys(span.get("entity_id", ""), span.get("entity_name", ""), span.get("service_name", ""))


def append_metric_entry(
    metric_rows: List[Dict[str, Any]],
    timestamp_ms: int,
    entity_name: str,
    metric_name: str,
    raw_value: Any,
    entity_level: str,
    raw_entity_name: str = "",
    extra_keys: Iterable[str] = (),
) -> None:
    """Append one numeric metric point in the shared row schema."""
    if raw_value in (None, "") or not metric_name:
        return
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return
    if not math.isfinite(value):
        return

    entity_name = clean_text(entity_name)
    metric_name = clean_text(metric_name)
    raw_entity_name = clean_text(raw_entity_name or entity_name)
    metric_rows.append(
        {
            "timestamp_ms": timestamp_ms,
            "entity_name": entity_name,
            "entity_id": raw_entity_name,
            "entity_level": entity_level,
            "metric_name": metric_name,
            "metric_key": f"{entity_name}.{metric_name}",
            "value": value,
            "_entity_keys": entity_keys(entity_name, raw_entity_name, *extra_keys),
        }
    )


def collect_pod_metric_rows(csv_path: Path, date_text: str, metric_rows: List[Dict[str, Any]]) -> None:
    """Load per-pod metric CSV rows."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pod_name = clean_text(row.get("PodName", ""))
            if not pod_name:
                continue
            timestamp_ms = parse_nezha_metric_time(row, date_text)
            for metric_name, raw_value in row.items():
                if metric_name not in {"Time", "TimeStamp", "PodName"}:
                    append_metric_entry(metric_rows, timestamp_ms, pod_name, metric_name, raw_value, "pod", pod_name)


def collect_front_service_rows(csv_path: Path, date_text: str, metric_rows: List[Dict[str, Any]]) -> None:
    """Load frontend service-level KPI rows."""
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            service_name = clean_text(row.get("ServiceName", "")).lower()
            if not service_name:
                continue
            timestamp_ms = parse_nezha_metric_time(row, date_text)
            for metric_name, raw_value in row.items():
                if metric_name not in {"Time", "TimeStamp", "ServiceName"}:
                    append_metric_entry(metric_rows, timestamp_ms, service_name, metric_name, raw_value, "service", service_name)


def collect_edge_metric_rows(csv_path: Path, date_text: str, metric_rows: List[Dict[str, Any]]) -> None:
    """Load edge latency metrics such as source_50 and destination_50."""
    metric_name = csv_path.stem
    with csv_path.open("rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            timestamp_ms = parse_nezha_metric_time(row, date_text)
            for edge_name, raw_value in row.items():
                if edge_name.lower() in {"time", "timestamp"}:
                    continue
                endpoints = edge_name.split("_", 1) if "_" in edge_name else [edge_name]
                append_metric_entry(metric_rows, timestamp_ms, edge_name, metric_name, raw_value, "edge", edge_name, endpoints)


def collect_metric_rows(date_dir: Path) -> List[Dict[str, Any]]:
    """Load all Nezha metrics for one date."""
    metric_rows = []
    metric_dir = date_dir / "metric"
    if not metric_dir.exists():
        return metric_rows
    for csv_path in sorted(metric_dir.glob("*.csv")):
        if csv_path.name.endswith("_metric.csv"):
            collect_pod_metric_rows(csv_path, date_dir.name, metric_rows)
        elif csv_path.name == "front_service.csv":
            collect_front_service_rows(csv_path, date_dir.name, metric_rows)
        elif csv_path.name in {"source_50.csv", "destination_50.csv"}:
            collect_edge_metric_rows(csv_path, date_dir.name, metric_rows)
    metric_rows.sort(key=lambda row: (row["timestamp_ms"], row["metric_key"]))
    return metric_rows


def normalize_log_severity(severity: Any) -> str:
    """Normalize Nezha log severity without substring replacement artifacts."""
    severity = clean_text(severity).lower()
    if severity == "warning":
        return "warn"
    if severity == "err":
        return "error"
    return severity


def strip_log_message_prefix(message: str) -> str:
    """Remove Nezha trace/span boilerplate from a log message."""
    stripped_message = LOG_TRACE_SPAN_PREFIX_PATTERN.sub("", clean_text(message), count=1)
    return clean_text(stripped_message)


def parse_log_payload(raw_log: str) -> Tuple[str, str]:
    """Extract message and severity from Nezha nested log payloads."""
    message = clean_text(raw_log)
    severity = ""
    try:
        payload = json.loads(raw_log)
    except Exception:
        payload = None

    if isinstance(payload, dict):
        inner_log = payload.get("log", "")
        inner_payload = None
        inner_text = ""
        if isinstance(inner_log, str):
            inner_text = inner_log.strip()
            try:
                inner_payload = json.loads(inner_text)
            except Exception:
                message = clean_text(inner_text)
        elif isinstance(inner_log, dict):
            inner_payload = inner_log
            inner_text = clean_text(inner_log)
        else:
            inner_text = clean_text(inner_log)
            message = inner_text

        if isinstance(inner_payload, dict):
            message = clean_text(inner_payload.get("message", inner_text))
            severity = normalize_log_severity(inner_payload.get("severity", ""))

    if not severity:
        match = LOG_SEVERITY_PATTERN.search(message)
        severity = normalize_log_severity(match.group(1)) if match else ""
    return strip_log_message_prefix(message), severity


def collect_log_rows(date_dir: Path) -> List[Dict[str, Any]]:
    """Load all Nezha logs for one date."""
    log_rows = []
    seen_raw_rows = set()
    log_dir = date_dir / "log"
    if not log_dir.exists():
        return log_rows
    for csv_path in sorted(log_dir.glob("*.csv")):
        with csv_path.open("rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if None in row:
                    continue
                raw_row_key = tuple(
                    row.get(field, "")
                    for field in (
                        "Timestamp",
                        "TimeUnixNano",
                        "Node",
                        "PodName",
                        "Container",
                        "TraceID",
                        "SpanID",
                        "Log",
                    )
                )
                if raw_row_key in seen_raw_rows:
                    continue
                seen_raw_rows.add(raw_row_key)
                pod_name = clean_text(row.get("PodName", ""))
                raw_timestamp = row.get("TimeUnixNano") or row.get("Timestamp")
                if not pod_name or not raw_timestamp:
                    continue
                message, severity = parse_log_payload(row.get("Log", ""))
                log_rows.append(
                    {
                        "timestamp_ms": timestamp_to_ms(raw_timestamp),
                        "entity_name": pod_name,
                        "entity_id": pod_name,
                        "container": clean_text(row.get("Container", "")),
                        "node_name": clean_text(row.get("Node", "") or row.get("NodeName", "")),
                        "trace_id": clean_text(row.get("TraceID", "")),
                        "span_id": clean_text(row.get("SpanID", "")),
                        "severity": severity,
                        "value": message,
                    }
                )
    log_rows.sort(key=lambda row: (row["timestamp_ms"], row["entity_name"], row["span_id"], row["value"]))
    return log_rows


def build_nezha_node_aliases(date_dirs: Iterable[Path]) -> Dict[str, str]:
    """Build one stable node-1-based mapping across the selected dataset dates."""
    node_names = set()
    for date_dir in date_dirs:
        log_dir = Path(date_dir) / "log"
        if not log_dir.exists():
            continue
        for csv_path in sorted(log_dir.glob("*.csv")):
            with csv_path.open("rt", encoding="utf-8", newline="") as file_handle:
                for row in csv.DictReader(file_handle):
                    node_name = clean_text(row.get("Node", "") or row.get("NodeName", ""))
                    if node_name:
                        node_names.add(node_name)
    return {
        node_name: f"node-{index}"
        for index, node_name in enumerate(sorted(node_names), start=1)
    }


def build_row_timestamp_index(rows: Sequence[Dict[str, Any]]) -> List[int]:
    """Extract timestamps for a sorted row list."""
    return [int(row["timestamp_ms"]) for row in rows]


def slice_rows_by_time(rows: Sequence[Dict[str, Any]], timestamps: Sequence[int], start_ms: int, end_ms: int) -> Sequence[Dict[str, Any]]:
    """Slice sorted rows by inclusive timestamp range."""
    return rows[bisect_left(timestamps, start_ms): bisect_right(timestamps, end_ms)]


def metric_context_window_ms(
    anchor_ms: int,
    lookback_minutes: int,
    lookahead_minutes: int,
) -> Tuple[int, int]:
    """Return the minute-aligned metric context window around a trace timestamp."""
    current_minute_ms = (int(anchor_ms) // MINUTE_MS) * MINUTE_MS
    start_ms = current_minute_ms - lookback_minutes * MINUTE_MS
    end_ms = current_minute_ms + (lookahead_minutes + 1) * MINUTE_MS - 1
    return start_ms, end_ms


def build_metric_indexes(metric_rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[int]]]:
    """Index metric rows by pod/service/edge lookup key."""
    rows_by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        for key in row.get("_entity_keys", ()): 
            rows_by_key[key].append(row)
    return rows_by_key, {key: build_row_timestamp_index(rows) for key, rows in rows_by_key.items()}


def build_log_indexes(log_rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Index log rows by TraceID."""
    rows_by_trace: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in log_rows:
        if row.get("trace_id"):
            rows_by_trace[row["trace_id"]].append(row)
    return rows_by_trace


def collect_trace_requests(date_dir: Path) -> List[Dict[str, Any]]:
    """Aggregate Nezha spans into complete requests by TraceID."""
    trace_requests: Dict[str, Dict[str, Any]] = {}
    seen_spans: Dict[Tuple[str, str], Tuple[Any, ...]] = {}
    trace_dir = date_dir / "trace"
    if not trace_dir.exists():
        return []

    for csv_path in sorted(trace_dir.glob("*.csv")):
        with csv_path.open("rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                trace_id = clean_text(row.get("TraceID", ""))
                pod_name = clean_text(row.get("PodName", ""))
                if not trace_id or not pod_name or not row.get("StartTimeUnixNano"):
                    continue
                start_ms = timestamp_to_ms(row["StartTimeUnixNano"])
                end_ms = timestamp_to_ms(row.get("EndTimeUnixNano") or row["StartTimeUnixNano"])
                if end_ms < start_ms:
                    end_ms = start_ms
                service_name = normalize_pod_name(pod_name)
                entity_name = pod_name
                span_id = clean_text(row.get("SpanID", ""))
                if span_id:
                    span_key = (trace_id, span_id)
                    raw_span_key = tuple(
                        row.get(field, "")
                        for field in (
                            "TraceID",
                            "SpanID",
                            "ParentID",
                            "PodName",
                            "OperationName",
                            "StartTimeUnixNano",
                            "EndTimeUnixNano",
                            "Duration",
                        )
                    )
                    previous_span = seen_spans.get(span_key)
                    if previous_span is not None:
                        if previous_span != raw_span_key:
                            raise ValueError(
                                f"Conflicting Nezha span {trace_id}/{span_id} in {csv_path}."
                            )
                        continue
                    seen_spans[span_key] = raw_span_key
                request = trace_requests.setdefault(
                    trace_id,
                    {
                        "trace_id": trace_id,
                        "window_start_ms": start_ms,
                        "window_end_ms": end_ms,
                        "trace_pods": set(),
                        "trace_spans": [],
                    },
                )
                request["window_start_ms"] = min(request["window_start_ms"], start_ms)
                request["window_end_ms"] = max(request["window_end_ms"], end_ms)
                request["trace_pods"].add(entity_name)
                raw_duration = row.get("Duration")
                duration_ms = (
                    max(0.0, float(raw_duration) / 1000.0)
                    if raw_duration not in (None, "")
                    else float(max(0, end_ms - start_ms))
                )
                request["trace_spans"].append(
                    {
                        "timestamp_ms": start_ms,
                        "span_end_ms": end_ms,
                        "duration_ms": duration_ms,
                        "entity_name": entity_name,
                        "entity_id": pod_name,
                        "service_name": service_name,
                        "operation_name": clean_text(row.get("OperationName", "")),
                        "span_id": clean_text(row.get("SpanID", "")),
                        "parent_id": clean_text(row.get("ParentID", "")),
                    }
                )

    requests = []
    for request in trace_requests.values():
        current = dict(request)
        current["trace_pods"] = sorted(request["trace_pods"])
        current["trace_spans"] = sorted(request["trace_spans"], key=lambda span: (span["timestamp_ms"], span["entity_name"], span["span_id"]))
        requests.append(current)
    return sorted(requests, key=lambda item: (item["window_start_ms"], item["window_end_ms"], item["trace_id"]))


def load_nezha_groundtruth(
    dataset_root: Union[str, Path],
    fault_duration_ms: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load Nezha fault intervals grouped by date."""
    groundtruth_by_date: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for date_dir in sorted(path for path in Path(dataset_root).iterdir() if path.is_dir() and not path.name.startswith(".")):
        fault_files = sorted(date_dir.glob("*-fault_list.json"))
        if not fault_files:
            continue
        raw_data = json.loads(fault_files[0].read_text(encoding="utf-8"))
        for hour_key in sorted(raw_data):
            for item in raw_data.get(hour_key, []):
                pod_name = clean_text(item.get("inject_pod", ""))
                failure_type = clean_text(item.get("inject_type", "")).lower()
                if not pod_name or not failure_type:
                    continue
                anomaly_type, anomaly_display = normalize_nezha_fault_type(failure_type)
                start_ms = timestamp_to_ms(item["inject_timestamp"])
                end_ms = start_ms + fault_duration_ms - 1
                groundtruth_by_date[date_dir.name].append(
                    {
                        "entity_id": pod_name,
                        "entity_name": pod_name,
                        "anomaly_type": anomaly_type,
                        "failure_type": failure_type,
                        "anomaly_display": anomaly_display,
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "time_text": clean_text(item.get("inject_time", "")),
                    }
                )
    return groundtruth_by_date


def get_trace_window_records(date_records: Sequence[Dict[str, Any]], window_start_ms: int, window_end_ms: int, pods: Iterable[str]) -> List[Dict[str, Any]]:
    """Match fault intervals that overlap a trace/evidence window and involved pod set."""
    pod_keys = {clean_text(pod).lower() for pod in pods}
    return [
        record
        for record in date_records
        if (
            record["start_ms"] <= window_end_ms
            and window_start_ms <= record["end_ms"]
            and record["entity_name"].lower() in pod_keys
        )
    ]


def build_trace_topology_edges(trace_request: Mapping[str, Any]) -> Tuple[Tuple[str, str, str, str], ...]:
    """Build a time-independent pod-operation call graph signature body."""
    spans = list(trace_request.get("trace_spans", ()))
    spans_by_id = {clean_text(span.get("span_id", "")): span for span in spans if clean_text(span.get("span_id", ""))}
    edges: List[Tuple[str, str, str, str]] = []
    for span in spans:
        child_pod = clean_text(span.get("entity_id", "") or span.get("entity_name", ""))
        child_operation = clean_text(span.get("operation_name", ""))
        parent_id = clean_text(span.get("parent_id", ""))
        parent_span = spans_by_id.get(parent_id) if parent_id else None
        if parent_span is None:
            parent_pod = "<root>"
            parent_operation = "<root>"
        else:
            parent_pod = clean_text(parent_span.get("entity_id", "") or parent_span.get("entity_name", ""))
            parent_operation = clean_text(parent_span.get("operation_name", ""))
        edges.append((parent_pod, parent_operation, child_pod, child_operation))
    return tuple(sorted(edges))


def build_trace_topology_signature(trace_request: Mapping[str, Any]) -> str:
    """Hash the trace call graph without TraceID, timestamps, or durations."""
    payload = json.dumps(build_trace_topology_edges(trace_request), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def build_trace_topology_name(
    trace_request: Mapping[str, Any],
    pod_aliases: Optional[Mapping[str, str]] = None,
) -> str:
    """Render a compact human-readable root label for a topology signature."""
    spans = sorted(
        trace_request.get("trace_spans", ()),
        key=lambda span: (int(span.get("timestamp_ms", 0)), clean_text(span.get("span_id", ""))),
    )
    if not spans:
        return "unknown"
    spans_by_id = {clean_text(span.get("span_id", "")): span for span in spans if clean_text(span.get("span_id", ""))}
    root_spans = [
        span
        for span in spans
        if not clean_text(span.get("parent_id", "")) or clean_text(span.get("parent_id", "")) not in spans_by_id
    ]
    root_span = root_spans[0] if root_spans else spans[0]
    root_pod = clean_text(root_span.get("entity_id", "") or root_span.get("entity_name", ""))
    root_pod = (pod_aliases or {}).get(root_pod, root_pod)
    entity_count = len({
        clean_text(span.get("entity_id", "") or span.get("entity_name", ""))
        for span in spans
    })
    safe_root = re.sub(r"[^A-Za-z0-9]+", "_", root_pod).strip("_").lower() or "unknown"
    signature = build_trace_topology_signature(trace_request)
    return f"{safe_root}_entities{entity_count}_spans{len(spans)}_{signature[:8]}"


def trace_request_has_anomaly(trace_request: Mapping[str, Any], date_records: Sequence[Dict[str, Any]]) -> bool:
    """Return whether a trace window overlaps a labeled fault on an involved pod."""
    return bool(
        get_trace_window_records(
            date_records,
            int(trace_request["window_start_ms"]),
            int(trace_request["window_end_ms"]),
            trace_request.get("trace_pods", ()),
        )
    )


def trace_metric_lookahead_has_anomaly(
    trace_request: Mapping[str, Any],
    date_records: Sequence[Dict[str, Any]],
    lookahead_minutes: int,
) -> bool:
    """Return whether displayed metric evidence overlaps a labeled fault.

    Negative labels are assigned by exact trace-window overlap. Metric evidence
    is minute-aggregated and includes 0m through +lookahead, so a trace can be
    labeled negative while its displayed metrics include a fault that happened
    earlier or later in the same metric horizon. Filter negatives whose involved
    pods have a fault anywhere in the displayed metric horizon.
    """
    if lookahead_minutes <= 0:
        return False
    current_minute_ms = (int(trace_request["window_start_ms"]) // MINUTE_MS) * MINUTE_MS
    lookahead_start_ms = current_minute_ms
    lookahead_end_ms = current_minute_ms + (lookahead_minutes + 1) * MINUTE_MS - 1
    if lookahead_start_ms > lookahead_end_ms:
        return False
    return bool(
        get_trace_window_records(
            date_records,
            lookahead_start_ms,
            lookahead_end_ms,
            trace_request.get("trace_pods", ()),
        )
    )
