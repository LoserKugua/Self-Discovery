import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Pattern, Sequence, Set, Tuple, Union

import numpy as np

from helper.aiops2021_io import (
    KPI_DISPLAY_NAMES,
    LOCALHOST_ACCESS_LOG_PATTERN,
    LOW_SIGNAL_METRIC_REGEXES,
    SERVICE_KPI_METRIC_NAMES,
    STATIC_CONFIG_METRIC_REGEXES,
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
    slice_rows_by_time,
    timestamp_to_second_key,
    trace_metric_context_has_anomaly,
    trace_request_has_anomaly,
)
from helper.trace_rendering import metric_entity_fields, render_trace_spans, semantic_entity_fields
from utils.encoding_utils import reindex_metric_prompt, timeseries_encoding, timeseries_to_list

SPLIT_CASE_KEYS_FIELD = "_split_case_keys"

def format_metric_name_for_prompt(metric_name: Any) -> str:
    """Expand short KPI names for evidence text."""
    normalized_name = clean_text(metric_name).strip()
    return KPI_DISPLAY_NAMES.get(normalized_name.lower(), normalized_name)


def metric_entry_values(metric_entry: Dict[str, Any]) -> List[float]:
    """Return metric values as floats for filtering rules."""
    return [float(value) for value in metric_entry.get("values", ())]


def metric_entry_name(metric_entry: Dict[str, Any]) -> str:
    """Return the cleaned metric name."""
    return clean_text(metric_entry.get("metric_name", ""))


def metric_entry_name_matches(metric_entry: Dict[str, Any], patterns: Sequence[Pattern[str]]) -> bool:
    """Check whether a metric name matches any regex."""
    metric_name = metric_entry_name(metric_entry)
    return any(pattern.search(metric_name) for pattern in patterns)


def metric_entry_is_all_zero(metric_entry: Dict[str, Any]) -> bool:
    """Return whether all values are effectively zero."""
    values = metric_entry_values(metric_entry)
    return bool(values) and all(abs(value) <= 1e-12 for value in values)


def metric_entry_relative_range(metric_entry: Dict[str, Any]) -> float:
    """Compute normalized max-min variation for a metric."""
    values = metric_entry_values(metric_entry)
    if not values:
        return 0.0
    scale = max(1.0, max(abs(value) for value in values))
    return (max(values) - min(values)) / scale


def metric_entry_is_constant_100_service_rate_kpi(metric_entry: Dict[str, Any]) -> bool:
    """Drop ServiceTest rate KPIs that stay at 100."""
    metric_name = metric_entry_name(metric_entry).lower()
    if metric_name not in {"rr", "sr"}:
        return False
    values = metric_entry_values(metric_entry)
    return bool(values) and all(abs(value - 100.0) <= 1e-12 for value in values)


def metric_entry_is_stable_normal_filesystem(metric_entry: Dict[str, Any]) -> bool:
    """Identify stable normal filesystem metrics."""
    metric_name = metric_entry_name(metric_entry).lower()
    if "filesystem_" not in metric_name:
        return False
    if "filesystem_-_" in metric_name or "filesystem_-tomcat_" in metric_name:
        return False

    values = metric_entry_values(metric_entry)
    if len(values) <= 1:
        return False
    if metric_entry_relative_range(metric_entry) > 0.001:
        return False

    min_value = min(values)
    max_value = max(values)
    if "fsinodeusedpercent" in metric_name:
        return max_value < 70.0
    if "fsavailablespace" in metric_name:
        return min_value > 128.0
    if "fsusedspace" in metric_name:
        return max_value < 10000.0
    return False


def metric_entry_is_monotonic_jvm_uptime(metric_entry: Dict[str, Any]) -> bool:
    """Identify monotonic JVM uptime metrics."""
    metric_name = metric_entry_name(metric_entry).lower()
    if "jvm_uptime" not in metric_name:
        return False
    values = metric_entry_values(metric_entry)
    if len(values) <= 1:
        return False
    return all(next_value >= value for value, next_value in zip(values, values[1:]))

def metric_entry_is_near_zero_network_bandwidth(metric_entry: Dict[str, Any]) -> bool:
    """Identify near-zero network bandwidth metrics."""
    metric_name = metric_entry_name(metric_entry).lower()
    if not metric_name.endswith("netbandwidthutil"):
        return False
    values = metric_entry_values(metric_entry)
    return bool(values) and max(abs(value) for value in values) <= 0.001

def metric_entry_is_low_signal_process(metric_entry: Dict[str, Any]) -> bool:
    """Identify low-signal process metrics."""
    metric_name = metric_entry_name(metric_entry).lower()
    if "process_zabbix-zabbix_agentd" in metric_name or "zabbix_agentd_procpp" in metric_name:
        return True
    if "process_process_procppmem" in metric_name:
        return metric_entry_relative_range(metric_entry) <= 0.01
    return False

def metric_entry_is_stable_memory_baseline(metric_entry: Dict[str, Any]) -> bool:
    """Drop stable host memory percentage baselines while keeping free-memory evidence."""
    memory_kind = parse_memory_metric_for_fold(metric_entry)
    if memory_kind not in {"memusedmemperc", "nocachememperc"}:
        return False
    values = metric_entry_values(metric_entry)
    if len(values) <= 1:
        return False
    if max(values) - min(values) > 1.0:
        return False
    if memory_kind == "memusedmemperc":
        return min(values) >= 70.0
    return True

def metric_entry_is_raw_network_counter(metric_entry: Dict[str, Any]) -> bool:
    """Drop raw network counters that do not directly indicate packet loss or latency."""
    network_kind = parse_network_metric_for_fold(metric_entry)
    if network_kind is None:
        container_kind = parse_container_metric_for_fold(metric_entry)
        return container_kind in {"networkrxbytes", "networktxbytes"}
    return (
        network_kind == "totaltcpconnnum"
        or network_kind.endswith("_netpacketsin")
        or network_kind.endswith("_netpacketsout")
    )

def metric_entry_is_low_signal_tomcat(metric_entry: Dict[str, Any]) -> bool:
    """Drop cumulative or normal Tomcat metrics that inflate prompts."""
    tomcat_info = parse_tomcat_metric_for_fold(metric_entry)
    if tomcat_info is None:
        return False
    _tomcat_port, _tomcat_connector, tomcat_kind = tomcat_info
    if tomcat_kind in {"maxtimerequestinfo", "processingtimerequestinfo", "requestcountrequestinfo"}:
        return True
    if tomcat_kind == "errorcountrequestinfo":
        return metric_entry_is_all_zero(metric_entry)
    if tomcat_kind == "currentthreadcountthreadinfo":
        return metric_entry_relative_range(metric_entry) <= 0.01
    return False

def metric_entry_should_keep(metric_entry: Dict[str, Any]) -> bool:
    """Apply AIOps2021 metric filtering rules."""
    if metric_entry["_is_service_kpi"]:
        return not metric_entry_is_constant_100_service_rate_kpi(metric_entry)
    singlecpu_info = parse_singlecpu_metric_entry(metric_entry)
    if singlecpu_info is not None:
        return False
    filesystem_info = parse_filesystem_metric_for_fold(metric_entry)
    if filesystem_info is not None and filesystem_info[1].lower() == "fsusedspace":
        return False
    cpu_basic_kind = parse_cpu_basic_metric_for_fold(metric_entry)
    if cpu_basic_kind == "cpuidleutil":
        return False
    if len(metric_entry.get("values", ())) <= 1 or len(metric_entry.get("value_timestamps", ())) <= 1:
        return False
    if metric_entry_is_stable_normal_filesystem(metric_entry):
        return False
    if metric_entry_is_monotonic_jvm_uptime(metric_entry):
        return False
    if metric_entry_is_near_zero_network_bandwidth(metric_entry):
        return False
    if metric_entry_is_low_signal_process(metric_entry):
        return False
    if metric_entry_is_stable_memory_baseline(metric_entry):
        return False
    if metric_entry_is_raw_network_counter(metric_entry):
        return False
    if metric_entry_is_low_signal_tomcat(metric_entry):
        return False
    if metric_entry_name_matches(metric_entry, STATIC_CONFIG_METRIC_REGEXES):
        return False
    if metric_entry_name_matches(metric_entry, LOW_SIGNAL_METRIC_REGEXES):
        return False
    if metric_entry_is_all_zero(metric_entry) and metric_entry_name_matches(
        metric_entry,
        ZERO_ONLY_LOW_SIGNAL_METRIC_REGEXES,
    ):
        return False
    return True

def parse_singlecpu_metric_entry(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Parse SingleCPU core and kind for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"cpu-(?P<core>\d+)_singlecpu(?P<kind>util|idle)$", metric_name, re.I)
    if not match:
        return None
    return match.group("core"), match.group("kind").lower()


def format_singlecpu_fold_kind(kind: str) -> str:
    """Display SingleCPU folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "idle": "SingleCpuidle",
        "util": "SingleCpuUtil",
    }.get(normalized_kind, clean_text(kind))

# Evidence selection helpers
def collect_span_metric_candidates(
    metric_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_entity: Mapping[str, Sequence[int]],
    service_kpi_rows: Sequence[Dict[str, Any]],
    service_kpi_timestamps: Sequence[int],
    trace_spans: Sequence[Dict[str, Any]],
    service_test_filter: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Collect same-entity metrics around spans and ServiceTest KPI metrics inside spans."""
    service_test_filter = {normalize_entity_name_for_match(item) for item in (service_test_filter or set())}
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
            },
        )
        metric_entry["values"].append(value)
        metric_entry["value_timestamps"].append(timestamp_ms)

    service_kpi_cache: Dict[Tuple[int, int], Sequence[Dict[str, Any]]] = {}
    for span in trace_spans:
        span_entity = normalize_entity_name_for_match(span.get("cmdb_id", ""))
        if not span_entity:
            continue
        span_start_ms = int(span.get("timestamp_ms", 0))
        window_start_ms, window_end_ms = metric_context_window_ms(span_start_ms)

        entity_rows = metric_rows_by_entity.get(span_entity, ())
        entity_timestamps = metric_timestamps_by_entity.get(span_entity, ())
        for row in slice_rows_by_time(entity_rows, entity_timestamps, window_start_ms, window_end_ms):
            append_metric_row(row)

        window_key = (window_start_ms, window_end_ms)
        if window_key not in service_kpi_cache:
            service_kpi_cache[window_key] = slice_rows_by_time(
                service_kpi_rows,
                service_kpi_timestamps,
                window_start_ms,
                window_end_ms,
            )
        for row in service_kpi_cache[window_key]:
            if service_test_filter and row["_entity_match"] not in service_test_filter:
                continue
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
    return [dict(entry) for entry in metric_candidates if metric_entry_should_keep(entry)]

def collect_span_log_candidates(
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    trace_spans: Sequence[Dict[str, Any]],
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

    return sorted(
        selected_logs,
        key=lambda entry: (
            int(entry.get("timestamp_ms", 0)),
            clean_text(entry.get("cmdb_id", "")),
            clean_text(entry.get("log_name", "")),
            clean_text(entry.get("value", "")),
        ),
    )


def extract_log_service_tests(log_rows: Sequence[Dict[str, Any]]) -> Set[str]:
    """Return ServiceTest names explicitly mentioned by selected logs."""
    tests = set()
    for row in log_rows:
        for match in re.finditer(r"ServiceTest\d+", clean_text(row.get("value", "")), re.I):
            tests.add(match.group(0).lower())
    return tests


def format_latency_ms(value: str) -> str:
    latency = float(value)
    return str(int(latency)) if latency.is_integer() else repr(round(latency, 6))


def parse_localhost_access_log(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if clean_text(row.get("log_name", "")).lower() != "localhost_access_log":
        return None
    match = LOCALHOST_ACCESS_LOG_PATTERN.match(clean_text(row.get("value", "")))
    if not match:
        return None
    return {
        "caller": clean_text(match.group("caller")),
        "method": clean_text(match.group("method")),
        "path": clean_text(match.group("path")),
        "status": clean_text(match.group("status")),
        "response_size": clean_text(match.group("response_size")),
        "latency_ms": format_latency_ms(match.group("latency_ms")),
    }


def fold_localhost_access_log_rows(log_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold equivalent access logs while preserving each request latency."""
    folded: List[Dict[str, Any]] = []
    groups: Dict[Tuple[str, str, str, str, str, str, str, str], Dict[str, Any]] = {}

    for row in log_rows:
        parsed = parse_localhost_access_log(row)
        if parsed is None:
            folded.append(dict(row))
            continue

        timestamp_text = format_timestamp(int(row["timestamp_ms"]))
        entity_name = clean_text(row.get("cmdb_id", "")) or "unknown"
        log_name = clean_text(row.get("log_name", ""))
        key = (
            timestamp_text,
            entity_name,
            log_name,
            parsed["caller"],
            parsed["method"],
            parsed["path"],
            parsed["status"],
            parsed["response_size"],
        )
        group = groups.get(key)
        if group is None:
            group = dict(row)
            group["_access_log"] = parsed
            group["_latency_ms_values"] = []
            groups[key] = group
            folded.append(group)
        group["_latency_ms_values"].append(parsed["latency_ms"])

    return folded


def render_log_message(row: Mapping[str, Any]) -> str:
    access_log = row.get("_access_log")
    if not access_log:
        return clean_text(row.get("value", ""))
    latency_values = list(row.get("_latency_ms_values", ()))
    latency_text = "[" + ", ".join(clean_text(value) for value in latency_values) + "]"
    return (
        f"{access_log['caller']} {access_log['method']} {access_log['path']} "
        f"status={access_log['status']} response_size={access_log['response_size']} "
        f"request_count={len(latency_values)} latency_ms={latency_text}"
    )


def format_log_rows(log_rows: Sequence[Dict[str, Any]]) -> str:
    """Render selected logs into a stable multi-line block."""
    if not log_rows:
        return "None"

    lines = []
    for idx, row in enumerate(fold_localhost_access_log_rows(log_rows)):
        row["log_id"] = f"L{idx:02d}"
        timestamp_text = format_timestamp(int(row["timestamp_ms"]), mode="second")
        entity_name = clean_text(row.get("cmdb_id", "")) or "unknown"
        log_name = clean_text(row.get("log_name", ""))
        lines.append(
            f"[{row['log_id']}] timestamp={timestamp_text}, "
            f"{semantic_entity_fields(dataset='aiops2021', entity_name=entity_name)}, "
            f"log_name={log_name}, message={render_log_message(row)}"
        )
    return "\n".join(lines)

# Metric prompt rendering helpers
def parse_memory_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[str]:
    """Parse host memory metrics for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"memory_memory_(?P<kind>memfreemem|memusedmemperc|nocachememperc)$", metric_name, re.I)
    if not match:
        return None
    return match.group("kind").lower()


def format_memory_fold_kind(kind: str) -> str:
    """Display memory folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "memfreemem": "MEMFreeMem",
        "memusedmemperc": "MEMUsedMemPerc",
        "nocachememperc": "NoCacheMemPerc",
    }.get(normalized_kind, clean_text(kind))


def parse_network_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[str]:
    """Parse network metrics for folding."""
    metric_name = metric_entry_name(metric_entry)
    network_match = re.search(r"network_network_(?P<kind>totaltcpconnnum|tcp-[a-z0-9-]+)$", metric_name, re.I)
    if network_match:
        return network_match.group("kind").lower()
    iface_match = re.search(r"network_(?P<iface>[^_]+)_(?P<kind>netbandwidthutil|netkbtotalpersec|netpacketsin|netpacketsout)$", metric_name, re.I)
    if iface_match:
        return (iface_match.group("iface") + "_" + iface_match.group("kind")).lower()
    return None


def format_network_fold_kind(kind: str) -> str:
    """Display network folded kind names."""
    normalized_kind = clean_text(kind).lower()
    if normalized_kind == "totaltcpconnnum":
        return "TotalTcpConnNum"
    if normalized_kind.startswith("tcp-"):
        return normalized_kind.upper()
    if "_" not in normalized_kind:
        return clean_text(kind)
    iface, metric_kind = normalized_kind.split("_", 1)
    display_kind = {
        "netbandwidthutil": "NETBandwidthUtil",
        "netkbtotalpersec": "NETKBTotalPerSec",
        "netpacketsin": "NETPacketsIn",
        "netpacketsout": "NETPacketsOut",
    }.get(metric_kind, clean_text(metric_kind))
    return iface + "_" + display_kind


def parse_tomcat_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """Parse Tomcat port, connector, and kind for folding."""
    metric_name = metric_entry_name(metric_entry).replace(chr(39), "")
    match = re.search(r"^tomcat-(?P<section>requests|threads)_(?P<port>\d+)[_-](?P<connector>[^_]+)_(?P<kind>.+)$", metric_name, re.I)
    if not match:
        return None
    kind = clean_text(match.group("kind")).lower()
    supported_kinds = {
        "errorcountrequestinfo",
        "maxtimerequestinfo",
        "processingtimerequestinfo",
        "requestcountrequestinfo",
        "currentthreadcountthreadinfo",
        "currentthreadsbusythreadinfo",
    }

    if kind not in supported_kinds:
        return None
    connector = clean_text(match.group("connector")).replace(" ", "")
    return match.group("port"), connector, kind


def format_tomcat_fold_kind(kind: str) -> str:
    """Display Tomcat folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "errorcountrequestinfo": "RequestErrorCount",
        "maxtimerequestinfo": "RequestMaxTime",
        "processingtimerequestinfo": "RequestProcessingTime",
        "requestcountrequestinfo": "RequestCount",
        "currentthreadcountthreadinfo": "CurrentThreadCount",
        "currentthreadsbusythreadinfo": "CurrentThreadsBusy",
    }.get(normalized_kind, clean_text(kind))

def parse_jvm_port_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Parse JVM port metrics for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"^jvm-[^_]+_(?P<port>\d+)_jvm_(?P<kind>.+)$", metric_name, re.I)
    if not match:
        return None
    kind = clean_text(match.group("kind")).lower()
    supported_kinds = {
        "memory_heapmemoryusage",
        "memory_heapmemoryused",
        "jvm_cpuload",
        "threadcount_threads",
    }

    if kind not in supported_kinds:
        return None
    return match.group("port"), kind


def format_jvm_port_fold_kind(kind: str) -> str:
    """Display JVM folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "memory_heapmemoryusage": "HeapMemoryUsage",
        "memory_heapmemoryused": "HeapMemoryUsed",
        "jvm_cpuload": "JVM_CPULoad",
        "threadcount_threads": "ThreadCount_Threads",
    }.get(normalized_kind, clean_text(kind))

def parse_cpu_basic_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[str]:
    """Parse host CPU metrics for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"cpu_cpu_(?P<kind>cpucpuutil|cpuload|cpusystime|cpuusertime|cpuwio|cpuidleutil)$", metric_name, re.I)
    if not match:
        return None
    return match.group("kind").lower()


def format_cpu_basic_fold_kind(kind: str) -> str:
    """Display CPU folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "cpucpuutil": "CPUCpuUtil",
        "cpuload": "CPULoad",
        "cpusystime": "CPUSysTime",
        "cpuusertime": "CPUUserTime",
        "cpuwio": "CPUWio",
        "cpuidleutil": "CPUidleutil",
    }.get(normalized_kind, clean_text(kind))

def parse_filesystem_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Parse filesystem mount and kind for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"filesystem_(?P<mount>.+?)_(?P<kind>fsavailablespace|fsusedspace|fsinodeusedpercent)$", metric_name, re.I)
    if not match:
        return None
    mount = match.group("mount")
    if mount == "-":
        mount_label = "/"
    elif mount.startswith("-"):
        mount_label = "/" + mount[1:].replace("-", "/")
    else:
        mount_label = mount
    return mount_label, match.group("kind")


def parse_localdisk_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Parse local disk device and kind for folding."""
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"localdisk-(?P<disk>[a-z0-9]+)_(?P<kind>dsk[a-z0-9]+)$", metric_name, re.I)
    if not match:
        return None
    return match.group("disk").lower(), match.group("kind").lower()


def format_localdisk_fold_kind(kind: str) -> str:
    """Display local disk folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "dskavgserv": "DSKAvgServ",
        "dskbps": "DSKBps",
        "dskpercentbusy": "DSKPercentBusy",
        "dskread": "DSKRead",
        "dskreadwrite": "DSKReadWrite",
        "dskrtps": "DSKRTps",
        "dsktps": "DSKTps",
        "dskwrite": "DSKWrite",
        "dskwtps": "DSKWTps",
    }.get(normalized_kind, clean_text(kind))

def parse_container_metric_for_fold(metric_entry: Dict[str, Any]) -> Optional[str]:
    metric_name = metric_entry_name(metric_entry)
    match = re.search(r"^container-.+_(?P<kind>cpupercent|mempercent|memusage|networkrxbytes|networktxbytes)$", metric_name, re.I)
    if not match:
        return None
    return match.group("kind").lower()


def format_container_fold_kind(kind: str) -> str:
    normalized_kind = clean_text(kind).lower()
    return {
        "cpupercent": "CpuPercent",
        "mempercent": "MemPercent",
        "memusage": "MemUsage",
        "networkrxbytes": "NetworkRxBytes",
        "networktxbytes": "NetworkTxBytes",
    }.get(normalized_kind, clean_text(kind))

def format_filesystem_fold_kind(kind: str) -> str:
    """Display filesystem folded kind names."""
    normalized_kind = clean_text(kind).lower()
    return {
        "fsavailablespace": "FSAvailableSpace",
        "fsusedspace": "FSUsedSpace",
        "fsinodeusedpercent": "FSInodeUsedPercent",
    }.get(normalized_kind, clean_text(kind))


def build_folded_metric_prompt_lines(
    selected_metrics: Sequence[Dict[str, Any]],
) -> List[str]:
    """Render metric evidence lines with AIOps2021-specific folding."""
    service_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    jvm_port_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    memory_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    network_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    tomcat_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    cpu_basic_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    filesystem_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    localdisk_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    singlecpu_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    container_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def fold_value(entry: Dict[str, Any]) -> str:
        value_prompt = clean_text(entry.get("value_prompt", "<ts><ts/>"))
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id and value_prompt.startswith(f"{metric_id}="):
            return value_prompt[len(metric_id) + 1 :]
        return value_prompt

    def folded_timestamps(entries: Sequence[Dict[str, Any]]) -> str:
        parts = [
            compact_timestamp_list(entry.get("value_timestamps", []))
            for entry in entries
        ]
        if not parts:
            return "[]"
        if all(part == parts[0] for part in parts):
            return parts[0]
        return "{" + "; ".join(parts) + "}"

    def have_shared_timestamps(entries: Sequence[Dict[str, Any]]) -> bool:
        parts = [
            compact_timestamp_list(entry.get("value_timestamps", []))
            for entry in entries
        ]
        return bool(parts) and all(part == parts[0] for part in parts)

    def folded_values(entries: Sequence[Dict[str, Any]], member_names: Sequence[str]) -> str:
        timestamp_parts = [
            compact_timestamp_list(entry.get("value_timestamps", []))
            for entry in entries
        ]
        shared_timestamps = bool(timestamp_parts) and all(part == timestamp_parts[0] for part in timestamp_parts)

        values = []
        for entry, member_name, timestamp_text in zip(entries, member_names, timestamp_parts):
            metric_id = clean_text(entry.get("metric_id", ""))
            prefix = f"{metric_id} {member_name}" if metric_id else member_name
            if not shared_timestamps:
                prefix = f"{prefix} timestamps={timestamp_text}"
            values.append(f"{prefix}: {fold_value(entry)}")
        return "{" + ", ".join(values) + "}"

    def append_folded_metric_line(
        group: Sequence[Dict[str, Any]],
        entity_name: str,
        metric_name_text: str,
        member_names: Sequence[str],
    ) -> None:
        ids = ", ".join(clean_text(item.get("metric_id", "")) for item in group)
        values = folded_values(group, member_names)
        if have_shared_timestamps(group):
            timestamps = folded_timestamps(group)
            lines.append(f"[{ids}] {metric_entity_fields(group[0], dataset='aiops2021', display_entity_name=entity_name)}, metric_name={metric_name_text}, timestamps={timestamps}, values={values}")
        else:
            lines.append(f"[{ids}] {metric_entity_fields(group[0], dataset='aiops2021', display_entity_name=entity_name)}, metric_name={metric_name_text}, values={values}")

    def service_sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
        service_name = clean_text(item.get("entity_name", ""))
        match = re.search(r"\d+$", service_name)
        return (int(match.group()) if match else 10 ** 9, service_name)

    for entry in selected_metrics:
        entity_name = clean_text(entry.get("entity_name", "")) or "unknown"
        metric_name = metric_entry_name(entry).lower()
        memory_kind = parse_memory_metric_for_fold(entry)
        if memory_kind is not None:
            memory_groups[entity_name].append(entry)
        network_kind = parse_network_metric_for_fold(entry)
        if network_kind is not None:
            network_groups[entity_name].append(entry)
        tomcat_info = parse_tomcat_metric_for_fold(entry)
        if tomcat_info is not None:
            tomcat_port, tomcat_connector, _ = tomcat_info
            tomcat_groups[(entity_name, tomcat_port, tomcat_connector)].append(entry)
        jvm_port_info = parse_jvm_port_metric_for_fold(entry)
        if jvm_port_info is not None:
            jvm_port, _ = jvm_port_info
            jvm_port_groups[(entity_name, jvm_port)].append(entry)
        cpu_basic_kind = parse_cpu_basic_metric_for_fold(entry)
        if cpu_basic_kind is not None:
            cpu_basic_groups[entity_name].append(entry)
        if metric_name in SERVICE_KPI_METRIC_NAMES and entity_name.lower().startswith("servicetest"):
            service_groups[metric_name].append(entry)
            continue
        filesystem_info = parse_filesystem_metric_for_fold(entry)
        if filesystem_info is not None:
            mount_label, _ = filesystem_info
            filesystem_groups[(entity_name, mount_label)].append(entry)
        localdisk_info = parse_localdisk_metric_for_fold(entry)
        if localdisk_info is not None:
            localdisk_groups[entity_name].append(entry)
        container_kind = parse_container_metric_for_fold(entry)
        if container_kind is not None:
            container_groups[entity_name].append(entry)
        singlecpu_info = parse_singlecpu_metric_entry(entry)
        if singlecpu_info is not None:
            _, singlecpu_kind = singlecpu_info
            singlecpu_groups[(entity_name, singlecpu_kind)].append(entry)

    used_ids: Set[str] = set()
    lines: List[str] = []

    for entry in selected_metrics:
        metric_id = clean_text(entry.get("metric_id", ""))
        if metric_id in used_ids:
            continue

        entity_name = clean_text(entry.get("entity_name", "")) or "unknown"
        memory_kind = parse_memory_metric_for_fold(entry)
        if memory_kind is not None:
            group = memory_groups.get(entity_name, [])
            if len(group) > 1:
                order = {"memfreemem": 0, "memusedmemperc": 1, "nocachememperc": 2}
                group = sorted(group, key=lambda item: (order.get(parse_memory_metric_for_fold(item), 99), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    kind_names.append(format_memory_fold_kind(parse_memory_metric_for_fold(item)))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"OSLinux-MEMORY({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        network_kind = parse_network_metric_for_fold(entry)
        if network_kind is not None:
            group = network_groups.get(entity_name, [])
            if len(group) > 1:
                order = {"totaltcpconnnum": 0, "tcp-close-wait": 1, "ens160_netbandwidthutil": 2, "ens160_netkbtotalpersec": 3, "ens160_netpacketsin": 4, "ens160_netpacketsout": 5}
                group = sorted(group, key=lambda item: (order.get(parse_network_metric_for_fold(item), 99), parse_network_metric_for_fold(item), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    kind_names.append(format_network_fold_kind(parse_network_metric_for_fold(item)))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"OSLinux-NETWORK({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        tomcat_info = parse_tomcat_metric_for_fold(entry)
        if tomcat_info is not None:
            tomcat_port, tomcat_connector, _ = tomcat_info
            group = tomcat_groups.get((entity_name, tomcat_port, tomcat_connector), [])
            if len(group) > 1:
                order = {"errorcountrequestinfo": 0, "maxtimerequestinfo": 1, "processingtimerequestinfo": 2, "requestcountrequestinfo": 3, "currentthreadcountthreadinfo": 4, "currentthreadsbusythreadinfo": 5}
                group = sorted(group, key=lambda item: (order.get(parse_tomcat_metric_for_fold(item)[2], 99), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    _, _, tomcat_kind = parse_tomcat_metric_for_fold(item)
                    kind_names.append(format_tomcat_fold_kind(tomcat_kind))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"Tomcat_{tomcat_port}_{tomcat_connector}({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        jvm_port_info = parse_jvm_port_metric_for_fold(entry)
        if jvm_port_info is not None:
            jvm_port, _ = jvm_port_info
            group = jvm_port_groups.get((entity_name, jvm_port), [])
            if len(group) > 1:
                order = {"memory_heapmemoryusage": 0, "memory_heapmemoryused": 1, "jvm_cpuload": 2, "threadcount_threads": 3}
                group = sorted(group, key=lambda item: (order.get(parse_jvm_port_metric_for_fold(item)[1], 99), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    _, jvm_kind = parse_jvm_port_metric_for_fold(item)
                    kind_names.append(format_jvm_port_fold_kind(jvm_kind))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"JVM_{jvm_port}({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        cpu_basic_kind = parse_cpu_basic_metric_for_fold(entry)
        if cpu_basic_kind is not None:
            group = cpu_basic_groups.get(entity_name, [])
            if len(group) > 1:
                order = {"cpucpuutil": 0, "cpuload": 1, "cpusystime": 2, "cpuusertime": 3, "cpuwio": 4, "cpuidleutil": 5}
                group = sorted(group, key=lambda item: (order.get(parse_cpu_basic_metric_for_fold(item), 99), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    kind_names.append(format_cpu_basic_fold_kind(parse_cpu_basic_metric_for_fold(item)))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"OSLinux-CPU_CPU({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        metric_name = metric_entry_name(entry).lower()
        if metric_name in SERVICE_KPI_METRIC_NAMES and metric_name in service_groups:
            group = service_groups[metric_name]
            if len(group) > 1:
                group = sorted(group, key=service_sort_key)
                service_names = ", ".join(clean_text(item.get("entity_name", "")) for item in group)
                service_metric_name = {"rr": "RequestRate", "sr": "RequestSuccessRate", "cnt": "RequestCount", "mrt": "MeanResponseTime"}.get(metric_name, format_metric_name_for_prompt(metric_name))
                service_entity = "ServiceTest"
                append_folded_metric_line(group, service_entity, f"{service_metric_name}({service_names})", [clean_text(item.get("entity_name", "")) for item in group])
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue

        filesystem_info = parse_filesystem_metric_for_fold(entry)
        if filesystem_info is not None:
            mount_label, _ = filesystem_info
            group = filesystem_groups.get((entity_name, mount_label), [])
            if len(group) > 1:
                order = {"fsavailablespace": 0, "fsusedspace": 1, "fsinodeusedpercent": 2}
                group = sorted(group, key=lambda item: order.get(parse_filesystem_metric_for_fold(item)[1].lower(), 99))
                names = []
                for item in group:
                    _, kind = parse_filesystem_metric_for_fold(item)
                    names.append(format_filesystem_fold_kind(kind))
                append_folded_metric_line(group, entity_name, f"OSLinux-OSLinux_FILESYSTEM_{mount_label}({', '.join(names)})", names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue

        localdisk_info = parse_localdisk_metric_for_fold(entry)
        if localdisk_info is not None:
            group = localdisk_groups.get(entity_name, [])
            if len(group) > 1:
                kind_order = {
                    "dskavgserv": 0,
                    "dskpercentbusy": 1,
                    "dskread": 2,
                    "dskreadwrite": 3,
                    "dsktps": 4,
                    "dskrtps": 5,
                    "dskwtps": 6,
                    "dskwrite": 7,
                    "dskbps": 8,
                }
                group = sorted(
                    group,
                    key=lambda item: (
                        kind_order.get(parse_localdisk_metric_for_fold(item)[1], 99),
                        parse_localdisk_metric_for_fold(item)[0],
                        clean_text(item.get("metric_id", "")),
                    ),
                )
                kind_to_disks: Dict[str, List[str]] = defaultdict(list)
                for item in group:
                    disk_label, localdisk_kind = parse_localdisk_metric_for_fold(item)
                    kind_to_disks[localdisk_kind].append(disk_label)
                kind_text_parts = []
                for localdisk_kind in sorted(kind_to_disks, key=lambda kind: kind_order.get(kind, 99)):
                    kind_name = format_localdisk_fold_kind(localdisk_kind)
                    disk_text = ",".join(kind_to_disks[localdisk_kind])
                    kind_text_parts.append(f"{kind_name}({disk_text})")
                kind_text = ", ".join(kind_text_parts)
                member_names = []
                for item in group:
                    disk_label, localdisk_kind = parse_localdisk_metric_for_fold(item)
                    member_names.append(f"{format_localdisk_fold_kind(localdisk_kind)}({disk_label})")
                append_folded_metric_line(group, entity_name, f"OSLinux-OSLinux_LOCALDISK({kind_text})", member_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        container_kind = parse_container_metric_for_fold(entry)
        if container_kind is not None:
            group = container_groups.get(entity_name, [])
            if len(group) > 1:
                order = {"cpupercent": 0, "mempercent": 1, "memusage": 2, "networkrxbytes": 3, "networktxbytes": 4}
                group = sorted(group, key=lambda item: (order.get(parse_container_metric_for_fold(item), 99), clean_text(item.get("metric_id", ""))))
                kind_names = []
                for item in group:
                    kind_names.append(format_container_fold_kind(parse_container_metric_for_fold(item)))
                kind_names_text = ", ".join(kind_names)
                append_folded_metric_line(group, entity_name, f"Container({kind_names_text})", kind_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        singlecpu_info = parse_singlecpu_metric_entry(entry)
        if singlecpu_info is not None:
            _, singlecpu_kind = singlecpu_info
            group = singlecpu_groups.get((entity_name, singlecpu_kind), [])
            if len(group) > 1:
                group = sorted(group, key=lambda item: (int(parse_singlecpu_metric_entry(item)[0]), clean_text(item.get("metric_id", ""))))
                core_names = []
                for item in group:
                    core_id, _ = parse_singlecpu_metric_entry(item)
                    core_names.append(f"CPU-{core_id}")
                kind_name = format_singlecpu_fold_kind(singlecpu_kind)
                core_text = ", ".join(core_names)
                append_folded_metric_line(group, entity_name, f"OSLinux-CPU_{kind_name}({core_text})", core_names)
                used_ids.update(clean_text(item.get("metric_id", "")) for item in group)
                continue
        metric_timestamps = folded_timestamps([entry])
        metric_name_text = format_metric_name_for_prompt(entry.get("metric_name", ""))
        value_prompt = clean_text(entry.get("value_prompt", "<ts><ts/>"))
        lines.append(f"[{metric_id}] timestamp={metric_timestamps}, {metric_entity_fields(entry, dataset='aiops2021', display_entity_name=entity_name)}, metric_name={metric_name_text}, values={value_prompt}")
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

    metric_prompt_parts = build_folded_metric_prompt_lines(selected_metrics)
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
                    str(int(record["st_ms"])),
                    str(int(record["ed_ms"])),
                )
            )
        )
    return sorted(set(case_keys))


# Main pipeline
def context_evidence_shard_path(
    record: Dict[str, Any],
    date_text: str,
    base_dir: Path,
    dataset_tag: str,
    shard_hours: int,
) -> Path:
    """Route one record to a date/hour JSONL shard."""
    window_start = clean_text(record["window_start"])
    hour = int(window_start[11:13])
    shard_start = (hour // shard_hours) * shard_hours
    shard_end = shard_start + shard_hours - 1
    filename = f"{dataset_tag}_trace_evidence_{date_text}_{shard_start:02d}-{shard_end:02d}.jsonl"
    return base_dir / date_text / filename


def build_trace_sample(
    trace_request: Dict[str, Any],
    metric_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    metric_timestamps_by_entity: Mapping[str, Sequence[int]],
    service_kpi_rows: Sequence[Dict[str, Any]],
    service_kpi_timestamps: Sequence[int],
    log_rows_by_entity: Mapping[str, Sequence[Dict[str, Any]]],
    log_timestamps_by_entity: Mapping[str, Sequence[int]],
    date_records: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Collect one complete request trace plus its same-service metrics/logs."""
    window_start_ms = int(trace_request["window_start_ms"])
    window_end_ms = int(trace_request["window_end_ms"])
    trace_services = list(trace_request.get("trace_services", ()))
    trace_spans = list(trace_request.get("trace_spans", ()))
    window_records = get_trace_window_records(
        date_records,
        window_start_ms,
        window_end_ms,
        trace_services,
    )
    log_candidates = collect_span_log_candidates(
        log_rows_by_entity,
        log_timestamps_by_entity,
        trace_spans,
    )
    metric_candidates = collect_span_metric_candidates(
        metric_rows_by_entity,
        metric_timestamps_by_entity,
        service_kpi_rows,
        service_kpi_timestamps,
        trace_spans,
        extract_log_service_tests(log_candidates),
    )
    if not metric_candidates or not log_candidates:
        return None

    sample = {
        "trace_id": trace_request["trace_id"],
        "trace_services": trace_services,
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


def build_label_payload(
    window_records: Sequence[Dict[str, Any]],
    window_start_ms: int,
    window_end_ms: int,
) -> Dict[str, Any]:
    """Build the fixed label saved with context evidence."""
    if not window_records:
        return {
            "has_anomaly": False,
            "affected_service": None,
            "anomaly_type": None,
            "failure_type": None,
            "anomaly_start": None,
            "anomaly_end": None,
        }

    affected_service = ", ".join(sorted({clean_text(record["entity_id"]) for record in window_records}))
    anomaly_type = ", ".join(sorted({clean_text(record["anomaly_type"]) for record in window_records}))
    failure_type = ", ".join(sorted({clean_text(record.get("failure_type")) for record in window_records if record.get("failure_type")}))
    starts = [max(record["st_ms"], window_start_ms) for record in window_records]
    ends = [min(record["ed_ms"], window_end_ms) for record in window_records]
    return {
        "has_anomaly": True,
        "affected_service": affected_service or None,
        "anomaly_type": anomaly_type or None,
        "failure_type": failure_type or None,
        "anomaly_start": format_timestamp(min(starts)),
        "anomaly_end": format_timestamp(max(ends)),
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
        build_metric_prompt_and_timeseries(selected_metrics, encoding_method)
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
            dataset="aiops2021",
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
    skip_trace_ids: Optional[Set[str]] = None,
) -> Iterator[Dict[str, Any]]:
    """Build context records for one date, optionally restricted to selected traces."""
    date_dir = Path(date_dir)
    skip_trace_ids = skip_trace_ids or set()
    eligible_trace_requests = []
    for trace_request in collect_date_trace_requests(date_dir):
        trace_id = clean_text(trace_request.get("trace_id", ""))
        if trace_id in skip_trace_ids:
            continue
        has_anomaly = trace_request_has_anomaly(trace_request, date_records)
        if (
            filter_metric_context_contaminated_negatives
            and not has_anomaly
            and trace_metric_context_has_anomaly(trace_request, date_records)
        ):
            continue
        trace_request["trace_topology_signature"] = build_trace_topology_signature(trace_request)
        trace_request["trace_topology_name"] = build_trace_topology_name(trace_request)
        eligible_trace_requests.append(trace_request)

    if not eligible_trace_requests:
        return

    metric_rows, log_rows = collect_date_metric_log_rows(date_dir)
    metric_rows_by_entity, metric_timestamps_by_entity, service_kpi_rows, service_kpi_timestamps = build_metric_row_indexes(metric_rows)
    log_rows_by_entity, log_timestamps_by_entity = build_log_row_indexes(log_rows)
    for trace_request in eligible_trace_requests:
        sample = build_trace_sample(
            trace_request=trace_request,
            metric_rows_by_entity=metric_rows_by_entity,
            metric_timestamps_by_entity=metric_timestamps_by_entity,
            service_kpi_rows=service_kpi_rows,
            service_kpi_timestamps=service_kpi_timestamps,
            log_rows_by_entity=log_rows_by_entity,
            log_timestamps_by_entity=log_timestamps_by_entity,
            date_records=date_records,
        )
        if sample is not None:
            yield build_context_evidence_record(sample, encoding_method)


def process_date_dir(
    date_dir: Union[str, Path],
    date_records: Sequence[Dict[str, Any]],
    context_evidence_dir: Union[str, Path],
    dataset_tag: str,
    shard_hours: int,
    flush_every: int,
    encoding_method: str,
    filter_metric_context_contaminated_negatives: bool,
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
            base_dir=context_evidence_dir,
            dataset_tag=dataset_tag,
            shard_hours=shard_hours,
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
            skip_trace_ids=existing_trace_ids,
        ):
            write_record(record)
    finally:
        for file_handle in file_handles.values():
            file_handle.flush()
            file_handle.close()

    # Commit one clean date snapshot so traces removed by current extraction
    # rules cannot survive in older final shards.
    for final_path in sorted(output_dir.glob("*.jsonl")):
        final_path.unlink()
    for temp_path in sorted(temp_paths):
        if temp_path.exists():
            os.replace(temp_path, temp_path.with_suffix(""))
    return date_dir.name, write_count
