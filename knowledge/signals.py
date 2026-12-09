"""Evidence-graph signals: one extractor per registered signal.

Every signal is a pure function of one context-evidence record and returns a
``SignalResult`` with the scalar the signature keeps, the evidence IDs it points at
and a one-line digest rendering. Signals are individually switchable through
``eg.signals_enabled`` in the profile, which is what makes the L0.4 ablation
possible without re-generating anything.

Deviation convention (``eg.deviation_baseline``) matches
``scripts/analysis/diagnose_self_disc_eval.py``: the window's own minute is compared
against the median / population stdev of the *preceding* points
(``peak_zscore`` / ``peak_relative_change``). ``prev3`` restricts the baseline to
the 3 preceding points instead of all of them; that choice is recorded in the
signal report because the two give different AUCs and must never be mixed.

P0 deliberately has no full call graph, no path search/propagation and no edge
error signal. See docs/library.md for the boundary.
"""

from __future__ import annotations

import pathlib
import re
import statistics
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TIMESERIES_PLACEHOLDER = "<ts><ts/>"

# --- metric series parsing ------------------------------------------------- #
# Grouped rows carry ``timestamps=<date>[..]``; single rows carry ``timestamp=<date>[..]``.
# Both spellings occur, so the plural ``s`` is optional. Missing it leaves single-series
# rows without a time axis, which then makes the window minute unresolvable.
METRIC_LINE_TS = re.compile(r"timestamps?=([\d-]+)\[([^\]]+)\]")
METRIC_ENTITY = re.compile(r"(?:pod_name|node_name|service_name)=([^,\s]+)")
METRIC_NAMED_SERIES = re.compile(r"(M\d+)\s+([^:]+?)\s*:\s*(<ts><ts/>|\[[^\]]*\])")
# Two value layouts occur in the shipped evidence and both must be handled:
#   grouped  [M00,M01] pod_name=..., metric_name=IstioTraffic(a, b), values={M00 a: <ts><ts/>; M01 b: <ts><ts/>}
#   single   [M24] timestamp=..., node_name=node-5, metric_name=system.disk.pct_usage, values=<ts><ts/>
# Only parsing the grouped form silently drops every single-series row (container CPU,
# system.load, disk utilisation...) and, because the placeholder cursor then advances by
# less than the row consumed, misaligns every following series.
METRIC_SINGLE_ID = re.compile(r"^\[(M\d+)\]")
METRIC_SINGLE_NAME = re.compile(r"metric_name=([^,]+)")
METRIC_VALUES_GROUPED = re.compile(r"values=\{(.*)\}\s*$")
METRIC_VALUES_SINGLE = re.compile(r"values=(<ts><ts/>|\[[^\]]*\])\s*$")

SPAN_LINE = re.compile(
    r"\[(T\d+)\]\s+start_time=(?P<start>[^,]+),\s+span_id=(?P<span>[^,]+),\s+"
    r"parent_id=(?P<parent>[^,]+),\s+pod_name=(?P<pod>[^,]+),\s+"
    r"operation=(?P<op>[^,]*),\s+type=(?P<type>[^,]*),\s+"
    r"status_code=(?P<status>[^,]+),\s+duration_ms=(?P<dur>[\d.]+)"
)
LOG_LINE = re.compile(r"\[(L\d+)\]\s+timestamp=(?P<ts>[^,]+),\s+pod_name=(?P<pod>[^,]+)")
LOG_SEVERITY = re.compile(r"severity=([A-Z]+)")
ERROR_SEVERITIES = ("WARN", "WARNING", "ERROR", "FATAL", "CRIT", "CRITICAL")
ERROR_KEYWORDS = ("exception", "timeout", "refused", "oom", "out of memory", "io error", "error")
# A span is healthy when its status_code is one of these; anything else is an error.
HEALTHY_SPAN_STATUS = ("0", "OK", "OK", "200", "UNSET", "")

# Metric families. One regex list per family; a series belongs to a family when its
# name matches. These are the aiops2022 names actually present in the shipped
# evidence (see docs/data.md) plus the common JVM/system spellings.
CPU_PATTERNS = (r"^pct_usage$", r"container_cpu_usage", r"^system\.load\.1$",
                r"SystemLoadAverage", r"cpu_usage")
MEM_PATTERNS = (r"^usage_MB$", r"^working_set_MB$", r"^max_usage_MB$", r"^system\.mem",
                r"Memory", r"BufferPool", r"FreePhysicalMemorySize", r"heap")
DISK_PATTERNS = (r"^util$", r"^await$", r"^w_await$", r"^avg_q_sz$", r"^iowait$",
                 r"system\.disk", r"disk_io")
LATENCY_PATTERNS = (r"^Mean response time$", r"request_duration_milliseconds",
                    r"^latency", r"Latency")
EDGE_LATENCY_PATTERNS = (r"request_duration_milliseconds",)


@dataclass
class MetricSeries:
    """One metric series inside a context-evidence record."""

    metric_id: str
    name: str
    entity: str
    values: List[float]
    timestamps: List[str]
    source_key: str  # "pod_name=..." or ""

    @property
    def is_edge(self) -> bool:
        """Istio rows name a source/destination pair, i.e. a flattened edge."""
        return bool(self.source_key and "." in self.source_key and
                    ("source" in self.source_key or "destination" in self.source_key))

    def edge_id(self) -> str:
        """``caller->callee`` for an istio row.

        Rows are named ``<owner>.<source|destination>.<namespace>.<service>``, so the
        owner is one end and the trailing service name is the other. The namespace
        segment is skipped; it is ``unknown`` for most of the shipped rows.
        """
        parts = self.source_key.split(".")
        if len(parts) < 3 or parts[1] not in ("source", "destination"):
            return self.source_key
        owner = parts[0]
        peer = parts[3] if len(parts) > 3 else parts[2]
        if parts[1] == "source":
            return f"{owner}->{peer}"
        return f"{peer}->{owner}"


@dataclass
class Span:
    label: str          # the row label the prompt shows, e.g. "T07"
    span_id: str        # the raw hex id from the trace line, not citable
    parent_id: str
    pod: str
    operation: str
    type: str
    status: str
    duration_ms: float
    start: str


@dataclass
class SignalResult:
    """What one signal contributes to the signature and the digest."""

    name: str
    value: float = 0.0
    extras: Dict[str, float] = field(default_factory=dict)
    entity: str = ""
    metric_name: str = ""
    evidence_ids: Tuple[str, ...] = ()
    digest_line: str = ""
    present: bool = False


SignalFn = Callable[[Mapping[str, Any], "EgConfig"], SignalResult]

REGISTRY: Dict[str, SignalFn] = {}


def register(name: str) -> Callable[[SignalFn], SignalFn]:
    def decorator(fn: SignalFn) -> SignalFn:
        REGISTRY[name] = fn
        return fn

    return decorator


@dataclass
class EgConfig:
    """Deviating-signal configuration taken from the profile."""

    signals_enabled: Sequence[str]
    deviation_baseline: str = "prev_all"      # prev_all | prev3
    digest_max_lines: int = 6
    digest_max_deviations: int = 3
    weak_auc_margin_abs: float = 0.10
    digest_version: str = "digest-lite-2b"

    def baseline_slice(
        self, values: Sequence[float], index: int
    ) -> Sequence[float]:
        """The baseline points preceding the window's own minute."""
        if index <= 0 or index >= len(values):
            return ()
        if self.deviation_baseline == "prev3":
            return values[max(0, index - 3):index]
        return values[:index]


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #


def split_metric_lines(text: str) -> List[str]:
    return [line for line in (text or "").split("\n") if line.strip()]


def resolve_series(
    raw: str, timeseries: Sequence[Sequence[float]], cursor: List[int]
) -> List[float]:
    """One series' values, consuming one placeholder when the row stores a slot."""
    if raw == TIMESERIES_PLACEHOLDER:
        index = cursor[0]
        if index >= len(timeseries):
            return []
        cursor[0] = index + 1
        return [float(value) for value in timeseries[index]]
    return [float(value) for value in raw.strip("[]").split(",") if value.strip()]


def fill_series_values(
    line: str, timeseries: Sequence[Sequence[float]], cursor: List[int]
) -> Dict[str, List[float]]:
    """Resolve every series of one metric line, both value layouts included.

    Placeholders are consumed in document order, which is the order the renderer used
    to emit them, so the cursor has to advance for single-series rows too.
    """
    resolved: Dict[str, List[float]] = {}
    grouped = METRIC_VALUES_GROUPED.search(line)
    if grouped:
        for match in METRIC_NAMED_SERIES.finditer(grouped.group(1)):
            resolved[match.group(1)] = resolve_series(match.group(3), timeseries, cursor)
        return resolved
    single_id = METRIC_SINGLE_ID.match(line)
    single_values = METRIC_VALUES_SINGLE.search(line)
    if single_id and single_values:
        resolved[single_id.group(1)] = resolve_series(
            single_values.group(1), timeseries, cursor
        )
    return resolved


def parse_metric_series(record: Mapping[str, Any]) -> List[MetricSeries]:
    """Every metric series of one record, with values resolved."""
    timeseries = record.get("timeseries") or []
    cursor = [0]
    series: List[MetricSeries] = []
    for line in split_metric_lines(record.get("metrics") or ""):
        ts_match = METRIC_LINE_TS.search(line)
        timestamps = (
            [token.strip() for token in ts_match.group(2).split(",")]
            if ts_match
            else []
        )
        date = ts_match.group(1) if ts_match else ""
        entity_match = METRIC_ENTITY.search(line)
        entity = entity_match.group(1) if entity_match else ""
        values_by_id = fill_series_values(line, timeseries, cursor)
        for metric_id, name in _series_names(line):
            values = values_by_id.get(metric_id)
            if not values or len(values) < 3:
                continue
            series.append(
                MetricSeries(
                    metric_id=metric_id,
                    name=name,
                    entity=entity,
                    values=values,
                    timestamps=_stamp_timestamps(timestamps, date, len(values)),
                    source_key=entity,
                )
            )
    return series


def _series_names(line: str) -> List[Tuple[str, str]]:
    """``(metric_id, metric_name)`` pairs declared on one line, in document order."""
    grouped = METRIC_VALUES_GROUPED.search(line)
    if grouped:
        return [
            (match.group(1), match.group(2).strip())
            for match in METRIC_NAMED_SERIES.finditer(grouped.group(1))
        ]
    single_id = METRIC_SINGLE_ID.match(line)
    single_name = METRIC_SINGLE_NAME.search(line)
    if single_id and single_name:
        return [(single_id.group(1), single_name.group(1).strip())]
    return []


def _stamp_timestamps(tokens: Sequence[str], date: str, count: int) -> List[str]:
    if tokens and len(tokens) == count:
        return [f"{date}T{token}" for token in tokens]
    return [f"{date}#{index}" for index in range(count)]


def parse_spans(record: Mapping[str, Any]) -> List[Span]:
    spans: List[Span] = []
    for match in SPAN_LINE.finditer(record.get("traces") or ""):
        try:
            duration = float(match.group("dur"))
        except (TypeError, ValueError):
            continue
        spans.append(
            Span(
                label=match.group(1),
                span_id=match.group("span"),
                parent_id=match.group("parent"),
                pod=match.group("pod"),
                operation=match.group("op"),
                type=match.group("type"),
                status=match.group("status"),
                duration_ms=duration,
                start=match.group("start"),
            )
        )
    return spans


def parse_logs(record: Mapping[str, Any]) -> List[Tuple[str, str, str, str]]:
    """``(log_id, pod, severity, text)`` for every rendered log line."""
    entries: List[Tuple[str, str, str, str]] = []
    for line in (record.get("logs") or "").split("\n"):
        match = LOG_LINE.search(line)
        if not match:
            continue
        severity_match = LOG_SEVERITY.search(line)
        entries.append(
            (
                match.group(1),
                match.group(2),
                (severity_match.group(1) if severity_match else "").upper(),
                line,
            )
        )
    return entries


def deviation(
    values: Sequence[float], index: Optional[int], config: EgConfig
) -> Tuple[float, float]:
    """(robust z, signed relative change) of the window minute vs its baseline."""
    if index is None or index <= 0 or index >= len(values):
        return 0.0, 0.0
    baseline = list(config.baseline_slice(values, index))
    if len(baseline) < 2:
        return 0.0, 0.0
    median = statistics.median(baseline)
    stdev = statistics.pstdev(baseline)
    z_score = abs(values[index] - median) / stdev if stdev > 1e-12 else 0.0
    magnitude = abs(median)
    relative = abs(values[index] - median) / magnitude if magnitude > 1e-9 else 0.0
    direction = 1.0 if values[index] >= median else -1.0
    return z_score, relative * direction


def window_minute_index(
    record: Mapping[str, Any], timestamps: Sequence[str]
) -> Optional[int]:
    """Index of the window's own minute inside a series.

    The rendered metric block carries lookback minutes, the window minute and one
    lookahead minute, and the number of lookback minutes varies per row, so the index
    cannot be hard-coded. ``scripts/analysis/diagnose_self_disc_eval.py`` resolves it
    the same way; reading the last point instead would measure the minute *after*
    the window.
    """
    start = str(record.get("window_start") or "")
    match = re.search(r"(\d{4}-\d\d-\d\d) (\d\d):(\d\d)", start)
    if not match or not timestamps:
        return None
    want = f"{int(match.group(2)):02d}:{int(match.group(3)):02d}"
    date = match.group(1)
    for index, stamp in enumerate(timestamps):
        body = stamp.split("T")[-1] if "T" in stamp else stamp
        if body == want and (stamp.startswith(date) or "#" in stamp):
            return index
    # Fall back to matching the minute alone: the date prefix is sometimes absent.
    for index, stamp in enumerate(timestamps):
        body = stamp.split("T")[-1] if "T" in stamp else stamp
        if body == want:
            return index
    return None


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, name, re.IGNORECASE) for pattern in patterns)


# --------------------------------------------------------------------------- #
# node metric signals
# --------------------------------------------------------------------------- #


def _best_metric_deviation(
    record: Mapping[str, Any],
    config: EgConfig,
    patterns: Sequence[str],
    skip_edges: bool = True,
) -> Tuple[float, float, MetricSeries, str, int, float, float]:
    """Largest deviation over the series of one metric family.

    Returns ``(z, signed_relative, series, entity, index, value_at_t0, baseline_median)``. The
    absolute level matters as much as the relative move: the type guidance asks for a
    "pronounced rise reaching a high level", and +300% of 0.004 is still nothing. A digest
    that prints only percentages invites the model to call ordinary jitter an anomaly,
    which is exactly what the ablation showed (recall 0.31 -> 0.93 while precision fell
    0.96 -> 0.53).

    Non-edge rows are preferred: a *.source./.destination. row measures an edge, and mixing
    the two would make "node resource deviation" mean two different things.
    """
    best: Tuple[float, float, Optional[MetricSeries], str, int, float, float] = (
        0.0, 0.0, None, "", -1, 0.0, 0.0,
    )
    for item in parse_metric_series(record):
        if skip_edges and item.is_edge:
            continue
        if not _matches(item.name, patterns):
            continue
        index = window_minute_index(record, item.timestamps)
        if index is None:
            continue
        z_score, relative = deviation(item.values, index, config)
        if abs(relative) > abs(best[1]) or (
            abs(relative) == abs(best[1]) and z_score > best[0]
        ):
            baseline = item.values[:index]
            median = statistics.median(baseline) if baseline else 0.0
            best = (
                z_score, relative, item, item.entity, index,
                float(item.values[index]), float(median),
            )
    return best


def _pct(value: float) -> str:
    scaled = value * 100
    if abs(scaled) < 10:
        return f"{scaled:+.1f}%"
    return f"{scaled:+.0f}%"


def _family_series_label(item: MetricSeries, value: float, index: int) -> str:
    stamp = item.timestamps[index] if 0 <= index < len(item.timestamps) else ""
    minute = stamp.split("T")[-1] if "T" in stamp else ""
    return f"{item.metric_id} {item.entity} {item.name} {_pct(value)} @{minute}".strip()


def _node_metric_signal(
    name: str, patterns: Sequence[str]
) -> SignalFn:
    def extractor(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
        z_score, relative, item, entity, index, at_t0, baseline = _best_metric_deviation(
            record, config, patterns
        )
        if item is None:
            return SignalResult(name=name, present=False)
        return SignalResult(
            name=name,
            value=abs(relative),
            extras={
                "robust_z": float(z_score),
                "signed_relative": float(relative),
                "value_at_window": float(at_t0),
                "baseline_median": float(baseline),
            },
            metric_name=item.name,
            entity=entity,
            evidence_ids=(item.metric_id,),
            digest_line=_family_series_label(item, relative, index),
            present=True,
        )

    return extractor


REGISTRY["node.M.cpu"] = _node_metric_signal("node.M.cpu", CPU_PATTERNS)
REGISTRY["node.M.mem"] = _node_metric_signal("node.M.mem", MEM_PATTERNS)
REGISTRY["node.M.disk_io"] = _node_metric_signal("node.M.disk_io", DISK_PATTERNS)
REGISTRY["node.M.latency"] = _node_metric_signal("node.M.latency", LATENCY_PATTERNS)


# --------------------------------------------------------------------------- #
# trace and log signals
# --------------------------------------------------------------------------- #


@register("node.T.err_span")
def extract_err_span(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
    spans = parse_spans(record)
    if not spans:
        return SignalResult(name="node.T.err_span", present=False)
    bad = [s for s in spans if s.status.strip().upper() not in HEALTHY_SPAN_STATUS]
    ratio = len(bad) / len(spans)
    ids = tuple(s.label for s in bad[:3])
    line = ""
    if bad:
        worst = max(bad, key=lambda s: s.duration_ms)
        line = (
            f"{len(bad)}/{len(spans)} error spans "
            f"({ratio * 100:.0f}%), e.g. {worst.label} {worst.pod} "
            f"status={worst.status} {worst.duration_ms:.0f}ms"
        )
    return SignalResult(
        name="node.T.err_span",
        value=ratio,
        extras={"err_span_count": float(len(bad)), "err_span_ratio": float(ratio)},
        evidence_ids=ids,
        digest_line=line,
        present=True,
    )


@register("node.T.self_time")
def extract_self_time(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
    """Largest self time (own duration minus direct children) against the p95.

    Uses only ``duration_ms`` and the direct parent links already in the trace
    block, so it needs neither a full call graph nor extra parsing.
    """
    spans = parse_spans(record)
    if len(spans) < 2:
        return SignalResult(name="node.T.self_time", present=False)
    child_sum: Dict[str, float] = {}
    for span in spans:
        if span.parent_id in ("ROOT", ""):
            continue
        child_sum[span.parent_id] = child_sum.get(span.parent_id, 0.0) + span.duration_ms
    self_times = [
        (span, max(0.0, span.duration_ms - child_sum.get(span.span_id, 0.0)))
        for span in spans
    ]
    p95 = _percentile([value for _, value in self_times], 0.95)
    worst_span, worst_self = max(self_times, key=lambda pair: pair[1])
    ratio = worst_self / p95 if p95 > 1e-9 else 0.0
    line = ""
    if ratio > 1.0:
        line = (
            f"{worst_span.label} {worst_span.pod} self_time "
            f"{worst_self:.0f}ms = x{ratio:.1f} window p95"
        )
    return SignalResult(
        name="node.T.self_time",
        value=float(ratio),
        extras={"max_self_time_ratio": float(ratio), "max_self_time_ms": float(worst_self)},
        entity=worst_span.pod,
        evidence_ids=(worst_span.label,),
        digest_line=line,
        present=True,
    )


@register("node.L.severity")
def extract_log_severity(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
    entries = parse_logs(record)
    if not entries:
        return SignalResult(name="node.L.severity", present=False)
    errors = [entry for entry in entries if entry[2] in ERROR_SEVERITIES]
    keyword_hits = [
        entry
        for entry in entries
        if any(word in entry[3].lower() for word in ERROR_KEYWORDS)
    ]
    ids = tuple(dict.fromkeys([entry[0] for entry in errors + keyword_hits]))[:3]
    line = ""
    if errors or keyword_hits:
        sample = (errors or keyword_hits)[0]
        line = (
            f"{len(errors)} WARN+ logs, {len(keyword_hits)} keyword hits, "
            f"e.g. {sample[0]} {sample[1]} {sample[2]}"
        )
    return SignalResult(
        name="node.L.severity",
        value=float(len(errors)),
        extras={
            "err_log_count": float(len(errors)),
            "kw_hits": float(len(keyword_hits)),
        },
        evidence_ids=ids,
        digest_line=line,
        present=True,
    )


@register("edge.latency")
def extract_edge_latency(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
    """Largest deviation on a flattened caller->callee edge.

    P0 has no path propagation: this is one edge's latency, taken straight from the
    istio metric whose entity string names both ends.
    """
    best: Tuple[float, float, Optional[MetricSeries], int] = (0.0, 0.0, None, -1)
    for item in parse_metric_series(record):
        if not item.is_edge:
            continue
        if not _matches(item.name, EDGE_LATENCY_PATTERNS):
            continue
        index = window_minute_index(record, item.timestamps)
        if index is None:
            continue
        z_score, relative = deviation(item.values, index, config)
        if abs(relative) > abs(best[1]):
            best = (z_score, relative, item, index)
    if best[2] is None:
        return SignalResult(name="edge.latency", present=False)
    item = best[2]
    line = f"{item.edge_id()} latency {_pct(best[1])} ({item.metric_id})"
    return SignalResult(
        name="edge.latency",
        value=abs(best[1]),
        extras={"robust_z": float(best[0]), "signed_relative": float(best[1])},
        entity=item.edge_id(),
        evidence_ids=(item.metric_id,),
        digest_line=line,
        present=True,
    )


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #


def extract(
    record: Mapping[str, Any], config: EgConfig, names: Optional[Sequence[str]] = None
) -> Dict[str, SignalResult]:
    """Run the enabled signals on one record."""
    enabled = list(names if names is not None else config.signals_enabled)
    results: Dict[str, SignalResult] = {}
    for name in enabled:
        extractor = REGISTRY.get(name)
        if extractor is None:
            raise KeyError(
                f"unknown signal {name!r}; known: {sorted(REGISTRY)}\n"
                f"fix: correct eg.signals_enabled in the profile yaml"
            )
        results[name] = extractor(record, config)
    return results


def available_signals() -> List[str]:
    return sorted(REGISTRY)


def sig_dimension_names(names: Sequence[str]) -> List[str]:
    """Stable feature-column names for ``sig(x)``.

    Kept as a function of the enabled signals so the router's feature order can
    never silently change between two runs of the same profile.
    """
    dims: List[str] = []
    for name in names:
        if name == "node.M.cpu":
            dims += ["max_rel_dev_cpu", "robust_z_cpu"]
        elif name == "node.M.mem":
            dims += ["max_rel_dev_mem", "robust_z_mem"]
        elif name == "node.M.disk_io":
            dims += ["max_rel_dev_disk_io", "robust_z_disk_io"]
        elif name == "node.M.latency":
            dims += ["max_rel_dev_latency", "robust_z_latency"]
        elif name == "node.T.err_span":
            dims += ["err_span_ratio", "err_span_count"]
        elif name == "node.T.self_time":
            dims += ["max_self_time_ratio"]
        elif name == "node.L.severity":
            dims += ["err_log_count", "kw_hits"]
        elif name == "edge.latency":
            dims += ["max_edge_lat_dev", "robust_z_edge_lat"]
        else:
            dims.append(name)
    return dims


def sig_vector(results: Mapping[str, SignalResult], names: Sequence[str]) -> List[float]:
    """Fixed-length signature: relative deviation, then the supporting scalars."""
    vector: List[float] = []
    for name in names:
        result = results.get(name)
        if result is None:
            vector.extend([0.0] * _dimension_count(name))
            continue
        if name in ("node.M.cpu", "node.M.mem", "node.M.disk_io", "node.M.latency"):
            vector.extend(
                [float(result.value), float(result.extras.get("robust_z", 0.0))]
            )
        elif name == "node.T.err_span":
            vector.extend(
                [
                    float(result.extras.get("err_span_ratio", 0.0)),
                    float(result.extras.get("err_span_count", 0.0)),
                ]
            )
        elif name == "node.T.self_time":
            vector.append(float(result.extras.get("max_self_time_ratio", 0.0)))
        elif name == "node.L.severity":
            vector.extend(
                [
                    float(result.extras.get("err_log_count", 0.0)),
                    float(result.extras.get("kw_hits", 0.0)),
                ]
            )
        elif name == "edge.latency":
            vector.extend(
                [float(result.value), float(result.extras.get("robust_z", 0.0))]
            )
        else:
            vector.append(float(result.value))
    return vector


def _dimension_count(name: str) -> int:
    if name in ("node.M.cpu", "node.M.mem", "node.M.disk_io", "node.M.latency",
                "node.T.err_span", "node.L.severity", "edge.latency"):
        return 2
    return 1
