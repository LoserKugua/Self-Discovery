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

import json
import math
import pathlib
import re
import statistics
import sys
from dataclasses import dataclass, field, asdict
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
METRIC_POD_NAME = re.compile(r"\bpod_name=([^,\s]+)")
METRIC_SERVICE_NAME = re.compile(r"\bservice_name=([^,\s]+)")
METRIC_NODE_NAME = re.compile(r"\bnode_name=([^,\s]+)")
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
LOG_SEVERITY = re.compile(r"severity=([A-Za-z]+)")
SPAN_LINE_NEZHA = re.compile(
    r"\[(T\d+)\]\s+start_time=(?P<start>[^,]+),\s+span_id=(?P<span>[^,]+),\s+"
    r"parent_id=(?P<parent>[^,]+),\s+pod_name=(?P<pod>[^,]+),\s+"
    r"operation=(?P<op>[^,]*),\s+duration_ms=(?P<dur>[\d.]+)"
)
SPAN_LINE_AIOPS2021 = re.compile(
    r"\[(T\d+)\]\s+start_time=(?P<start>[^,]+),\s+span_id=(?P<span>[^,]+),\s+"
    r"parent_id=(?P<parent>[^,]+),\s+service_name=(?P<pod>[^,]+),\s+"
    r"duration_ms=(?P<dur>[\d.]+)(?P<rest>.*)"
)
SPAN_LINE_AIOPS2025 = re.compile(
    r"\[(T\d+)\]\s+start_time=(?P<start>[^,]+),\s+span_id=(?P<span>[^,]+),\s+"
    r"parent_id=(?P<parent>[^,]+),\s+service_name=(?P<svc>[^,]+),\s+"
    r"pod_name=(?P<pod>[^,]+),\s+node_name=[^,]+,\s+"
    r"operation=(?P<op>[^,]*),\s+status_code=(?P<status>[^,]+),\s+"
    r"duration_ms=(?P<dur>[\d.]+)"
)
LOG_LINE_AIOPS2021 = re.compile(
    r"\[(L\d+)\]\s+timestamp=(?P<ts>[^,]+),\s+service_name=(?P<pod>[^,]+),\s+"
    r"log_name=(?P<lname>[^,]+),\s+message=(?P<msg>.*)"
)
METRIC_NAMED_SERIES_2021 = re.compile(
    r"(M\d+)\s+([^\s:]+)(?:\s+timestamps?=([\d-]+)\[([^\]]+)\])?\s*:\s*(<ts><ts/>|\[[^\]]*\])"
)
AIOPS2021_STATUS_ERR_RE = re.compile(r"status=(5\d\d|4\d\d)")
AIOPS2021_GC_ERR_RE = re.compile(
    r"error|exception|timeout|oom|outofmemory|refused|reset|fail|gc overhead|full gc|allocation failure",
    re.IGNORECASE,
)
ERROR_SEVERITIES = ("WARN", "WARNING", "ERROR", "FATAL", "CRIT", "CRITICAL")
ERROR_KEYWORDS = ("exception", "timeout", "refused", "oom", "out of memory", "io error", "error")
# A span is healthy when its status_code is one of these; anything else is an error.
HEALTHY_SPAN_STATUS = ("0", "OK", "OK", "200", "302", "UNSET", "")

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
    host_node: str = ""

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
    digest_version: str = "digest-lite-4"
    # Per-metric D_tr NORMAL scale, keyed by metric name. Empty means "not fitted":
    # every consumer then falls back to the unfloored relative move, which is what
    # runs produced before the norm stats existed.
    norm_stats: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    # Skip series whose window-minute value is below the D_tr NORMAL median of the same
    # metric: a +218% move of 0.0045 is still idle, and a digest that prints it invites
    # the model to call ordinary jitter an anomaly.
    level_gate: bool = True
    # Dataset tag ("aiops2022" default preserves exact legacy behavior; "aiops2021" enables
    # per-series timestamp parsing, len>=1 series, directional level-vs-normal z-scores, and JVM).
    dataset: str = "aiops2022"

    def baseline_slice(
        self, values: Sequence[float], index: int
    ) -> Sequence[float]:
        """The baseline points preceding the window's own minute."""
        if index <= 0 or index >= len(values):
            return ()
        if self.deviation_baseline == "prev3":
            return values[max(0, index - 3):index]
        return values[:index]

    def metric_stats(self, metric_name: str) -> Optional[Mapping[str, float]]:
        stats = self.norm_stats.get(metric_name) if self.norm_stats else None
        return stats or None

    def has_norm_stats(self) -> bool:
        return bool(self.norm_stats)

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


def parse_metric_series(
    record: Mapping[str, Any],
    dataset: str = "aiops2022",
) -> List[MetricSeries]:
    """Every metric series of one record, with values resolved."""
    timeseries = record.get("timeseries") or []
    cursor = [0]
    series: List[MetricSeries] = []
    if dataset == "aiops2025":
        return _parse_metric_series_aiops2025(record, timeseries, cursor)
    if dataset == "nezha":
        return _parse_metric_series_nezha(record, timeseries, cursor)
    if dataset == "aiops2021":
        for line in split_metric_lines(record.get("metrics") or ""):
            if not line.startswith("[M"):
                continue
            svc_match = METRIC_SERVICE_NAME.search(line)
            entity = svc_match.group(1) if svc_match else ""
            node_match = METRIC_NODE_NAME.search(line)
            host_node = node_match.group(1) if node_match else ""
            gm = re.search(r"metric_name=([^\s,]+)", line)
            group_raw = gm.group(1) if gm else ""
            base_grp = group_raw.split("(")[0] if "(" in group_raw else group_raw
            grouped = METRIC_VALUES_GROUPED.search(line)
            if grouped:
                for match in METRIC_NAMED_SERIES_2021.finditer(grouped.group(1)):
                    mid = match.group(1)
                    sname = match.group(2).strip()
                    dt = match.group(3) or ""
                    tstr = match.group(4) or ""
                    vals = resolve_series(match.group(5), timeseries, cursor)
                    if not vals:
                        continue
                    tokens = [t.strip() for t in tstr.split(",") if t.strip()]
                    full_name = f"{base_grp}.{sname}" if base_grp else sname
                    series.append(
                        MetricSeries(
                            metric_id=mid,
                            name=full_name,
                            entity=entity,
                            values=vals,
                            timestamps=_stamp_timestamps(tokens, dt, len(vals)),
                            source_key=entity,
                            host_node=host_node,
                        )
                    )
                continue
            single_id = METRIC_SINGLE_ID.match(line)
            single_values = METRIC_VALUES_SINGLE.search(line)
            if single_id and single_values:
                vals = resolve_series(single_values.group(1), timeseries, cursor)
                if not vals:
                    continue
                ts_match = METRIC_LINE_TS.search(line)
                tokens = (
                    [t.strip() for t in ts_match.group(2).split(",") if t.strip()]
                    if ts_match
                    else []
                )
                dt = ts_match.group(1) if ts_match else ""
                single_name = METRIC_SINGLE_NAME.search(line)
                mname = single_name.group(1).strip() if single_name else base_grp
                series.append(
                    MetricSeries(
                        metric_id=single_id.group(1),
                        name=mname,
                        entity=entity,
                        values=vals,
                        timestamps=_stamp_timestamps(tokens, dt, len(vals)),
                        source_key=entity,
                        host_node=host_node,
                    )
                )
        return series
    for line in split_metric_lines(record.get("metrics") or ""):
        ts_match = METRIC_LINE_TS.search(line)
        timestamps = (
            [token.strip() for token in ts_match.group(2).split(",")]
            if ts_match
            else []
        )
        date = ts_match.group(1) if ts_match else ""
        pod_match = METRIC_POD_NAME.search(line)
        svc_match = METRIC_SERVICE_NAME.search(line)
        node_match = METRIC_NODE_NAME.search(line)
        # Prefer the most specific entity: pod_name > service_name > node_name.
        # Pod metric lines list node_name before pod_name, so a single alternation regex
        # previously shadowed pod_name with node_name on every container series.
        if pod_match:
            entity = pod_match.group(1)
        elif svc_match:
            entity = svc_match.group(1)
        elif node_match:
            entity = node_match.group(1)
        else:
            entity_match = METRIC_ENTITY.search(line)
            entity = entity_match.group(1) if entity_match else ""
        host_node = node_match.group(1) if node_match else ""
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
                    host_node=host_node,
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
    if not spans:
        for match in SPAN_LINE_AIOPS2025.finditer(record.get("traces") or ""):
            try:
                duration = float(match.group("dur"))
            except (TypeError, ValueError):
                continue
            spans.append(
                Span(
                    label=match.group(1),
                    span_id=match.group("span").strip(),
                    parent_id=match.group("parent").strip(),
                    pod=_clean_aiops2025_entity(match.group("pod")),
                    operation=match.group("op").strip(),
                    type="",
                    status=match.group("status").strip(),
                    duration_ms=duration,
                    start=match.group("start").strip(),
                )
            )
    if not spans:
        for match in SPAN_LINE_AIOPS2021.finditer(record.get("traces") or ""):
            try:
                duration = float(match.group("dur"))
            except (TypeError, ValueError):
                continue
            rest = match.group("rest") or ""
            st_m = re.search(r"status_code=([^,\s]+)", rest)
            status = st_m.group(1) if st_m else "OK"
            spans.append(
                Span(
                    label=match.group(1),
                    span_id=match.group("span"),
                    parent_id=match.group("parent"),
                    pod=match.group("pod").strip(),
                    operation="",
                    type="",
                    status=status,
                    duration_ms=duration,
                    start=match.group("start"),
                )
            )
    if not spans:
        for match in SPAN_LINE_NEZHA.finditer(record.get("traces") or ""):
            try:
                duration = float(match.group("dur"))
            except (TypeError, ValueError):
                continue
            spans.append(
                Span(
                    label=match.group(1),
                    span_id=match.group("span").strip(),
                    parent_id=match.group("parent").strip(),
                    pod=match.group("pod").strip(),
                    operation=match.group("op").strip(),
                    type="",
                    status="OK",
                    duration_ms=duration,
                    start=match.group("start").strip(),
                )
            )
    return spans


def parse_logs(record: Mapping[str, Any]) -> List[Tuple[str, str, str, str]]:
    """``(log_id, pod, severity, text)`` for every rendered log line."""
    entries: List[Tuple[str, str, str, str]] = []
    for line in (record.get("logs") or "").split("\n"):
        match = LOG_LINE.search(line)
        if match:
            severity_match = LOG_SEVERITY.search(line)
            entries.append(
                (
                    match.group(1),
                    match.group("pod").strip(),
                    (severity_match.group(1) if severity_match else "").upper(),
                    line,
                )
            )
            continue
        m21 = LOG_LINE_AIOPS2021.search(line)
        if m21:
            lname = m21.group("lname").strip().lower()
            msg = m21.group("msg")
            sev = "INFO"
            if AIOPS2021_STATUS_ERR_RE.search(msg) or AIOPS2021_GC_ERR_RE.search(msg):
                sev = "ERROR"
            elif "gc" in lname:
                sev = "WARN"
            entries.append((m21.group(1), m21.group("pod").strip(), sev, line))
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
# per-metric D_tr NORMAL scale
# --------------------------------------------------------------------------- #


@dataclass
class MetricNormStats:
    """How one metric moves in D_tr NORMAL windows.

    ``scale_floor`` is the smallest deviation this metric is allowed to contribute:
    the larger of the delta IQR / 1.349, the robust sigma of the deltas, and the 75th
    percentile of |delta|. Without it a metric whose baseline is ~0 (0.0045 -> 0.0178)
    reports +218% and a z of 40 on an idle node, and that row wins every digest slot.
    """

    metric_name: str
    med_val: float
    p90_val: float
    scale_floor: float
    p95_abs_delta: float
    n: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "MetricNormStats":
        return cls(
            metric_name=str(raw.get("metric_name") or ""),
            med_val=float(raw.get("med_val") or 0.0),
            p90_val=float(raw.get("p90_val") or 0.0),
            scale_floor=float(raw.get("scale_floor") or 1e-6),
            p95_abs_delta=float(raw.get("p95_abs_delta") or 0.0),
            n=int(raw.get("n") or 0),
        )


def fit_metric_norm_stats(
    records: Iterable[Mapping[str, Any]],
    manifest: Optional[Any] = None,
    context: str = "fit_metric_norm_stats",
    dataset: str = "aiops2022",
) -> Dict[str, MetricNormStats]:
    """Fit ``MetricNormStats`` on D_tr NORMAL windows only.

    The fit must never see a validation row: every number the digest uses to decide what
    is "large" is a property of the training split, so D_val stays an acceptance set.
    """
    from knowledge.eg_lite import sample_id_for

    train_ids = (
        {entry.sample_id for entry in manifest.by_split("train")}
        if manifest is not None
        else None
    )
    if manifest is not None:
        from knowledge.eg_lite import assert_no_val

        assert_no_val(manifest.by_split("train"), context)
    values_by_metric: Dict[str, List[float]] = {}
    deltas_by_metric: Dict[str, List[float]] = {}
    for record in records:
        label = record.get("label") or {}
        if label.get("has_anomaly"):
            continue
        if train_ids is not None and sample_id_for(record) not in train_ids:
            continue
        if dataset in ("aiops2021", "aiops2025", "nezha"):
            for item in parse_metric_series(record, dataset=dataset):
                if not item.values:
                    continue
                vals = [float(v) for v in item.values]
                values_by_metric.setdefault(item.name, []).extend(vals)
                if len(vals) >= 2:
                    med = statistics.median(vals)
                    deltas_by_metric.setdefault(item.name, []).extend(
                        float(v - med) for v in vals
                    )
            continue
        for item in parse_metric_series(record):
            index = window_minute_index(record, item.timestamps)
            if index is None or index <= 0:
                continue
            baseline = item.values[:index]
            if len(baseline) < 2:
                continue
            median = statistics.median(baseline)
            values_by_metric.setdefault(item.name, []).append(float(item.values[index]))
            deltas_by_metric.setdefault(item.name, []).extend(
                float(value - median) for value in baseline
            )

    stats: Dict[str, MetricNormStats] = {}
    for name, values in values_by_metric.items():
        if not values:
            continue
        sorted_vals = sorted(values)
        med_val = _percentile(sorted_vals, 0.5)
        p90_val = _percentile(sorted_vals, 0.90)
        deltas = deltas_by_metric.get(name) or []
        if dataset in ("aiops2021", "aiops2025", "nezha"):
            # Measure cross-window dispersion on D_tr NORMAL so idle zero-median metrics
            # never explode on small baseline jitter.
            q1_v = _percentile(sorted_vals, 0.25)
            q3_v = _percentile(sorted_vals, 0.75)
            iqr_v = (q3_v - q1_v) / 1.349
            abs_from_med = sorted(abs(v - med_val) for v in sorted_vals)
            mad_v = 1.4826 * _percentile(abs_from_med, 0.5)
            p95_abs = _percentile(abs_from_med, 0.95)
            stdev_v = statistics.pstdev(sorted_vals) if len(sorted_vals) >= 2 else 0.0
            if dataset == "aiops2021":
                pct_floor = 0.5 if re.search(r"Percent|Util|Usage|Busy", name, re.I) else 1e-3
                scale_floor = max(iqr_v, mad_v, p95_abs, stdev_v, abs(med_val) * 0.02, pct_floor)
                within_floor = p95_abs
            elif dataset == "nezha":
                if re.search(r"CpuUsageRate|SuccessRate", name, re.I):
                    min_floor = 1.0
                elif re.search(r"CpuUsage\(m\)", name, re.I):
                    min_floor = 5.0
                else:
                    min_floor = 0.01
                scale_floor = max(iqr_v, mad_v, p95_abs, stdev_v, abs(med_val) * 0.05, min_floor)
                abs_within = sorted(abs(d) for d in deltas) if deltas else []
                within_p95 = _percentile(abs_within, 0.95) if abs_within else p95_abs
                within_floor = max(within_p95, min_floor)
            else:
                # aiops2025: PodResource.CPUUsage is in 0..0.1 core scale while node rates are 0..100%.
                if name in ("PodResource.CPUUsage", "io_util"):
                    min_floor = 0.02
                elif name in ("PodResource.Processes", "ServiceTraffic.Timeout", "ServiceTraffic.Error",
                              "ServiceTraffic.ServerError", "ServiceTraffic.ClientError"):
                    min_floor = 0.5
                elif re.search(r"UsageRate", name, re.I):
                    min_floor = 0.5
                else:
                    min_floor = 1e-3
                scale_floor = max(iqr_v, mad_v, p95_abs, stdev_v, abs(med_val) * 0.05, min_floor)
                abs_within = sorted(abs(d) for d in deltas) if deltas else []
                within_p95 = _percentile(abs_within, 0.95) if abs_within else p95_abs
                within_floor = max(
                    within_p95,
                    1.0 if re.search(r"UsageRate", name, re.I) else min_floor,
                )
            stats[name] = MetricNormStats(
                metric_name=name,
                med_val=round(med_val, 6),
                p90_val=round(p90_val, 6),
                scale_floor=round(scale_floor, 6),
                p95_abs_delta=round(within_floor, 6),
                n=len(values),
            )
            continue
        if not deltas:
            continue
        ordered = sorted(deltas)
        q1 = _percentile(ordered, 0.25)
        q3 = _percentile(ordered, 0.75)
        abs_deltas = sorted(abs(value) for value in deltas)
        iqr_sigma = (q3 - q1) / 1.349
        median_delta = _percentile(ordered, 0.5)
        mad = statistics.median(abs(value - median_delta) for value in deltas)
        robust_sigma = 1.4826 * mad
        p75_abs = _percentile(abs_deltas, 0.75)
        stats[name] = MetricNormStats(
            metric_name=name,
            med_val=round(med_val, 6),
            p90_val=round(p90_val, 6),
            scale_floor=round(max(iqr_sigma, robust_sigma, p75_abs, 1e-6), 6),
            p95_abs_delta=round(_percentile(abs_deltas, 0.95), 6),
            n=len(values),
        )
    return stats


def norm_stats_payload(
    stats: Mapping[str, MetricNormStats], manifest: Optional[Any] = None
) -> Dict[str, Any]:
    """The serialised form written to ``metric_norm_stats.json``."""
    meta: Dict[str, Any] = {
        "fitted_on": "D_tr NORMAL windows",
        "deviation_baseline": "prev_all",
    }
    if manifest is not None:
        meta["split_seed"] = getattr(manifest, "seed", None)
        meta["n_train"] = len(manifest.by_split("train"))
    return {
        "meta": meta,
        "metrics": {name: item.to_dict() for name, item in sorted(stats.items())},
    }


def load_metric_norm_stats(path: pathlib.Path) -> Dict[str, Dict[str, float]]:
    """Load the serialised stats as ``{metric_name: {med_val, scale_floor, ...}}``."""
    payload = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    metrics = payload.get("metrics") if isinstance(payload, dict) else None
    if metrics is None:
        raise ValueError(
            f"{path} has no 'metrics' block; rebuild it with\n"
            f"python -m knowledge.eg_lite --fit-norm-stats --out {path}"
        )
    return {str(name): dict(values) for name, values in metrics.items()}


# --------------------------------------------------------------------------- #
# node metric signals
# --------------------------------------------------------------------------- #


@dataclass
class FamilyDeviation:
    """The representative series of one family, with the scale it is judged on."""

    z: float = 0.0
    relative: float = 0.0
    series: Optional[MetricSeries] = None
    entity: str = ""
    index: int = -1
    value: float = 0.0
    baseline: float = 0.0
    floored_z: float = 0.0
    above_normal_median: bool = False
    normal_med_val: Optional[float] = None
    normal_p90_val: Optional[float] = None
    scale_floor: Optional[float] = None
    level_gate_admitted: bool = True

    def present(self) -> bool:
        return self.series is not None


def _series_deviation(
    item: MetricSeries, index: int, config: EgConfig
) -> Tuple[float, float, float, Optional[Mapping[str, float]], bool]:
    """``(z, signed_relative, floored_z, stats, above_normal_median)`` for one series."""
    baseline = item.values[:index]
    median = statistics.median(baseline) if baseline else 0.0
    stdev = statistics.pstdev(baseline) if len(baseline) >= 2 else 0.0
    value = float(item.values[index])
    stats = config.metric_stats(item.name)
    floor = float((stats or {}).get("scale_floor") or 0.0)
    divisor = max(stdev, floor) if floor > 0 else stdev
    floored_z = abs(value - median) / divisor if divisor > 1e-12 else 0.0
    z_score = abs(value - median) / stdev if stdev > 1e-12 else 0.0
    magnitude = abs(median)
    relative = abs(value - median) / magnitude if magnitude > 1e-9 else 0.0
    direction = 1.0 if value >= median else -1.0
    med_val = float((stats or {}).get("med_val")) if stats and stats.get("med_val") is not None else None
    above = med_val is None or value >= med_val
    return z_score, relative * direction, floored_z, stats, above


def _best_metric_deviation(
    record: Mapping[str, Any],
    config: EgConfig,
    patterns: Sequence[str],
    skip_edges: bool = True,
) -> FamilyDeviation:
    ds = getattr(config, "dataset", "aiops2022")
    if ds == "aiops2021":
        return _best_metric_deviation_aiops2021(record, config, patterns)
    if ds == "aiops2025":
        return _best_metric_deviation_aiops2025(record, config, patterns)
    if ds == "nezha":
        return _best_metric_deviation_nezha(record, config, patterns)
    """Largest deviation over the series of one metric family.

    The absolute level matters as much as the relative move: the type guidance asks for a
    "pronounced rise reaching a high level", and +300% of 0.004 is still nothing. A digest
    that prints only percentages invites the model to call ordinary jitter an anomaly,
    which is exactly what the ablation showed (recall 0.31 -> 0.93 while precision fell
    0.96 -> 0.53).

    With ``norm_stats`` fitted, ``level_gate`` drops series whose window-minute value is
    below the metric's D_tr NORMAL median; the representative is still the largest
    relative move among the admitted series, and the floored z is attached for the row
    text. The unfloored best is kept as a fallback so a family that only has low-level
    series still contributes a (marked) row instead of disappearing.

    Non-edge rows are preferred: a *.source./.destination. row measures an edge, and mixing
    the two would make "node resource deviation" mean two different things.
    """
    best_gated = FamilyDeviation()
    best_any = FamilyDeviation()
    for item in parse_metric_series(record):
        if skip_edges and item.is_edge:
            continue
        if not _matches(item.name, patterns):
            continue
        index = window_minute_index(record, item.timestamps)
        if index is None or index <= 0:
            continue
        z_score, relative, floored_z, stats, above = _series_deviation(item, index, config)
        baseline = item.values[:index]
        median = statistics.median(baseline) if baseline else 0.0
        candidate = FamilyDeviation(
            z=z_score,
            relative=relative,
            series=item,
            entity=item.entity,
            index=index,
            value=float(item.values[index]),
            baseline=float(median),
            floored_z=floored_z,
            above_normal_median=above,
            normal_med_val=(float(stats["med_val"]) if stats and stats.get("med_val") is not None else None),
            normal_p90_val=(float(stats["p90_val"]) if stats and stats.get("p90_val") is not None else None),
            scale_floor=(float(stats["scale_floor"]) if stats and stats.get("scale_floor") is not None else None),
            level_gate_admitted=above,
        )
        if _better(candidate, best_any, config):
            best_any = candidate
        if (above or not config.level_gate) and _better(candidate, best_gated, config):
            best_gated = candidate
    if best_gated.present():
        return best_gated
    if best_any.present():
        # Every series sat below its normal median: keep the row but mark it, so the
        # digest can refuse to print it as a large deviation.
        best_any.above_normal_median = False
        best_any.level_gate_admitted = not config.has_norm_stats()
        return best_any
    return FamilyDeviation()


def _better(candidate: FamilyDeviation, incumbent: FamilyDeviation, config: EgConfig) -> bool:
    """The representative series of a family: largest relative move among admitted series.

    The floored z is reported next to it but does not select it. Ranking by the floored z
    instead drops the max-amplitude AUC on D_val from 0.809 to 0.727 (measured on the
    rendered digest), because the floor suppresses exactly the quiet-series jumps that
    carry most of the anomaly signal in this pool. The floor's job is to keep the printed
    z honest and to decide the quiet line, not to pick the row.
    """
    if not incumbent.present():
        return True
    _ = config
    return (
        (abs(candidate.relative), candidate.z, candidate.floored_z)
        > (abs(incumbent.relative), incumbent.z, incumbent.floored_z)
    )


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
        best = _best_metric_deviation(record, config, patterns)
        if not best.present():
            return SignalResult(name=name, present=False)
        item = best.series
        extras = {
            "robust_z": float(best.z),
            "signed_relative": float(best.relative),
            "value_at_window": float(best.value),
            "baseline_median": float(best.baseline),
            "floored_z": float(best.floored_z),
            "above_normal_median": 1.0 if best.above_normal_median else 0.0,
            "level_gate_admitted": 1.0 if best.level_gate_admitted else 0.0,
        }
        if best.normal_med_val is not None:
            extras["normal_med_val"] = float(best.normal_med_val)
        if best.normal_p90_val is not None:
            extras["normal_p90_val"] = float(best.normal_p90_val)
        if best.scale_floor is not None:
            extras["scale_floor"] = float(best.scale_floor)
        return SignalResult(
            name=name,
            value=abs(best.relative),
            extras=extras,
            metric_name=item.name,
            entity=best.entity,
            evidence_ids=(item.metric_id,),
            digest_line=_family_series_label(item, best.relative, best.index),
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


_SPECIFIC_ERR_SPAN_CODES = frozenset({"14", "13", "1", "2", "4", "9"})


@register("node.T.err_span")
def extract_err_span(record: Mapping[str, Any], config: EgConfig) -> SignalResult:
    spans = parse_spans(record)
    if not spans:
        return SignalResult(name="node.T.err_span", present=False)
    bad = [s for s in spans if s.status.strip().upper() not in HEALTHY_SPAN_STATUS]
    ratio = len(bad) / len(spans)
    bad_ranked = sorted(
        bad,
        key=lambda s: (
            0 if s.status.strip() in _SPECIFIC_ERR_SPAN_CODES else 1,
            -s.duration_ms,
        ),
    )
    ids = tuple(s.label for s in bad_ranked[:3])
    line = ""
    if bad_ranked:
        rep = bad_ranked[0]
        code_counts: Dict[str, int] = {}
        for s in bad:
            code = s.status.strip()
            code_counts[code] = code_counts.get(code, 0) + 1
        codes_tag = ""
        if len(code_counts) > 1:
            ordered_codes = sorted(
                code_counts.items(),
                key=lambda kv: (0 if kv[0] in _SPECIFIC_ERR_SPAN_CODES else 1, -kv[1], kv[0]),
            )
            codes_tag = " [codes: " + ", ".join(f"{k}x{v}" for k, v in ordered_codes[:4]) + "]"
        line = (
            f"{len(bad)}/{len(spans)} error spans "
            f"({ratio * 100:.0f}%), e.g. {rep.label} {rep.pod} "
            f"status={rep.status} {rep.duration_ms:.0f}ms{codes_tag}"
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
    istio metric whose entity string names both ends. The per-metric D_tr NORMAL scale
    applies here too: edge latency is one of the most tail-heavy metrics in the pool.
    """
    ds = getattr(config, "dataset", "aiops2022")
    if ds in ("aiops2021", "aiops2025", "nezha"):
        if ds == "aiops2021":
            best = _best_metric_deviation_aiops2021(
                record, config, (r"NETBandwidthUtil|NETKBTotal|NETPacket|NETWORK|RequestErrorCount",)
            )
        elif ds == "nezha":
            best = _best_metric_deviation_nezha(
                record, config, (r"EdgeLatency",)
            )
        else:
            best = _best_metric_deviation_aiops2025(
                record, config, (r"ServiceLatency|ServiceErrorRatio|ServiceTraffic\.Timeout|ServiceTraffic\.(?:Server|Client)?Error",)
            )
        if not best.present():
            return SignalResult(name="edge.latency", present=False)
        item = best.series
        extras = {
            "robust_z": float(best.z),
            "signed_relative": float(best.relative),
            "value_at_window": float(best.value),
            "baseline_median": float(best.baseline),
            "floored_z": float(best.floored_z),
            "above_normal_median": 1.0 if best.above_normal_median else 0.0,
            "level_gate_admitted": 1.0 if best.level_gate_admitted else 0.0,
        }
        line = f"{item.entity} network {item.name} {_pct(best.relative)} ({item.metric_id})"
        return SignalResult(
            name="edge.latency",
            value=float(best.relative),
            extras=extras,
            entity=item.entity,
            metric_name=item.name,
            evidence_ids=(item.metric_id,),
            digest_line=line,
            present=True,
        )
    best_gated = FamilyDeviation()
    best_any = FamilyDeviation()
    for item in parse_metric_series(record):
        if not item.is_edge:
            continue
        if not _matches(item.name, EDGE_LATENCY_PATTERNS):
            continue
        index = window_minute_index(record, item.timestamps)
        if index is None or index <= 0:
            continue
        z_score, relative, floored_z, stats, above = _series_deviation(item, index, config)
        baseline = item.values[:index]
        median = statistics.median(baseline) if baseline else 0.0
        candidate = FamilyDeviation(
            z=z_score,
            relative=relative,
            series=item,
            entity=item.edge_id(),
            index=index,
            value=float(item.values[index]),
            baseline=float(median),
            floored_z=floored_z,
            above_normal_median=above,
            normal_med_val=(float(stats["med_val"]) if stats and stats.get("med_val") is not None else None),
            normal_p90_val=(float(stats["p90_val"]) if stats and stats.get("p90_val") is not None else None),
            scale_floor=(float(stats["scale_floor"]) if stats and stats.get("scale_floor") is not None else None),
            level_gate_admitted=above,
        )
        if _better(candidate, best_any, config):
            best_any = candidate
        if (above or not config.level_gate) and _better(candidate, best_gated, config):
            best_gated = candidate
    if best_gated.present():
        best = best_gated
    elif best_any.present():
        best = best_any
        best.above_normal_median = False
        best.level_gate_admitted = not config.has_norm_stats()
    else:
        return SignalResult(name="edge.latency", present=False)
    item = best.series
    extras = {
        "robust_z": float(best.z),
        "signed_relative": float(best.relative),
        "value_at_window": float(best.value),
        "baseline_median": float(best.baseline),
        "floored_z": float(best.floored_z),
        "above_normal_median": 1.0 if best.above_normal_median else 0.0,
        "level_gate_admitted": 1.0 if best.level_gate_admitted else 0.0,
    }
    if best.normal_med_val is not None:
        extras["normal_med_val"] = float(best.normal_med_val)
    if best.normal_p90_val is not None:
        extras["normal_p90_val"] = float(best.normal_p90_val)
    if best.scale_floor is not None:
        extras["scale_floor"] = float(best.scale_floor)
    line = f"{item.edge_id()} latency {_pct(best.relative)} ({item.metric_id})"
    return SignalResult(
        name="edge.latency",
        value=abs(best.relative),
        extras=extras,
        metric_name=item.name,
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


# --------------------------------------------------------------------------- #
# P1: same-entity multi-signal alignment & lightweight trace topology
# --------------------------------------------------------------------------- #

# Primary metric patterns used by P1 entity-aligned profiles. Excluding JVM Eden/Survivor
# GC sawtooth series from primary memory attribution removes the dominant source of false
# entity selection in MEMORY windows.
P1_CPU_RE = re.compile(
    r"^(pct_usage|container_cpu_usage_seconds|system\.load\.1|system\.cpu\.pct_usage)$",
    re.IGNORECASE,
)
P1_MEM_PRIMARY_RE = re.compile(
    r"^(working_set_MB|container_memory_working_set_MB|max_usage_MB|system\.mem\.pct_usage)$",
    re.IGNORECASE,
)
P1_MEM_USAGE_RE = re.compile(r"^(usage_MB|container_memory_usage_MB)$", re.IGNORECASE)
P1_DISK_RE = re.compile(
    r"^(util|await|w_await|avg_q_sz|iowait|system\.disk\.pct_usage)$",
    re.IGNORECASE,
)
P1_NET_ERR_RE = re.compile(
    r"^(requests\.(grpc\.0\.|grpc\.200\.[1-9]|http\.0\.|http\.5)"
    r"|request_duration_milliseconds\.(grpc\.0\.|grpc\.200\.[1-9]|http\.0\.|http\.5))",
    re.IGNORECASE,
)
P1_NET_LAT_RE = re.compile(
    r"^(request_duration_milliseconds\.|Mean response time$)",
    re.IGNORECASE,
)
P1_NET_RETRANS_RE = re.compile(r"^tcp\.retrans_segs$", re.IGNORECASE)

P1_FEATURE_NAMES: Tuple[str, ...] = (
    "p1_cpu_pos_fz",
    "p1_cpu_pos_rel",
    "p1_cpu_on_lat_path_fz",
    "p1_cpu_on_lat_path_rel",
    "p1_cpu_pure_fz",
    "p1_cpu_over_mem",
    "p1_cpu_over_disk",
    "p1_mem_pos_fz",
    "p1_mem_pos_rel",
    "p1_mem_usage_fz",
    "p1_mem_on_lat_path_fz",
    "p1_mem_pure_fz",
    "p1_mem_over_cpu",
    "p1_mem_over_disk",
    "p1_disk_pos_fz",
    "p1_disk_pos_rel",
    "p1_disk_sub_hits",
    "p1_disk_pure_fz",
    "p1_disk_over_cpu",
    "p1_disk_over_mem",
    "p1_topo_callee_gap_ms",
    "p1_topo_callee_gap_quiet",
    "p1_topo_root_dur_ms",
    "p1_topo_leaf_self_ms",
    "p1_topo_edge_dur_ms",
    "p1_net_edge_lat_fz",
    "p1_net_edge_lat_rel",
    "p1_net_err_fz",
    "p1_net_err_rel",
    "p1_net_lat_fz",
    "p1_net_retrans_fz",
    "p1_total_err_spans",
)


def canonical_entity(entity: str) -> str:
    """Normalize a pod, service, or node identifier while keeping pod replica identity."""
    text = (entity or "").strip()
    if not text:
        return ""
    if text.startswith("node-"):
        return text.split(":")[0]
    text = re.sub(r"\.ts:\d+$", "", text)
    text = re.sub(r":\d+$", "", text)
    if ".source." in text or ".destination." in text:
        text = text.split(".")[0]
    text = re.sub(r"-(grpc|http)$", "", text)
    return text


def canonical_service(entity: str) -> str:
    """Map pod/service identifiers to the shared service stem for cross-modal joins."""
    text = canonical_entity(entity)
    if text.startswith("node-"):
        return text
    return re.sub(r"2?-\d+$", "", text)


def _signed_positive_rise(
    values: Sequence[float],
    index: int,
    metric_name: str,
    config: EgConfig,
) -> Tuple[float, float, float, float, float]:
    """Positive rise across the window minute and short lookahead (idx..idx+2).

    Returns ``(pos_rel, pos_fz, baseline_median, peak_value, abs_delta)``.
    Downweights rises that remain far below the D_tr NORMAL median when norm stats exist.
    """
    best_rel = 0.0
    best_fz = 0.0
    best_med = 0.0
    best_val = 0.0
    best_delta = 0.0
    stats = config.metric_stats(metric_name) or {}
    floor = float(stats.get("scale_floor") or 0.0)
    med_norm = stats.get("med_val")
    for step in (index, index + 1, index + 2):
        if step < 1 or step >= len(values):
            continue
        baseline = values[:index] if index >= 1 else values[:step]
        if not baseline:
            continue
        med = float(statistics.median(baseline))
        stdev = float(statistics.pstdev(baseline)) if len(baseline) >= 2 else 0.0
        val = float(values[step])
        delta = val - med
        if delta <= 0.0:
            continue
        if floor > 0.0:
            denom = abs(med) if abs(med) > 1e-6 else max(floor, 1e-6)
            divisor = max(stdev, floor)
        else:
            # Unfloored fallback (cross-domain / cold start without norm_stats): avoid
            # 1e-6 explosion on flat percentage or low-variance baseline series.
            is_pct = bool(re.search(r"pct|perc|percent|util|usage|busy", metric_name, re.I))
            fallback_floor = max(abs(med) * 0.05, 0.5 if is_pct else 0.05)
            denom = abs(med) if abs(med) > fallback_floor else fallback_floor
            divisor = max(stdev, fallback_floor)
        rel = delta / denom
        fz = delta / divisor
        if med_norm is not None and val < float(med_norm) * 0.5:
            fz *= 0.25
            rel *= 0.25
        if fz > best_fz or (fz == best_fz and rel > best_rel):
            best_fz = fz
            best_rel = max(best_rel, rel)
            best_med = med
            best_val = val
            best_delta = delta
        elif rel > best_rel:
            best_rel = rel
    return best_rel, best_fz, best_med, best_val, best_delta


def extract_trace_topology(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Lightweight trace topology: ``callee_of`` cross-pod gaps and ``on_lat_path``."""
    spans = parse_spans(record)
    by_id: Dict[str, Span] = {span.span_id: span for span in spans}
    children: Dict[str, List[Span]] = {}
    for span in spans:
        if span.parent_id in by_id:
            children.setdefault(span.parent_id, []).append(span)

    roots = [span for span in spans if span.parent_id not in by_id]
    max_root_dur = max((span.duration_ms for span in roots), default=0.0)

    on_lat_path_pods: List[str] = []
    on_lat_path_svcs: set = set()
    bottleneck_leaf_pod = ""
    bottleneck_leaf_self_ms = 0.0
    bottleneck_leaf_row = ""
    if roots:
        cur: Optional[Span] = max(roots, key=lambda item: item.duration_ms)
        seen: set = set()
        while cur is not None and cur.span_id not in seen:
            seen.add(cur.span_id)
            if cur.pod not in on_lat_path_pods:
                on_lat_path_pods.append(cur.pod)
            on_lat_path_svcs.add(canonical_service(cur.pod))
            kids = children.get(cur.span_id, [])
            self_ms = max(0.0, cur.duration_ms - sum(child.duration_ms for child in kids))
            if self_ms >= bottleneck_leaf_self_ms:
                bottleneck_leaf_self_ms = self_ms
                bottleneck_leaf_pod = cur.pod
                bottleneck_leaf_row = cur.label
            if not kids:
                break
            cur = max(kids, key=lambda item: item.duration_ms)

    pod_self_ms: Dict[str, float] = {}
    pod_err_spans: Dict[str, int] = {}
    pod_callee_gap_ms: Dict[str, float] = {}
    max_cross_gap_ms = 0.0
    max_cross_gap_caller = ""
    max_cross_gap_callee = ""
    max_cross_gap_row = ""
    max_cross_edge_dur_ms = 0.0
    total_err_spans = 0

    for span in spans:
        kids = children.get(span.span_id, [])
        sum_kids = sum(child.duration_ms for child in kids)
        self_ms = max(0.0, span.duration_ms - sum_kids)
        if self_ms > pod_self_ms.get(span.pod, 0.0):
            pod_self_ms[span.pod] = self_ms
        status_norm = span.status.strip().upper()
        if status_norm not in ("OK", "0", "200", "302", "UNSET", "NONE", ""):
            pod_err_spans[span.pod] = pod_err_spans.get(span.pod, 0) + 1
            total_err_spans += 1
        remote_kids = [child for child in kids if child.pod != span.pod]
        if remote_kids:
            gap = max(0.0, span.duration_ms - sum_kids)
            if gap > max_cross_gap_ms:
                slowest_child = max(remote_kids, key=lambda child: child.duration_ms)
                max_cross_gap_ms = gap
                max_cross_gap_caller = span.pod
                max_cross_gap_callee = slowest_child.pod
                max_cross_gap_row = span.label
            for child in remote_kids:
                if gap > pod_callee_gap_ms.get(child.pod, 0.0):
                    pod_callee_gap_ms[child.pod] = gap
                if child.duration_ms > max_cross_edge_dur_ms:
                    max_cross_edge_dur_ms = child.duration_ms

    return {
        "on_lat_path_pods": on_lat_path_pods,
        "on_lat_path_svcs": sorted(on_lat_path_svcs),
        "max_root_dur_ms": float(max_root_dur),
        "bottleneck_leaf_pod": bottleneck_leaf_pod,
        "bottleneck_leaf_self_ms": float(bottleneck_leaf_self_ms),
        "bottleneck_leaf_row": bottleneck_leaf_row,
        "max_cross_gap_ms": float(max_cross_gap_ms),
        "max_cross_gap_caller": max_cross_gap_caller,
        "max_cross_gap_callee": max_cross_gap_callee,
        "max_cross_gap_row": max_cross_gap_row,
        "max_cross_edge_dur_ms": float(max_cross_edge_dur_ms),
        "total_err_spans": int(total_err_spans),
        "pod_self_ms": pod_self_ms,
        "pod_err_spans": pod_err_spans,
        "pod_callee_gap_ms": pod_callee_gap_ms,
    }


def extract_p1_evidence(
    record: Mapping[str, Any],
    config: EgConfig,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Extract P1 same-entity multi-signal features and attributed entity summaries.

    Returns ``(p1_features, p1_entities)``. All evidence IDs recorded in ``p1_entities``
    come directly from the parsed metrics/spans/logs of the record.
    """
    ds = getattr(config, "dataset", "aiops2022")
    if ds == "aiops2021":
        return _extract_p1_evidence_aiops2021(record, config)
    if ds == "aiops2025":
        return _extract_p1_evidence_aiops2025(record, config)
    if ds == "nezha":
        return _extract_p1_evidence_nezha(record, config)
    topo = extract_trace_topology(record)
    on_path_pods = set(topo["on_lat_path_pods"])
    on_path_svcs = set(topo["on_lat_path_svcs"])

    pod_err_logs: Dict[str, int] = {}
    for _, pod, severity, _ in parse_logs(record):
        if severity in ERROR_SEVERITIES:
            pod_err_logs[pod] = pod_err_logs.get(pod, 0) + 1

    entities: Dict[str, Dict[str, Any]] = {}

    def _slot(entity_key: str) -> Dict[str, Any]:
        slot = entities.get(entity_key)
        if slot is None:
            slot = {
                "cpu_fz": 0.0,
                "cpu_rel": 0.0,
                "cpu_id": "",
                "cpu_metric": "",
                "cpu_med": 0.0,
                "cpu_val": 0.0,
                "mem_fz": 0.0,
                "mem_rel": 0.0,
                "mem_id": "",
                "mem_metric": "",
                "mem_med": 0.0,
                "mem_val": 0.0,
                "mem_usage_fz": 0.0,
                "disk_fz": 0.0,
                "disk_rel": 0.0,
                "disk_id": "",
                "disk_metric": "",
                "disk_med": 0.0,
                "disk_val": 0.0,
                "disk_sub_hits": 0.0,
                "lat_fz": 0.0,
                "lat_id": "",
                "edge_lat_fz": 0.0,
                "edge_lat_rel": 0.0,
                "edge_lat_id": "",
                "on_lat_path": 0.0,
                "self_ms": 0.0,
                "callee_gap_ms": 0.0,
                "err_spans": 0.0,
                "err_logs": 0.0,
            }
            entities[entity_key] = slot
        return slot

    edge_lat_fz_max = 0.0
    edge_lat_rel_max = 0.0
    edge_lat_callee = ""
    edge_lat_id = ""
    net_err_fz_max = 0.0
    net_err_rel_max = 0.0
    net_err_entity = ""
    net_err_id = ""
    net_lat_fz_max = 0.0
    net_lat_entity = ""
    net_lat_id = ""
    retrans_fz_max = 0.0

    for item in parse_metric_series(record):
        index = window_minute_index(record, item.timestamps)
        if index is None or index >= len(item.values):
            continue
        pos_rel, pos_fz, med, peak, _ = _signed_positive_rise(
            item.values, index, item.name, config
        )
        edge_id = item.edge_id()
        if "->" in edge_id:
            parts = edge_id.split("->")
            callee = canonical_entity(parts[1]) if len(parts) == 2 else canonical_entity(item.entity)
            if P1_NET_ERR_RE.search(item.name):
                if pos_fz > net_err_fz_max:
                    net_err_fz_max = pos_fz
                    net_err_entity = callee
                    net_err_id = item.metric_id
                if pos_rel > net_err_rel_max:
                    net_err_rel_max = pos_rel
            if P1_NET_LAT_RE.search(item.name):
                if pos_fz > edge_lat_fz_max:
                    edge_lat_fz_max = pos_fz
                    edge_lat_callee = callee
                    edge_lat_id = item.metric_id
                if pos_rel > edge_lat_rel_max:
                    edge_lat_rel_max = pos_rel
                slot = _slot(callee)
                if pos_fz > slot["edge_lat_fz"]:
                    slot["edge_lat_fz"] = pos_fz
                    slot["edge_lat_id"] = item.metric_id
                if pos_rel > slot["edge_lat_rel"]:
                    slot["edge_lat_rel"] = pos_rel
            continue

        e_key = canonical_entity(item.entity)
        if not e_key:
            continue
        slot = _slot(e_key)
        if P1_CPU_RE.search(item.name):
            if pos_fz > slot["cpu_fz"]:
                slot["cpu_fz"] = pos_fz
                slot["cpu_id"] = item.metric_id
                slot["cpu_metric"] = item.name
                slot["cpu_med"] = med
                slot["cpu_val"] = peak
            if pos_rel > slot["cpu_rel"]:
                slot["cpu_rel"] = pos_rel
        elif P1_MEM_PRIMARY_RE.search(item.name):
            if pos_fz > slot["mem_fz"]:
                slot["mem_fz"] = pos_fz
                slot["mem_id"] = item.metric_id
                slot["mem_metric"] = item.name
                slot["mem_med"] = med
                slot["mem_val"] = peak
            if pos_rel > slot["mem_rel"]:
                slot["mem_rel"] = pos_rel
        elif P1_MEM_USAGE_RE.search(item.name):
            if pos_fz > slot["mem_usage_fz"]:
                slot["mem_usage_fz"] = pos_fz
        elif P1_DISK_RE.search(item.name):
            if pos_fz > slot["disk_fz"]:
                slot["disk_fz"] = pos_fz
                slot["disk_id"] = item.metric_id
                slot["disk_metric"] = item.name
                slot["disk_med"] = med
                slot["disk_val"] = peak
            if pos_rel > slot["disk_rel"]:
                slot["disk_rel"] = pos_rel
            if pos_rel >= 1.0 or pos_fz >= 5.0:
                slot["disk_sub_hits"] += 1.0
        elif P1_NET_ERR_RE.search(item.name):
            if pos_fz > net_err_fz_max:
                net_err_fz_max = pos_fz
                net_err_entity = e_key
                net_err_id = item.metric_id
            if pos_rel > net_err_rel_max:
                net_err_rel_max = pos_rel
        elif P1_NET_LAT_RE.search(item.name):
            if pos_fz > net_lat_fz_max:
                net_lat_fz_max = pos_fz
                net_lat_entity = e_key
                net_lat_id = item.metric_id
            if pos_fz > slot["lat_fz"]:
                slot["lat_fz"] = pos_fz
                slot["lat_id"] = item.metric_id
        elif P1_NET_RETRANS_RE.search(item.name):
            if pos_fz > retrans_fz_max:
                retrans_fz_max = pos_fz

    for e_key, slot in entities.items():
        svc = canonical_service(e_key)
        slot["on_lat_path"] = 1.0 if (e_key in on_path_pods or svc in on_path_svcs) else 0.0
        slot["self_ms"] = float(topo["pod_self_ms"].get(e_key, 0.0))
        slot["callee_gap_ms"] = float(topo["pod_callee_gap_ms"].get(e_key, 0.0))
        slot["err_spans"] = float(topo["pod_err_spans"].get(e_key, 0))
        slot["err_logs"] = float(pod_err_logs.get(e_key, 0))

    def _best(key: str) -> Tuple[float, str, Dict[str, Any]]:
        best_val = 0.0
        best_ent = ""
        best_slot: Dict[str, Any] = {}
        for e_key, slot in entities.items():
            val = float(slot.get(key, 0.0))
            if val > best_val:
                best_val = val
                best_ent = e_key
                best_slot = slot
        return best_val, best_ent, best_slot

    cpu_fz_max, cpu_ent, cpu_slot = _best("cpu_fz")
    cpu_rel_max, _, _ = _best("cpu_rel")
    mem_fz_max, mem_ent, mem_slot = _best("mem_fz")
    mem_rel_max, _, _ = _best("mem_rel")
    mem_usage_fz_max, _, _ = _best("mem_usage_fz")
    disk_fz_max, disk_ent, disk_slot = _best("disk_fz")
    disk_rel_max, _, _ = _best("disk_rel")
    disk_hits_max, _, _ = _best("disk_sub_hits")

    onpath_cpu_fz = max(
        (float(s["cpu_fz"]) for s in entities.values() if float(s["on_lat_path"]) > 0.5),
        default=0.0,
    )
    onpath_cpu_rel = max(
        (float(s["cpu_rel"]) for s in entities.values() if float(s["on_lat_path"]) > 0.5),
        default=0.0,
    )
    onpath_mem_fz = max(
        (float(s["mem_fz"]) for s in entities.values() if float(s["on_lat_path"]) > 0.5),
        default=0.0,
    )

    same_ent_cpu_pure = max(
        (float(s["cpu_fz"]) / (1.0 + float(s["mem_fz"]) + float(s["disk_fz"])) for s in entities.values()),
        default=0.0,
    )
    same_ent_mem_pure = max(
        (float(s["mem_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["disk_fz"])) for s in entities.values()),
        default=0.0,
    )
    same_ent_disk_pure = max(
        (float(s["disk_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["mem_fz"])) for s in entities.values()),
        default=0.0,
    )

    max_cross_gap_ms = float(topo["max_cross_gap_ms"])
    callee_gap_quiet = max_cross_gap_ms / (1.0 + math.log1p(cpu_fz_max) + math.log1p(disk_fz_max))

    p1_features: Dict[str, float] = {
        "p1_cpu_pos_fz": float(cpu_fz_max),
        "p1_cpu_pos_rel": float(cpu_rel_max),
        "p1_cpu_on_lat_path_fz": float(onpath_cpu_fz),
        "p1_cpu_on_lat_path_rel": float(onpath_cpu_rel),
        "p1_cpu_pure_fz": float(same_ent_cpu_pure),
        "p1_cpu_over_mem": float(math.log1p(cpu_fz_max) - math.log1p(mem_fz_max)),
        "p1_cpu_over_disk": float(math.log1p(cpu_fz_max) - math.log1p(disk_fz_max)),
        "p1_mem_pos_fz": float(mem_fz_max),
        "p1_mem_pos_rel": float(mem_rel_max),
        "p1_mem_usage_fz": float(mem_usage_fz_max),
        "p1_mem_on_lat_path_fz": float(onpath_mem_fz),
        "p1_mem_pure_fz": float(same_ent_mem_pure),
        "p1_mem_over_cpu": float(math.log1p(mem_fz_max) - math.log1p(cpu_fz_max)),
        "p1_mem_over_disk": float(math.log1p(mem_fz_max) - math.log1p(disk_fz_max)),
        "p1_disk_pos_fz": float(disk_fz_max),
        "p1_disk_pos_rel": float(disk_rel_max),
        "p1_disk_sub_hits": float(disk_hits_max),
        "p1_disk_pure_fz": float(same_ent_disk_pure),
        "p1_disk_over_cpu": float(math.log1p(disk_fz_max) - math.log1p(cpu_fz_max)),
        "p1_disk_over_mem": float(math.log1p(disk_fz_max) - math.log1p(mem_fz_max)),
        "p1_topo_callee_gap_ms": max_cross_gap_ms,
        "p1_topo_callee_gap_quiet": float(callee_gap_quiet),
        "p1_topo_root_dur_ms": float(topo["max_root_dur_ms"]),
        "p1_topo_leaf_self_ms": float(topo["bottleneck_leaf_self_ms"]),
        "p1_topo_edge_dur_ms": float(topo["max_cross_edge_dur_ms"]),
        "p1_net_edge_lat_fz": float(edge_lat_fz_max),
        "p1_net_edge_lat_rel": float(edge_lat_rel_max),
        "p1_net_err_fz": float(net_err_fz_max),
        "p1_net_err_rel": float(net_err_rel_max),
        "p1_net_lat_fz": float(net_lat_fz_max),
        "p1_net_retrans_fz": float(retrans_fz_max),
        "p1_total_err_spans": float(topo["total_err_spans"]),
    }

    net_entity = (
        net_err_entity
        or topo["max_cross_gap_callee"]
        or edge_lat_callee
        or net_lat_entity
    )
    net_evidence_id = (
        net_err_id
        or topo["max_cross_gap_row"]
        or edge_lat_id
        or net_lat_id
    )
    p1_entities: Dict[str, Any] = {
        "CPU": {
            "entity": cpu_ent,
            "evidence_id": str(cpu_slot.get("cpu_id") or ""),
            "metric": str(cpu_slot.get("cpu_metric") or ""),
            "pos_fz": round(float(cpu_fz_max), 2),
            "pos_rel": round(float(cpu_slot.get("cpu_rel", 0.0)), 3),
            "med": round(float(cpu_slot.get("cpu_med", 0.0)), 4),
            "val": round(float(cpu_slot.get("cpu_val", 0.0)), 4),
            "on_lat_path": bool(float(cpu_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "MEMORY": {
            "entity": mem_ent,
            "evidence_id": str(mem_slot.get("mem_id") or ""),
            "metric": str(mem_slot.get("mem_metric") or ""),
            "pos_fz": round(float(mem_fz_max), 2),
            "pos_rel": round(float(mem_slot.get("mem_rel", 0.0)), 3),
            "med": round(float(mem_slot.get("mem_med", 0.0)), 4),
            "val": round(float(mem_slot.get("mem_val", 0.0)), 4),
            "on_lat_path": bool(float(mem_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "DISK": {
            "entity": disk_ent,
            "evidence_id": str(disk_slot.get("disk_id") or ""),
            "metric": str(disk_slot.get("disk_metric") or ""),
            "pos_fz": round(float(disk_fz_max), 2),
            "pos_rel": round(float(disk_slot.get("disk_rel", 0.0)), 3),
            "med": round(float(disk_slot.get("disk_med", 0.0)), 4),
            "val": round(float(disk_slot.get("disk_val", 0.0)), 4),
            "sub_hits": int(disk_slot.get("disk_sub_hits", 0.0)),
        },
        "NETWORK": {
            "entity": net_entity,
            "evidence_id": str(net_evidence_id),
            "callee_gap_ms": round(max_cross_gap_ms, 2),
            "callee_gap_edge": (
                f"{topo['max_cross_gap_caller']}->{topo['max_cross_gap_callee']}"
                if topo["max_cross_gap_caller"] and topo["max_cross_gap_callee"]
                else ""
            ),
            "callee_gap_row": str(topo["max_cross_gap_row"] or ""),
            "edge_lat_fz": round(float(edge_lat_fz_max), 2),
            "edge_lat_id": str(edge_lat_id),
            "net_err_fz": round(float(net_err_fz_max), 2),
            "net_err_id": str(net_err_id),
        },
        "topology": {
            "on_lat_path_pods": topo["on_lat_path_pods"][:6],
            "max_root_dur_ms": round(float(topo["max_root_dur_ms"]), 2),
            "bottleneck_leaf_pod": topo["bottleneck_leaf_pod"],
            "bottleneck_leaf_self_ms": round(float(topo["bottleneck_leaf_self_ms"]), 2),
            "bottleneck_leaf_row": str(topo["bottleneck_leaf_row"] or ""),
        },
    }
    return p1_features, p1_entities


# --------------------------------------------------------------------------- #
# AIOps 2021 directional level-vs-normal & 5-class (including JVM) P1 extractor
# --------------------------------------------------------------------------- #

AIOPS2021_CPU_RE = re.compile(r"(?<!JVM_)CPUCpuUtil|(?<!JVM_)CPULoad|CPUUserTime|CPUSysTime|CPUWio", re.I)
AIOPS2021_MEM_FREE_RE = re.compile(r"MEMFreeMem|MEMAvailable", re.I)
AIOPS2021_MEM_USED_RE = re.compile(r"MEMUsed|MEMUtil|MEMSwap", re.I)
AIOPS2021_JVM_HEAP_RE = re.compile(
    r"JVM_.*HeapMemory|HeapMemoryUsed|HeapMemoryUsage|OldGen|Survivor|Eden|PermGen|Metaspace", re.I
)
AIOPS2021_JVM_CPU_RE = re.compile(r"JVM_CPULoad|JVM_.*ThreadCount", re.I)
AIOPS2021_DISK_IO_RE = re.compile(
    r"DSKPercentBusy|DSKReadWrite|DSKRead\(|DSKWrite\(|DSKWTps|DSKRTps|LOCALDISK", re.I
)
AIOPS2021_DISK_FS_RE = re.compile(r"FSAvailable|FSInode|FILESYSTEM", re.I)
AIOPS2021_NET_BW_RE = re.compile(r"NETBandwidthUtil|NETKBTotal|NETPacket|NETWORK", re.I)
AIOPS2021_NET_ERR_RE = re.compile(r"RequestErrorCount|ErrorCount|NETDrop|NETErr", re.I)
AIOPS2021_LAT_RE = re.compile(r"MeanResponseTime|ResponseTime|Latency", re.I)
AIOPS2021_REQ_RE = re.compile(r"RequestCount", re.I)


def _aiops2021_family_patterns(patterns: Sequence[str]) -> Tuple[re.Pattern, int]:
    """Map P0 pattern tuple to AIOps2021 regex and anomaly direction (+1 rise, -1 drop)."""
    joined = " ".join(patterns)
    if "cpu" in joined.lower():
        return AIOPS2021_CPU_RE, +1
    if "mem" in joined.lower():
        return re.compile(r"MEMFreeMem|MEMAvailable|MEMUsed|MEMUtil|MEMSwap", re.I), -1
    if "disk" in joined.lower() or "await" in joined.lower():
        return re.compile(r"DSKPercentBusy|DSKReadWrite|DSKRead\(|DSKWrite\(|FSAvailable|FSInode|LOCALDISK|FILESYSTEM", re.I), +1
    if "latency" in joined.lower() or "duration" in joined.lower():
        return AIOPS2021_LAT_RE, +1
    return re.compile("|".join(patterns), re.I), +1


_BYTE_OR_LARGE_METRIC_RE = re.compile(
    r"bytes|heap|memoryworkingset|writtenbytes|readbytes|memfree|kb", re.I
)
_PCT_OR_RATE_METRIC_RE = re.compile(
    r"pct|rate|busy|util|wio|percent|usagerate", re.I
)


def _uncalibrated_series_floor(
    metric_name: str, values: Sequence[float], ref_med: float
) -> float:
    """Fallback denominator when per-metric D_tr NORMAL stats are absent."""
    prefix_spread = (
        max(abs(float(v) - ref_med) for v in values[:-1]) if len(values) >= 3 else 0.0
    )
    name = str(metric_name or "")
    max_abs = max((abs(float(v)) for v in values), default=0.0)
    if _BYTE_OR_LARGE_METRIC_RE.search(name) or max_abs > 1e5:
        unit_floor = max(abs(ref_med) * 0.25, 1e6)
    elif _PCT_OR_RATE_METRIC_RE.search(name) and "podresource.cpuusage" not in name.lower():
        unit_floor = max(abs(ref_med) * 0.10, 1.0)
    else:
        unit_floor = max(abs(ref_med) * 0.10, 0.05)
    return max(prefix_spread, unit_floor)


def _aiops2021_series_deviation(
    item: MetricSeries,
    config: EgConfig,
    direction: int,
) -> Tuple[float, float, float, float, float]:
    """Return ``(dir_level_z, abs_level_z, dir_rel, normal_med, extreme_val)``."""
    vs = [float(v) for v in item.values]
    if not vs:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    stats = config.metric_stats(item.name) or {}
    raw_floor = float(stats.get("scale_floor") or 0.0)
    has_calibrated = bool(stats) and raw_floor > 0.0
    if has_calibrated:
        med_n = float(stats["med_val"]) if stats.get("med_val") is not None else float(vs[0])
        floor = raw_floor
        denom = abs(med_n) if abs(med_n) > 1e-6 else floor
    else:
        med_n = float(statistics.median(vs[:-1])) if len(vs) >= 2 else float(vs[0])
        floor = _uncalibrated_series_floor(item.name, vs, med_n)
        denom = max(abs(med_n), floor)
    ext_val = max(vs) if direction > 0 else min(vs)
    dir_z = ((ext_val - med_n) * direction) / floor
    abs_z = max(abs(v - med_n) for v in vs) / floor
    dir_rel = ((ext_val - med_n) * direction) / denom
    return (
        min(max(dir_z, -500.0), 500.0),
        min(abs_z, 500.0),
        max(-50.0, min(50.0, dir_rel)),
        med_n,
        ext_val,
    )


def _best_metric_deviation_aiops2021(
    record: Mapping[str, Any],
    config: EgConfig,
    patterns: Sequence[str],
) -> FamilyDeviation:
    pat, default_dir = _aiops2021_family_patterns(patterns)
    best = FamilyDeviation()
    for item in parse_metric_series(record, dataset="aiops2021"):
        if not pat.search(item.name):
            continue
        direction = (
            -1
            if (AIOPS2021_MEM_FREE_RE.search(item.name) or AIOPS2021_DISK_FS_RE.search(item.name))
            else default_dir
        )
        dir_z, abs_z, dir_rel, med_n, ext_val = _aiops2021_series_deviation(item, config, direction)
        stats = config.metric_stats(item.name)
        candidate = FamilyDeviation(
            z=max(dir_z, 0.0),
            relative=dir_rel,
            series=item,
            entity=item.entity,
            index=len(item.values) - 1,
            value=ext_val,
            baseline=med_n,
            floored_z=max(dir_z, 0.0),
            above_normal_median=(dir_z > 0.0),
            normal_med_val=(float(stats["med_val"]) if stats and stats.get("med_val") is not None else None),
            normal_p90_val=(float(stats["p90_val"]) if stats and stats.get("p90_val") is not None else None),
            scale_floor=(float(stats["scale_floor"]) if stats and stats.get("scale_floor") is not None else None),
            level_gate_admitted=True,
        )
        if not best.present() or candidate.floored_z > best.floored_z:
            best = candidate
    return best


def _extract_p1_evidence_aiops2021(
    record: Mapping[str, Any],
    config: EgConfig,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Entity-level directional level-vs-normal & within-window P1 features for AIOps 2021."""
    topo = extract_trace_topology(record)
    on_path_svcs = set(topo["on_lat_path_pods"]) | set(topo["on_lat_path_svcs"])

    log_cnt = log_gc = log_err_kw = log_5xx = 0
    gc_entity = ""
    gc_id = ""
    svc_gc_logs: Dict[str, int] = {}
    for line in (record.get("logs") or "").split("\n"):
        m = LOG_LINE_AIOPS2021.search(line)
        if not m:
            continue
        log_cnt += 1
        lid = m.group(1)
        svc = m.group("pod").strip()
        lname = m.group("lname").strip().lower()
        msg = m.group("msg")
        if "gc" in lname:
            log_gc += 1
            svc_gc_logs[svc] = svc_gc_logs.get(svc, 0) + 1
            if not gc_id:
                gc_id = lid
                gc_entity = svc
        if AIOPS2021_GC_ERR_RE.search(msg):
            log_err_kw += 1
        if AIOPS2021_STATUS_ERR_RE.search(msg):
            log_5xx += 1

    entities: Dict[str, Dict[str, Any]] = {}

    def _slot(e_key: str) -> Dict[str, Any]:
        slot = entities.get(e_key)
        if slot is None:
            slot = {
                "cpu_fz": 0.0, "cpu_rel": 0.0, "cpu_wrel": 0.0, "cpu_id": "", "cpu_metric": "", "cpu_med": 0.0, "cpu_val": 0.0,
                "mem_fz": 0.0, "mem_rel": 0.0, "mem_wrel": 0.0, "mem_id": "", "mem_metric": "", "mem_med": 0.0, "mem_val": 0.0,
                "disk_fz": 0.0, "disk_rel": 0.0, "disk_wrel": 0.0, "disk_id": "", "disk_metric": "", "disk_med": 0.0, "disk_val": 0.0, "disk_sub_hits": 0.0,
                "disk_fs_fz": 0.0,
                "net_fz": 0.0, "net_rel": 0.0, "net_wrel": 0.0, "net_id": "", "net_metric": "", "net_med": 0.0, "net_val": 0.0,
                "net_err_fz": 0.0, "lat_fz": 0.0, "req_fz": 0.0,
                "jvm_heap_fz": 0.0, "jvm_cpu_fz": 0.0, "jvm_fz": 0.0, "jvm_rel": 0.0, "jvm_wrel": 0.0, "jvm_id": "", "jvm_metric": "", "jvm_med": 0.0, "jvm_val": 0.0,
                "on_lat_path": 0.0,
            }
            entities[e_key] = slot
        return slot

    def _update(slot: Dict[str, Any], prefix: str, item: MetricSeries, dir_z: float, dir_rel: float, w_rel: float, med_n: float, ext_val: float) -> None:
        fz = max(dir_z, 0.0)
        if fz > slot[f"{prefix}_fz"]:
            slot[f"{prefix}_fz"] = fz
            slot[f"{prefix}_id"] = item.metric_id
            slot[f"{prefix}_metric"] = item.name
            slot[f"{prefix}_med"] = med_n
            slot[f"{prefix}_val"] = ext_val
        if dir_rel > slot[f"{prefix}_rel"]:
            slot[f"{prefix}_rel"] = dir_rel
        if w_rel > slot[f"{prefix}_wrel"]:
            slot[f"{prefix}_wrel"] = w_rel

    for item in parse_metric_series(record, dataset="aiops2021"):
        e_key = canonical_entity(item.entity) or "unknown"
        slot = _slot(e_key)
        vs = [float(v) for v in item.values]
        if not vs:
            continue
        if AIOPS2021_JVM_HEAP_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            slot["jvm_heap_fz"] = max(slot["jvm_heap_fz"], max(dz, 0.0))
            _update(slot, "jvm", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_JVM_CPU_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            slot["jvm_cpu_fz"] = max(slot["jvm_cpu_fz"], max(dz, 0.0))
            _update(slot, "jvm", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_CPU_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "cpu", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_MEM_FREE_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, -1)
            wr = (vs[0] - vs[-1]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "mem", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_MEM_USED_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "mem", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_DISK_IO_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "disk", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
            if dz >= 3.0 or dr >= 0.5:
                slot["disk_sub_hits"] += 1.0
        elif AIOPS2021_DISK_FS_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, -1)
            wr = (vs[0] - vs[-1]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            slot["disk_fs_fz"] = max(slot["disk_fs_fz"], max(dz, 0.0))
            _update(slot, "disk", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
            if dz >= 3.0 or dr >= 0.2:
                slot["disk_sub_hits"] += 1.0
        elif AIOPS2021_NET_BW_RE.search(item.name):
            dz, _, dr, mn, ev = _aiops2021_series_deviation(item, config, +1)
            wr = (vs[-1] - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "net", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev)
        elif AIOPS2021_NET_ERR_RE.search(item.name):
            dz, _, _, _, _ = _aiops2021_series_deviation(item, config, +1)
            slot["net_err_fz"] = max(slot["net_err_fz"], max(dz, 0.0))
        elif AIOPS2021_LAT_RE.search(item.name):
            dz, _, _, _, _ = _aiops2021_series_deviation(item, config, +1)
            slot["lat_fz"] = max(slot["lat_fz"], max(dz, 0.0))
        elif AIOPS2021_REQ_RE.search(item.name):
            dz, _, _, _, _ = _aiops2021_series_deviation(item, config, -1)
            slot["req_fz"] = max(slot["req_fz"], max(dz, 0.0))

    for e_key, slot in entities.items():
        slot["on_lat_path"] = 1.0 if (e_key in on_path_svcs or canonical_service(e_key) in on_path_svcs) else 0.0

    def _best(key: str) -> Tuple[float, str, Dict[str, Any]]:
        bv, be, bs = 0.0, "", {}
        for ek, sl in entities.items():
            v = float(sl.get(key, 0.0))
            if v > bv:
                bv, be, bs = v, ek, sl
        return bv, be, bs

    cpu_fz, cpu_ent, cpu_slot = _best("cpu_fz")
    cpu_rel, _, _ = _best("cpu_rel")
    cpu_wrel, _, _ = _best("cpu_wrel")
    mem_fz, mem_ent, mem_slot = _best("mem_fz")
    mem_rel, _, _ = _best("mem_rel")
    mem_wrel, _, _ = _best("mem_wrel")
    disk_fz, disk_ent, disk_slot = _best("disk_fz")
    disk_rel, _, _ = _best("disk_rel")
    disk_wrel, _, _ = _best("disk_wrel")
    disk_fs_fz, _, _ = _best("disk_fs_fz")
    disk_hits, _, _ = _best("disk_sub_hits")
    net_fz, net_ent, net_slot = _best("net_fz")
    net_rel, _, _ = _best("net_rel")
    net_wrel, _, _ = _best("net_wrel")
    net_err_fz, _, _ = _best("net_err_fz")
    lat_fz, _, _ = _best("lat_fz")
    req_fz, _, _ = _best("req_fz")
    jvm_fz, jvm_ent, jvm_slot = _best("jvm_fz")
    jvm_heap_fz, _, _ = _best("jvm_heap_fz")
    jvm_cpu_fz, _, _ = _best("jvm_cpu_fz")
    jvm_rel, _, _ = _best("jvm_rel")
    jvm_wrel, _, _ = _best("jvm_wrel")

    spans = parse_spans(record)
    durs = sorted(float(s.duration_ms) for s in spans)
    trace_p95 = durs[int(0.95 * (len(durs) - 1))] if durs else 0.0
    trace_max = durs[-1] if durs else 0.0

    cpu_pure = max((float(s["cpu_fz"]) / (1.0 + float(s["mem_fz"]) + float(s["disk_fz"]) + float(s["jvm_fz"])) for s in entities.values()), default=0.0)
    mem_pure = max((float(s["mem_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["disk_fz"]) + float(s["jvm_fz"])) for s in entities.values()), default=0.0)
    disk_pure = max((float(s["disk_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["mem_fz"]) + float(s["jvm_fz"])) for s in entities.values()), default=0.0)
    jvm_pure = max((float(s["jvm_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["mem_fz"]) + float(s["disk_fz"])) for s in entities.values()), default=0.0)

    max_cross_gap_ms = float(topo["max_cross_gap_ms"])
    callee_gap_quiet = max_cross_gap_ms / (1.0 + math.log1p(cpu_fz) + math.log1p(disk_fz))

    p1_features: Dict[str, float] = {
        "p1_cpu_pos_fz": float(cpu_fz),
        "p1_cpu_pos_rel": float(cpu_rel),
        "p1_cpu_wrel": float(cpu_wrel),
        "p1_cpu_pure_fz": float(cpu_pure),
        "p1_cpu_over_mem": float(math.log1p(cpu_fz) - math.log1p(mem_fz)),
        "p1_cpu_over_disk": float(math.log1p(cpu_fz) - math.log1p(disk_fz)),
        "p1_cpu_over_jvm": float(math.log1p(cpu_fz) - math.log1p(jvm_fz)),
        "p1_mem_pos_fz": float(mem_fz),
        "p1_mem_pos_rel": float(mem_rel),
        "p1_mem_wrel": float(mem_wrel),
        "p1_mem_pure_fz": float(mem_pure),
        "p1_mem_over_cpu": float(math.log1p(mem_fz) - math.log1p(cpu_fz)),
        "p1_mem_over_disk": float(math.log1p(mem_fz) - math.log1p(disk_fz)),
        "p1_mem_over_jvm": float(math.log1p(mem_fz) - math.log1p(jvm_fz)),
        "p1_disk_pos_fz": float(disk_fz),
        "p1_disk_pos_rel": float(disk_rel),
        "p1_disk_wrel": float(disk_wrel),
        "p1_disk_fs_fz": float(disk_fs_fz),
        "p1_disk_sub_hits": float(disk_hits),
        "p1_disk_pure_fz": float(disk_pure),
        "p1_disk_over_cpu": float(math.log1p(disk_fz) - math.log1p(cpu_fz)),
        "p1_disk_over_mem": float(math.log1p(disk_fz) - math.log1p(mem_fz)),
        "p1_jvm_pos_fz": float(jvm_fz),
        "p1_jvm_heap_fz": float(jvm_heap_fz),
        "p1_jvm_cpu_fz": float(jvm_cpu_fz),
        "p1_jvm_pos_rel": float(jvm_rel),
        "p1_jvm_wrel": float(jvm_wrel),
        "p1_jvm_pure_fz": float(jvm_pure),
        "p1_jvm_over_cpu": float(math.log1p(jvm_fz) - math.log1p(cpu_fz)),
        "p1_jvm_over_mem": float(math.log1p(jvm_fz) - math.log1p(mem_fz)),
        "p1_log_cnt": float(log_cnt),
        "p1_log_gc_cnt": float(log_gc),
        "p1_log_err_kw_cnt": float(log_err_kw),
        "p1_log_5xx_cnt": float(log_5xx),
        "p1_net_bw_fz": float(net_fz),
        "p1_net_bw_rel": float(net_rel),
        "p1_net_bw_wrel": float(net_wrel),
        "p1_net_err_fz": float(net_err_fz),
        "p1_net_lat_fz": float(lat_fz),
        "p1_net_req_drop_fz": float(req_fz),
        "p1_topo_callee_gap_ms": max_cross_gap_ms,
        "p1_topo_callee_gap_quiet": float(callee_gap_quiet),
        "p1_topo_root_dur_ms": float(topo["max_root_dur_ms"]),
        "p1_topo_leaf_self_ms": float(topo["bottleneck_leaf_self_ms"]),
        "p1_topo_edge_dur_ms": float(topo["max_cross_edge_dur_ms"]),
        "p1_trace_p95_dur_ms": float(trace_p95),
        "p1_trace_max_dur_ms": float(trace_max),
        "p1_trace_span_cnt": float(len(spans)),
    }

    p1_entities: Dict[str, Any] = {
        "CPU": {
            "entity": cpu_ent,
            "evidence_id": str(cpu_slot.get("cpu_id") or ""),
            "metric": str(cpu_slot.get("cpu_metric") or ""),
            "pos_fz": round(float(cpu_fz), 2),
            "pos_rel": round(float(cpu_slot.get("cpu_rel", 0.0)), 3),
            "med": round(float(cpu_slot.get("cpu_med", 0.0)), 4),
            "val": round(float(cpu_slot.get("cpu_val", 0.0)), 4),
            "on_lat_path": bool(float(cpu_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "MEMORY": {
            "entity": mem_ent,
            "evidence_id": str(mem_slot.get("mem_id") or ""),
            "metric": str(mem_slot.get("mem_metric") or ""),
            "pos_fz": round(float(mem_fz), 2),
            "pos_rel": round(float(mem_slot.get("mem_rel", 0.0)), 3),
            "med": round(float(mem_slot.get("mem_med", 0.0)), 4),
            "val": round(float(mem_slot.get("mem_val", 0.0)), 4),
            "on_lat_path": bool(float(mem_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "DISK": {
            "entity": disk_ent,
            "evidence_id": str(disk_slot.get("disk_id") or ""),
            "metric": str(disk_slot.get("disk_metric") or ""),
            "pos_fz": round(float(disk_fz), 2),
            "pos_rel": round(float(disk_slot.get("disk_rel", 0.0)), 3),
            "med": round(float(disk_slot.get("disk_med", 0.0)), 4),
            "val": round(float(disk_slot.get("disk_val", 0.0)), 4),
            "sub_hits": int(disk_slot.get("disk_sub_hits", 0.0)),
        },
        "JVM": {
            "entity": jvm_ent or gc_entity,
            "evidence_id": str(jvm_slot.get("jvm_id") or gc_id),
            "metric": str(jvm_slot.get("jvm_metric") or ("gc_log" if gc_id else "")),
            "pos_fz": round(float(jvm_fz), 2),
            "pos_rel": round(float(jvm_slot.get("jvm_rel", 0.0)), 3),
            "med": round(float(jvm_slot.get("jvm_med", 0.0)), 4),
            "val": round(float(jvm_slot.get("jvm_val", 0.0)), 4),
            "gc_logs": int(log_gc),
            "on_lat_path": bool(float(jvm_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "NETWORK": {
            "entity": net_ent or topo["max_cross_gap_callee"],
            "evidence_id": str(net_slot.get("net_id") or topo["max_cross_gap_row"] or ""),
            "callee_gap_ms": round(max_cross_gap_ms, 2),
            "callee_gap_edge": (
                f"{topo['max_cross_gap_caller']}->{topo['max_cross_gap_callee']}"
                if topo["max_cross_gap_caller"] and topo["max_cross_gap_callee"]
                else ""
            ),
            "callee_gap_row": str(topo["max_cross_gap_row"] or ""),
            "edge_lat_fz": round(float(net_fz), 2),
            "edge_lat_id": str(net_slot.get("net_id") or ""),
            "net_err_fz": round(float(net_err_fz), 2),
            "net_err_id": "",
        },
        "topology": {
            "on_lat_path_pods": topo["on_lat_path_pods"][:6],
            "max_root_dur_ms": round(float(topo["max_root_dur_ms"]), 2),
            "bottleneck_leaf_pod": topo["bottleneck_leaf_pod"],
            "bottleneck_leaf_self_ms": round(float(topo["bottleneck_leaf_self_ms"]), 2),
            "bottleneck_leaf_row": str(topo["bottleneck_leaf_row"] or ""),
        },
    }
    return p1_features, p1_entities


# --------------------------------------------------------------------------- #
# AIOps 2025 7-class metric parsing & P1 evidence extraction
# --------------------------------------------------------------------------- #

AIOPS2025_CANONICAL_SINGLE: Dict[str, str] = {
    "pod_cpu_usage": "PodResource.CPUUsage",
    "pod_memory_working_set_bytes": "PodResource.MemoryWorkingSetBytes",
    "pod_processes": "PodResource.Processes",
    "node_memory_usage_rate": "NodeMemory.UsageRate",
    "node_memory_MemAvailable_bytes": "NodeMemory.MemAvailableBytes",
    "node_filesystem_usage_rate": "NodeFilesystem.UsageRate",
    "node_filesystem_free_bytes": "NodeFilesystem.FreeBytes",
    "node_disk_written_bytes_total": "NodeDiskIO.WrittenBytesTotal",
    "node_disk_write_time_seconds_total": "NodeDiskIO.WriteTimeSecondsTotal",
    "node_disk_read_bytes_total": "NodeDiskIO.ReadBytesTotal",
    "timeout": "ServiceTraffic.Timeout",
    "error": "ServiceTraffic.Error",
    "client_error": "ServiceTraffic.ClientError",
    "request": "ServiceTraffic.Request",
    "response": "ServiceTraffic.Response",
}

AIOPS2025_CPU_RE = re.compile(r"^(?:node_cpu_usage_rate|PodResource\.CPUUsage)$", re.I)
AIOPS2025_MEM_USED_RE = re.compile(r"^(?:NodeMemory\.UsageRate|PodResource\.MemoryWorkingSetBytes)$", re.I)
AIOPS2025_MEM_FREE_RE = re.compile(r"^NodeMemory\.MemAvailableBytes$", re.I)
AIOPS2025_DISK_UP_RE = re.compile(
    r"^(?:io_util|NodeFilesystem\.UsageRate|NodeDiskIO\.(?:WrittenBytesTotal|WriteTimeSecondsTotal|ReadBytesTotal|ReadTimeSecondsTotal)|pod_fs_reads_bytes)$",
    re.I,
)
AIOPS2025_DISK_FREE_RE = re.compile(r"^NodeFilesystem\.FreeBytes$", re.I)
AIOPS2025_LAT_RE = re.compile(r"^(?:ServiceLatency\.(?:RRT|RRTMax)|Max)$", re.I)
AIOPS2025_ERR_METRIC_RE = re.compile(
    r"^(?:ServiceErrorRatio\.(?:ErrorRatio|ServerErrorRatio|ClientErrorRatio)|ServiceTraffic\.(?:Error|ServerError|ClientError))$",
    re.I,
)
AIOPS2025_TIMEOUT_RE = re.compile(r"^ServiceTraffic\.Timeout$", re.I)
AIOPS2025_PROC_RE = re.compile(r"^PodResource\.Processes$", re.I)

AIOPS2025_LOG_RE = re.compile(
    r"^\[(L\d+)\]\s+timestamp=.*?pod_name=([^,]+),\s*node_name=([^,]+),\s*log_name=([^,]+),\s*(?:severity=([^,]+),\s*)?(?:count=(\d+),\s*)?message=(.*)$"
)
AIOPS2025_JVM_KW_RE = re.compile(
    r"java\.|byteman|chaos agent|attach listener|outofmemory|gc overhead|full gc|allocation failure|adservice.*exception|jvm"
    r"|rule\.execute|gchelper|transformlistener|agent failed to start|adservice--(?:gc|stress|latency|cpu|mem|oom)",
    re.I,
)
AIOPS2025_PORT_KW_RE = re.compile(
    r"connection refused|connect: connection refused|failed to retrieve|unavailable|target port|no such host|dial tcp|econnrefused|bind",
    re.I,
)
AIOPS2025_CODE_KW_RE = re.compile(
    r"request error|exception|traceback|nullpointer|runtimeerror|status[=:\s]+500|internal server error|checkout|panic",
    re.I,
)
AIOPS2025_DNS_NET_KW_RE = re.compile(
    r"dns|no such host|lookup|timeout|deadline exceeded|corrupt|packet|transport is closing|connection reset|broken pipe",
    re.I,
)
AIOPS2025_SPAN_STATUS_RE = re.compile(r"status(?:_code)?=([^,\s]+)")
AIOPS2025_SPAN_POD_RE = re.compile(r"pod_name=([^,\s]+)")
AIOPS2025_SPAN_SVC_RE = re.compile(r"service_name=([^,\s]+)")


def _clean_aiops2025_entity(raw: str) -> str:
    ent = str(raw or "").strip().split(",")[0].strip()
    if "/" in ent:
        ent = ent.rsplit("/", 1)[-1].strip()
    return ent


def _parse_metric_series_aiops2025(
    record: Mapping[str, Any],
    timeseries: Sequence[Sequence[float]],
    cursor: List[int],
) -> List[MetricSeries]:
    series: List[MetricSeries] = []
    for line in split_metric_lines(record.get("metrics") or ""):
        if not line.startswith("[M"):
            continue
        ts_match = METRIC_LINE_TS.search(line)
        tokens = [t.strip() for t in ts_match.group(2).split(",") if t.strip()] if ts_match else []
        dt = ts_match.group(1) if ts_match else ""
        pod_match = METRIC_POD_NAME.search(line)
        svc_match = METRIC_SERVICE_NAME.search(line)
        node_match = METRIC_NODE_NAME.search(line)
        if pod_match:
            entity = _clean_aiops2025_entity(pod_match.group(1))
        elif svc_match:
            entity = _clean_aiops2025_entity(svc_match.group(1))
        elif node_match:
            entity = _clean_aiops2025_entity(node_match.group(1))
        else:
            entity = ""
        host_node = _clean_aiops2025_entity(node_match.group(1)) if node_match else ""
        gm = re.search(r"metric_name=([^\s,(]+)", line)
        base_grp = gm.group(1).split("[")[0].strip() if gm else ""
        values_by_id = fill_series_values(line, timeseries, cursor)
        grouped = METRIC_VALUES_GROUPED.search(line)
        if grouped:
            for match in METRIC_NAMED_SERIES.finditer(grouped.group(1)):
                mid = match.group(1)
                sname = match.group(2).strip()
                vals = values_by_id.get(mid)
                if not vals:
                    continue
                full_name = f"{base_grp}.{sname}" if base_grp else sname
                series.append(
                    MetricSeries(
                        metric_id=mid,
                        name=full_name,
                        entity=entity,
                        values=vals,
                        timestamps=_stamp_timestamps(tokens, dt, len(vals)),
                        source_key=entity,
                        host_node=host_node,
                    )
                )
        else:
            single_id = METRIC_SINGLE_ID.match(line)
            if single_id:
                mid = single_id.group(1)
                vals = values_by_id.get(mid)
                if not vals:
                    continue
                canon_name = AIOPS2025_CANONICAL_SINGLE.get(base_grp, base_grp)
                series.append(
                    MetricSeries(
                        metric_id=mid,
                        name=canon_name,
                        entity=entity,
                        values=vals,
                        timestamps=_stamp_timestamps(tokens, dt, len(vals)),
                        source_key=entity,
                        host_node=host_node,
                    )
                )
    return series


def _aiops2025_family_patterns(patterns: Sequence[str]) -> Tuple[re.Pattern, int]:
    joined = "|".join(patterns)
    if "cpu" in joined.lower():
        return AIOPS2025_CPU_RE, +1
    if "mem" in joined.lower():
        return re.compile(r"^(?:NodeMemory\.(?:UsageRate|MemAvailableBytes)|PodResource\.MemoryWorkingSetBytes)$", re.I), +1
    if "disk" in joined.lower() or "io" in joined.lower():
        return re.compile(
            r"^(?:io_util|NodeFilesystem\.(?:UsageRate|FreeBytes)|NodeDiskIO\.(?:WrittenBytesTotal|WriteTimeSecondsTotal|ReadBytesTotal|ReadTimeSecondsTotal)|pod_fs_reads_bytes)$",
            re.I,
        ), +1
    if "serviceerrorratio" in joined.lower() or "timeout" in joined.lower():
        return re.compile(
            r"^(?:ServiceLatency\.(?:RRT|RRTMax)|ServiceErrorRatio\..*|ServiceTraffic\.(?:Timeout|Error|ServerError|ClientError))$",
            re.I,
        ), +1
    return AIOPS2025_LAT_RE, +1


def _aiops2025_series_deviation(
    item: MetricSeries,
    config: EgConfig,
    direction: int,
) -> Tuple[float, float, float, float, float, float]:
    """Return ``(best_dir_z, abs_z, best_dir_rel, ref_med, ext_val, jump_z)`` for AIOps 2025.

    Combines cross-window level z-score against D_tr NORMAL with within-window peak-over-baseline
    jump z-score (using per-metric within-window p95_abs_delta) so sudden node memory/CPU spikes
    on low-baseline nodes are not masked by cross-node baseline variance or late-point recovery.
    """
    level_z, abs_z, level_rel, med_n, ext_val = _aiops2021_series_deviation(item, config, direction)
    vs = [float(v) for v in item.values]
    if len(vs) < 3:
        return level_z, abs_z, level_rel, med_n, ext_val, 0.0
    split_idx = max(1, len(vs) - 2)
    base_med = float(statistics.median(vs[:split_idx]))
    tail = vs[split_idx:]
    peak_val = max(tail) if direction > 0 else min(tail)
    raw_jump = direction * (peak_val - base_med)
    stats = config.metric_stats(item.name) or {}
    raw_within_floor = float(stats.get("p95_abs_delta") or 0.0)
    if raw_within_floor > 0.0:
        within_floor = max(raw_within_floor, abs(base_med) * 0.02, 1e-6)
        jump_rel = max(-50.0, min(50.0, raw_jump / max(abs(base_med), 1e-6)))
    else:
        within_floor = _uncalibrated_series_floor(item.name, vs, base_med)
        jump_rel = max(-50.0, min(50.0, raw_jump / max(abs(base_med), within_floor)))
    jump_z = max(-500.0, min(500.0, raw_jump / within_floor))
    if jump_z > level_z:
        return jump_z, max(abs_z, abs(jump_z)), max(level_rel, jump_rel), base_med, peak_val, max(jump_z, 0.0)
    return level_z, max(abs_z, abs(jump_z)), max(level_rel, jump_rel), med_n, ext_val, max(jump_z, 0.0)


def _best_metric_deviation_aiops2025(
    record: Mapping[str, Any],
    config: EgConfig,
    patterns: Sequence[str],
) -> FamilyDeviation:
    pat, default_dir = _aiops2025_family_patterns(patterns)
    best = FamilyDeviation()
    for item in parse_metric_series(record, dataset="aiops2025"):
        if not pat.search(item.name):
            continue
        direction = (
            -1
            if (AIOPS2025_MEM_FREE_RE.search(item.name) or AIOPS2025_DISK_FREE_RE.search(item.name))
            else default_dir
        )
        dir_z, _, dir_rel, med_n, ext_val, _ = _aiops2025_series_deviation(item, config, direction)
        stats = config.metric_stats(item.name)
        candidate = FamilyDeviation(
            series=item,
            entity=item.entity,
            index=len(item.values) - 1,
            z=dir_z,
            relative=dir_rel,
            value=ext_val,
            baseline=med_n,
            floored_z=max(dir_z, 0.0),
            above_normal_median=(dir_z > 0.0),
            normal_med_val=(float(stats["med_val"]) if stats and stats.get("med_val") is not None else None),
            normal_p90_val=(float(stats["p90_val"]) if stats and stats.get("p90_val") is not None else None),
            scale_floor=(float(stats["scale_floor"]) if stats and stats.get("scale_floor") is not None else None),
            level_gate_admitted=(dir_z > 0.0),
        )
        if not best.present() or candidate.floored_z > best.floored_z:
            best = candidate
    return best


def _extract_p1_evidence_aiops2025(
    record: Mapping[str, Any],
    config: EgConfig,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Entity-level metric + log + trace-status P1 features for AIOps 2025 (7-class)."""
    topo = extract_trace_topology(record)
    on_path_svcs = set(topo["on_lat_path_pods"]) | set(topo["on_lat_path_svcs"])

    log_cnt = 0
    log_err_sev = 0
    log_warn_sev = 0
    log_net_err = 0
    log_net_warn = 0
    log_err_file = 0
    log_err_file_sev_err = 0
    log_slow_file = 0
    log_jvm_kw = 0
    log_port_kw = 0
    log_code_kw = 0
    log_dns_kw = 0
    jvm_log_id = jvm_log_ent = ""
    code_log_id = code_log_ent = ""
    port_log_id = port_log_ent = ""
    net_log_id = net_log_ent = ""

    for line in (record.get("logs") or "").split("\n"):
        m = AIOPS2025_LOG_RE.search(line)
        if not m:
            continue
        lid = m.group(1)
        pod = _clean_aiops2025_entity(m.group(2))
        lname = m.group(4).strip().lower()
        sev = (m.group(5) or "").strip().upper()
        cnt = int(m.group(6)) if m.group(6) else 1
        msg = m.group(7) or ""
        log_cnt += cnt
        if sev in ("ERROR", "FATAL", "CRITICAL"):
            log_err_sev += cnt
        elif sev in ("WARNING", "WARN"):
            log_warn_sev += cnt
        if lname == "network_log":
            if sev in ("ERROR", "FATAL", "CRITICAL"):
                log_net_err += cnt
                if not net_log_id:
                    net_log_id, net_log_ent = lid, pod
            elif sev in ("WARNING", "WARN"):
                log_net_warn += cnt
                if not port_log_id:
                    port_log_id, port_log_ent = lid, pod
        elif lname == "error_log":
            log_err_file += cnt
            if sev in ("ERROR", "FATAL", "CRITICAL"):
                log_err_file_sev_err += cnt
                if not code_log_id:
                    code_log_id, code_log_ent = lid, pod
            elif not jvm_log_id:
                jvm_log_id, jvm_log_ent = lid, pod
        elif lname == "slow_log":
            log_slow_file += cnt
            if not jvm_log_id:
                jvm_log_id, jvm_log_ent = lid, pod
        if AIOPS2025_JVM_KW_RE.search(msg):
            log_jvm_kw += cnt
            if not jvm_log_id:
                jvm_log_id, jvm_log_ent = lid, pod
        if AIOPS2025_PORT_KW_RE.search(msg):
            log_port_kw += cnt
            if not port_log_id:
                port_log_id, port_log_ent = lid, pod
        if AIOPS2025_CODE_KW_RE.search(msg):
            log_code_kw += cnt
            if not code_log_id:
                code_log_id, code_log_ent = lid, pod
        if AIOPS2025_DNS_NET_KW_RE.search(msg):
            log_dns_kw += cnt
            if not net_log_id:
                net_log_id, net_log_ent = lid, pod

    spans = parse_spans(record)
    durs = sorted(float(s.duration_ms) for s in spans)
    trace_p95 = durs[int(0.95 * (len(durs) - 1))] if durs else 0.0
    trace_max = durs[-1] if durs else 0.0
    st_500 = st_1 = st_2 = st_4 = st_9 = st_13 = st_14 = st_404 = st_err_total = 0
    code_span_id = code_span_ent = ""
    port_span_id = port_span_ent = ""
    jvm_span_id = jvm_span_ent = ""
    for line in (record.get("traces") or "").split("\n"):
        if not line.startswith("[T"):
            continue
        sm = AIOPS2025_SPAN_STATUS_RE.search(line)
        if not sm:
            continue
        code = sm.group(1).strip()
        if code in ("0", "200", "302", "OK", "ok"):
            continue
        st_err_total += 1
        tid = line[1:line.find("]")]
        pm = AIOPS2025_SPAN_POD_RE.search(line)
        svm = AIOPS2025_SPAN_SVC_RE.search(line)
        ent = _clean_aiops2025_entity(pm.group(1) if pm else (svm.group(1) if svm else ""))
        if code == "500":
            st_500 += 1
            if not code_span_id:
                code_span_id, code_span_ent = tid, ent
        elif code == "1":
            st_1 += 1
            if not code_span_id:
                code_span_id, code_span_ent = tid, ent
        elif code == "2":
            st_2 += 1
            if not jvm_span_id:
                jvm_span_id, jvm_span_ent = tid, ent
        elif code == "4":
            st_4 += 1
            if not jvm_span_id:
                jvm_span_id, jvm_span_ent = tid, ent
        elif code == "9":
            st_9 += 1
        elif code == "13":
            st_13 += 1
            if not port_span_id:
                port_span_id, port_span_ent = tid, ent
        elif code == "14":
            st_14 += 1
            if not port_span_id:
                port_span_id, port_span_ent = tid, ent
        elif code == "404":
            st_404 += 1
            if not code_span_id:
                code_span_id, code_span_ent = tid, ent

    entities: Dict[str, Dict[str, Any]] = {}

    def _slot(e_key: str) -> Dict[str, Any]:
        slot = entities.get(e_key)
        if slot is None:
            slot = {
                "cpu_fz": 0.0, "cpu_rel": 0.0, "cpu_wrel": 0.0, "cpu_jump_z": 0.0, "cpu_id": "", "cpu_metric": "", "cpu_med": 0.0, "cpu_val": 0.0,
                "mem_fz": 0.0, "mem_rel": 0.0, "mem_wrel": 0.0, "mem_jump_z": 0.0, "mem_id": "", "mem_metric": "", "mem_med": 0.0, "mem_val": 0.0,
                "disk_fz": 0.0, "disk_rel": 0.0, "disk_wrel": 0.0, "disk_jump_z": 0.0, "disk_id": "", "disk_metric": "", "disk_med": 0.0, "disk_val": 0.0,
                "disk_fs_fz": 0.0, "disk_sub_hits": 0.0,
                "lat_fz": 0.0, "lat_rel": 0.0, "lat_id": "", "lat_metric": "", "lat_med": 0.0, "lat_val": 0.0,
                "err_fz": 0.0, "err_id": "", "err_metric": "", "err_med": 0.0, "err_val": 0.0,
                "timeout_fz": 0.0, "timeout_id": "", "timeout_metric": "", "timeout_med": 0.0, "timeout_val": 0.0,
                "proc_fz": 0.0, "proc_id": "", "proc_metric": "", "proc_med": 0.0, "proc_val": 0.0,
                "on_lat_path": 0.0,
            }
            entities[e_key] = slot
        return slot

    def _update(slot: Dict[str, Any], prefix: str, item: MetricSeries, dir_z: float, dir_rel: float, w_rel: float, med_n: float, ext_val: float, jump_z: float = 0.0) -> None:
        fz = max(dir_z, 0.0)
        if fz > slot[f"{prefix}_fz"]:
            slot[f"{prefix}_fz"] = fz
            slot[f"{prefix}_id"] = item.metric_id
            slot[f"{prefix}_metric"] = item.name
            slot[f"{prefix}_med"] = med_n
            slot[f"{prefix}_val"] = ext_val
        if f"{prefix}_rel" in slot and dir_rel > slot[f"{prefix}_rel"]:
            slot[f"{prefix}_rel"] = dir_rel
        if f"{prefix}_wrel" in slot and w_rel > slot[f"{prefix}_wrel"]:
            slot[f"{prefix}_wrel"] = w_rel
        if f"{prefix}_jump_z" in slot and jump_z > slot[f"{prefix}_jump_z"]:
            slot[f"{prefix}_jump_z"] = jump_z

    for item in parse_metric_series(record, dataset="aiops2025"):
        e_key = canonical_entity(item.entity) or "unknown"
        slot = _slot(e_key)
        vs = [float(v) for v in item.values]
        if not vs:
            continue
        if AIOPS2025_CPU_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, +1)
            wr = (max(vs[1:]) - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "cpu", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev, jz)
        elif AIOPS2025_MEM_FREE_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, -1)
            wr = (vs[0] - min(vs[1:])) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "mem", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev, jz)
        elif AIOPS2025_MEM_USED_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, +1)
            wr = (max(vs[1:]) - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            _update(slot, "mem", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev, jz)
        elif AIOPS2025_DISK_FREE_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, -1)
            wr = (vs[0] - min(vs[1:])) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            slot["disk_fs_fz"] = max(slot["disk_fs_fz"], max(dz, 0.0))
            _update(slot, "disk", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev, jz)
            if dz >= 3.0 or dr >= 0.15:
                slot["disk_sub_hits"] += 1.0
        elif AIOPS2025_DISK_UP_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, +1)
            wr = (max(vs[1:]) - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            if "Filesystem" in item.name:
                slot["disk_fs_fz"] = max(slot["disk_fs_fz"], max(dz, 0.0))
            _update(slot, "disk", item, dz, dr, max(-50.0, min(50.0, wr)), mn, ev, jz)
            if dz >= 3.0 or dr >= 0.5:
                slot["disk_sub_hits"] += 1.0
        elif AIOPS2025_ERR_METRIC_RE.search(item.name):
            dz, _, dr, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            _update(slot, "err", item, dz, dr, 0.0, mn, ev)
        elif AIOPS2025_TIMEOUT_RE.search(item.name):
            dz, _, _, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            if max(dz, 0.0) > slot["timeout_fz"]:
                slot["timeout_fz"] = max(dz, 0.0)
                slot["timeout_id"] = item.metric_id
                slot["timeout_metric"] = item.name
                slot["timeout_med"] = mn
                slot["timeout_val"] = ev
        elif AIOPS2025_PROC_RE.search(item.name):
            dz, _, _, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            if max(dz, 0.0) > slot["proc_fz"]:
                slot["proc_fz"] = max(dz, 0.0)
                slot["proc_id"] = item.metric_id
                slot["proc_metric"] = item.name
                slot["proc_med"] = mn
                slot["proc_val"] = ev
        elif AIOPS2025_LAT_RE.search(item.name):
            dz, _, dr, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            _update(slot, "lat", item, dz, dr, 0.0, mn, ev)

    for e_key, slot in entities.items():
        slot["on_lat_path"] = 1.0 if (e_key in on_path_svcs or canonical_service(e_key) in on_path_svcs) else 0.0

    def _best(key: str) -> Tuple[float, str, Dict[str, Any]]:
        bv, be, bs = 0.0, "", {}
        for ek, sl in entities.items():
            v = float(sl.get(key, 0.0))
            if v > bv:
                bv, be, bs = v, ek, sl
        return bv, be, bs

    cpu_fz, cpu_ent, cpu_slot = _best("cpu_fz")
    cpu_rel, _, _ = _best("cpu_rel")
    cpu_wrel, _, _ = _best("cpu_wrel")
    cpu_jump_z, _, _ = _best("cpu_jump_z")
    mem_fz, mem_ent, mem_slot = _best("mem_fz")
    mem_rel, _, _ = _best("mem_rel")
    mem_wrel, _, _ = _best("mem_wrel")
    mem_jump_z, _, _ = _best("mem_jump_z")
    disk_fz, disk_ent, disk_slot = _best("disk_fz")
    disk_rel, _, _ = _best("disk_rel")
    disk_wrel, _, _ = _best("disk_wrel")
    disk_jump_z, _, _ = _best("disk_jump_z")
    disk_fs_fz, _, _ = _best("disk_fs_fz")
    disk_hits, _, _ = _best("disk_sub_hits")
    lat_fz, lat_ent, lat_slot = _best("lat_fz")
    err_fz, err_ent, err_slot = _best("err_fz")
    timeout_fz, timeout_ent, timeout_slot = _best("timeout_fz")
    proc_fz, proc_ent, proc_slot = _best("proc_fz")

    cpu_pure = max((float(s["cpu_fz"]) / (1.0 + float(s["mem_fz"]) + float(s["disk_fz"])) for s in entities.values()), default=0.0)
    mem_pure = max((float(s["mem_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["disk_fz"])) for s in entities.values()), default=0.0)
    disk_pure = max((float(s["disk_fz"]) / (1.0 + float(s["cpu_fz"]) + float(s["mem_fz"])) for s in entities.values()), default=0.0)

    max_cross_gap_ms = float(topo["max_cross_gap_ms"])
    callee_gap_quiet = max_cross_gap_ms / (1.0 + math.log1p(cpu_fz) + math.log1p(disk_fz))

    jvm_sig = float(log_jvm_kw + log_slow_file + st_2 + st_4 + (log_err_file - log_err_file_sev_err))
    code_sig = float(log_err_file_sev_err + st_1 + st_404 + (st_500 if st_14 == 0 else 0) + (1.0 if proc_fz >= 3.0 else 0.0))
    port_sig = float(st_14 + st_13 + log_port_kw + log_net_warn)

    p1_features: Dict[str, float] = {
        "p1_cpu_pos_fz": float(cpu_fz),
        "p1_cpu_pos_rel": float(cpu_rel),
        "p1_cpu_wrel": float(cpu_wrel),
        "p1_cpu_jump_z": float(cpu_jump_z),
        "p1_cpu_pure_fz": float(cpu_pure),
        "p1_cpu_over_mem": float(math.log1p(cpu_fz) - math.log1p(mem_fz)),
        "p1_cpu_over_disk": float(math.log1p(cpu_fz) - math.log1p(disk_fz)),
        "p1_mem_pos_fz": float(mem_fz),
        "p1_mem_pos_rel": float(mem_rel),
        "p1_mem_wrel": float(mem_wrel),
        "p1_mem_jump_z": float(mem_jump_z),
        "p1_mem_pure_fz": float(mem_pure),
        "p1_mem_over_cpu": float(math.log1p(mem_fz) - math.log1p(cpu_fz)),
        "p1_mem_over_disk": float(math.log1p(mem_fz) - math.log1p(disk_fz)),
        "p1_disk_pos_fz": float(disk_fz),
        "p1_disk_pos_rel": float(disk_rel),
        "p1_disk_wrel": float(disk_wrel),
        "p1_disk_jump_z": float(disk_jump_z),
        "p1_disk_fs_fz": float(disk_fs_fz),
        "p1_disk_sub_hits": float(disk_hits),
        "p1_disk_pure_fz": float(disk_pure),
        "p1_disk_over_cpu": float(math.log1p(disk_fz) - math.log1p(cpu_fz)),
        "p1_disk_over_mem": float(math.log1p(disk_fz) - math.log1p(mem_fz)),
        "p1_net_lat_fz": float(lat_fz),
        "p1_net_err_fz": float(err_fz),
        "p1_net_timeout_fz": float(timeout_fz),
        "p1_proc_fz": float(proc_fz),
        "p1_jvm_sig": jvm_sig,
        "p1_code_sig": code_sig,
        "p1_port_sig": port_sig,
        "p1_log_cnt": float(log_cnt),
        "p1_log_err_sev": float(log_err_sev),
        "p1_log_warn_sev": float(log_warn_sev),
        "p1_log_net_err": float(log_net_err),
        "p1_log_net_warn": float(log_net_warn),
        "p1_log_err_file": float(log_err_file),
        "p1_log_err_file_sev_err": float(log_err_file_sev_err),
        "p1_log_slow_file": float(log_slow_file),
        "p1_log_jvm_kw": float(log_jvm_kw),
        "p1_log_port_kw": float(log_port_kw),
        "p1_log_code_kw": float(log_code_kw),
        "p1_log_dns_kw": float(log_dns_kw),
        "p1_span_st_500": float(st_500),
        "p1_span_st_1": float(st_1),
        "p1_span_st_2": float(st_2),
        "p1_span_st_4": float(st_4),
        "p1_span_st_9": float(st_9),
        "p1_span_st_13": float(st_13),
        "p1_span_st_14": float(st_14),
        "p1_span_st_404": float(st_404),
        "p1_span_err_total": float(st_err_total),
        "p1_topo_callee_gap_ms": max_cross_gap_ms,
        "p1_topo_callee_gap_quiet": float(callee_gap_quiet),
        "p1_topo_root_dur_ms": float(topo["max_root_dur_ms"]),
        "p1_topo_leaf_self_ms": float(topo["bottleneck_leaf_self_ms"]),
        "p1_topo_edge_dur_ms": float(topo["max_cross_edge_dur_ms"]),
        "p1_trace_p95_dur_ms": float(trace_p95),
        "p1_trace_max_dur_ms": float(trace_max),
        "p1_trace_span_cnt": float(len(spans)),
    }

    p1_entities: Dict[str, Any] = {
        "CPU": {
            "entity": cpu_ent,
            "evidence_id": str(cpu_slot.get("cpu_id") or ""),
            "metric": str(cpu_slot.get("cpu_metric") or ""),
            "pos_fz": round(float(cpu_fz), 2),
            "pos_rel": round(float(cpu_slot.get("cpu_rel", 0.0)), 3),
            "med": round(float(cpu_slot.get("cpu_med", 0.0)), 4),
            "val": round(float(cpu_slot.get("cpu_val", 0.0)), 4),
            "on_lat_path": bool(float(cpu_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "MEMORY": {
            "entity": mem_ent,
            "evidence_id": str(mem_slot.get("mem_id") or ""),
            "metric": str(mem_slot.get("mem_metric") or ""),
            "pos_fz": round(float(mem_fz), 2),
            "pos_rel": round(float(mem_slot.get("mem_rel", 0.0)), 3),
            "med": round(float(mem_slot.get("mem_med", 0.0)), 4),
            "val": round(float(mem_slot.get("mem_val", 0.0)), 4),
            "on_lat_path": bool(float(mem_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "DISK": {
            "entity": disk_ent,
            "evidence_id": str(disk_slot.get("disk_id") or ""),
            "metric": str(disk_slot.get("disk_metric") or ""),
            "pos_fz": round(float(disk_fz), 2),
            "pos_rel": round(float(disk_slot.get("disk_rel", 0.0)), 3),
            "med": round(float(disk_slot.get("disk_med", 0.0)), 4),
            "val": round(float(disk_slot.get("disk_val", 0.0)), 4),
            "sub_hits": int(disk_slot.get("disk_sub_hits", 0.0)),
        },
        "NETWORK": {
            "entity": lat_ent or net_log_ent or topo["max_cross_gap_callee"],
            "evidence_id": str(lat_slot.get("lat_id") or net_log_id or topo["max_cross_gap_row"] or ""),
            "callee_gap_ms": round(max_cross_gap_ms, 2),
            "callee_gap_edge": (
                f"{topo['max_cross_gap_caller']}->{topo['max_cross_gap_callee']}"
                if topo["max_cross_gap_caller"] and topo["max_cross_gap_callee"]
                else ""
            ),
            "callee_gap_row": str(topo["max_cross_gap_row"] or ""),
            "edge_lat_fz": round(float(lat_fz), 2),
            "edge_lat_id": str(lat_slot.get("lat_id") or ""),
            "net_err_fz": round(float(err_fz), 2),
            "net_err_id": str(err_slot.get("err_id") or net_log_id or ""),
        },
        "JVM": {
            "entity": jvm_log_ent or jvm_span_ent,
            "evidence_id": str(jvm_log_id or jvm_span_id or ""),
            "metric": "jvm_log_or_grpc24" if (jvm_log_id or jvm_span_id) else "",
            "pos_fz": round(jvm_sig, 2),
            "pos_rel": 0.0,
            "med": 0.0,
            "val": round(jvm_sig, 2),
            "gc_logs": int(log_jvm_kw + log_slow_file),
        },
        "CODE_ERROR": (
            {
                "entity": code_log_ent or code_span_ent or err_ent,
                "evidence_id": str(code_log_id or code_span_id or err_slot.get("err_id") or ""),
                "metric": str(err_slot.get("err_metric") or ("code_err_log" if code_log_id else "span_500_or_1")),
                "pos_fz": round(max(code_sig, err_fz), 2),
                "pos_rel": 0.0,
                "med": 0.0,
                "val": round(max(code_sig, err_fz), 2),
            }
            if (code_log_id or code_span_id or err_slot.get("err_id"))
            else (
                {
                    "entity": proc_ent,
                    "evidence_id": str(proc_slot.get("proc_id") or ""),
                    "metric": str(proc_slot.get("proc_metric") or "PodResource.Processes"),
                    "pos_fz": round(proc_fz, 2),
                    "pos_rel": 0.0,
                    "med": round(float(proc_slot.get("proc_med", 0.0)), 4),
                    "val": round(float(proc_slot.get("proc_val", 0.0)), 4),
                }
                if proc_fz >= timeout_fz and proc_slot.get("proc_id")
                else {
                    "entity": timeout_ent,
                    "evidence_id": str(timeout_slot.get("timeout_id") or ""),
                    "metric": str(timeout_slot.get("timeout_metric") or "ServiceTraffic.Timeout"),
                    "pos_fz": round(timeout_fz, 2),
                    "pos_rel": 0.0,
                    "med": round(float(timeout_slot.get("timeout_med", 0.0)), 4),
                    "val": round(float(timeout_slot.get("timeout_val", 0.0)), 4),
                }
            )
        ),
        "PORT_MISCONFIG": {
            "entity": port_span_ent or port_log_ent or net_log_ent,
            "evidence_id": str(port_span_id or port_log_id or net_log_id or ""),
            "metric": "grpc_14_or_port_log" if (port_span_id or port_log_id) else "",
            "pos_fz": round(port_sig, 2),
            "pos_rel": 0.0,
            "med": 0.0,
            "val": round(port_sig, 2),
        },
        "topology": {
            "on_lat_path_pods": topo["on_lat_path_pods"][:6],
            "max_root_dur_ms": round(float(topo["max_root_dur_ms"]), 2),
            "bottleneck_leaf_pod": topo["bottleneck_leaf_pod"],
            "bottleneck_leaf_self_ms": round(float(topo["bottleneck_leaf_self_ms"]), 2),
            "bottleneck_leaf_row": str(topo["bottleneck_leaf_row"] or ""),
        },
    }
    return p1_features, p1_entities


# --------------------------------------------------------------------------- #
# Nezha (3-class: CPU, NETWORK, CODE_ERROR + NORMAL)
# --------------------------------------------------------------------------- #

NEZHA_CPU_RE = re.compile(r"^CPU\.", re.I)
NEZHA_CPU_RATE_RE = re.compile(r"^CPU\.CpuUsageRate", re.I)
NEZHA_EDGE_SRC_RE = re.compile(r"^EdgeLatency\.source_50$", re.I)
NEZHA_EDGE_DST_RE = re.compile(r"^EdgeLatency\.destination_50$", re.I)
NEZHA_CLI_LAT_RE = re.compile(r"^PodClientLatency", re.I)
NEZHA_SRV_LAT_RE = re.compile(r"^PodServerLatency", re.I)
NEZHA_FE_LAT_RE = re.compile(r"^FrontendLatency", re.I)
NEZHA_SR_RE = re.compile(r"^SuccessRate", re.I)
NEZHA_CODE_KW_RE = re.compile(
    r"error|exception|fail|could not|invalid|panic|abort|nullpointer|status=[45]\d\d",
    re.I,
)


def _parse_metric_series_nezha(
    record: Mapping[str, Any],
    timeseries: Sequence[Sequence[float]],
    cursor: List[int],
) -> List[MetricSeries]:
    series: List[MetricSeries] = []
    for line in split_metric_lines(record.get("metrics") or ""):
        if not line.startswith("[M"):
            continue
        ts_match = METRIC_LINE_TS.search(line)
        line_tokens = [t.strip() for t in ts_match.group(2).split(",") if t.strip()] if ts_match else []
        line_dt = ts_match.group(1) if ts_match else ""
        pod_match = METRIC_POD_NAME.search(line)
        svc_match = METRIC_SERVICE_NAME.search(line)
        entity = (
            pod_match.group(1).strip()
            if pod_match
            else (svc_match.group(1).strip() if svc_match else "")
        )
        gm = re.search(r"metric_name=([^\s,(]+)", line)
        base_grp = gm.group(1).strip() if gm else ""
        grouped = METRIC_VALUES_GROUPED.search(line)
        if grouped:
            for match in METRIC_NAMED_SERIES_2021.finditer(grouped.group(1)):
                mid = match.group(1)
                sname = match.group(2).strip()
                dt = match.group(3) or line_dt
                tstr = match.group(4) or ""
                tokens = [t.strip() for t in tstr.split(",") if t.strip()] if tstr else line_tokens
                vals = resolve_series(match.group(5), timeseries, cursor)
                if not vals:
                    continue
                full_name = f"{base_grp}.{sname}" if base_grp else sname
                series.append(
                    MetricSeries(
                        metric_id=mid,
                        name=full_name,
                        entity=entity,
                        values=vals,
                        timestamps=_stamp_timestamps(tokens, dt, len(vals)),
                        source_key=entity,
                    )
                )
        else:
            single_id = METRIC_SINGLE_ID.match(line)
            single_vals = METRIC_VALUES_SINGLE.search(line)
            if single_id and single_vals:
                mid = single_id.group(1)
                vals = resolve_series(single_vals.group(1), timeseries, cursor)
                if not vals:
                    continue
                mname_m = re.search(r"metric_name=([^,]+)", line)
                full_name = mname_m.group(1).strip() if mname_m else base_grp
                series.append(
                    MetricSeries(
                        metric_id=mid,
                        name=full_name,
                        entity=entity,
                        values=vals,
                        timestamps=_stamp_timestamps(line_tokens, line_dt, len(vals)),
                        source_key=entity,
                    )
                )
    return series


def _best_metric_deviation_nezha(
    record: Mapping[str, Any],
    config: EgConfig,
    patterns: Sequence[str],
) -> FamilyDeviation:
    joined = "|".join(patterns).lower()
    if "cpu" in joined:
        pat, direction = NEZHA_CPU_RE, +1
    elif "edge" in joined:
        pat, direction = NEZHA_EDGE_SRC_RE, +1
    elif "lat" in joined:
        pat, direction = re.compile(r"^(?:PodClientLatency|PodServerLatency|FrontendLatency|EdgeLatency)", re.I), +1
    else:
        return FamilyDeviation()
    best = FamilyDeviation()
    for item in parse_metric_series(record, dataset="nezha"):
        if not pat.search(item.name):
            continue
        dir_z, _, dir_rel, med_n, ext_val, _ = _aiops2025_series_deviation(item, config, direction)
        candidate = FamilyDeviation(
            series=item,
            z=dir_z,
            relative=dir_rel,
            value=ext_val,
            baseline=med_n,
            floored_z=max(dir_z, 0.0),
            above_normal_median=(dir_z > 0.0),
            level_gate_admitted=(dir_z > 0.0),
        )
        if not best.present() or candidate.floored_z > best.floored_z:
            best = candidate
    return best


def _extract_p1_evidence_nezha(
    record: Mapping[str, Any],
    config: EgConfig,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Entity-level CPU, EdgeLatency transit gap, SuccessRate, log, and topology P1 features for Nezha."""
    topo = extract_trace_topology(record)
    on_path_pods = set(topo["on_lat_path_pods"]) | set(topo["on_lat_path_svcs"])

    spans = parse_spans(record)
    durs = sorted(float(s.duration_ms) for s in spans)
    trace_p95 = durs[int(0.95 * (len(durs) - 1))] if durs else 0.0
    trace_max = durs[-1] if durs else 0.0

    log_cnt = 0
    log_err_sev = 0
    log_warn_sev = 0
    log_code_kw = 0
    log_err_on_path = 0
    code_log_id = code_log_ent = ""
    for lid, pod, sev, line in parse_logs(record):
        log_cnt += 1
        on_path = (pod in on_path_pods) or (canonical_service(pod) in on_path_pods)
        if sev in ("ERROR", "FATAL", "CRITICAL"):
            log_err_sev += 1
            if on_path:
                log_err_on_path += 1
            if not code_log_id:
                code_log_id, code_log_ent = lid, pod
        elif sev in ("WARN", "WARNING"):
            log_warn_sev += 1
            if not code_log_id:
                code_log_id, code_log_ent = lid, pod
        if NEZHA_CODE_KW_RE.search(line):
            log_code_kw += 1

    entities: Dict[str, Dict[str, Any]] = {}
    edge_pairs: Dict[str, Dict[str, MetricSeries]] = {}
    pod_cli_p99: Dict[str, List[float]] = {}
    pod_srv_p99: Dict[str, List[float]] = {}

    def _slot(e_key: str) -> Dict[str, Any]:
        slot = entities.get(e_key)
        if slot is None:
            slot = {
                "cpu_fz": 0.0, "cpu_rel": 0.0, "cpu_wrel": 0.0, "cpu_jump_z": 0.0,
                "cpu_rate_max": 0.0, "cpu_rate_jump": 0.0,
                "cpu_id": "", "cpu_metric": "", "cpu_med": 0.0, "cpu_val": 0.0,
                "lat_fz": 0.0, "lat_rel": 0.0, "lat_id": "", "lat_metric": "", "lat_med": 0.0, "lat_val": 0.0,
                "on_lat_path": 0.0,
            }
            entities[e_key] = slot
        return slot

    sr_present = 0.0
    sr_deficit = 0.0
    sr_drop = 0.0
    sr_tail_drop = 0.0
    sr_id = sr_ent = ""

    for item in parse_metric_series(record, dataset="nezha"):
        vs = [float(v) for v in item.values]
        if not vs:
            continue
        e_key = item.entity or "unknown"
        slot = _slot(e_key)
        if NEZHA_CPU_RE.search(item.name):
            dz, _, dr, mn, ev, jz = _aiops2025_series_deviation(item, config, +1)
            wr = (max(vs[1:]) - vs[0]) / max(abs(vs[0]), 1e-6) if len(vs) >= 2 else 0.0
            fz = max(dz, 0.0)
            if fz > slot["cpu_fz"]:
                slot["cpu_fz"] = fz
                slot["cpu_id"] = item.metric_id
                slot["cpu_metric"] = item.name
                slot["cpu_med"] = mn
                slot["cpu_val"] = ev
            slot["cpu_rel"] = max(slot["cpu_rel"], dr)
            slot["cpu_wrel"] = max(slot["cpu_wrel"], max(-50.0, min(50.0, wr)))
            slot["cpu_jump_z"] = max(slot["cpu_jump_z"], jz)
            if NEZHA_CPU_RATE_RE.search(item.name):
                slot["cpu_rate_max"] = max(slot["cpu_rate_max"], max(vs))
                if len(vs) >= 3:
                    base_med = float(statistics.median(vs[:-2]))
                    slot["cpu_rate_jump"] = max(slot["cpu_rate_jump"], max(vs[-2:]) - base_med)
        elif NEZHA_EDGE_SRC_RE.search(item.name):
            edge_pairs.setdefault(e_key, {})["src"] = item
            dz, _, dr, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            if max(dz, 0.0) > slot["lat_fz"]:
                slot["lat_fz"] = max(dz, 0.0)
                slot["lat_rel"] = dr
                slot["lat_id"] = item.metric_id
                slot["lat_metric"] = item.name
                slot["lat_med"] = mn
                slot["lat_val"] = ev
        elif NEZHA_EDGE_DST_RE.search(item.name):
            edge_pairs.setdefault(e_key, {})["dst"] = item
        elif NEZHA_SR_RE.search(item.name):
            sr_present = 1.0
            min_v = min(vs)
            def_v = max(0.0, 100.0 - min_v)
            drop_v = max(0.0, vs[0] - min_v)
            tail_d = max(0.0, float(statistics.median(vs[:-2])) - min(vs[-2:])) if len(vs) >= 3 else drop_v
            if def_v >= sr_deficit:
                sr_deficit = def_v
                sr_drop = max(sr_drop, drop_v)
                sr_tail_drop = max(sr_tail_drop, tail_d)
                sr_id, sr_ent = item.metric_id, e_key
        elif NEZHA_CLI_LAT_RE.search(item.name):
            if "P99" in item.name or e_key not in pod_cli_p99:
                pod_cli_p99[e_key] = vs
            dz, _, dr, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            if max(dz, 0.0) > slot["lat_fz"]:
                slot["lat_fz"] = max(dz, 0.0)
                slot["lat_rel"] = dr
                slot["lat_id"] = item.metric_id
                slot["lat_metric"] = item.name
                slot["lat_med"] = mn
                slot["lat_val"] = ev
        elif NEZHA_SRV_LAT_RE.search(item.name):
            if "P99" in item.name or e_key not in pod_srv_p99:
                pod_srv_p99[e_key] = vs
        elif NEZHA_FE_LAT_RE.search(item.name):
            dz, _, dr, mn, ev, _ = _aiops2025_series_deviation(item, config, +1)
            if max(dz, 0.0) > slot["lat_fz"]:
                slot["lat_fz"] = max(dz, 0.0)
                slot["lat_rel"] = dr
                slot["lat_id"] = item.metric_id
                slot["lat_metric"] = item.name
                slot["lat_med"] = mn
                slot["lat_val"] = ev

    edge_gap = 0.0
    edge_gap_jump = 0.0
    edge_src_max = 0.0
    edge_src_jump = 0.0
    edge_best_ent = edge_best_id = ""
    for e_key, pair in edge_pairs.items():
        s_item = pair.get("src")
        d_item = pair.get("dst")
        if s_item is None:
            continue
        sv = [float(v) for v in s_item.values]
        if not sv:
            continue
        s_max = max(sv)
        s_jmp = (max(sv[-2:]) - float(statistics.median(sv[:-2]))) if len(sv) >= 3 else (sv[-1] - sv[0])
        if s_max > edge_src_max:
            edge_src_max = s_max
        if s_jmp > edge_src_jump:
            edge_src_jump = s_jmp
        if d_item is not None and d_item.values:
            dv = [float(v) for v in d_item.values]
            n_pts = min(len(sv), len(dv))
            gaps = [sv[i] - dv[i] for i in range(n_pts)]
            g_max = max(gaps) if gaps else 0.0
            g_jmp = (max(gaps[-2:]) - float(statistics.median(gaps[:-2]))) if len(gaps) >= 3 else g_max
            if g_max > edge_gap:
                edge_gap = g_max
                edge_best_ent = e_key
                edge_best_id = s_item.metric_id
            if g_jmp > edge_gap_jump:
                edge_gap_jump = g_jmp

    cli_srv_gap = 0.0
    for e_key, cv in pod_cli_p99.items():
        sv = pod_srv_p99.get(e_key)
        if sv:
            n_pts = min(len(cv), len(sv))
            g = max(cv[i] - sv[i] for i in range(n_pts)) if n_pts else 0.0
            if g > cli_srv_gap:
                cli_srv_gap = g

    for e_key, slot in entities.items():
        slot["on_lat_path"] = 1.0 if (e_key in on_path_pods or canonical_service(e_key) in on_path_pods) else 0.0

    def _best(key: str) -> Tuple[float, str, Dict[str, Any]]:
        bv, be, bs = 0.0, "", {}
        for ek, sl in entities.items():
            v = float(sl.get(key, 0.0))
            if v > bv:
                bv, be, bs = v, ek, sl
        return bv, be, bs

    cpu_fz, cpu_ent, cpu_slot = _best("cpu_fz")
    cpu_rel, _, _ = _best("cpu_rel")
    cpu_wrel, _, _ = _best("cpu_wrel")
    cpu_jump_z, _, _ = _best("cpu_jump_z")
    cpu_rate_max, _, _ = _best("cpu_rate_max")
    cpu_rate_jump, _, _ = _best("cpu_rate_jump")
    lat_fz, lat_ent, lat_slot = _best("lat_fz")

    max_cross_gap_ms = float(topo["max_cross_gap_ms"])
    callee_gap_quiet = max_cross_gap_ms / (1.0 + math.log1p(cpu_fz))
    cpu_over_edge = float(math.log1p(cpu_rate_jump) - math.log1p(edge_gap * 100.0))
    code_sig = float(
        (2.0 if sr_present > 0.5 else 0.0)
        + min(sr_deficit, 50.0) * 0.2
        + float(log_err_sev)
        + 0.5 * float(log_warn_sev)
    )

    p1_features: Dict[str, float] = {
        "p1_cpu_pos_fz": float(cpu_fz),
        "p1_cpu_pos_rel": float(cpu_rel),
        "p1_cpu_wrel": float(cpu_wrel),
        "p1_cpu_jump_z": float(cpu_jump_z),
        "p1_cpu_rate_max": float(cpu_rate_max),
        "p1_cpu_rate_jump": float(cpu_rate_jump),
        "p1_cpu_over_edge": float(cpu_over_edge),
        "p1_net_lat_fz": float(lat_fz),
        "p1_net_edge_gap": float(edge_gap),
        "p1_net_edge_gap_jump": float(edge_gap_jump),
        "p1_net_edge_src_max": float(edge_src_max),
        "p1_net_edge_src_jump": float(edge_src_jump),
        "p1_net_cli_srv_gap": float(cli_srv_gap),
        "p1_code_sr_present": float(sr_present),
        "p1_code_sr_deficit": float(sr_deficit),
        "p1_code_sr_drop": float(sr_drop),
        "p1_code_sr_tail_drop": float(sr_tail_drop),
        "p1_code_sig": float(code_sig),
        "p1_log_cnt": float(log_cnt),
        "p1_log_err_sev": float(log_err_sev),
        "p1_log_warn_sev": float(log_warn_sev),
        "p1_log_code_kw": float(log_code_kw),
        "p1_log_err_on_path": float(log_err_on_path),
        "p1_topo_callee_gap_ms": max_cross_gap_ms,
        "p1_topo_callee_gap_quiet": float(callee_gap_quiet),
        "p1_topo_root_dur_ms": float(topo["max_root_dur_ms"]),
        "p1_topo_leaf_self_ms": float(topo["bottleneck_leaf_self_ms"]),
        "p1_topo_edge_dur_ms": float(topo["max_cross_edge_dur_ms"]),
        "p1_trace_p95_dur_ms": float(trace_p95),
        "p1_trace_max_dur_ms": float(trace_max),
        "p1_trace_span_cnt": float(len(spans)),
    }

    p1_entities: Dict[str, Any] = {
        "CPU": {
            "entity": cpu_ent,
            "evidence_id": str(cpu_slot.get("cpu_id") or ""),
            "metric": str(cpu_slot.get("cpu_metric") or ""),
            "pos_fz": round(float(cpu_fz), 2),
            "pos_rel": round(float(cpu_slot.get("cpu_rel", 0.0)), 3),
            "med": round(float(cpu_slot.get("cpu_med", 0.0)), 4),
            "val": round(float(cpu_slot.get("cpu_val", 0.0)), 4),
            "on_lat_path": bool(float(cpu_slot.get("on_lat_path", 0.0)) > 0.5),
        },
        "NETWORK": {
            "entity": edge_best_ent or lat_ent or topo["max_cross_gap_callee"],
            "evidence_id": str(edge_best_id or lat_slot.get("lat_id") or topo["max_cross_gap_row"] or ""),
            "callee_gap_ms": round(max_cross_gap_ms, 2),
            "callee_gap_edge": (
                f"{topo['max_cross_gap_caller']}->{topo['max_cross_gap_callee']}"
                if topo["max_cross_gap_caller"] and topo["max_cross_gap_callee"]
                else ""
            ),
            "callee_gap_row": str(topo["max_cross_gap_row"] or ""),
            "edge_lat_fz": round(float(lat_fz), 2),
            "edge_lat_id": str(edge_best_id or lat_slot.get("lat_id") or ""),
            "edge_gap_s": round(float(edge_gap), 4),
        },
        "CODE_ERROR": {
            "entity": code_log_ent or sr_ent,
            "evidence_id": str(code_log_id or sr_id or ""),
            "metric": "SuccessRate(%)" if sr_id else ("err_log" if code_log_id else ""),
            "pos_fz": round(float(code_sig), 2),
            "pos_rel": round(float(sr_deficit) / 100.0, 3),
            "med": 100.0 if sr_id else 0.0,
            "val": round(100.0 - float(sr_deficit), 2) if sr_id else float(log_err_sev),
        },
        "topology": {
            "on_lat_path_pods": topo["on_lat_path_pods"][:6],
            "max_root_dur_ms": round(float(topo["max_root_dur_ms"]), 2),
            "bottleneck_leaf_pod": topo["bottleneck_leaf_pod"],
            "bottleneck_leaf_self_ms": round(float(topo["bottleneck_leaf_self_ms"]), 2),
            "bottleneck_leaf_row": str(topo["bottleneck_leaf_row"] or ""),
        },
    }
    return p1_features, p1_entities
