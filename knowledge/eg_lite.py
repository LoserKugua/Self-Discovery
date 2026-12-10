"""EG-lite: entity x signal extraction, the fixed-length signature and the digest.

Two things are derived from one context-evidence record:

``sig(x)``      the ~15-float feature vector the router and the rule fitter use.
``digest``      at most ``eg.digest_max_lines`` lines of text with real evidence IDs,
                rendered into the prompt only for the groups that take a digest.

The digest is the here-and-now answer to "the model misses anomalies because the
decisive number is buried in 60 metric rows". Whether it actually helps is decided
by the L0.4 ablation (group D vs E), not asserted here.

    python -m knowledge.eg_lite --split train --out results/lib/r0/eg.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knowledge.signals import (  # noqa: E402
    EgConfig,
    SignalResult,
    available_signals,
    deviation,
    extract,
    parse_metric_series,
    sig_dimension_names,
    sig_vector,
    window_minute_index,
)

# Signal -> which deviation rows may enter the digest, in priority order.
METRIC_DEVIATION_SIGNALS = (
    "node.M.cpu",
    "node.M.mem",
    "node.M.disk_io",
    "node.M.latency",
)
ERROR_SIGNALS = ("node.T.err_span", "node.L.severity")
SELF_TIME_SIGNAL = "node.T.self_time"
EDGE_SIGNAL = "edge.latency"
# A self-time line is only worth a digest slot when the span really stands out;
# otherwise every window would print "x1.1 window p95" and waste a line. This is a
# presentation threshold, not a correctness judge.
SELF_TIME_DIGEST_MIN_RATIO = 1.5


@dataclass
class EvidenceGraph:
    """One sample's signals plus the identifiers needed to cite them."""

    sample_id: str
    split: str
    date: str
    window_start: str
    window_end: str
    signature: List[float] = field(default_factory=list)
    dimension_names: List[str] = field(default_factory=list)
    signals: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    present: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    gt_is_anomaly: bool = False
    gt_type: Optional[str] = None
    # Real evidence IDs the record can cite, used by the V1 ID-existence check.
    metric_ids: List[str] = field(default_factory=list)
    log_ids: List[str] = field(default_factory=list)
    span_ids: List[str] = field(default_factory=list)
    # The raw record, kept in memory only so the digest can re-read a series at a
    # different minute (the lookahead). Never serialised: it is the input, and duplicating
    # it into eg.jsonl would multiply the file size for no gain.
    source: Dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload.pop("source", None)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvidenceGraph":
        known = {field_name for field_name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in raw.items() if key in known})


def sample_id_for(record: Mapping[str, Any]) -> str:
    """Stable identity for a window.

    The shipped splits carry no ``sample_id``; the join key is the window start plus
    the rendered trace block, which is unique across the 1800 training rows (a
    duplicate timestamp exists and the trace hash separates the two rows).
    """
    start = str(record.get("window_start") or "")
    digest = hashlib.sha1((record.get("traces") or "").encode("utf-8")).hexdigest()[:10]
    return f"{start}|{digest}"


def collect_evidence_ids(record: Mapping[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    """The IDs the prompt actually shows, in citable form.

    Metric and log rows are rendered with their own labels (``[M07]``, ``[L02]``), and
    trace rows are rendered as ``[T07]`` while the raw ``span_id`` inside the row is a
    hex hash that never appears as a citable token. So the citable span id is the row
    label, not the hash: a digest that prints a hash cites an ID the reader cannot find.
    """
    import re

    metric_ids = sorted(set(re.findall(r"\b(M\d+)\b", record.get("metrics") or "")))
    log_ids = sorted(set(re.findall(r"\b(L\d+)\b", record.get("logs") or "")))
    span_ids = sorted(set(re.findall(r"^\[(T\d+)\]", record.get("traces") or "", re.MULTILINE)))
    return metric_ids, log_ids, span_ids


def build_eg(
    record: Mapping[str, Any],
    config: EgConfig,
    split: str = "train",
) -> EvidenceGraph:
    names = list(config.signals_enabled)
    results = extract(record, config, names)
    label = record.get("label") or {}
    metric_ids, log_ids, span_ids = collect_evidence_ids(record)
    graph = EvidenceGraph(
        sample_id=sample_id_for(record),
        split=split,
        date=str(record.get("window_start") or "")[:10],
        window_start=str(record.get("window_start") or ""),
        window_end=str(record.get("window_end") or ""),
        signature=sig_vector(results, names),
        dimension_names=sig_dimension_names(names),
        signals={name: _signal_dict(result) for name, result in results.items()},
        present=sorted(name for name, result in results.items() if result.present),
        missing=sorted(name for name, result in results.items() if not result.present),
        gt_is_anomaly=bool(label.get("has_anomaly")),
        gt_type=(str(label.get("anomaly_type")).upper() if label.get("has_anomaly") else None),
        metric_ids=metric_ids,
        log_ids=log_ids,
        span_ids=span_ids,
        source=record,
    )
    return graph


def _signal_dict(result: SignalResult) -> Dict[str, Any]:
    return {
        "value": float(result.value),
        "extras": {key: float(value) for key, value in result.extras.items()},
        "entity": result.entity,
        "evidence_ids": list(result.evidence_ids),
        "digest_line": result.digest_line,
        "present": bool(result.present),
    }


METRIC_FAMILY_SIGNALS = (
    "node.M.cpu",
    "node.M.mem",
    "node.M.disk_io",
    "node.M.latency",
)
# A series above this relative move counts as "moving" in the spread line. It is a
# presentation threshold for a count, not a decision.
MOVING_SERIES_THRESHOLD = 0.5


def _fmt_value(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def _family_line(graph: EvidenceGraph, name: str) -> Optional[str]:
    """One resource row: what moved, from what level to what, and how many sigma.

    The absolute level is the part the earlier digest omitted, and it is what lets the
    reader separate "0.004 -> 0.05 per second, still idle" from "12 -> 48 cores busy".
    """
    entry = graph.signals.get(name) or {}
    if not entry.get("present"):
        return None
    extras = entry.get("extras") or {}
    entity = str(entry.get("entity") or "")
    series = str(entry.get("metric_name") or name.split(".")[-1])
    value = float(extras.get("value_at_window", 0.0))
    baseline = float(extras.get("baseline_median", 0.0))
    relative = float(extras.get("signed_relative", 0.0))
    z_score = float(extras.get("robust_z", 0.0))
    ids = entry.get("evidence_ids") or []
    label = f"{ids[0]} " if ids else ""
    return (
        f"- resource {entity} {series}: {_fmt_value(baseline)} -> {_fmt_value(value)} "
        f"({relative * 100:+.0f}%, {_fmt_z(z_score)}) [{label.strip()}]"
    )


def _fmt_z(z_score: float) -> str:
    """``z=flat`` when the baseline has no spread.

    A flat baseline makes the robust z divide by ~0, and printing "z=0.0" next to
    "+92%" reads as "nothing happened". Saying "flat" is the honest rendering.
    """
    if z_score <= 1e-9:
        return "z=flat"
    return f"z={z_score:.1f}"


def _lookahead_line(
    graph: EvidenceGraph,
    config: EgConfig,
    shown_series: Optional[set] = None,
) -> Optional[str]:
    """The strongest deviation in the minute *after* the window.

    The type guidance is explicit: a CPU anomaly is a rise "at or just after the window
    start". Several training windows put the spike one minute later than the window
    minute -- the sampled CPU window at 01:06:53 moves 33.6 -> 79.0 pct_usage at 01:07 and
    is flat at 01:06. A digest that only reads the window minute is silent exactly when the
    evidence is loudest, which is the likeliest cause of the MEMORY/DISK recall gap.
    """
    best: Optional[Tuple[float, str]] = None
    for name in METRIC_FAMILY_SIGNALS:
        entry = graph.signals.get(name) or {}
        if not entry.get("present"):
            continue
        series_id = (entry.get("evidence_ids") or [""])[0]
        target_entity = str(entry.get("entity") or "")
        target_name = str(entry.get("metric_name") or "")
        for item in parse_metric_series(graph.source):
            if item.metric_id != series_id:
                continue
            index = window_minute_index(graph.source, item.timestamps)
            if index is None or index + 1 >= len(item.values):
                continue
            z_score, relative = deviation(item.values, index + 1, config)
            # Only a *rise* is anomaly evidence for "at or just after the window start";
            # a drop one minute later is usually recovery, and reporting it invites the
            # model to call a settling window anomalous.
            if relative <= 0 or relative <= float(entry.get("value", 0.0)):
                continue
            baseline = item.values[: index + 1]
            median = statistics.median(baseline) if baseline else 0.0
            minute = ""
            if index + 1 < len(item.timestamps):
                stamp = item.timestamps[index + 1]
                minute = stamp.split("T")[-1] if "T" in stamp else ""
            line = (
                f"- resource {target_entity} {target_name or item.name}: next minute "
                f"{_fmt_value(median)} -> {_fmt_value(item.values[index + 1])} "
                f"({relative * 100:+.0f}%, {_fmt_z(z_score)}) [{item.metric_id}"
                + (f" @{minute}" if minute else "") + "]"
            )
            if best is None or abs(relative) > best[0]:
                best = (abs(relative), line, item.metric_id)
            break
    if best is None:
        return None
    # The same series can be reported twice: a drop at the window minute and a rise one
    # minute later is exactly the "just after" case. Prefer the lookahead then, and drop
    # the duplicate so the row is not shown twice.
    return best[1], best[2]


def _spread_line(graph: EvidenceGraph) -> str:
    """How many series move, and whether the movement is entity-local.

    A normal window shows a handful of small moves; a real fault concentrates them on one
    entity. This is a count, not a verdict -- the reader still decides.
    """
    moving = 0
    total = 0
    entities: Dict[str, int] = {}
    for name in METRIC_FAMILY_SIGNALS:
        entry = graph.signals.get(name) or {}
        if not entry.get("present"):
            continue
        total += 1
        if abs(float(entry.get("value", 0.0))) >= MOVING_SERIES_THRESHOLD:
            moving += 1
            entity = str(entry.get("entity") or "")
            if entity:
                entities[entity] = entities.get(entity, 0) + 1
    if not total:
        return ""
    if not moving:
        return f"- spread: none of the {total} resource families move more than {int(MOVING_SERIES_THRESHOLD * 100)}%"
    where = ", ".join(f"{entity} x{count}" for entity, count in sorted(entities.items()))
    return (
        f"- spread: {moving} of {total} resource families move more than "
        f"{int(MOVING_SERIES_THRESHOLD * 100)}%" + (f", on {where}" if where else "")
    )


def _error_line(graph: EvidenceGraph) -> str:
    """Error counts, including the zero.

    Omitting the zero was a real defect: a digest that only lists deviations reads as
    "something is deviating" even when every trace status is healthy and no log line is
    above INFO.
    """
    spans = graph.signals.get("node.T.err_span") or {}
    logs = graph.signals.get("node.L.severity") or {}
    parts: List[str] = []
    if spans.get("present"):
        ratio = float(spans.get("extras", {}).get("err_span_ratio", 0.0))
        count = int(spans.get("extras", {}).get("err_span_count", 0.0))
        parts.append(
            f"traces: {count} spans with a non-healthy status"
            + ("" if count else " (all healthy)")
        )
        _ = ratio
    if logs.get("present"):
        errors = int(logs.get("extras", {}).get("err_log_count", 0.0))
        keywords = int(logs.get("extras", {}).get("kw_hits", 0.0))
        parts.append(
            f"logs: {errors} WARN+, {keywords} keyword hits"
            + ("" if errors or keywords else " (quiet)")
        )
    if not parts:
        return ""
    return "- errors: " + "; ".join(parts)


def _self_time_line(graph: EvidenceGraph) -> Optional[str]:
    entry = graph.signals.get(SELF_TIME_SIGNAL) or {}
    if not entry.get("present"):
        return None
    ratio = float(entry.get("value", 0.0))
    if ratio < SELF_TIME_DIGEST_MIN_RATIO:
        return None
    return str(entry.get("digest_line") or "").strip() or None


def render_digest_v2(
    graph: EvidenceGraph,
    config: EgConfig,
    max_lines: Optional[int] = None,
) -> str:
    """digest-lite-2: same line budget, different content.

    Slots, in order, one per concern instead of three rows from whichever family happened
    to deviate most:

    1-3  the three strongest resource families, each with the absolute level it moved from
         and to, its relative move and its z score
    4    the strongest flattened edge
    5    error counts, including the zeros
    6    the spread: how many families move and whether they are entity-local

    The previous version ranked all resource rows by magnitude, so one noisy family could
    take every slot, no line carried an absolute level, and a window with zero errors
    printed nothing about errors at all. Those three omissions are what let the model read
    ordinary jitter as a fault.
    """
    budget = max_lines if max_lines is not None else config.digest_max_lines
    if budget <= 0:
        return ""
    known = set(graph.metric_ids) | set(graph.log_ids) | set(graph.span_ids)
    lines: List[str] = []

    families: List[Tuple[float, str, str]] = []
    for name in METRIC_FAMILY_SIGNALS:
        entry = graph.signals.get(name) or {}
        if not entry.get("present"):
            continue
        line = _family_line(graph, name)
        if not line:
            continue
        ids = set(entry.get("evidence_ids") or [])
        if ids and not ids & known:
            continue
        # Rank by z, not by the relative move: +300% of 0.01 -> 0.04 is noise, while the
        # same percentage on a loaded node is a fault. z normalises by the baseline's own
        # spread, so it orders "how surprising" rather than "how large a ratio".
        z_score = float((entry.get("extras") or {}).get("robust_z", 0.0))
        salience = z_score if z_score > 1e-9 else abs(float(entry.get("value", 0.0)))
        families.append((salience, name, line, set(entry.get("evidence_ids") or [])))
    families.sort(key=lambda item: -item[0])
    shown_series: set = set()
    for _, _, line, ids in families[:2]:
        lines.append(line)
        shown_series |= ids

    lookahead = _lookahead_line(graph, config, shown_series)
    if lookahead and len(lines) < budget:
        line, series_id = lookahead
        lines = [
            existing for existing in lines
            if f"[{series_id}" not in existing
        ]
        lines.append(line)

    edge = graph.signals.get(EDGE_SIGNAL) or {}
    if edge.get("present"):
        line = str(edge.get("digest_line") or "").strip()
        ids = set(edge.get("evidence_ids") or [])
        if line and (not ids or ids & known):
            lines.append(f"- edge {line}")

    self_time = _self_time_line(graph)
    if self_time and len(lines) < budget:
        lines.append(f"- self-time {self_time}")

    error = _error_line(graph)
    if error:
        lines.append(error)

    spread = _spread_line(graph)
    if spread:
        lines.append(spread)

    deduped: List[str] = []
    for line in lines:
        if line not in deduped:
            deduped.append(line)
    return "\n".join(deduped[:budget])


def render_digest(
    graph: EvidenceGraph,
    config: EgConfig,
    max_lines: Optional[int] = None,
) -> str:
    """Dispatch on ``config.digest_version``."""

    version = getattr(config, "digest_version", "digest-lite-1")
    # 2a and 2b are the two halves of digest-lite-2, split so each can be judged as a
    # single change: one adds absolute levels, the other adds the lookahead line. A merged
    # change carries the variance of both, and the merged version already missed the
    # probability bar on one metric by 0.015.
    switches = {
        "digest-lite-1": (False, False),
        "digest-lite-2a": (True, False),
        "digest-lite-2b": (False, True),
        # 2d and 4 are handled below with a third flag (all_families).
        # 3 is the two accepted switches on the *v1* skeleton: v1's three resource slots
        # and its selection order are untouched. v2 mixed these two changes with two more
        # (two slots instead of three, and ranking by z), which is what cost MEMORY recall.
        "digest-lite-3": (True, True),
        "digest-lite-2": (True, True),
        # 2d and 4 keep v1's slot structure and only list every resource family.
        "digest-lite-2d": (False, False, True),
        "digest-lite-4": (False, True, True),
    }
    if version == "digest-lite-2":
        return render_digest_v2(graph, config, max_lines)
    if version not in switches:
        raise ValueError(
            f"unknown digest version {version!r}; expected one of "
            f"{sorted(switches)} or digest-lite-2"
        )
    flags = switches[version]
    with_levels, include_lookahead = flags[0], flags[1]
    all_families = flags[2] if len(flags) > 2 else False
    return _render_digest_v1(
        graph, config, max_lines,
        with_levels=with_levels, include_lookahead=include_lookahead,
        all_families=all_families,
    )


def _render_digest_v1(
    graph: EvidenceGraph,
    config: EgConfig,
    max_lines: Optional[int] = None,
    with_levels: bool = False,
    include_lookahead: bool = False,
    all_families: bool = False,
) -> str:
    """At most ``digest_max_lines`` evidence lines with real IDs.

    Slot structure, matching the signal table in docs/library.md: top-N metric
    deviations by magnitude, then one edge-latency line, then the error counts. The
    slots are independent on purpose -- letting the edge line compete with the top-3
    metric deviations would drop it in almost every window, because the metric
    families alone fill the budget.

    Lines whose evidence IDs do not exist in the record are dropped: a digest is only
    useful if every ID it prints can be walked back to the evidence block.

    Two independent switches exist so a variant can be judged as one change at a time:

    ``with_levels``
        render ``baseline -> value`` beside the percentage, so ``+300%`` of 0.01 is not
        mistaken for a fault. Changes the text of the selected rows, not the selection.
    ``include_lookahead``
        append one line for a rise in the minute after the window, which is what the type
        guidance calls "at or just after the window start". Adds one line, nothing else.
    ``all_families``
        list all four resource families instead of the top three, so the family that
        actually matters is never the one dropped. Measured on D_tr: the top three keep the
        anomaly's own family in 93.5% of anomaly windows, all four in 99.4%; per type
        1.00 / 1.00 / 0.97 / 1.00 against 1.00 / 0.94 / 0.84 / 0.96. The extra row needs a
        slot, so this variant also raises the line budget to at least 8.
    """
    budget = max_lines if max_lines is not None else config.digest_max_lines
    if all_families:
        budget = max(budget, 8)
    if budget <= 0:
        return ""
    known = set(graph.metric_ids) | set(graph.log_ids) | set(graph.span_ids)
    chosen: List[str] = []
    seen_ids: set = set()

    def try_add(name: str, sort_value: float, gate: bool = True) -> bool:
        entry = graph.signals.get(name)
        if not entry or not entry.get("present") or not gate:
            return False
        # Only per-series rows are deduplicated against each other. An error *count* and a
        # self-time row can mention the same span while saying different things, so keying
        # them together silently dropped the "0 errors" line on healthy windows.
        dedupe = name in METRIC_DEVIATION_SIGNALS or name == EDGE_SIGNAL
        line = (
            _family_line(graph, name)
            if with_levels and name in METRIC_DEVIATION_SIGNALS
            else str(entry.get("digest_line") or "")
        )
        line = (line or "").strip().lstrip("- ").strip()
        if not line or len(chosen) >= budget:
            return False
        ids = set(entry.get("evidence_ids") or [])
        if ids and not ids & known:
            return False
        if dedupe and ids & seen_ids:
            return False
        chosen.append(line)
        if dedupe:
            seen_ids.update(ids)
        _ = sort_value
        return True

    metric_rows = []
    for name in METRIC_DEVIATION_SIGNALS:
        entry = graph.signals.get(name)
        if not entry or not entry.get("present"):
            continue
        metric_rows.append((name, float(entry.get("value", 0.0))))
    metric_rows.sort(key=lambda pair: -pair[1])
    limit = (
        len(METRIC_DEVIATION_SIGNALS)
        if all_families
        else config.digest_max_deviations
    )
    for name, value in metric_rows[:limit]:
        try_add(name, value)

    try_add(EDGE_SIGNAL, 0.0)

    self_time = graph.signals.get(SELF_TIME_SIGNAL) or {}
    try_add(
        SELF_TIME_SIGNAL,
        0.0,
        gate=float(self_time.get("value", 0.0)) >= SELF_TIME_DIGEST_MIN_RATIO,
    )
    for name in ERROR_SIGNALS:
        try_add(name, 0.0)

    if include_lookahead and len(chosen) < budget:
        lookahead = _lookahead_line(graph, config)
        if lookahead:
            line, series_id = lookahead
            # Only add it; a variant that also dropped the duplicate row would be two
            # changes at once.
            if f"[{series_id}" not in "\n".join(chosen):
                chosen.append(line.lstrip("- ").strip())

    return "\n".join(f"- {line}" for line in chosen[:budget])


def _ids_in_line(line: str) -> set:
    import re

    return set(re.findall(r"\b([MLT][0-9a-zA-Z]+)\b", line))


def render_digest_block(graph: EvidenceGraph, config: EgConfig) -> str:
    """The digest as it appears in a prompt, or an empty string when there is none."""
    body = render_digest(graph, config)
    if not body:
        return ""
    return (
        "### Signal Summary (computed deviations at the window minute)\n"
        f"{body}"
    )


def eg_config_from_profile(profile: Any) -> EgConfig:
    return EgConfig(
        signals_enabled=list(profile.get("eg.signals_enabled") or available_signals()),
        deviation_baseline=str(profile.get("eg.deviation_baseline") or "prev_all"),
        digest_max_lines=int(profile.get("eg.digest_max_lines") or 6),
        digest_max_deviations=int(profile.get("eg.digest_max_deviations") or 3),
        weak_auc_margin_abs=float(profile.get("eg.weak_auc_margin_abs") or 0.10),
        digest_version=str(profile.get("eg.digest_version") or "digest-lite-4"),
    )


def load_records(path: pathlib.Path, split: Optional[str] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if split is not None and record.get("split") not in (split, None):
                continue
            records.append(record)
    return records


# --------------------------------------------------------------------------- #
# split discipline
# --------------------------------------------------------------------------- #

VAL_SPLIT_NAMES = ("val", "test")


def tag_splits(graphs: Iterable[Any], manifest: Any) -> Dict[str, int]:
    """Replace the ``split`` field of EG rows with the manifest's D_tr / D_val / D_test.

    ``eg.jsonl`` is built from the whole training pool, so every row carries the evidence
    file's own ``split: train`` -- including the 360 rows that belong to D_val. That makes
    ``assert_no_val`` useless on those rows: it cannot see a difference. This function
    rewrites the field from ``split_manifest.json``, which is the only authority on the
    split, and reports how many rows went to each.
    """
    val_ids = {entry.sample_id for entry in manifest.by_split("val")}
    test_ids = {entry.sample_id for entry in manifest.by_split("test")}
    counts = {"train": 0, "val": 0, "test": 0, "unknown": 0}
    for graph in graphs:
        if graph.sample_id in val_ids:
            graph.split = "val"
        elif graph.sample_id in test_ids:
            graph.split = "test"
        elif getattr(graph, "split", None) in ("train", None):
            graph.split = "train"
        else:
            counts["unknown"] += 1
            continue
        counts[graph.split] += 1
    return counts


def load_eg_split(path: pathlib.Path, manifest: Any) -> List["EvidenceGraph"]:
    """Load ``eg.jsonl`` and tag every row with its real split."""
    graphs: List[EvidenceGraph] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                graphs.append(EvidenceGraph.from_dict(json.loads(line)))
    tag_splits(graphs, manifest)
    return graphs


def assert_no_val(rows: Iterable[Any], context: str = "") -> None:
    """Refuse to fit anything on validation rows.

    Every fitting entry point calls this instead of trusting the caller to remember.
    Accepts dataclasses with a ``split`` attribute, dicts, or plain split strings.
    """
    bad = [row for row in rows if _split_of(row) == "val"]
    if bad:
        raise AssertionError(
            f"{context or 'fit'}: received {len(bad)} rows tagged split=val; "
            "D_val is read-only (see Implement.md section 1, data discipline)"
        )


def assert_no_test(rows: Iterable[Any], context: str = "") -> None:
    bad = [row for row in rows if _split_of(row) == "test"]
    if bad:
        raise AssertionError(
            f"{context or 'fit'}: received {len(bad)} rows tagged split=test; "
            "the test split is evaluated once at the end of the phase"
        )


def _split_of(row: Any) -> Optional[str]:
    if isinstance(row, str):
        return row
    if isinstance(row, Mapping):
        return row.get("split")
    return getattr(row, "split", None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="context-evidence jsonl")
    parser.add_argument(
        "--dataset", default="aiops2022", help="dataset tag used to resolve --input"
    )
    parser.add_argument("--split", default=None, help="filter records by split")
    parser.add_argument("--out", default="results/lib/r0/eg.jsonl")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--print-digest", type=int, default=0, help="show N digests")
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    config = eg_config_from_profile(profile)

    input_path = pathlib.Path(args.input) if args.input else _default_evidence_path(
        args.dataset, args.split or "train"
    )
    records = load_records(input_path, args.split)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    digests_shown = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            graph = build_eg(record, config, split=str(record.get("split") or "train"))
            handle.write(json.dumps(graph.to_dict(), ensure_ascii=False) + "\n")
            if digests_shown < args.print_digest:
                print(f"--- {graph.sample_id} gt={graph.gt_type} present={graph.present}")
                print(render_digest(graph, config) or "(empty digest)")
                digests_shown += 1

    print(f"[eg] wrote {out_path} rows={len(records)} dims={len(sig_dimension_names(config.signals_enabled))}")
    print(f"[eg] signals={list(config.signals_enabled)}")
    print(f"[eg] deviation_baseline={config.deviation_baseline}")
    return 0


def _default_evidence_path(dataset: str, split: str) -> pathlib.Path:
    size = 2000 if split == "train" else 1000
    return pathlib.Path(
        f"dataset/data/context_evidence/{dataset}_sampled/pos1_neg6/"
        f"{dataset}_trace_evidence_sample_{size}_{split}.jsonl"
    )


if __name__ == "__main__":
    sys.exit(main())
