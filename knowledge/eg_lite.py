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
    extract,
    sig_dimension_names,
    sig_vector,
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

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


def render_digest(
    graph: EvidenceGraph,
    config: EgConfig,
    max_lines: Optional[int] = None,
) -> str:
    """At most ``digest_max_lines`` evidence lines with real IDs.

    Slot structure, matching the signal table in docs/library.md: top-N metric
    deviations by magnitude, then one edge-latency line, then the error counts. The
    slots are independent on purpose -- letting the edge line compete with the top-3
    metric deviations would drop it in almost every window, because the metric
    families alone fill the budget.

    Lines whose evidence IDs do not exist in the record are dropped: a digest is only
    useful if every ID it prints can be walked back to the evidence block.
    """
    budget = max_lines if max_lines is not None else config.digest_max_lines
    if budget <= 0:
        return ""
    known = set(graph.metric_ids) | set(graph.log_ids) | set(graph.span_ids)
    chosen: List[str] = []
    seen_ids: set = set()

    def try_add(name: str, sort_value: float, gate: bool = True) -> bool:
        entry = graph.signals.get(name)
        if not entry or not entry.get("present") or not gate:
            return False
        line = str(entry.get("digest_line") or "").strip()
        if not line or len(chosen) >= budget:
            return False
        ids = set(entry.get("evidence_ids") or [])
        if ids and not ids & known:
            return False
        if ids & seen_ids:
            return False
        chosen.append(line)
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
    for name, value in metric_rows[: config.digest_max_deviations]:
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
