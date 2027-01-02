"""Unified leak-free multimodal window adapter for external baselines (Route 6).

Provides sanitized ``metrics``, ``spans``, and ``logs`` parsed via ``knowledge.signals`` with:
  - Byteman / fault-injector log lines removed (``strip_injection_logs``);
  - Calendar date tokens (``YYYY-MM-DD``) removed while preserving intra-window ``HH:MM:SS``;
  - Exact alignment to the 800 ``D_tr`` multi-day normal windows, Route 5 ``held`` windows,
    and Route 4/5 ``D_test`` windows.

    python -m baselines.data_adapter --selftest
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.eval_utils import cluster_injections  # noqa: E402
from knowledge.eg_lite import (  # noqa: E402
    _INJECTION_LOG_RE,
    _default_evidence_path,
    load_records,
    sample_id_for,
    strip_injection_logs,
)
from knowledge.signals import (  # noqa: E402
    Span,
    parse_logs,
    parse_metric_series,
    parse_spans,
)
from library.component_ranker import edge_of  # noqa: E402
from library.open_world_attrib import candidate_entities, service_of  # noqa: E402
from library.prompts import strip_calendar_dates  # noqa: E402

DATE_RE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
DEFAULT_MANIFESTS = {
    "aiops2021": pathlib.Path("results/lib/aiops2021_p2_hybrid/split_manifest.json"),
    "aiops2022": pathlib.Path("results/lib/p2_hybrid_clean/split_manifest.json"),
    "aiops2025": pathlib.Path("results/lib/aiops2025_p2_hybrid_v2_sft/split_manifest.json"),
    "nezha": pathlib.Path("results/lib/nezha_p2_hybrid/split_manifest.json"),
}
DEFAULT_R4_HANDOFF = pathlib.Path("handoff/results/open_world_route4")
DEFAULT_R5_HANDOFF = pathlib.Path("handoff/results/open_world_route5")


@dataclass
class ParsedWindow:
    sample_id: str
    dataset: str
    candidates: List[str]
    metrics: List[Any]
    spans: List[Span]
    logs: List[Tuple[str, str, str, str]]  # (log_id, service_stem, severity, cleaned_line)
    true_type: str = ""
    gold: Tuple[str, ...] = ()
    injection: str = ""


def sanitize_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip fault-injection logs and calendar dates from a raw evidence record."""
    clean = strip_injection_logs(dict(record))
    for field in ("logs", "traces"):
        if field in clean and isinstance(clean[field], str):
            clean[field] = strip_calendar_dates(clean[field])
    return clean


def extract_candidates(record: Mapping[str, Any], dataset: str) -> List[str]:
    """Canonicalized candidate components (services, VM instances, and host nodes)."""
    raw = candidate_entities(record, dataset)
    stems = set()
    for name in raw:
        if "_" in name:
            caller, callee = edge_of(name)
            if caller:
                stems.add(caller)
            if callee:
                stems.add(callee)
            continue
        stem = service_of(name)
        if stem:
            stems.add(stem)
    if not stems:
        stems = {service_of(n) for n in raw if service_of(n)}
    return sorted(stems)


def parse_window(record: Mapping[str, Any], dataset: str, *,
                 sample_id: Optional[str] = None,
                 true_type: str = "",
                 gold: Sequence[str] = (),
                 injection: str = "") -> ParsedWindow:
    """Parse one raw window record into a sanitized multimodal ``ParsedWindow``."""
    sid = sample_id if sample_id is not None else sample_id_for(record)
    clean = sanitize_record(record)
    # Use raw record only for metric timestamps/names (no date text leaks to baselines).
    metrics = parse_metric_series(record, dataset=dataset)
    spans = parse_spans(clean)
    raw_logs = parse_logs(clean)
    logs: List[Tuple[str, str, str, str]] = []
    for log_id, pod, severity, line in raw_logs:
        logs.append((str(log_id), service_of(pod), str(severity or "").upper(),
                     strip_calendar_dates(str(line))))
    candidates = extract_candidates(clean, dataset)
    for item in metrics:
        if item.host_node:
            host = service_of(item.host_node)
            if host and host not in candidates:
                candidates.append(host)
    candidates = sorted(set(candidates))
    return ParsedWindow(
        sample_id=sid,
        dataset=dataset,
        candidates=candidates,
        metrics=metrics,
        spans=spans,
        logs=logs,
        true_type=str(true_type),
        gold=tuple(gold),
        injection=str(injection),
    )


def _find_manifest_path(dataset: str, r4_data_root: Optional[pathlib.Path] = None) -> Optional[pathlib.Path]:
    candidates = []
    if r4_data_root is not None:
        candidates.append(r4_data_root / dataset / "split_manifest.json")
    candidates.append(pathlib.Path("results/lib/r4/data") / dataset / "split_manifest.json")
    if dataset in DEFAULT_MANIFESTS:
        candidates.append(DEFAULT_MANIFESTS[dataset])
    for path in candidates:
        if path.exists():
            return path
    return None


def load_train_normals(dataset: str, r4_data_root: Optional[pathlib.Path] = None,
                       expected: int = 800) -> List[ParsedWindow]:
    """Load the exact ``D_tr`` normal windows matching Route 4 / Route 5 split manifests."""
    manifest_path = _find_manifest_path(dataset, r4_data_root)
    records_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in load_records(_default_evidence_path(dataset, "train"), "train"):
        records_by_id[sample_id_for(rec)] = rec

    # Include multi-day extra normal records when running on the remote cluster.
    if manifest_path is not None:
        extra_path = manifest_path.parent / "extra_records.jsonl"
        if extra_path.exists():
            with extra_path.open(encoding="utf-8") as handle:
                for line in handle:
                    rec = json.loads(line)
                    records_by_id.setdefault(sample_id_for(rec), rec)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        norm_ids = [
            e["sample_id"]
            for e in manifest["entries"]
            if e["split"] == "train" and not e["label_has_anomaly"]
        ]
        selected = [records_by_id[sid] for sid in norm_ids if sid in records_by_id]
        if expected and len(selected) != expected:
            raise RuntimeError(
                f"[data_adapter] {dataset}: expected {expected} D_tr normals from {manifest_path}, "
                f"got {len(selected)}"
            )
    else:
        selected = [r for r in records_by_id.values() if not (r.get("label") or {}).get("has_anomaly")]
        selected = selected[:expected] if expected else selected

    return [parse_window(rec, dataset, true_type="NORMAL") for rec in selected]


def load_test_windows(dataset: str, r4_handoff: pathlib.Path = DEFAULT_R4_HANDOFF) -> List[ParsedWindow]:
    """Load the exact ``D_test`` anomaly windows aligned with Route 4 / Route 5."""
    ent_path = r4_handoff / "preds" / f"entity_{dataset}.jsonl.gz"
    with gzip.open(ent_path, "rt", encoding="utf-8") as handle:
        metas = {r["id"]: r for r in map(json.loads, handle)}
    records_by_id = {
        sample_id_for(rec): rec
        for rec in load_records(_default_evidence_path(dataset, "test"), "test")
    }
    windows: List[ParsedWindow] = []
    missing = []
    for sid in sorted(metas):
        if sid not in records_by_id:
            missing.append(sid)
            continue
        meta = metas[sid]
        windows.append(parse_window(
            records_by_id[sid],
            dataset,
            sample_id=sid,
            true_type=meta["type"],
            gold=meta["gold"],
            injection=meta["injection"],
        ))
    if missing:
        raise RuntimeError(f"[data_adapter] {dataset}: {len(missing)} D_test IDs missing from test jsonl")
    return windows


def load_held_windows(dataset: str, r5_handoff: pathlib.Path = DEFAULT_R5_HANDOFF) -> List[ParsedWindow]:
    """Load the exact Route 5 ``held`` anomaly windows for hyperparameter selection / sanity checks."""
    held_path = r5_handoff / "preds" / f"held_{dataset}.jsonl.gz"
    metas: Dict[str, Dict[str, Any]] = {}
    with gzip.open(held_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            metas.setdefault(row["id"], {
                "id": row["id"],
                "true_type": row["true_type"],
                "gold": row["gold"],
            })
    inj_map = cluster_injections(list(metas.values()))
    records_by_id = {
        sample_id_for(rec): rec
        for rec in load_records(_default_evidence_path(dataset, "train"), "train")
    }
    windows: List[ParsedWindow] = []
    missing = []
    for sid in sorted(metas):
        if sid not in records_by_id:
            missing.append(sid)
            continue
        meta = metas[sid]
        windows.append(parse_window(
            records_by_id[sid],
            dataset,
            sample_id=sid,
            true_type=meta["true_type"],
            gold=meta["gold"],
            injection=inj_map[sid],
        ))
    if missing:
        raise RuntimeError(f"[data_adapter] {dataset}: {len(missing)} held IDs missing from train jsonl")
    return windows


def audit_sanitization(windows: Sequence[ParsedWindow]) -> Dict[str, int]:
    """Count remaining calendar date tokens and fault-injector log lines across windows."""
    date_hits = 0
    inj_hits = 0
    for win in windows:
        for _, _, _, line in win.logs:
            date_hits += len(DATE_RE.findall(line))
            body = line.split("message=", 1)[-1]
            if _INJECTION_LOG_RE.search(body):
                inj_hits += 1
        for span in win.spans:
            if span.start and DATE_RE.search(span.start):
                date_hits += 1
    return {"date_hits": date_hits, "injection_log_hits": inj_hits}


def selftest() -> int:
    raw = {
        "window_start": "2025-06-06 08:10:00.000",
        "traces": "[T00] start_time=2025-06-06 08:10:00.001, span_id=a1, parent_id=ROOT, service_name=frontend, "
                  "pod_name=frontend-0, node_name=node-1, operation=GET, status_code=0, duration_ms=12.0\n"
                  "[T01] start_time=2025-06-06 08:10:00.002, span_id=b2, parent_id=a1, service_name=cartservice, "
                  "pod_name=cartservice-1, node_name=node-2, operation=Add, status_code=ERROR, duration_ms=10.0",
        "logs": "[L00] timestamp=2025-06-06 08:10:00.005, pod_name=cartservice-1, node_name=node-2, "
                "log_name=app, severity=ERROR, message=NullPointerException in Cart\n"
                "[L01] timestamp=2025-06-06 08:10:00.006, pod_name=adservice-0, node_name=node-1, "
                "log_name=app, severity=INFO, message=org.jboss.byteman.rule.Rule.execute AdService--gc",
        "metrics": "",
        "timeseries": {},
        "label": {"has_anomaly": True, "anomaly_type": "CODE_ERROR"},
    }
    win = parse_window(raw, "aiops2025", sample_id="2025-06-06 08:10:00.000|demo",
                       true_type="CODE_ERROR", gold=["cartservice"], injection="CODE_ERROR|cartservice|0")
    stats = audit_sanitization([win])
    assert stats["date_hits"] == 0, stats
    assert stats["injection_log_hits"] == 0, stats
    assert all("byteman" not in line.lower() for _, _, _, line in win.logs)
    assert "cartservice" in win.candidates and "frontend" in win.candidates and "node-2" in win.candidates
    assert not any("_" in c for c in win.candidates)
    # Planted leak must be caught by audit_sanitization
    leaked = ParsedWindow(
        sample_id="leak",
        dataset="aiops2025",
        candidates=["adservice"],
        metrics=[],
        spans=[],
        logs=[("L0", "adservice", "INFO", "timestamp=2025-06-06 01:02:03, message=byteman Rule.execute")],
    )
    bad = audit_sanitization([leaked])
    assert bad["date_hits"] >= 1 and bad["injection_log_hits"] == 1, bad
    print("[baselines.data_adapter] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
