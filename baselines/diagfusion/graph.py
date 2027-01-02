"""Leak-free component-agnostic multimodal graph builder for Baseline 2 (DiagFusion / Eadro).

Converts each sanitized window into a ``WindowGraph`` whose nodes are canonicalized
``candidate_entities`` (services, VM instances, and host nodes) and whose 4 relation channels
capture self-loops, inter-service calls (caller->callee and callee->caller), and
service<->host deployment links. Node features combine:
  - ``x_metric`` (14 dims): resource-family z-deviations + edge deviations + BARO-style stats
  - ``x_trace``  (11 dims): own self-time excess, failures, depth, degrees, error rate
  - ``x_log``    (28 dims): log counts, novel template rate, 8 symptom buckets, 16-dim
                            deterministic signed hash of entity-stripped error log tokens
  - ``x_ctx``    ( 8 dims): ``is_host``, ``1/N``, and window-relative contrast features
  - ``global_phys``: ``library.type_head.vector(feat_rows)`` for graph-level pooling

Zero component-name one-hot inputs, zero calendar dates, and zero Byteman injection logs.
"""

from __future__ import annotations

import hashlib
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.nezha.model import log_template  # noqa: E402
from baselines.rag_sop.retriever import anonymize_case_text  # noqa: E402
from knowledge.eg_lite import _INJECTION_LOG_RE, strip_injection_logs  # noqa: E402
from knowledge.signals import (  # noqa: E402
    ERROR_SEVERITIES,
    HEALTHY_SPAN_STATUS,
    parse_logs,
    parse_spans,
)
from library.component_ranker import (  # noqa: E402
    Baseline,
    edge_of,
    features as ranker_features,
)
from library.open_world_attrib import (  # noqa: E402
    ERROR_TEXT,
    candidate_entities,
    entity_match,
    ranked_series,
    service_of,
)
from library.prompts import strip_calendar_dates  # noqa: E402
from library.type_head import USED as TYPE_USED, vector as type_vector  # noqa: E402
from library.xfer_rl_data import gold_names  # noqa: E402

METRIC_DIM = 14
TRACE_DIM = 11
LOG_DIM = 28
CTX_DIM = 8
N_RELATIONS = 4
GLOBAL_DIM = len(TYPE_USED) * 4

SYMPTOM_BUCKETS: Tuple[re.Pattern, ...] = (
    re.compile(r"network|timeout|refused|reset|unreachable|socket|broken pipe|eof", re.I),
    re.compile(r"\boom\b|out of memory|memory|heap|gc overhead|full gc|allocation fail", re.I),
    re.compile(r"disk|filesystem|no space|\bio\b|i/o|write fail|read fail|fs_", re.I),
    re.compile(r"\bcpu\b|throttl|load avg|contention|starv", re.I),
    re.compile(r"exception|nullpointer|traceback|panic|5\d\d|status=5|internal server", re.I),
    re.compile(r"port|bind|address already|unavailable|connection refused|status=14", re.I),
    re.compile(r"\bsql\b|jdbc|database|deadlock|lock wait|query fail|mysql|redis|mongo", re.I),
    re.compile(r"thread|pool|queue|reject|overload|backpressure|limit exceeded", re.I),
)
TOKEN_RE = re.compile(r"[a-z][a-z0-9_]{2,}", re.I)
DATE_RE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
_HASH_DIMS = 16


@dataclass
class WindowGraph:
    sample_id: str
    dataset: str
    injection: str
    true_type: str
    gold: Tuple[str, ...]
    nodes: List[str]
    x_metric: np.ndarray      # (N, 14)
    x_trace: np.ndarray       # (N, 11)
    x_log: np.ndarray         # (N, 28)
    x_ctx: np.ndarray         # (N, 8)
    global_phys: np.ndarray   # (GLOBAL_DIM,)
    adj: np.ndarray           # (4, N, N)
    gold_mask: np.ndarray     # (N,)


def fit_normal_log_rates(normal_records: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], float]:
    """Document frequency of normalized log templates on ``D_tr`` normal windows."""
    n_norm = max(len(normal_records), 1)
    doc_freq: Counter = Counter()
    for rec in normal_records:
        clean = strip_injection_logs(dict(rec))
        seen: Set[Tuple[str, str]] = set()
        for _, pod, _, line in parse_logs(clean):
            tpl = log_template(strip_calendar_dates(str(line)))
            if tpl:
                seen.add((service_of(pod), tpl))
        for key in seen:
            doc_freq[key] += 1
    return {k: c / n_norm for k, c in doc_freq.items()}


def _signed_token_hash(text: str, dims: int = _HASH_DIMS) -> np.ndarray:
    """Deterministic L2-normalized signed token hash (zero external deps, zero entity names)."""
    vec = np.zeros(dims, dtype=np.float32)
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        if tok.startswith("svc_") or tok.startswith("host_"):
            continue
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % dims
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    row_sums = mat.sum(axis=1, keepdims=True)
    return np.where(row_sums > 1e-8, mat / np.where(row_sums > 1e-8, row_sums, 1.0), 0.0).astype(np.float32)


def build_window_graph(
    record: Mapping[str, Any],
    cfg: Any,
    dataset: str,
    baseline: Baseline,
    p_free_log: Mapping[Tuple[str, str], float],
    *,
    sample_id: str,
    injection: str = "",
    true_type: str = "",
    gold: Optional[Sequence[str]] = None,
) -> WindowGraph:
    """Build one leak-free, component-count-agnostic ``WindowGraph``."""
    clean = strip_injection_logs(dict(record))
    for field_name in ("logs", "traces"):
        if field_name in clean and isinstance(clean[field_name], str):
            clean[field_name] = strip_calendar_dates(clean[field_name])

    feat_rows = ranker_features(clean, cfg, dataset, baseline)
    nodes = sorted(feat_rows.keys())
    if not nodes:
        nodes = sorted({service_of(e) for e in candidate_entities(clean, dataset) if "_" not in e and service_of(e)})
    if not nodes:
        nodes = ["unknown"]
    n_nodes = len(nodes)
    idx_of = {name: i for i, name in enumerate(nodes)}

    raw_gold = tuple(gold) if gold is not None else tuple(gold_names(clean.get("label") or {}))
    gold_mask = np.array(
        [1.0 if any(entity_match(n, g) for g in raw_gold) else 0.0 for n in nodes],
        dtype=np.float32,
    )

    # 1. Metric node features (14 dims) + host deployment links
    x_metric = np.zeros((n_nodes, METRIC_DIM), dtype=np.float32)
    metric_keys = (
        "z_jvm", "z_cpu", "z_memory", "z_disk", "z_network",
        "z_service", "z_any", "z_top", "z_edge_callee", "z_edge_caller",
    )
    for name, i in idx_of.items():
        row = feat_rows.get(name) or {}
        for j, k in enumerate(metric_keys):
            x_metric[i, j] = float(row.get(k, 0.0))

    max_pos_z = np.zeros(n_nodes, dtype=np.float32)
    min_neg_z = np.zeros(n_nodes, dtype=np.float32)
    n_series = np.zeros(n_nodes, dtype=np.float32)
    n_dev2 = np.zeros(n_nodes, dtype=np.float32)
    max_step = np.zeros(n_nodes, dtype=np.float32)
    deploy_edges: Set[Tuple[int, int]] = set()

    for abs_z, signed_z, item in ranked_series(clean, cfg, dataset):
        if item.host_node and item.entity:
            s_ent = service_of(item.entity)
            s_host = service_of(item.host_node)
            if s_ent in idx_of and s_host in idx_of and s_ent != s_host:
                deploy_edges.add((idx_of[s_ent], idx_of[s_host]))
        caller, callee = edge_of(item.entity)
        targets = [t for t in ((callee,) if caller else (service_of(item.entity),)) if t in idx_of]
        vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
        step_jump = 0.0
        if len(vals) >= 2:
            denom = max(float(np.median([abs(v) for v in vals])), 1.0)
            step_jump = math.log1p(max(abs(vals[t] - vals[t - 1]) for t in range(1, len(vals))) / denom)
        for tgt in targets:
            i = idx_of[tgt]
            n_series[i] += 1.0
            if abs_z >= 2.0:
                n_dev2[i] += 1.0
            val_log = math.log1p(abs_z)
            if signed_z >= 0 and val_log > max_pos_z[i]:
                max_pos_z[i] = val_log
            if signed_z < 0 and -val_log < min_neg_z[i]:
                min_neg_z[i] = -val_log
            if step_jump > max_step[i]:
                max_step[i] = step_jump

    x_metric[:, 10] = max_pos_z
    x_metric[:, 11] = min_neg_z
    x_metric[:, 12] = np.where(n_series > 0, n_dev2 / np.maximum(n_series, 1.0), 0.0)
    x_metric[:, 13] = max_step

    # 2. Trace node features (11 dims) + call edges
    x_trace = np.zeros((n_nodes, TRACE_DIM), dtype=np.float32)
    trace_keys = ("slow", "slow_top", "self_share", "failed", "failed_leaf", "depth", "in_trace")
    for name, i in idx_of.items():
        row = feat_rows.get(name) or {}
        for j, k in enumerate(trace_keys):
            x_trace[i, j] = float(row.get(k, 0.0))

    spans = parse_spans(clean)
    by_id = {s.span_id: s for s in spans if s.span_id}
    in_deg = np.zeros(n_nodes, dtype=np.float32)
    out_deg = np.zeros(n_nodes, dtype=np.float32)
    span_cnt = np.zeros(n_nodes, dtype=np.float32)
    span_err = np.zeros(n_nodes, dtype=np.float32)
    call_edges: Set[Tuple[int, int]] = set()
    for s in spans:
        callee = service_of(s.pod)
        if callee in idx_of:
            ci = idx_of[callee]
            span_cnt[ci] += 1.0
            if str(s.status or "").strip().upper() not in HEALTHY_SPAN_STATUS:
                span_err[ci] += 1.0
        if s.parent_id and s.parent_id != s.span_id and s.parent_id in by_id:
            caller = service_of(by_id[s.parent_id].pod)
            if caller in idx_of and callee in idx_of and caller != callee:
                u, v = idx_of[caller], idx_of[callee]
                call_edges.add((u, v))
                out_deg[u] += 1.0
                in_deg[v] += 1.0
    x_trace[:, 7] = np.log1p(in_deg)
    x_trace[:, 8] = np.log1p(out_deg)
    x_trace[:, 9] = np.where(span_cnt > 0, span_err / np.maximum(span_cnt, 1.0), 0.0)
    x_trace[:, 10] = np.log1p(span_cnt)

    # 3. Log node features (28 dims) — zero entity names in hashed tokens
    x_log = np.zeros((n_nodes, LOG_DIM), dtype=np.float32)
    tot_logs = np.zeros(n_nodes, dtype=np.float32)
    err_logs = np.zeros(n_nodes, dtype=np.float32)
    novel_tpls: Dict[int, Set[str]] = defaultdict(set)
    err_texts: Dict[int, List[str]] = defaultdict(list)
    raw_cands = candidate_entities(clean, dataset)

    for _, pod, severity, line in parse_logs(clean):
        svc = service_of(pod)
        if svc not in idx_of:
            continue
        i = idx_of[svc]
        tot_logs[i] += 1.0
        body = strip_calendar_dates(str(line).split("message=", 1)[-1])
        tpl = log_template(body)
        if tpl and p_free_log.get((svc, tpl), 0.0) < 0.02:
            novel_tpls[i].add(tpl)
        is_err = (severity in ERROR_SEVERITIES) or bool(ERROR_TEXT.search(body))
        if is_err:
            err_logs[i] += 1.0
            err_texts[i].append(body)
            for bi, pat in enumerate(SYMPTOM_BUCKETS):
                if pat.search(body):
                    x_log[i, 4 + bi] += 1.0

    x_log[:, 0] = np.log1p(err_logs)
    x_log[:, 1] = np.log1p(tot_logs)
    x_log[:, 2] = np.where(tot_logs > 0, err_logs / np.maximum(tot_logs, 1.0), 0.0)
    for i in range(n_nodes):
        x_log[i, 3] = math.log1p(len(novel_tpls[i]))
        x_log[i, 4:12] = np.log1p(x_log[i, 4:12])
        if err_texts[i]:
            joined = " ".join(err_texts[i][:30])
            anon_body, _, _ = anonymize_case_text(joined, raw_cands, "")
            x_log[i, 12:] = _signed_token_hash(anon_body, _HASH_DIMS)

    # 4. Context & relative contrast features (8 dims)
    x_ctx = np.zeros((n_nodes, CTX_DIM), dtype=np.float32)
    z_any = np.array([float((feat_rows.get(n) or {}).get("z_any", 0.0)) for n in nodes], dtype=np.float32)
    slow_v = x_trace[:, 0]
    err_v = x_log[:, 0]
    for name, i in idx_of.items():
        x_ctx[i, 0] = float((feat_rows.get(name) or {}).get("is_host", 0.0))
    x_ctx[:, 1] = 1.0 / max(n_nodes, 1)
    for col_base, arr in ((2, z_any), (4, slow_v), (6, err_v)):
        top = float(arr.max()) if len(arr) else 0.0
        x_ctx[:, col_base] = arr - top
        x_ctx[:, col_base + 1] = arr / (top + 1e-6) if top > 1e-6 else 0.0

    # 5. Global physical vector
    global_phys = (
        type_vector(feat_rows).astype(np.float32)
        if feat_rows else np.zeros(GLOBAL_DIM, dtype=np.float32)
    )

    # 6. Build 4 relation adjacency matrices (row-normalized)
    adj = np.zeros((N_RELATIONS, n_nodes, n_nodes), dtype=np.float32)
    np.fill_diagonal(adj[0], 1.0)
    for u, v in call_edges:
        adj[1, u, v] = 1.0  # caller -> callee
        adj[2, v, u] = 1.0  # callee -> caller
    for u, v in deploy_edges:
        adj[3, u, v] = 1.0
        adj[3, v, u] = 1.0
    for r in range(1, N_RELATIONS):
        adj[r] = _row_normalize(adj[r])

    return WindowGraph(
        sample_id=sample_id,
        dataset=dataset,
        injection=str(injection),
        true_type=str(true_type),
        gold=raw_gold,
        nodes=nodes,
        x_metric=x_metric,
        x_trace=x_trace,
        x_log=x_log,
        x_ctx=x_ctx,
        global_phys=global_phys,
        adj=adj,
        gold_mask=gold_mask,
    )


class FeatureScaler:
    """Standardizer fitted strictly on training graphs; clips outliers to ``[-10, 10]``."""

    FIELDS = ("x_metric", "x_trace", "x_log", "x_ctx", "global_phys")

    def __init__(self) -> None:
        self.means: Dict[str, np.ndarray] = {}
        self.stds: Dict[str, np.ndarray] = {}

    def fit(self, graphs: Sequence[WindowGraph]) -> "FeatureScaler":
        if not graphs:
            raise ValueError("FeatureScaler.fit requires non-empty graphs")
        for f in ("x_metric", "x_trace", "x_log", "x_ctx"):
            mat = np.vstack([getattr(g, f) for g in graphs]).astype(np.float64)
            self.means[f] = mat.mean(axis=0).astype(np.float32)
            std = mat.std(axis=0)
            self.stds[f] = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        gmat = np.vstack([g.global_phys[None, :] for g in graphs]).astype(np.float64)
        self.means["global_phys"] = gmat.mean(axis=0).astype(np.float32)
        gstd = gmat.std(axis=0)
        self.stds["global_phys"] = np.where(gstd > 1e-6, gstd, 1.0).astype(np.float32)
        return self

    def transform_arrays(self, g: WindowGraph) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for f in self.FIELDS:
            arr = (getattr(g, f) - self.means[f]) / self.stds[f]
            out[f] = np.clip(arr, -10.0, 10.0).astype(np.float32)
        return out

    def state_dict(self) -> Dict[str, Dict[str, List[float]]]:
        return {
            "means": {k: v.tolist() for k, v in self.means.items()},
            "stds": {k: v.tolist() for k, v in self.stds.items()},
        }

    @classmethod
    def from_state_dict(cls, data: Mapping[str, Any]) -> "FeatureScaler":
        sc = cls()
        sc.means = {k: np.array(v, dtype=np.float32) for k, v in data["means"].items()}
        sc.stds = {k: np.array(v, dtype=np.float32) for k, v in data["stds"].items()}
        return sc


def audit_record_text(record: Mapping[str, Any]) -> Dict[str, int]:
    """Check sanitized logs and traces for residual calendar dates or Byteman lines."""
    clean = strip_injection_logs(dict(record))
    date_hits = 0
    inj_hits = 0
    for field_name in ("logs", "traces"):
        raw = str(clean.get(field_name) or "")
        txt = strip_calendar_dates(raw)
        date_hits += len(DATE_RE.findall(txt))
        if field_name == "logs" and _INJECTION_LOG_RE.search(txt):
            inj_hits += 1
    return {"date_hits": date_hits, "injection_log_hits": inj_hits}
