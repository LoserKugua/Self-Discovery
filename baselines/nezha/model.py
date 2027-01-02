"""Baseline 1: Nezha (ESEC/FSE 2023) multimodal homogeneous event-graph localization.

Adapts Nezha's core pipeline (Yu et al., ESEC/FSE 2023, IntelligentDDS/Nezha) to the aligned
sanitized ``ParsedWindow`` interface:
  1. Fit fault-free metric, span, and log-template distributions on the 800 ``D_tr`` normals.
  2. Convert metrics, traces (own self-time and error status), and logs (normalized templates)
     into homogeneous events and construct a directed event graph across inter-service calls,
     intra-service multimodal links, and service-to-host deployment links.
  3. Compare fault-free vs fault-suffering unary and event-pair support, attenuating upstream
     callers that carry only propagated latency/errors without inner-service root alarms.

Supports both single-window ranking (``rank``) and native multi-window incident-level event
graph ranking (``rank_incident``).

    python -m baselines.nezha --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import ParsedWindow  # noqa: E402
from knowledge.signals import ERROR_SEVERITIES, HEALTHY_SPAN_STATUS, Span  # noqa: E402
from library.component_ranker import edge_of  # noqa: E402
from library.open_world_attrib import ERROR_TEXT, service_of  # noqa: E402

_HEX_UUID_RE = re.compile(r"\b[0-9a-f]{8,}\b|\b[0-9a-f]{8}-[0-9a-f-]{27}\b", re.I)
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_POD_SUFFIX_RE = re.compile(r"-(?=[0-9a-f]*\d)[0-9a-f]{5}\b|-\d+\b")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_URL_ID_RE = re.compile(r"(/[a-zA-Z_-]+/)[A-Za-z0-9_-]{4,}")
_WS_RE = re.compile(r"\s+")
_MSG_PREFIX_RE = re.compile(r"message=(.*)$", re.S)


def log_template(line: str) -> str:
    """Drain-style deterministic template key from a sanitized log line."""
    found = _MSG_PREFIX_RE.search(line)
    body = found.group(1) if found else line
    body = body.strip()
    body = _TIME_RE.sub("<T>", body)
    body = _IP_RE.sub("<IP>", body)
    body = _HEX_UUID_RE.sub("<ID>", body)
    body = _URL_ID_RE.sub(r"\1<VAR>", body)
    body = _POD_SUFFIX_RE.sub("", body)
    body = _NUM_RE.sub("<N>", body)
    body = _WS_RE.sub(" ", body).strip().lower()
    return body[:96]


def _robust_stats(values: Sequence[float]) -> Tuple[float, float, float, float]:
    """Return ``(median, scale, p05, p95)`` with strict floor against zero variance."""
    xs = sorted(float(v) for v in values)
    n = len(xs)
    med = xs[n // 2]
    p05 = xs[int(0.05 * (n - 1))]
    p95 = xs[int(0.95 * (n - 1))]
    abs_dev = sorted(abs(v - med) for v in xs)
    mad = abs_dev[n // 2]
    scale = max(1.4826 * mad, (p95 - p05) / 3.29, 1e-3 * max(abs(med), 1.0), 1e-6)
    return med, scale, p05, p95


def _span_self_times(spans: Sequence[Span]) -> Tuple[List[Tuple[Span, float, bool]], Dict[str, Span]]:
    """Compute ``(span, own_ms, is_leaf)`` and ``span_id -> Span`` map."""
    by_id = {s.span_id: s for s in spans if s.span_id}
    child_dur: Dict[str, float] = defaultdict(float)
    parents: Set[str] = set()
    for s in spans:
        if s.parent_id and s.parent_id != s.span_id and s.parent_id in by_id:
            child_dur[s.parent_id] += max(float(s.duration_ms), 0.0)
            parents.add(s.parent_id)
    out = [
        (s, max(float(s.duration_ms) - child_dur.get(s.span_id, 0.0), 0.0), s.span_id not in parents)
        for s in spans
    ]
    return out, by_id


@dataclass(frozen=True)
class NezhaConfig:
    z_thr: float = 4.0
    span_z_thr: float = 2.0
    rare_log_p: float = 0.05
    metric_weight: float = 1.0
    trace_weight: float = 1.0
    log_weight: float = 1.5
    pair_weight: float = 1.0
    caller_discount: float = 0.35
    edge_mode: str = "callee"  # "callee" or "both"
    host_link_weight: float = 0.5


@dataclass(frozen=True)
class ActiveEvent:
    event_id: str
    service: str
    modality: str  # "M", "T", "L"
    intensity: float
    is_root_like: bool = True  # False for pure propagated span duration/error


class NezhaModel:
    """Fault-free baseline profile and homogeneous event-graph ranker (Nezha FSE'23)."""

    def __init__(self, config: NezhaConfig = NezhaConfig()):
        self.config = config
        self.n_normal: int = 0
        self.metric_stats: Dict[Tuple[str, str], Tuple[float, float, float, float]] = {}
        self.metric_global: Dict[str, Tuple[float, float, float, float]] = {}
        self.delta_p95: Dict[Tuple[str, str], float] = {}
        self.span_self_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self.span_svc_stats: Dict[str, Tuple[float, float]] = {}
        self.p_free_event: Dict[str, float] = {}
        self.p_free_pair: Dict[Tuple[str, str], float] = {}
        self.p_free_log: Dict[Tuple[str, str], float] = {}

    def _metric_key(self, item: Any) -> Tuple[str, str]:
        if item.is_edge or "_" in str(item.entity) or ".source." in str(item.entity) or ".destination." in str(item.entity):
            caller, callee = edge_of(item.entity)
            if caller or callee:
                return f"{caller}->{callee}", str(item.name)
        return service_of(item.entity), str(item.name)

    def _metric_alarm(self, item: Any) -> Tuple[float, str]:
        """Return ``(max_robust_z, direction)`` relative to fault-free baseline."""
        vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
        if not vals:
            return 0.0, "up"
        key = self._metric_key(item)
        stats = self.metric_stats.get(key) or self.metric_global.get(str(item.name))
        if stats is None:
            return 0.0, "up"
        med, scale, p05, p95 = stats
        # Tail excess against normal range [p05, p95] scaled robustly, plus jump detection.
        max_v, min_v = max(vals), min(vals)
        up_z = (max_v - med) / scale if max_v > p95 else 0.0
        dn_z = (med - min_v) / scale if min_v < p05 else 0.0
        best_z, direction = (up_z, "up") if up_z >= dn_z else (dn_z, "down")
        if len(vals) >= 2 and key in self.delta_p95:
            d_floor = max(self.delta_p95[key], scale)
            jump = max(abs(vals[i] - vals[i - 1]) for i in range(1, len(vals)))
            jump_z = jump / d_floor
            if jump_z > best_z:
                best_z = jump_z
                idx = max(range(1, len(vals)), key=lambda i: abs(vals[i] - vals[i - 1]))
                direction = "up" if vals[idx] >= vals[idx - 1] else "down"
        return min(float(best_z), 200.0), direction

    def _extract_graph(
        self, window: ParsedWindow
    ) -> Tuple[Dict[str, ActiveEvent], List[Tuple[str, str, str]], Set[str], Set[str]]:
        """Build homogeneous event graph for one window.

        Returns ``(events_by_id, directed_edges, inner_alarm_svcs, callee_svcs)`` where each
        edge is ``(src_event_id, dst_event_id, edge_kind)`` with ``edge_kind`` in
        ``{"call", "intra", "host"}``.
        """
        cfg = self.config
        cand_set = set(window.candidates)
        events: Dict[str, ActiveEvent] = {}
        svc_events: Dict[str, List[str]] = defaultdict(list)
        svc_trace_events: Dict[str, List[str]] = defaultdict(list)
        inner_alarm_svcs: Set[str] = set()
        host_links: Set[Tuple[str, str]] = set()

        def register(ev: ActiveEvent, is_trace: bool = False) -> None:
            prev = events.get(ev.event_id)
            if prev is None or ev.intensity > prev.intensity:
                events[ev.event_id] = ev
            if prev is None:
                svc_events[ev.service].append(ev.event_id)
                if is_trace:
                    svc_trace_events[ev.service].append(ev.event_id)

        # 1. Metric alarm events
        for item in window.metrics:
            z, direction = self._metric_alarm(item)
            if item.host_node and item.entity:
                s_ent = service_of(item.entity)
                s_host = service_of(item.host_node)
                if s_ent in cand_set and s_host in cand_set and s_ent != s_host:
                    host_links.add((s_ent, s_host))
            if z <= cfg.z_thr:
                continue
            intensity = math.log1p(z - cfg.z_thr)
            mname = str(item.name)
            caller, callee = ("", "")
            if item.is_edge or ".source." in str(item.entity) or ".destination." in str(item.entity) or "_" in str(item.entity):
                caller, callee = edge_of(item.entity)
            if caller or callee:
                targets = []
                if callee and callee in cand_set:
                    targets.append((callee, 1.0))
                if cfg.edge_mode == "both" and caller and caller in cand_set and caller != callee:
                    targets.append((caller, 0.7))
                for tgt, mult in targets:
                    eid = f"M|{tgt}|{mname}|{direction}"
                    register(ActiveEvent(eid, tgt, "M", intensity * mult, is_root_like=True))
                    inner_alarm_svcs.add(tgt)
            else:
                svc = service_of(item.entity)
                if svc in cand_set:
                    eid = f"M|{svc}|{mname}|{direction}"
                    register(ActiveEvent(eid, svc, "M", intensity, is_root_like=True))
                    inner_alarm_svcs.add(svc)

        # 2. Trace span events (own self-time & error status)
        span_rows, by_id = _span_self_times(window.spans)
        span_event_of: Dict[str, str] = {}
        span_svc_of: Dict[str, str] = {}
        for s, own_ms, is_leaf in span_rows:
            svc = service_of(s.pod)
            if svc not in cand_set:
                continue
            span_svc_of[s.span_id] = svc
            op = str(s.operation or "op").strip()[:48]
            st = self.span_self_stats.get((svc, op)) or self.span_svc_stats.get(svc)
            own_z = 0.0
            if st is not None:
                med, spread = st
                own_z = (math.log1p(own_ms) - med) / spread
            bad_status = str(s.status or "").strip().upper() not in HEALTHY_SPAN_STATUS
            if bad_status:
                eid = f"T_ERR|{svc}|{op}"
                intensity = 1.0 + max(0.0, math.log1p(max(own_z, 0.0)))
                # A non-leaf error span may simply propagate a callee failure.
                register(ActiveEvent(eid, svc, "T", intensity, is_root_like=is_leaf), is_trace=True)
                span_event_of[s.span_id] = eid
                if is_leaf:
                    inner_alarm_svcs.add(svc)
            elif own_z > cfg.span_z_thr:
                eid = f"T_SLOW|{svc}|{op}"
                intensity = math.log1p(own_z - cfg.span_z_thr)
                register(ActiveEvent(eid, svc, "T", intensity, is_root_like=True), is_trace=True)
                span_event_of[s.span_id] = eid
                inner_alarm_svcs.add(svc)

        # 3. Log events (novel/rare templates and error logs)
        log_counts: Counter = Counter()
        log_err: Dict[Tuple[str, str], bool] = {}
        for _, svc, severity, line in window.logs:
            if svc not in cand_set:
                continue
            tpl = log_template(line)
            if not tpl:
                continue
            key = (svc, tpl)
            log_counts[key] += 1
            body = line.split("message=", 1)[-1]
            if severity in ERROR_SEVERITIES or ERROR_TEXT.search(body):
                log_err[key] = True
        for (svc, tpl), cnt in log_counts.items():
            p_norm = self.p_free_log.get((svc, tpl), 0.0)
            is_err = bool(log_err.get((svc, tpl), False))
            if not is_err and p_norm >= cfg.rare_log_p:
                continue
            novelty = max(0.0, 1.0 - p_norm)
            err_boost = 1.5 if is_err else 0.7
            intensity = math.log1p(cnt) * err_boost * (0.5 + novelty)
            eid = f"L|{svc}|{tpl}"
            register(ActiveEvent(eid, svc, "L", intensity, is_root_like=is_err or p_norm < 0.01))
            if is_err or p_norm < 0.01:
                inner_alarm_svcs.add(svc)

        # 4. Build directed edges in homogeneous event graph
        edges: Set[Tuple[str, str, str]] = set()
        callee_svcs: Set[str] = set()
        # Inter-service call edges from spans
        for s, _, _ in span_rows:
            if s.parent_id and s.parent_id in by_id:
                caller = span_svc_of.get(s.parent_id, "")
                callee = span_svc_of.get(s.span_id, "")
                if caller and callee and caller != callee:
                    u = span_event_of.get(s.parent_id)
                    v = span_event_of.get(s.span_id)
                    if u and v:
                        edges.add((u, v, "call"))
                        callee_svcs.add(callee)
                    elif v and svc_trace_events.get(caller):
                        for cu in svc_trace_events[caller][:3]:
                            edges.add((cu, v, "call"))
                        callee_svcs.add(callee)
                    elif v:
                        callee_svcs.add(callee)

        # Intra-service multimodal edges (trace -> metric/log)
        for svc, eids in svc_events.items():
            t_eids = [e for e in eids if events[e].modality == "T"]
            ml_eids = [e for e in eids if events[e].modality in ("M", "L")]
            anchors = t_eids[:4]
            for u in anchors:
                for v in ml_eids:
                    if u != v:
                        edges.add((u, v, "intra"))
            # Connect metrics to logs inside the same service when no trace exists
            if not anchors and len(ml_eids) >= 2:
                m_eids = [e for e in ml_eids if events[e].modality == "M"]
                l_eids = [e for e in ml_eids if events[e].modality == "L"]
                for u in m_eids[:4]:
                    for v in l_eids[:4]:
                        edges.add((u, v, "intra"))

        # Host deployment edges (service events -> host metric events)
        for s_ent, s_host in host_links:
            s_eids = svc_events.get(s_ent, ())[:3]
            h_eids = [e for e in svc_events.get(s_host, ()) if events[e].modality == "M"][:4]
            for u in s_eids:
                for v in h_eids:
                    edges.add((u, v, "host"))

        return events, sorted(edges), inner_alarm_svcs, callee_svcs

    def fit(self, normal_windows: Sequence[ParsedWindow]) -> "NezhaModel":
        """Fit fault-free metric, span, log-template, and event-pair profiles on ``D_tr`` normals."""
        self.n_normal = len(normal_windows)
        if self.n_normal == 0:
            raise ValueError("NezhaModel.fit requires non-empty normal_windows")

        metric_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        global_vals: Dict[str, List[float]] = defaultdict(list)
        delta_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        span_own_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        span_svc_vals: Dict[str, List[float]] = defaultdict(list)
        log_doc_freq: Counter = Counter()

        for win in normal_windows:
            for item in win.metrics:
                vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
                if not vals:
                    continue
                key = self._metric_key(item)
                metric_vals[key].extend(vals)
                global_vals[str(item.name)].extend(vals)
                for i in range(1, len(vals)):
                    delta_vals[key].append(abs(vals[i] - vals[i - 1]))
            span_rows, _ = _span_self_times(win.spans)
            for s, own_ms, _ in span_rows:
                svc = service_of(s.pod)
                op = str(s.operation or "op").strip()[:48]
                lv = math.log1p(own_ms)
                span_own_vals[(svc, op)].append(lv)
                span_svc_vals[svc].append(lv)
            seen_logs: Set[Tuple[str, str]] = set()
            for _, svc, _, line in win.logs:
                tpl = log_template(line)
                if tpl:
                    seen_logs.add((svc, tpl))
            for key in seen_logs:
                log_doc_freq[key] += 1

        self.metric_stats = {k: _robust_stats(v) for k, v in metric_vals.items() if len(v) >= 5}
        self.metric_global = {k: _robust_stats(v) for k, v in global_vals.items() if len(v) >= 5}
        self.delta_p95 = {
            k: sorted(v)[int(0.95 * (len(v) - 1))]
            for k, v in delta_vals.items()
            if len(v) >= 5
        }
        for k, v in span_own_vals.items():
            if len(v) >= 5:
                xs = sorted(v)
                med = xs[len(xs) // 2]
                spread = max(xs[int(0.95 * (len(xs) - 1))] - med, 0.25)
                self.span_self_stats[k] = (med, spread)
        for k, v in span_svc_vals.items():
            if len(v) >= 5:
                xs = sorted(v)
                med = xs[len(xs) // 2]
                spread = max(xs[int(0.95 * (len(xs) - 1))] - med, 0.25)
                self.span_svc_stats[k] = (med, spread)
        self.p_free_log = {k: c / self.n_normal for k, c in log_doc_freq.items()}

        # Second pass: build normal event graphs to estimate fault-free event & pair support.
        ev_doc_freq: Counter = Counter()
        pair_doc_freq: Counter = Counter()
        for win in normal_windows:
            events, edges, _, _ = self._extract_graph(win)
            for eid in events:
                ev_doc_freq[eid] += 1
            for u, v, _ in edges:
                pair_doc_freq[(u, v)] += 1
        self.p_free_event = {k: c / self.n_normal for k, c in ev_doc_freq.items()}
        self.p_free_pair = {k: c / self.n_normal for k, c in pair_doc_freq.items()}
        return self

    def _attribute_graphs(
        self, graphs: Sequence[Tuple[Dict[str, ActiveEvent], List[Tuple[str, str, str]], Set[str], Set[str]]],
        candidates: Sequence[str],
    ) -> Tuple[List[str], Dict[str, float]]:
        """Differential unary + event-pair support attribution across 1 or more windows."""
        cfg = self.config
        n_win = max(len(graphs), 1)
        mod_w = {"M": cfg.metric_weight, "T": cfg.trace_weight, "L": cfg.log_weight}

        ev_support: Counter = Counter()
        pair_support: Counter = Counter()
        ev_intensity: Dict[str, float] = defaultdict(float)
        ev_obj: Dict[str, ActiveEvent] = {}
        edge_kind_of: Dict[Tuple[str, str], str] = {}
        inner_alarm_all: Set[str] = set()
        callee_all: Set[str] = set()

        for events, edges, inner_svcs, callee_svcs in graphs:
            inner_alarm_all |= inner_svcs
            callee_all |= callee_svcs
            for eid, ev in events.items():
                ev_support[eid] += 1
                ev_intensity[eid] += ev.intensity
                ev_obj[eid] = ev
            for u, v, ek in edges:
                pair_support[(u, v)] += 1
                edge_kind_of[(u, v)] = ek

        svc_val: Dict[str, float] = {c: 0.0 for c in candidates}

        # Unary event divergence against fault-free baseline
        for eid, cnt in ev_support.items():
            ev = ev_obj[eid]
            if ev.service not in svc_val:
                continue
            p_fault = cnt / n_win
            p_free = self.p_free_event.get(eid, 0.0)
            diff = max(0.0, p_fault - p_free)
            mean_int = ev_intensity[eid] / max(cnt, 1)
            contribution = diff * mod_w[ev.modality] * mean_int
            # Attenuate propagated non-root trace alarms when the service lacks inner alarms.
            if ev.modality == "T" and not ev.is_root_like and ev.service not in inner_alarm_all:
                contribution *= cfg.caller_discount
            svc_val[ev.service] += contribution

        # Event-pair divergence against fault-free baseline (Nezha differential graph mining)
        for (u, v), cnt in pair_support.items():
            ek = edge_kind_of[(u, v)]
            eu, ev = ev_obj.get(u), ev_obj.get(v)
            if eu is None or ev is None:
                continue
            p_fault = cnt / n_win
            p_free = self.p_free_pair.get((u, v), 0.0)
            diff = max(0.0, p_fault - p_free)
            if diff <= 0.0:
                continue
            iu = ev_intensity[u] / max(ev_support[u], 1)
            iv = ev_intensity[v] / max(ev_support[v], 1)
            pair_contrib = cfg.pair_weight * diff * math.sqrt(max(iu * iv, 0.0))
            if ek == "call":
                # Attribute anomalous inter-service transition to deeper callee origin.
                if ev.service in svc_val:
                    svc_val[ev.service] += pair_contrib
                if eu.service in svc_val and eu.service not in inner_alarm_all:
                    svc_val[eu.service] += 0.1 * cfg.caller_discount * pair_contrib
            elif ek == "host":
                if ev.service in svc_val:
                    svc_val[ev.service] += cfg.host_link_weight * pair_contrib
            else:
                if ev.service in svc_val:
                    svc_val[ev.service] += pair_contrib

        # Tie-break deterministically by alphabetical name.
        ranked = sorted(candidates, key=lambda c: (-svc_val.get(c, 0.0), c))
        return ranked, {c: round(float(svc_val.get(c, 0.0)), 6) for c in ranked}

    def rank(self, window: ParsedWindow) -> Tuple[List[str], Dict[str, float]]:
        """Rank candidate components for a single fault window."""
        graph = self._extract_graph(window)
        return self._attribute_graphs([graph], window.candidates)

    def rank_incident(self, windows: Sequence[ParsedWindow]) -> Tuple[List[str], Dict[str, float]]:
        """Native multi-window incident-level event-graph pattern ranking."""
        graphs = [self._extract_graph(w) for w in windows]
        candidates = sorted({c for w in windows for c in w.candidates})
        return self._attribute_graphs(graphs, candidates)


def _synth_metric(entity: str, name: str, values: List[float], host_node: str = "") -> Any:
    from types import SimpleNamespace
    return SimpleNamespace(
        entity=entity, name=name, values=values, host_node=host_node,
        is_edge=False, edge_id="", metric_id="M0", source_key=entity, timestamps=[],
    )


def selftest() -> int:
    # Build 20 fault-free synthetic normal windows
    normals: List[ParsedWindow] = []
    for i in range(20):
        jitter = 0.2 * ((i % 5) - 2)
        normals.append(ParsedWindow(
            sample_id=f"norm-{i}",
            dataset="synth",
            candidates=["frontend", "checkoutservice", "cartservice", "node-1", "node-2"],
            metrics=[
                _synth_metric("node-1", "cpu_usage", [10.0 + jitter] * 5),
                _synth_metric("node-2", "cpu_usage", [10.0 + jitter] * 5),
                _synth_metric("cartservice", "cpu_usage", [15.0 + jitter] * 5),
                _synth_metric("checkoutservice", "cpu_usage", [15.0 + jitter] * 5),
            ],
            spans=[
                Span("T0", "root", "ROOT", "frontend-0", "GET /order", "", "OK", 15.0 + jitter, "08:00:00"),
                Span("T1", "leaf", "root", "checkoutservice-0", "PlaceOrder", "", "OK", 12.0 + jitter, "08:00:00"),
            ],
            logs=[
                ("L0", "frontend", "INFO", "message=request accepted id=12345"),
                ("L1", "cartservice", "INFO", "message=cart synced count=2"),
            ],
        ))
    model = NezhaModel().fit(normals)

    # Case 1: Host CPU metric spike on node-2
    c1 = ParsedWindow(
        sample_id="c1",
        dataset="synth",
        candidates=["frontend", "checkoutservice", "cartservice", "node-1", "node-2"],
        metrics=[
            _synth_metric("node-1", "cpu_usage", [10.2] * 5),
            _synth_metric("node-2", "cpu_usage", [85.0, 92.0, 95.0, 94.0, 93.0]),
            _synth_metric("cartservice", "cpu_usage", [15.1] * 5),
            _synth_metric("checkoutservice", "cpu_usage", [15.0] * 5),
        ],
        spans=[],
        logs=[],
    )
    r1, _ = model.rank(c1)
    assert r1[0] == "node-2", r1

    # Case 2: Downstream leaf span slow + ERROR propagating to frontend caller
    c2 = ParsedWindow(
        sample_id="c2",
        dataset="synth",
        candidates=["frontend", "checkoutservice", "cartservice", "node-1", "node-2"],
        metrics=[_synth_metric("node-1", "cpu_usage", [10.0] * 5)],
        spans=[
            Span("T0", "root", "ROOT", "frontend-0", "GET /order", "", "ERROR", 510.0, "08:01:00"),
            Span("T1", "leaf", "root", "checkoutservice-0", "PlaceOrder", "", "ERROR", 500.0, "08:01:00"),
        ],
        logs=[],
    )
    r2, _ = model.rank(c2)
    assert r2[0] == "checkoutservice", r2

    # Case 3: Novel ERROR log burst on cartservice without metric spike
    c3 = ParsedWindow(
        sample_id="c3",
        dataset="synth",
        candidates=["frontend", "checkoutservice", "cartservice", "node-1", "node-2"],
        metrics=[_synth_metric("cartservice", "cpu_usage", [15.0] * 5)],
        spans=[],
        logs=[
            ("L0", "frontend", "INFO", "message=request accepted id=999"),
            ("L1", "cartservice", "ERROR", "message=NullPointerException at CartService.addItem"),
            ("L2", "cartservice", "ERROR", "message=NullPointerException at CartService.addItem"),
            ("L3", "cartservice", "ERROR", "message=NullPointerException at CartService.addItem"),
        ],
    )
    r3, _ = model.rank(c3)
    assert r3[0] == "cartservice", r3

    # Case 4: Incident-level graph ranking combines noisy windows cleanly
    ri, _ = model.rank_incident([c2, c2])
    assert ri[0] == "checkoutservice", ri
    print("[baselines.nezha] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
