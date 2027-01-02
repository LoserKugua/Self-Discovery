"""Baseline 3b: TraceRCA (IWQoS 2021) trace-only root cause localization.

Adapts TraceRCA (Li et al., IWQoS 2021) to the aligned sanitized ``ParsedWindow`` interface:
  1. Fit fault-free latency distributions (both total ``log1p(duration_ms)`` and own
     ``log1p(self_ms)``) at ``(caller, callee, op)``, ``(callee, op)``, and ``callee``
     levels strictly from the 800 ``D_tr`` normal windows (zero metrics, zero logs).
  2. Reconstruct trace call trees inside each window, detect anomalous invocations (unhealthy
     status code or latency excess above ``lat_z_thr``), and partition trees into ``T_abn``
     vs ``T_norm``.
  3. Mine candidate microservice itemsets ``S`` (singletons, anomalous edges, and full
     anomalous trace service sets), compute Jaccard Index ``JI(S)`` penalized by fault-free
     normal traces and ``norm_weight * P_free_trace(S)``, and In-Set Suspiciousness
     ``IS(m, S)`` from incoming vs outgoing anomalous invocations. Rank components by
     ``max_{S containing m} (JI(S) * IS(m, S))``.

When spans exist in a window/incident but zero spans cross the anomaly threshold, fall back
purely within traces to peak own-self-time latency excess. Host nodes absent from traces
receive ``0.0`` without artificial patching.

    python -m baselines.tracerca --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import ParsedWindow  # noqa: E402
from knowledge.signals import HEALTHY_SPAN_STATUS, Span  # noqa: E402
from library.open_world_attrib import service_of  # noqa: E402


@dataclass(frozen=True)
class TraceRCAConfig:
    lat_z_thr: float = 3.0       # 2.0 | 3.0 | 4.0
    use_self_time: bool = True   # True uses own_self_ms, False uses total duration_ms
    is_mode: str = "directed"    # "directed" | "abs"
    norm_weight: float = 1.0     # 0.5 | 1.0 | 2.0


@dataclass
class _SpanRow:
    span: Span
    caller: str          # "" for root or orphan span
    callee: str          # canonical service stem
    op: str
    own_ms: float
    total_ms: float
    bad_status: bool
    is_root: bool


@dataclass
class _TraceTree:
    services: FrozenSet[str]
    rows: List[_SpanRow]
    abn_rows: List[_SpanRow]
    abn_edges: Set[Tuple[str, str]]
    has_anomaly: bool


def _robust_log_stats(values: Sequence[float]) -> Tuple[float, float]:
    """Return ``(median, spread)`` in log1p(ms) space with strict floor ``0.25``."""
    xs = sorted(values)
    n = len(xs)
    med = xs[n // 2]
    p95 = xs[int(0.95 * (n - 1))]
    spread = max(p95 - med, 0.25)
    return med, spread


def _build_span_rows(spans: Sequence[Span]) -> Tuple[List[_SpanRow], Dict[str, List[_SpanRow]]]:
    """Reconstruct call-tree connected components and own self-time per span."""
    by_id: Dict[str, Span] = {}
    for s in spans:
        if s.span_id:
            by_id[s.span_id] = s

    child_dur: Dict[str, float] = defaultdict(float)
    for s in spans:
        pid = s.parent_id
        if pid and pid != s.span_id and pid in by_id:
            child_dur[pid] += max(float(s.duration_ms), 0.0)

    rows: List[_SpanRow] = []
    # Union-Find over span indices to group connected call trees.
    parent_uf = list(range(len(spans)))

    def find(x: int) -> int:
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent_uf[rb] = ra

    id_to_idx: Dict[str, int] = {}
    for idx, s in enumerate(spans):
        if s.span_id:
            id_to_idx[s.span_id] = idx
        total_ms = max(float(s.duration_ms), 0.0)
        own_ms = max(total_ms - child_dur.get(s.span_id, 0.0), 0.0)
        has_parent = bool(s.parent_id and s.parent_id != s.span_id and s.parent_id in by_id)
        caller = service_of(by_id[s.parent_id].pod) if has_parent else ""
        callee = service_of(s.pod)
        op = str(s.operation or "op").strip()[:48]
        bad_status = str(s.status or "").strip().upper() not in HEALTHY_SPAN_STATUS
        rows.append(_SpanRow(
            span=s,
            caller=caller,
            callee=callee,
            op=op,
            own_ms=own_ms,
            total_ms=total_ms,
            bad_status=bad_status,
            is_root=not has_parent,
        ))

    for idx, s in enumerate(spans):
        if s.parent_id and s.parent_id != s.span_id and s.parent_id in id_to_idx:
            union(idx, id_to_idx[s.parent_id])

    # Fallback: if spans carry distinct trace_id values, also link spans sharing trace_id
    # when trace_id is not a generic per-span ID like "T00".
    trees: Dict[str, List[_SpanRow]] = defaultdict(list)
    for idx, row in enumerate(rows):
        root_key = f"tree_{find(idx)}"
        trees[root_key].append(row)
    return rows, trees


class TraceRCAModel:
    """Trace-only anomalous-itemset Jaccard × In-Set Suspiciousness ranker (IWQoS 2021)."""

    def __init__(self, config: TraceRCAConfig = TraceRCAConfig()):
        if config.is_mode not in ("directed", "abs"):
            raise ValueError(f"unsupported is_mode: {config.is_mode}")
        self.config = config
        self.n_normal: int = 0
        self.own_edge_op: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
        self.own_svc_op: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self.own_svc: Dict[str, Tuple[float, float]] = {}
        self.tot_edge_op: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
        self.tot_svc_op: Dict[Tuple[str, str], Tuple[float, float]] = {}
        self.tot_svc: Dict[str, Tuple[float, float]] = {}
        self.p_free_trace: Dict[FrozenSet[str], float] = {}

    def _lookup_stats(self, row: _SpanRow, use_self: bool) -> Optional[Tuple[float, float]]:
        if use_self:
            return (
                self.own_edge_op.get((row.caller, row.callee, row.op))
                or self.own_svc_op.get((row.callee, row.op))
                or self.own_svc.get(row.callee)
            )
        return (
            self.tot_edge_op.get((row.caller, row.callee, row.op))
            or self.tot_svc_op.get((row.callee, row.op))
            or self.tot_svc.get(row.callee)
        )

    def _lat_excess(self, row: _SpanRow, use_self: Optional[bool] = None) -> float:
        flag = self.config.use_self_time if use_self is None else use_self
        stats = self._lookup_stats(row, flag)
        if stats is None:
            return 0.0
        med, spread = stats
        dur = row.own_ms if flag else row.total_ms
        return (math.log1p(dur) - med) / spread

    def _extract_trees(self, window: ParsedWindow) -> Tuple[List[_SpanRow], List[_TraceTree]]:
        rows, raw_trees = _build_span_rows(window.spans)
        thr = self.config.lat_z_thr
        trees: List[_TraceTree] = []
        for trows in raw_trees.values():
            svcs = frozenset(r.callee for r in trows if r.callee)
            if not svcs:
                continue
            abn_rows: List[_SpanRow] = []
            abn_edges: Set[Tuple[str, str]] = set()
            for r in trows:
                if not r.callee:
                    continue
                is_abn = r.bad_status or (self._lat_excess(r) > thr)
                if is_abn:
                    abn_rows.append(r)
                    if r.caller and r.caller != r.callee:
                        abn_edges.add((r.caller, r.callee))
            trees.append(_TraceTree(
                services=svcs,
                rows=trows,
                abn_rows=abn_rows,
                abn_edges=abn_edges,
                has_anomaly=bool(abn_rows),
            ))
        return rows, trees

    def fit(self, normal_windows: Sequence[ParsedWindow]) -> "TraceRCAModel":
        """Fit hierarchical latency baselines and fault-free trace itemset frequencies."""
        self.n_normal = len(normal_windows)
        if self.n_normal == 0:
            raise ValueError("TraceRCAModel.fit requires non-empty normal_windows")

        own_eo: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
        own_so: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        own_s: Dict[str, List[float]] = defaultdict(list)
        tot_eo: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
        tot_so: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        tot_s: Dict[str, List[float]] = defaultdict(list)

        for win in normal_windows:
            rows, _ = _build_span_rows(win.spans)
            for r in rows:
                if not r.callee:
                    continue
                lo = math.log1p(r.own_ms)
                lt = math.log1p(r.total_ms)
                own_eo[(r.caller, r.callee, r.op)].append(lo)
                own_so[(r.callee, r.op)].append(lo)
                own_s[r.callee].append(lo)
                tot_eo[(r.caller, r.callee, r.op)].append(lt)
                tot_so[(r.callee, r.op)].append(lt)
                tot_s[r.callee].append(lt)

        self.own_edge_op = {k: _robust_log_stats(v) for k, v in own_eo.items() if len(v) >= 5}
        self.own_svc_op = {k: _robust_log_stats(v) for k, v in own_so.items() if len(v) >= 5}
        self.own_svc = {k: _robust_log_stats(v) for k, v in own_s.items() if len(v) >= 5}
        self.tot_edge_op = {k: _robust_log_stats(v) for k, v in tot_eo.items() if len(v) >= 5}
        self.tot_svc_op = {k: _robust_log_stats(v) for k, v in tot_so.items() if len(v) >= 5}
        self.tot_svc = {k: _robust_log_stats(v) for k, v in tot_s.items() if len(v) >= 5}

        # Second pass: estimate fault-free anomalous-trace itemset rates P_free_trace(S).
        itemset_doc_freq: Counter = Counter()
        for win in normal_windows:
            _, trees = self._extract_trees(win)
            seen_in_win: Set[FrozenSet[str]] = set()
            for tree in trees:
                if not tree.has_anomaly:
                    continue
                for r in tree.abn_rows:
                    seen_in_win.add(frozenset((r.callee,)))
                for u, v in tree.abn_edges:
                    seen_in_win.add(frozenset((u, v)))
                abn_svcs = frozenset(r.callee for r in tree.abn_rows if r.callee)
                if abn_svcs:
                    seen_in_win.add(abn_svcs)
            for s in seen_in_win:
                itemset_doc_freq[s] += 1
        self.p_free_trace = {s: c / self.n_normal for s, c in itemset_doc_freq.items()}
        return self

    def _inset_suspiciousness(
        self,
        svc: str,
        itemset: FrozenSet[str],
        t_abn: Sequence[_TraceTree],
    ) -> float:
        """Compute TraceRCA In-Set Suspiciousness ``IS(svc, S)`` across anomalous trees.

        Evaluates incoming vs outgoing anomalous invocations incident to ``svc`` across the
        full anomalous subgraph of each tree containing ``itemset`` so intermediate callers
        are never mistaken for sinks when evaluated inside a caller-side subset.
        """
        in_abn = 0.0
        out_abn = 0.0
        for tree in t_abn:
            if not itemset.issubset(tree.services):
                continue
            for r in tree.abn_rows:
                # Incoming anomalous invocation ending at svc
                if r.callee == svc:
                    in_abn += 1.0
                # Outgoing anomalous invocation starting at svc toward another anomalous service
                if r.caller == svc and r.callee != svc:
                    out_abn += 1.0

        total = in_abn + out_abn
        if total <= 0.0:
            return 0.0
        diff = (in_abn - out_abn) / total
        if self.config.is_mode == "directed":
            # Favor root-like sinks (in_abn > out_abn) while keeping small non-zero residual.
            return max(diff, 0.0) + 0.1 * abs(diff)
        return abs(diff)

    def _rank_from_trees(
        self,
        all_rows: Sequence[_SpanRow],
        trees: Sequence[_TraceTree],
        candidates: Sequence[str],
    ) -> Tuple[List[str], Dict[str, float]]:
        cand_set = set(candidates)
        comp_val: Dict[str, float] = {c: 0.0 for c in candidates}

        t_abn = [t for t in trees if t.has_anomaly]
        t_norm = [t for t in trees if not t.has_anomaly]

        if t_abn:
            # Mine candidate itemsets S: singletons, anomalous edges, and full anomalous-subgraph sets.
            cand_sets: Set[FrozenSet[str]] = set()
            for tree in t_abn:
                abn_svcs = frozenset(r.callee for r in tree.abn_rows if r.callee in cand_set)
                for s in abn_svcs:
                    cand_sets.add(frozenset((s,)))
                for u, v in tree.abn_edges:
                    if u in cand_set and v in cand_set:
                        cand_sets.add(frozenset((u, v)))
                if len(abn_svcs) >= 2:
                    cand_sets.add(abn_svcs)
                    # Also include full trace service set when it differs slightly
                    full_cand = frozenset(s for s in tree.services if s in cand_set)
                    if 2 <= len(full_cand) <= 12:
                        cand_sets.add(full_cand)

            n_abn = len(t_abn)
            for itemset in cand_sets:
                hit_abn = sum(1 for t in t_abn if itemset.issubset(t.services))
                if hit_abn == 0:
                    continue
                hit_norm = sum(1 for t in t_norm if itemset.issubset(t.services))
                p_free = self.p_free_trace.get(itemset, 0.0)
                denom = n_abn + hit_norm + self.config.norm_weight * p_free * max(n_abn, 1.0)
                ji = hit_abn / denom if denom > 0.0 else 0.0
                for svc in itemset:
                    if svc not in comp_val:
                        continue
                    is_val = self._inset_suspiciousness(svc, itemset, t_abn)
                    prod = ji * is_val
                    if prod > comp_val[svc]:
                        comp_val[svc] = prod
        elif all_rows:
            # Pure trace-only fallback: peak own-self-time latency excess when spans exist
            # but zero invocations crossed the anomaly threshold.
            for r in all_rows:
                if r.callee not in comp_val:
                    continue
                exc = max(self._lat_excess(r, use_self=True), 0.0)
                if exc > comp_val[r.callee]:
                    comp_val[r.callee] = exc

        ranked = sorted(candidates, key=lambda c: (-comp_val.get(c, 0.0), c))
        return ranked, {c: round(float(comp_val.get(c, 0.0)), 6) for c in ranked}

    def rank(self, window: ParsedWindow) -> Tuple[List[str], Dict[str, float]]:
        """Rank candidate components for a single window (trace-only)."""
        rows, trees = self._extract_trees(window)
        return self._rank_from_trees(rows, trees, window.candidates)

    def rank_incident(self, windows: Sequence[ParsedWindow]) -> Tuple[List[str], Dict[str, float]]:
        """Pool trace trees across all windows of an injection and run TraceRCA."""
        all_rows: List[_SpanRow] = []
        all_trees: List[_TraceTree] = []
        candidates = sorted({c for w in windows for c in w.candidates})
        for win in windows:
            rows, trees = self._extract_trees(win)
            all_rows.extend(rows)
            all_trees.extend(trees)
        return self._rank_from_trees(all_rows, all_trees, candidates)


def selftest() -> int:
    # 20 normal windows containing two healthy call chains:
    #   frontend -> cartservice -> redis
    #   frontend -> checkoutservice -> paymentservice
    normals: List[ParsedWindow] = []
    cands = ["frontend", "cartservice", "redis", "checkoutservice", "paymentservice", "node-1"]
    for i in range(20):
        j = 0.5 * ((i % 5) - 2)
        normals.append(ParsedWindow(
            sample_id=f"norm-{i}",
            dataset="synth",
            candidates=cands,
            metrics=[],
            spans=[
                Span("T0", f"a0_{i}", "ROOT", "frontend-0", "GET /cart", "", "OK", 30.0 + j, "08:00:00"),
                Span("T1", f"a1_{i}", f"a0_{i}", "cartservice-0", "GetCart", "", "OK", 20.0 + j, "08:00:00"),
                Span("T2", f"a2_{i}", f"a1_{i}", "redis-0", "GET", "", "OK", 10.0 + j, "08:00:00"),
                Span("T3", f"b0_{i}", "ROOT", "frontend-0", "POST /checkout", "", "OK", 40.0 + j, "08:00:01"),
                Span("T4", f"b1_{i}", f"b0_{i}", "checkoutservice-0", "PlaceOrder", "", "OK", 30.0 + j, "08:00:01"),
                Span("T5", f"b2_{i}", f"b1_{i}", "paymentservice-0", "Charge", "", "OK", 15.0 + j, "08:00:01"),
            ],
            logs=[],
        ))
    model = TraceRCAModel(TraceRCAConfig(lat_z_thr=3.0, use_self_time=True, is_mode="directed")).fit(normals)

    # Fault window: paymentservice is slow + failing, propagating ERROR up to checkoutservice & frontend.
    fault_win = ParsedWindow(
        sample_id="fault-1",
        dataset="synth",
        candidates=cands,
        metrics=[],
        spans=[
            # Healthy cart chain (serves as T_norm)
            Span("T0", "na0", "ROOT", "frontend-0", "GET /cart", "", "OK", 30.0, "08:05:00"),
            Span("T1", "na1", "na0", "cartservice-0", "GetCart", "", "OK", 20.0, "08:05:00"),
            Span("T2", "na2", "na1", "redis-0", "GET", "", "OK", 10.0, "08:05:00"),
            # Failing checkout -> payment chain (T_abn)
            Span("T3", "nb0", "ROOT", "frontend-0", "POST /checkout", "", "ERROR", 540.0, "08:05:01"),
            Span("T4", "nb1", "nb0", "checkoutservice-0", "PlaceOrder", "", "ERROR", 525.0, "08:05:01"),
            Span("T5", "nb2", "nb1", "paymentservice-0", "Charge", "", "ERROR", 510.0, "08:05:01"),
        ],
        logs=[],
    )
    r_win, v_win = model.rank(fault_win)
    assert r_win[0] == "paymentservice", (r_win, v_win)
    assert v_win["node-1"] == 0.0, v_win

    r_inc, v_inc = model.rank_incident([fault_win, fault_win])
    assert r_inc[0] == "paymentservice", (r_inc, v_inc)

    # Also test abs IS mode
    abs_model = TraceRCAModel(TraceRCAConfig(lat_z_thr=3.0, use_self_time=False, is_mode="abs")).fit(normals)
    r_abs, v_abs = abs_model.rank(fault_win)
    assert r_abs[0] == "paymentservice", (r_abs, v_abs)

    # Latency-only fallback when zero spans cross anomaly threshold
    mild_win = ParsedWindow(
        sample_id="mild-1",
        dataset="synth",
        candidates=cands,
        metrics=[],
        spans=[
            Span("T0", "ma0", "ROOT", "frontend-0", "GET /cart", "", "OK", 30.0, "08:06:00"),
            Span("T1", "ma1", "ma0", "cartservice-0", "GetCart", "", "OK", 20.0, "08:06:00"),
            Span("T2", "ma2", "ma1", "redis-0", "GET", "", "OK", 13.0, "08:06:00"),
        ],
        logs=[],
    )
    r_mild, v_mild = model.rank(mild_win)
    assert r_mild[0] == "redis", (r_mild, v_mild)
    assert v_mild["node-1"] == 0.0, v_mild

    print("[baselines.tracerca] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
