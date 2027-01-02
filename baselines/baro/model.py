"""Baseline 3a: BARO (ESEC/FSE 2024 Best Artifact) metric-only robust localization.

Adapts BARO's nonparametric ``RobustScorer`` (Pham et al., ESEC/FSE 2024, phamquiluan/baro)
to the aligned sanitized ``ParsedWindow`` interface:
  1. Fit fault-free robust center and spread ``(median, iqr, mad)`` plus normal step-delta
     spread per metric series on the 800 ``D_tr`` normal windows (strictly metric-only: zero
     spans, zero logs).
  2. For each fault window (``rank``) or concatenated incident series (``rank_incident``),
     compute robust nonparametric deviation ``|v - median| / scale`` and optional internal
     change-point median jump across the series.
  3. Map per-metric deviations to canonical components (supporting ``"callee"`` and
     ``"both"`` edge attribution) and aggregate via ``"max"`` or ``"top3_mean"``.

    python -m baselines.baro --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import ParsedWindow  # noqa: E402
from library.component_ranker import edge_of  # noqa: E402
from library.open_world_attrib import service_of  # noqa: E402


def _quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile on a pre-sorted non-empty sequence."""
    n = len(xs)
    if n == 1:
        return xs[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return xs[lo] + frac * (xs[hi] - xs[lo])


def _median(xs: Sequence[float]) -> float:
    ys = sorted(xs)
    n = len(ys)
    mid = n // 2
    if n % 2 == 1:
        return ys[mid]
    return 0.5 * (ys[mid - 1] + ys[mid])


def _robust_center_scale(
    values: Sequence[float],
    iqr_floor_ratio: float,
) -> Tuple[float, float, float, float]:
    """Return ``(median, iqr, mad, denom)`` with outlier-resistant scaling."""
    xs = sorted(float(v) for v in values)
    med = _quantile(xs, 0.5)
    q25 = _quantile(xs, 0.25)
    q75 = _quantile(xs, 0.75)
    iqr = max(q75 - q25, 0.0)
    abs_dev = sorted(abs(v - med) for v in xs)
    mad = _quantile(abs_dev, 0.5)
    denom = max(iqr, 1.4826 * mad, iqr_floor_ratio * max(abs(med), 1.0), 1e-6)
    return med, iqr, mad, denom


def _is_edge_item(item: Any) -> bool:
    ent = str(item.entity)
    return bool(item.is_edge or "_" in ent or ".source." in ent or ".destination." in ent)


def _metric_key(item: Any) -> Tuple[str, str]:
    if _is_edge_item(item):
        caller, callee = edge_of(item.entity)
        if caller or callee:
            return f"{caller}->{callee}", str(item.name)
    return service_of(item.entity), str(item.name)


@dataclass(frozen=True)
class BaroConfig:
    stat_mode: str = "max"       # "max" or "median"
    use_cp: bool = True          # include within-series change-point median jump
    edge_mode: str = "callee"    # "callee" or "both"
    comp_agg: str = "max"        # "max" or "top3_mean"
    iqr_floor_ratio: float = 1e-3


class BaroModel:
    """Metric-only nonparametric robust ranker adapted from BARO (FSE 2024)."""

    def __init__(self, config: BaroConfig = BaroConfig()):
        if config.stat_mode not in ("max", "median"):
            raise ValueError(f"unsupported stat_mode: {config.stat_mode}")
        if config.edge_mode not in ("callee", "both"):
            raise ValueError(f"unsupported edge_mode: {config.edge_mode}")
        if config.comp_agg not in ("max", "top3_mean"):
            raise ValueError(f"unsupported comp_agg: {config.comp_agg}")
        self.config = config
        self.n_normal: int = 0
        self.metric_stats: Dict[Tuple[str, str], Tuple[float, float, float, float]] = {}
        self.metric_global: Dict[str, Tuple[float, float, float, float]] = {}
        self.delta_denom: Dict[Tuple[str, str], float] = {}
        self.delta_global: Dict[str, float] = {}

    def fit(self, normal_windows: Sequence[ParsedWindow]) -> "BaroModel":
        """Fit fault-free median/IQR/MAD statistics strictly from ``D_tr`` normal metrics."""
        self.n_normal = len(normal_windows)
        if self.n_normal == 0:
            raise ValueError("BaroModel.fit requires non-empty normal_windows")

        series_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        global_vals: Dict[str, List[float]] = defaultdict(list)
        delta_vals: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        delta_glob: Dict[str, List[float]] = defaultdict(list)

        for win in normal_windows:
            for item in win.metrics:
                vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
                if not vals:
                    continue
                key = _metric_key(item)
                mname = str(item.name)
                series_vals[key].extend(vals)
                global_vals[mname].extend(vals)
                for i in range(1, len(vals)):
                    step = abs(vals[i] - vals[i - 1])
                    delta_vals[key].append(step)
                    delta_glob[mname].append(step)

        ratio = self.config.iqr_floor_ratio
        self.metric_stats = {
            k: _robust_center_scale(v, ratio)
            for k, v in series_vals.items()
            if len(v) >= 5
        }
        self.metric_global = {
            k: _robust_center_scale(v, ratio)
            for k, v in global_vals.items()
            if len(v) >= 5
        }
        for k, v in delta_vals.items():
            if len(v) >= 5:
                _, _, _, d_scale = _robust_center_scale(v, ratio)
                self.delta_denom[k] = d_scale
        for k, v in delta_glob.items():
            if len(v) >= 5:
                _, _, _, d_scale = _robust_center_scale(v, ratio)
                self.delta_global[k] = d_scale
        return self

    def _series_deviation(self, key: Tuple[str, str], mname: str, vals: Sequence[float]) -> float:
        """Compute robust nonparametric shift + optional internal change-point jump."""
        if not vals:
            return 0.0
        stats = self.metric_stats.get(key) or self.metric_global.get(mname)
        if stats is None:
            return 0.0
        med, _, _, denom = stats

        devs = [abs(v - med) / denom for v in vals]
        shift_val = max(devs) if self.config.stat_mode == "max" else _median(devs)

        best_val = shift_val
        if self.config.use_cp and len(vals) >= 3:
            d_scale = max(
                self.delta_denom.get(key, self.delta_global.get(mname, denom)),
                denom,
            )
            # Evaluate every split point dividing series into pre/post segments.
            best_jump = 0.0
            for split in range(1, len(vals)):
                pre_med = _median(vals[:split])
                post_med = _median(vals[split:])
                jump = abs(post_med - pre_med) / d_scale
                if jump > best_jump:
                    best_jump = jump
            if best_jump > best_val:
                best_val = best_jump
        return min(float(best_val), 1e6)

    def _targets_for_item(self, item: Any, cand_set: set) -> List[str]:
        if _is_edge_item(item):
            caller, callee = edge_of(item.entity)
            if caller or callee:
                out: List[str] = []
                if callee and callee in cand_set:
                    out.append(callee)
                if (
                    self.config.edge_mode == "both"
                    and caller
                    and caller in cand_set
                    and caller != callee
                ):
                    out.append(caller)
                return out
        svc = service_of(item.entity)
        return [svc] if svc in cand_set else []

    def _aggregate_series(
        self,
        series_map: Dict[Tuple[Tuple[str, str], str], List[float]],
        target_map: Dict[Tuple[Tuple[str, str], str], List[str]],
        candidates: Sequence[str],
    ) -> Tuple[List[str], Dict[str, float]]:
        comp_vals: Dict[str, List[float]] = {c: [] for c in candidates}
        for s_key, vals in series_map.items():
            key, mname = s_key[0], s_key[1]
            dev = self._series_deviation(key, mname, vals)
            for tgt in target_map[s_key]:
                if tgt in comp_vals:
                    comp_vals[tgt].append(dev)

        agg_val: Dict[str, float] = {}
        for c in candidates:
            xs = sorted(comp_vals.get(c, ()), reverse=True)
            if not xs:
                agg_val[c] = 0.0
            elif self.config.comp_agg == "max":
                agg_val[c] = xs[0]
            else:
                top3 = xs[:3]
                agg_val[c] = sum(top3) / len(top3)

        ranked = sorted(candidates, key=lambda c: (-agg_val.get(c, 0.0), c))
        return ranked, {c: round(float(agg_val.get(c, 0.0)), 6) for c in ranked}

    def rank(self, window: ParsedWindow) -> Tuple[List[str], Dict[str, float]]:
        """Rank candidate components for a single window (metric-only)."""
        cand_set = set(window.candidates)
        series_map: Dict[Tuple[Tuple[str, str], str], List[float]] = {}
        target_map: Dict[Tuple[Tuple[str, str], str], List[str]] = {}
        for item in window.metrics:
            vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
            if not vals:
                continue
            targets = self._targets_for_item(item, cand_set)
            if not targets:
                continue
            key = _metric_key(item)
            mname = str(item.name)
            s_key = (key, mname)
            if s_key not in series_map:
                series_map[s_key] = list(vals)
                target_map[s_key] = targets
            else:
                series_map[s_key].extend(vals)
                seen = set(target_map[s_key])
                for t in targets:
                    if t not in seen:
                        target_map[s_key].append(t)
                        seen.add(t)
        return self._aggregate_series(series_map, target_map, window.candidates)

    def rank_incident(self, windows: Sequence[ParsedWindow]) -> Tuple[List[str], Dict[str, float]]:
        """Concatenate per-metric values across incident windows (time order) and rank."""
        ordered = sorted(windows, key=lambda w: w.sample_id)
        candidates = sorted({c for w in ordered for c in w.candidates})
        cand_set = set(candidates)
        series_map: Dict[Tuple[Tuple[str, str], str], List[float]] = defaultdict(list)
        target_map: Dict[Tuple[Tuple[str, str], str], List[str]] = {}
        for win in ordered:
            for item in win.metrics:
                vals = [float(v) for v in (item.values or ()) if math.isfinite(float(v))]
                if not vals:
                    continue
                targets = self._targets_for_item(item, cand_set)
                if not targets:
                    continue
                key = _metric_key(item)
                mname = str(item.name)
                s_key = (key, mname)
                series_map[s_key].extend(vals)
                if s_key not in target_map:
                    target_map[s_key] = list(targets)
                else:
                    seen = set(target_map[s_key])
                    for t in targets:
                        if t not in seen:
                            target_map[s_key].append(t)
                            seen.add(t)
        return self._aggregate_series(series_map, target_map, candidates)


def _synth_metric(entity: str, name: str, values: List[float]) -> Any:
    from types import SimpleNamespace
    return SimpleNamespace(
        entity=entity, name=name, values=values, host_node="",
        is_edge=False, edge_id="", metric_id="M0", source_key=entity, timestamps=[],
    )


def selftest() -> int:
    # 20 synthetic normals WITH extreme single-point outliers on node-1 to verify
    # median/IQR robustness against mean/std blow-up.
    normals: List[ParsedWindow] = []
    for i in range(20):
        jitter = 0.25 * ((i % 5) - 2)
        node1_vals = [10.0 + jitter] * 5
        if i in (3, 11):
            node1_vals[2] = 500.0  # outlier in normal data
        normals.append(ParsedWindow(
            sample_id=f"2025-01-01 00:{i:02d}:00|n{i}",
            dataset="synth",
            candidates=["frontend", "cartservice", "node-1", "node-2"],
            metrics=[
                _synth_metric("node-1", "cpu_usage", node1_vals),
                _synth_metric("node-2", "disk_usage", [20.0 + jitter] * 5),
                _synth_metric("frontend", "cpu_usage", [15.0 + jitter] * 5),
                _synth_metric("cartservice", "cpu_usage", [12.0 + jitter] * 5),
            ],
            spans=[],
            logs=[],
        ))
    model = BaroModel(BaroConfig(stat_mode="max", use_cp=True)).fit(normals)

    # Window 1: clear step jump + sustained spike on node-2 disk_usage
    w1 = ParsedWindow(
        sample_id="2025-01-02 08:00:00|f1",
        dataset="synth",
        candidates=["frontend", "cartservice", "node-1", "node-2"],
        metrics=[
            _synth_metric("node-1", "cpu_usage", [10.3, 10.1, 10.2, 10.4, 10.2]),
            _synth_metric("node-2", "disk_usage", [20.2, 20.5, 88.0, 95.0, 96.0]),
            _synth_metric("frontend", "cpu_usage", [15.1] * 5),
            _synth_metric("cartservice", "cpu_usage", [12.2] * 5),
        ],
        spans=[],
        logs=[],
    )
    r1, w1_vals = model.rank(w1)
    assert r1[0] == "node-2", (r1, w1_vals)

    # Window 2: continuation of fault on node-2
    w2 = ParsedWindow(
        sample_id="2025-01-02 08:01:00|f2",
        dataset="synth",
        candidates=["frontend", "cartservice", "node-1", "node-2"],
        metrics=[
            _synth_metric("node-1", "cpu_usage", [10.1] * 5),
            _synth_metric("node-2", "disk_usage", [95.0, 96.0, 97.0, 96.5, 97.2]),
            _synth_metric("frontend", "cpu_usage", [15.0] * 5),
            _synth_metric("cartservice", "cpu_usage", [12.1] * 5),
        ],
        spans=[],
        logs=[],
    )
    ri, ri_vals = model.rank_incident([w2, w1])
    assert ri[0] == "node-2", (ri, ri_vals)

    # Median mode also ranks node-2 first on sustained shift
    med_model = BaroModel(BaroConfig(stat_mode="median", use_cp=False)).fit(normals)
    rm, _ = med_model.rank(w1)
    assert rm[0] == "node-2", rm

    # Ensure strictly metric-only: empty metrics yields deterministic 0.0 weights
    w_empty = ParsedWindow(
        sample_id="empty", dataset="synth", candidates=["b", "a"],
        metrics=[], spans=[], logs=[],
    )
    re_list, re_vals = model.rank(w_empty)
    assert re_list == ["a", "b"] and all(v == 0.0 for v in re_vals.values())

    print("[baselines.baro] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
