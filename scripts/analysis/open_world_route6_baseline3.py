"""Route 6 Baseline 3 runner: BARO (FSE 2024) + TraceRCA (IWQoS 2021) vs Nezha & Route 4/5.

    python scripts/analysis/open_world_route6_baseline3.py --selftest
    python scripts/analysis/open_world_route6_baseline3.py --all
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
from collections import defaultdict
from itertools import product
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.baro import BaroConfig, BaroModel  # noqa: E402
from baselines.data_adapter import (  # noqa: E402
    DEFAULT_R4_HANDOFF,
    DEFAULT_R5_HANDOFF,
    ParsedWindow,
    audit_sanitization,
    load_held_windows,
    load_test_windows,
    load_train_normals,
)
from baselines.eval_utils import (  # noqa: E402
    METRIC_KEYS,
    aggregate_by_injection,
    bootstrap_averager,
    grade_prediction,
    pooled_draws,
    summarize_interval,
)
from baselines.tracerca import TraceRCAConfig, TraceRCAModel  # noqa: E402
from library.open_world_attrib import service_of  # noqa: E402
from library.xfer_rl_reward import is_true_entity  # noqa: E402

TEST_PAIRS = (("25", "21"), ("22", "21"), ("25", "nz"), ("22", "25"))
TEST_TARGETS = ("aiops2021", "aiops2025", "nezha")
ALL_DATASETS = ("aiops2022", "aiops2021", "aiops2025", "nezha")
DS_TO_SHORT = {"aiops2021": "21", "aiops2022": "22", "aiops2025": "25", "nezha": "nz"}
SHORT_TO_DS = {v: k for k, v in DS_TO_SHORT.items()}
BUDGET_ORDER = ("k1", "k3", "k5", "k10", "k0")
BUDGET_LABEL = {"k1": "k=1", "k3": "k=3", "k5": "k=5", "k10": "k=10", "k0": "all"}
BOOT = 1000
DEFAULT_OUT_DIR = pathlib.Path("handoff/results/open_world_route6")

BARO_STAT_MODES = ("max", "median")
BARO_USE_CP = (True, False)
BARO_EDGE_MODES = ("callee", "both")
BARO_COMP_AGGS = ("max", "top3_mean")

TRCA_LAT_Z = (2.0, 3.0, 4.0)
TRCA_USE_SELF = (True, False)
TRCA_IS_MODES = ("directed", "abs")
TRCA_NORM_WEIGHTS = (0.5, 1.0, 2.0)


def _load_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _gold_in_spans(win: ParsedWindow) -> bool:
    span_svcs = {service_of(s.pod) for s in win.spans if s.pod}
    gold_svcs = {service_of(g) for g in win.gold if g}
    return bool(span_svcs & gold_svcs)


def _trace_coverage(windows: Sequence[ParsedWindow]) -> Dict[str, Any]:
    total = len(windows)
    has_span = sum(1 for w in windows if w.spans)
    gold_cov = sum(1 for w in windows if _gold_in_spans(w))
    return {
        "n_windows": total,
        "has_spans_pct": round(100.0 * has_span / total, 1) if total else 0.0,
        "trace_gold_cov_pct": round(100.0 * gold_cov / total, 1) if total else 0.0,
    }


def _eval_localization_windows(
    windows: Sequence[ParsedWindow],
    ranked_map: Mapping[str, Sequence[str]],
) -> Dict[str, Dict[str, float]]:
    """Compute macro and micro ``entity1 / entity3 / strict1`` for pure localization."""
    if not windows:
        zero = {"entity1": 0.0, "entity3": 0.0, "strict1": 0.0}
        return {"macro": dict(zero), "micro": dict(zero)}
    by_type: Dict[str, List[List[float]]] = defaultdict(list)
    all_rows: List[List[float]] = []
    for win in windows:
        ents = list(ranked_map[win.sample_id])[:3]
        vals = grade_prediction(ents, "", win.true_type, win.gold)
        by_type[win.true_type].append(vals)
        all_rows.append(vals)
    keys = ("entity1", "entity3", "strict1")
    idxs = (0, 1, 4)
    macro_arr = 100.0 * np.mean([np.mean(by_type[t], axis=0) for t in sorted(by_type)], axis=0)
    micro_arr = 100.0 * np.mean(all_rows, axis=0)
    return {
        "macro": {k: round(float(macro_arr[i]), 1) for k, i in zip(keys, idxs)},
        "micro": {k: round(float(micro_arr[i]), 1) for k, i in zip(keys, idxs)},
    }


def _eval_native_incident(
    model: Any,
    windows: Sequence[ParsedWindow],
) -> Dict[str, Any]:
    """Run model's native multi-window ``rank_incident`` per ``injection``."""
    grouped: Dict[str, List[ParsedWindow]] = defaultdict(list)
    for win in windows:
        grouped[win.injection].append(win)
    by_type: Dict[str, List[List[float]]] = defaultdict(list)
    all_rows: List[List[float]] = []
    per_inj: Dict[str, Dict[str, Any]] = {}
    for inj_id in sorted(grouped):
        wins = grouped[inj_id]
        ranked, _ = model.rank_incident(wins)
        w0 = wins[0]
        vals = grade_prediction(ranked[:3], "", w0.true_type, w0.gold)
        by_type[w0.true_type].append(vals)
        all_rows.append(vals)
        per_inj[inj_id] = {
            "true_type": w0.true_type,
            "gold": list(w0.gold),
            "n_windows": len(wins),
            "entities": ranked[:3],
            "entity1": vals[0],
            "entity3": vals[1],
            "strict1": vals[4],
        }
    keys = ("entity1", "entity3", "strict1")
    idxs = (0, 1, 4)
    macro_arr = 100.0 * np.mean([np.mean(by_type[t], axis=0) for t in sorted(by_type)], axis=0)
    micro_arr = 100.0 * np.mean(all_rows, axis=0)
    return {
        "n_injections": len(grouped),
        "macro": {k: round(float(macro_arr[i]), 1) for k, i in zip(keys, idxs)},
        "micro": {k: round(float(micro_arr[i]), 1) for k, i in zip(keys, idxs)},
        "incidents": per_inj,
    }


def _baro_cfg_dict(cfg: BaroConfig) -> Dict[str, Any]:
    return {
        "stat_mode": cfg.stat_mode,
        "use_cp": cfg.use_cp,
        "edge_mode": cfg.edge_mode,
        "comp_agg": cfg.comp_agg,
        "iqr_floor_ratio": cfg.iqr_floor_ratio,
    }


def _trca_cfg_dict(cfg: TraceRCAConfig) -> Dict[str, Any]:
    return {
        "lat_z_thr": cfg.lat_z_thr,
        "use_self_time": cfg.use_self_time,
        "is_mode": cfg.is_mode,
        "norm_weight": cfg.norm_weight,
    }


def run_audit(r4_dir: pathlib.Path, r5_dir: pathlib.Path) -> Dict[str, Any]:
    """Audit sanitization, zero overlap, and trace coverage across all 4 datasets."""
    report: Dict[str, Any] = {}
    for ds in ALL_DATASETS:
        normals = load_train_normals(ds)
        held = load_held_windows(ds, r5_dir)
        norm_ids = {w.sample_id for w in normals}
        san_norm = audit_sanitization(normals)
        san_held = audit_sanitization(held)
        entry: Dict[str, Any] = {
            "n_train_normals": len(normals),
            "n_held": len(held),
            "trace_cov_held": _trace_coverage(held),
            "sanitization_normals": san_norm,
            "sanitization_held": san_held,
            "overlap_normals_held": len(norm_ids & {w.sample_id for w in held}),
        }
        assert san_norm["date_hits"] == 0 and san_norm["injection_log_hits"] == 0, (ds, san_norm)
        assert san_held["date_hits"] == 0 and san_held["injection_log_hits"] == 0, (ds, san_held)
        assert entry["overlap_normals_held"] == 0, (ds, entry)
        if ds in TEST_TARGETS:
            test = load_test_windows(ds, r4_dir)
            san_test = audit_sanitization(test)
            entry["n_test"] = len(test)
            entry["n_test_injections"] = len({w.injection for w in test})
            entry["trace_cov_test"] = _trace_coverage(test)
            entry["sanitization_test"] = san_test
            entry["overlap_normals_test"] = len(norm_ids & {w.sample_id for w in test})
            assert san_test["date_hits"] == 0 and san_test["injection_log_hits"] == 0, (ds, san_test)
            assert entry["overlap_normals_test"] == 0, (ds, entry)
        report[ds] = entry
        print(
            f"[audit] {ds:10s}: normals={entry['n_train_normals']} held={entry['n_held']} "
            f"(tr_cov={entry['trace_cov_held']['trace_gold_cov_pct']:.1f}%) "
            f"test={entry.get('n_test', '-')}"
        )
    return report


def run_select_held(r5_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, Any]:
    """Select BARO (16 cfgs) and TraceRCA (36 cfgs) solely on ``aiops2022 held``."""
    normals_22 = load_train_normals("aiops2022")
    held_22 = load_held_windows("aiops2022", r5_dir)

    # 1. BARO grid search (fit once per iqr_floor_ratio since stats are config-independent)
    n_baro = len(BARO_STAT_MODES) * len(BARO_USE_CP) * len(BARO_EDGE_MODES) * len(BARO_COMP_AGGS)
    print(f"[baro] searching {n_baro} configs on aiops2022 held ({len(held_22)} windows)...")
    base_baro = BaroModel(BaroConfig()).fit(normals_22)
    baro_grid: List[Dict[str, Any]] = []
    best_baro_key = (-1.0, -1.0, -1.0)
    best_baro_cfg = BaroConfig()
    for stat_mode, use_cp, edge_mode, comp_agg in product(
        BARO_STAT_MODES, BARO_USE_CP, BARO_EDGE_MODES, BARO_COMP_AGGS
    ):
        cfg = BaroConfig(
            stat_mode=stat_mode,
            use_cp=use_cp,
            edge_mode=edge_mode,
            comp_agg=comp_agg,
        )
        base_baro.config = cfg
        ranked_map = {w.sample_id: base_baro.rank(w)[0] for w in held_22}
        res = _eval_localization_windows(held_22, ranked_map)
        key = (res["macro"]["entity1"], res["macro"]["entity3"], res["macro"]["strict1"])
        baro_grid.append({"config": _baro_cfg_dict(cfg), "aiops2022_held": res})
        if key > best_baro_key:
            best_baro_key = key
            best_baro_cfg = cfg
    baro_grid.sort(key=lambda x: (
        -x["aiops2022_held"]["macro"]["entity1"],
        -x["aiops2022_held"]["macro"]["entity3"],
        -x["aiops2022_held"]["macro"]["strict1"],
    ))
    print(f"[baro] best on aiops2022 held: {best_baro_cfg} -> E@1={best_baro_key[0]:.1f} E@3={best_baro_key[1]:.1f}")

    # 2. TraceRCA grid search
    n_trca = len(TRCA_LAT_Z) * len(TRCA_USE_SELF) * len(TRCA_IS_MODES) * len(TRCA_NORM_WEIGHTS)
    print(f"[tracerca] searching {n_trca} configs on aiops2022 held ({len(held_22)} windows)...")
    trca_grid: List[Dict[str, Any]] = []
    best_trca_key = (-1.0, -1.0, -1.0)
    best_trca_cfg = TraceRCAConfig()
    # Cache fitted models per (lat_z_thr, use_self_time) because P_free_trace depends on them.
    trca_fit_cache: Dict[Tuple[float, bool], TraceRCAModel] = {}
    for lat_z, use_self, is_mode, norm_w in product(
        TRCA_LAT_Z, TRCA_USE_SELF, TRCA_IS_MODES, TRCA_NORM_WEIGHTS
    ):
        cfg = TraceRCAConfig(
            lat_z_thr=lat_z,
            use_self_time=use_self,
            is_mode=is_mode,
            norm_weight=norm_w,
        )
        ck = (lat_z, use_self)
        if ck not in trca_fit_cache:
            trca_fit_cache[ck] = TraceRCAModel(cfg).fit(normals_22)
        model = trca_fit_cache[ck]
        model.config = cfg
        ranked_map = {w.sample_id: model.rank(w)[0] for w in held_22}
        res = _eval_localization_windows(held_22, ranked_map)
        key = (res["macro"]["entity1"], res["macro"]["entity3"], res["macro"]["strict1"])
        trca_grid.append({"config": _trca_cfg_dict(cfg), "aiops2022_held": res})
        if key > best_trca_key:
            best_trca_key = key
            best_trca_cfg = cfg
    trca_grid.sort(key=lambda x: (
        -x["aiops2022_held"]["macro"]["entity1"],
        -x["aiops2022_held"]["macro"]["entity3"],
        -x["aiops2022_held"]["macro"]["strict1"],
    ))
    print(f"[tracerca] best on aiops2022 held: {best_trca_cfg} -> E@1={best_trca_key[0]:.1f} E@3={best_trca_key[1]:.1f}")

    # 3. Held sanity checks across all 4 datasets
    baro_sanity: Dict[str, Any] = {}
    trca_sanity: Dict[str, Any] = {}
    trace_cov_held: Dict[str, Any] = {}
    for ds in ALL_DATASETS:
        normals = normals_22 if ds == "aiops2022" else load_train_normals(ds)
        held = held_22 if ds == "aiops2022" else load_held_windows(ds, r5_dir)
        trace_cov_held[ds] = _trace_coverage(held)

        bm = BaroModel(best_baro_cfg).fit(normals)
        b_ranked = {w.sample_id: bm.rank(w)[0] for w in held}
        b_win = _eval_localization_windows(held, b_ranked)
        b_inc = _eval_native_incident(bm, held)
        baro_sanity[ds] = {
            "n_windows": len(held),
            "n_injections": b_inc["n_injections"],
            "window": b_win,
            "native_incident": {"macro": b_inc["macro"], "micro": b_inc["micro"]},
        }
        print(
            f"[baro]     held sanity {ds:10s}: win={b_win['macro']['entity1']:.1f}/{b_win['macro']['entity3']:.1f} "
            f"| inc={b_inc['macro']['entity1']:.1f}/{b_inc['macro']['entity3']:.1f}"
        )

        tm = TraceRCAModel(best_trca_cfg).fit(normals)
        t_ranked = {w.sample_id: tm.rank(w)[0] for w in held}
        t_win = _eval_localization_windows(held, t_ranked)
        t_inc = _eval_native_incident(tm, held)
        cov_wins = [w for w in held if _gold_in_spans(w)]
        t_cov_win = _eval_localization_windows(cov_wins, t_ranked)
        trca_sanity[ds] = {
            "n_windows": len(held),
            "n_injections": t_inc["n_injections"],
            "trace_gold_cov_pct": trace_cov_held[ds]["trace_gold_cov_pct"],
            "n_covered_windows": len(cov_wins),
            "window": t_win,
            "window_trace_covered": t_cov_win,
            "native_incident": {"macro": t_inc["macro"], "micro": t_inc["micro"]},
        }
        print(
            f"[tracerca] held sanity {ds:10s}: win={t_win['macro']['entity1']:.1f}/{t_win['macro']['entity3']:.1f} "
            f"| cov_only={t_cov_win['macro']['entity1']:.1f}/{t_cov_win['macro']['entity3']:.1f} "
            f"(cov={trace_cov_held[ds]['trace_gold_cov_pct']:.1f}%) "
            f"| inc={t_inc['macro']['entity1']:.1f}/{t_inc['macro']['entity3']:.1f}"
        )

    frozen = {
        "baseline": "Baseline 3: BARO (FSE 2024) + TraceRCA (IWQoS 2021)",
        "selected_on": "aiops2022 held (window macro Entity@1, tie-break Entity@3, strict1)",
        "baro": {
            "config": _baro_cfg_dict(best_baro_cfg),
            "held_sanity": baro_sanity,
            "top5_grid_aiops2022": baro_grid[:5],
        },
        "tracerca": {
            "config": _trca_cfg_dict(best_trca_cfg),
            "held_sanity": trca_sanity,
            "top5_grid_aiops2022": trca_grid[:5],
        },
        "trace_coverage_held": trace_cov_held,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "baseline3_frozen.json"
    frozen_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[baseline3] wrote {frozen_path}")
    return frozen


def _save_preds_gz(
    path: pathlib.Path,
    windows: Sequence[ParsedWindow],
    ranked_map: Mapping[str, Sequence[str]],
    weight_map: Mapping[str, Mapping[str, float]],
) -> None:
    lines: List[str] = []
    for win in windows:
        top3 = list(ranked_map[win.sample_id])[:3]
        lines.append(json.dumps({
            "id": win.sample_id,
            "injection": win.injection,
            "true_type": win.true_type,
            "gold": list(win.gold),
            "entities": top3,
            "top3_weights": {c: weight_map[win.sample_id][c] for c in top3},
        }) + "\n")
    path.write_bytes(gzip.compress("".join(lines).encode("utf-8"), mtime=0))


def _eval_pure_for_model(
    label: str,
    model: Any,
    ds: str,
    test_wins: Sequence[ParsedWindow],
    preds_path: pathlib.Path,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    ranked_map: Dict[str, List[str]] = {}
    weight_map: Dict[str, Dict[str, float]] = {}
    for win in test_wins:
        ranked, weights = model.rank(win)
        ranked_map[win.sample_id] = ranked
        weight_map[win.sample_id] = weights
    _save_preds_gz(preds_path, test_wins, ranked_map, weight_map)

    win_loc = _eval_localization_windows(test_wins, ranked_map)
    native_inc = _eval_native_incident(model, test_wins)
    rr_rows = [
        {
            "id": w.sample_id,
            "injection": w.injection,
            "true_type": w.true_type,
            "gold": list(w.gold),
            "entities": ranked_map[w.sample_id][:3],
            "type": "",
        }
        for w in test_wins
    ]
    rr_agg = aggregate_by_injection(rr_rows)
    cov_wins = [w for w in test_wins if _gold_in_spans(w)]
    entry = {
        "n_windows": len(test_wins),
        "n_injections": native_inc["n_injections"],
        "window": win_loc,
        "window_trace_covered": _eval_localization_windows(cov_wins, ranked_map),
        "incident_rr": {
            "n_injections": rr_agg["n_injections"],
            "macro": {k: rr_agg["macro"][k] for k in ("entity1", "entity3", "strict1")},
            "micro": {k: rr_agg["micro"][k] for k in ("entity1", "entity3", "strict1")},
        },
        "incident_native": {
            "n_injections": native_inc["n_injections"],
            "macro": native_inc["macro"],
            "micro": native_inc["micro"],
        },
    }
    print(
        f"[{label:8s}] test {ds:10s}: win={win_loc['macro']['entity1']:.1f}/{win_loc['macro']['entity3']:.1f} "
        f"| inc-RR={entry['incident_rr']['macro']['entity1']:.1f}/{entry['incident_rr']['macro']['entity3']:.1f} "
        f"| inc-native={native_inc['macro']['entity1']:.1f}/{native_inc['macro']['entity3']:.1f} "
        f"(micro {native_inc['micro']['entity1']:.1f}/{native_inc['micro']['entity3']:.1f})"
    )
    return ranked_map, entry


def run_eval_test(r4_dir: pathlib.Path, r5_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, Any]:
    """One-shot final ``D_test`` evaluation of frozen BARO and TraceRCA across 3 targets."""
    frozen_path = out_dir / "baseline3_frozen.json"
    if not frozen_path.exists():
        raise SystemExit(f"[baseline3] missing {frozen_path}; run --select-held first")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    baro_cfg = BaroConfig(**frozen["baro"]["config"])
    trca_cfg = TraceRCAConfig(**frozen["tracerca"]["config"])
    frozen_r4 = json.loads((r4_dir / "frozen.json").read_text(encoding="utf-8"))
    gate_field, gate_q, gate_router = frozen_r4["detector"]

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    pure_baro: Dict[str, Any] = {}
    pure_trca: Dict[str, Any] = {}
    trace_cov_test: Dict[str, Any] = {}
    per_type_by_target: Dict[str, Any] = {}
    e2e_out: Dict[str, Any] = {}

    pooled_win_parts: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
    pooled_inc_rr: Dict[str, Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)
    pooled_inc_native_baro: Dict[Tuple[str, str], Dict[str, float]] = {}
    pooled_inc_native_trca: Dict[Tuple[str, str], Dict[str, float]] = {}

    for ds in TEST_TARGETS:
        normals = load_train_normals(ds)
        test_wins = load_test_windows(ds, r4_dir)
        trace_cov_test[ds] = _trace_coverage(test_wins)

        bm = BaroModel(baro_cfg).fit(normals)
        baro_map, pure_baro[ds] = _eval_pure_for_model(
            "baro", bm, ds, test_wins, preds_dir / f"baro_test_{ds}.jsonl.gz"
        )
        tm = TraceRCAModel(trca_cfg).fit(normals)
        trca_map, pure_trca[ds] = _eval_pure_for_model(
            "tracerca", tm, ds, test_wins, preds_dir / f"tracerca_test_{ds}.jsonl.gz"
        )

        # Load frozen Baseline 1 (Nezha) predictions for direct side-by-side comparison
        nezha_path = preds_dir / f"nezha_test_{ds}.jsonl.gz"
        if not nezha_path.exists():
            raise SystemExit(f"[baseline3] missing {nezha_path}; run open_world_route6_nezha.py first")
        nezha_map = {r["id"]: r["entities"] for r in _load_jsonl_gz(nezha_path)}

        ent_meta = {r["id"]: r for r in _load_jsonl_gz(r4_dir / "preds" / f"entity_{ds}.jsonl.gz")}
        r5_rows = _load_jsonl_gz(r5_dir / "preds" / f"test_{ds}.jsonl.gz")
        grouped_r5: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in r5_rows:
            grouped_r5[(r["run"], r["id"])][r["system"]] = r
        by_run: Dict[str, List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (run, wid), sm in grouped_r5.items():
            by_run[run].append((wid, sm))

        win_by_id = {w.sample_id: w for w in test_wins}
        per_type_k5: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))
        per_type_cov: Dict[str, List[float]] = defaultdict(list)

        for run, items in sorted(by_run.items()):
            items.sort(key=lambda x: x[0])
            src, short, k_tok, s_tok = run.split("-")
            k_num, seed = int(k_tok[1:]), int(s_tok[1:])
            run_key = (src, short, k_num, seed)
            meta_rows = [
                {
                    "id": wid,
                    "true_type": sm["ren fused"]["true_type"],
                    "gold": sm["ren fused"]["gold"],
                    "injection": ent_meta[wid]["injection"],
                }
                for wid, sm in items
            ]
            avg = bootstrap_averager(meta_rows, seed=seed, boot=BOOT)
            systems_preds: Dict[str, List[Tuple[Sequence[str], str]]] = {
                "max-z": [(ent_meta[wid]["max-z"][:3], "") for wid, _ in items],
                "Nezha": [(nezha_map[wid][:3], "") for wid, _ in items],
                "Nezha+router_type": [(nezha_map[wid][:3], sm["routed"]["type"]) for wid, sm in items],
                "Nezha+stat_type": [(nezha_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "BARO": [(baro_map[wid][:3], "") for wid, _ in items],
                "BARO+router_type": [(baro_map[wid][:3], sm["routed"]["type"]) for wid, sm in items],
                "BARO+stat_type": [(baro_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "TraceRCA": [(trca_map[wid][:3], "") for wid, _ in items],
                "TraceRCA+router_type": [(trca_map[wid][:3], sm["routed"]["type"]) for wid, sm in items],
                "TraceRCA+stat_type": [(trca_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "no LLM": [(sm["no LLM"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
                "cont greedy": [(sm["cont greedy"]["entities"], sm["cont greedy"]["type"]) for _, sm in items],
                "ren fused": [(sm["ren fused"]["entities"], sm["ren fused"]["type"]) for _, sm in items],
                "ren+stat_type": [(sm["ren fused"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
            }
            rr_keep = (
                "Nezha+router_type", "Nezha+stat_type",
                "BARO+router_type", "BARO+stat_type",
                "TraceRCA+router_type", "TraceRCA+stat_type",
                "no LLM", "ren fused", "ren+stat_type",
            )
            pt_keep = ("max-z", "Nezha", "BARO", "TraceRCA", "no LLM", "ren fused")
            for sname, plist in systems_preds.items():
                arr = np.array([
                    grade_prediction(ents, pt, mr["true_type"], mr["gold"])
                    for (ents, pt), mr in zip(plist, meta_rows)
                ], dtype=float)
                pooled_win_parts[sname][run_key] = avg(arr)
                if k_tok == "k5" and sname in pt_keep:
                    for mr, row_vals in zip(meta_rows, arr):
                        per_type_k5[mr["true_type"]][sname].append(row_vals.tolist())
                        if sname == "TraceRCA":
                            per_type_cov[mr["true_type"]].append(float(_gold_in_spans(win_by_id[mr["id"]])))
                if sname in rr_keep:
                    agg_rows = [
                        {
                            "id": mr["id"],
                            "injection": mr["injection"],
                            "true_type": mr["true_type"],
                            "gold": mr["gold"],
                            "entities": list(ents[:3]),
                            "type": pt,
                        }
                        for mr, (ents, pt) in zip(meta_rows, plist)
                    ]
                    agg = aggregate_by_injection(agg_rows)
                    pooled_inc_rr[sname][run_key] = [agg["macro"][m] for m in METRIC_KEYS]

        per_type_by_target[ds] = {
            ft: {
                "n_rows": len(sm["BARO"]),
                "trace_gold_cov_pct": round(float(100.0 * np.mean(per_type_cov[ft])), 1),
                **{
                    sn: {
                        "entity1": round(float(100.0 * np.mean([r[0] for r in sm[sn]])), 1),
                        "entity3": round(float(100.0 * np.mean([r[1] for r in sm[sn]])), 1),
                        "type": round(float(100.0 * np.mean([r[2] for r in sm[sn]])), 1),
                        "joint": round(float(100.0 * np.mean([r[3] for r in sm[sn]])), 1),
                    }
                    for sn in sm
                },
            }
            for ft, sm in sorted(per_type_k5.items())
        }

        # End-to-end behind the frozen Route 4 detector gate
        det_rows = _load_jsonl_gz(r4_dir / "preds" / f"detector_{ds}.jsonl.gz")
        by_tk_test: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in det_rows:
            if r["origin"] == "test":
                by_tk_test[r["tickets"]].append(r)
        short = DS_TO_SHORT[ds]
        primary_src = "22" if ds == "aiops2025" else "25"
        e2e_systems = (
            "BARO+router_type", "BARO+stat_type",
            "TraceRCA+router_type", "TraceRCA+stat_type",
            "Nezha+stat_type", "no LLM", "ren fused", "ren+stat_type",
        )
        for k_num in (1, 3, 5, 10, 0):
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            first_test = by_tk_test[f"k{k_num}-s{seeds[0]}"]
            n_fault = sum(1 for r in first_test if r["type"] != "NORMAL")
            ratio = (len(first_test) - n_fault) / n_fault
            cell: Dict[str, Any] = {}
            for sname in e2e_systems:
                seed_vals = []
                for s in seeds:
                    run = f"{primary_src}-{short}-k{k_num}-s{s}"
                    rows = by_tk_test[f"k{k_num}-s{s}"]
                    flag = np.array([r[gate_field] >= gate_q for r in rows])
                    if gate_router:
                        flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
                    of = np.array([r["type"] for r in rows])
                    fault = of != "NORMAL"
                    fpr, hit = float(flag[~fault].mean()), float(flag[fault].mean())
                    kinds, names = [], []
                    for r in rows:
                        wid = r["id"]
                        sm = grouped_r5.get((run, wid))
                        if sname == "BARO+router_type":
                            names.append(baro_map[wid][0] if wid in baro_map else "")
                            kinds.append(sm["routed"]["type"] if sm else "")
                        elif sname == "BARO+stat_type":
                            names.append(baro_map[wid][0] if wid in baro_map else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "TraceRCA+router_type":
                            names.append(trca_map[wid][0] if wid in trca_map else "")
                            kinds.append(sm["routed"]["type"] if sm else "")
                        elif sname == "TraceRCA+stat_type":
                            names.append(trca_map[wid][0] if wid in trca_map else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "Nezha+stat_type":
                            names.append(nezha_map[wid][0] if wid in nezha_map else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "no LLM":
                            names.append(sm["no LLM"]["entities"][0] if sm and sm["no LLM"]["entities"] else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "ren fused":
                            names.append(sm["ren fused"]["entities"][0] if sm and sm["ren fused"]["entities"] else "")
                            kinds.append(sm["ren fused"]["type"] if sm else "")
                        else:
                            names.append(sm["ren fused"]["entities"][0] if sm and sm["ren fused"]["entities"] else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                    right_t = np.array([bool(f and k == t) for f, k, t in zip(flag, kinds, of)])
                    right_e = np.array([
                        bool(f and t != "NORMAL" and is_true_entity(n, {"gold": ent_meta[r["id"]]["gold"], "type": t}))
                        for f, n, t, r in zip(flag, names, of, rows)
                    ])
                    det_m = float(np.mean([flag[of == t].mean() for t in np.unique(of[fault])]))
                    t_m = float(np.mean([right_t[of == t].mean() for t in np.unique(of[fault])]))
                    e_m = float(np.mean([right_e[of == t].mean() for t in np.unique(of[fault])]))
                    j_m = float(np.mean([(right_t & right_e)[of == t].mean() for t in np.unique(of[fault])]))
                    ad_f1 = 2.0 * hit / (2.0 * hit + ratio * fpr + 1.0 - hit)
                    saved = 1.0 - (hit + ratio * fpr) / (1.0 + ratio)
                    seed_vals.append([ad_f1, fpr, det_m, saved, t_m, e_m, j_m])
                m_keys = ("ad_f1", "fpr", "detected", "saved", "type", "entity", "joint")
                cell[sname] = dict(zip(m_keys, [round(float(x), 1) for x in 100.0 * np.mean(seed_vals, axis=0)]))
            e2e_out[f"{ds} k={BUDGET_LABEL[f'k{k_num}']}"] = cell

        for src, short in TEST_PAIRS:
            if SHORT_TO_DS[short] == ds:
                pooled_inc_native_baro[(src, short)] = pure_baro[ds]["incident_native"]["macro"]
                pooled_inc_native_trca[(src, short)] = pure_trca[ds]["incident_native"]["macro"]

    compare_pairs = (
        ("BARO", "max-z"),
        ("BARO", "Nezha"),
        ("TraceRCA", "max-z"),
        ("TraceRCA", "Nezha"),
        ("ren fused", "BARO"),
        ("ren fused", "TraceRCA"),
        ("ren+stat_type", "BARO+stat_type"),
        ("ren+stat_type", "TraceRCA+stat_type"),
        ("ren fused", "BARO+stat_type"),
        ("ren fused", "TraceRCA+stat_type"),
    )
    pooled_metrics: Dict[str, Any] = {}
    pooled_diffs: Dict[str, Any] = {}
    pooled_inc_4p: Dict[str, Any] = {}
    for k_tok in BUDGET_ORDER:
        k_num = int(k_tok[1:])
        k_lbl = BUDGET_LABEL[k_tok]
        keys = sorted(key for key in pooled_win_parts["BARO"] if key[2] == k_num)
        pooled_metrics[k_lbl] = {
            sn: summarize_interval(pooled_draws(pooled_win_parts[sn], keys))
            for sn in pooled_win_parts
        }
        pooled_diffs[k_lbl] = {
            f"{a} - {b}": summarize_interval(
                pooled_draws(pooled_win_parts[a], keys) - pooled_draws(pooled_win_parts[b], keys)
            )
            for a, b in compare_pairs
        }
        inc_cell: Dict[str, Any] = {}
        for sn in pooled_inc_rr:
            by_p: Dict[Tuple[str, str], List[List[float]]] = defaultdict(list)
            for key in keys:
                by_p[key[:2]].append(pooled_inc_rr[sn][key])
            arr = np.mean([np.mean(v, axis=0) for v in by_p.values()], axis=0)
            inc_cell[sn] = dict(zip(METRIC_KEYS, [round(float(x), 1) for x in arr]))
        pooled_inc_4p[k_lbl] = inc_cell

    native_4p_baro = {
        k: round(float(np.mean([pooled_inc_native_baro[p][k] for p in TEST_PAIRS])), 1)
        for k in ("entity1", "entity3", "strict1")
    }
    native_4p_trca = {
        k: round(float(np.mean([pooled_inc_native_trca[p][k] for p in TEST_PAIRS])), 1)
        for k in ("entity1", "entity3", "strict1")
    }

    summary = {
        "frozen_config": {"baro": frozen["baro"]["config"], "tracerca": frozen["tracerca"]["config"]},
        "trace_coverage_test": trace_cov_test,
        "pure_by_target": {"baro": pure_baro, "tracerca": pure_trca},
        "native_incident_4pair_macro": {"baro": native_4p_baro, "tracerca": native_4p_trca},
        "pooled_window_metrics": pooled_metrics,
        "pooled_window_diffs": pooled_diffs,
        "pooled_incident_rr": pooled_inc_4p,
        "per_type_k5": per_type_by_target,
        "end_to_end": e2e_out,
    }
    out_path = out_dir / "baseline3_summary.json"
    out_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 4-pair Pure Localization (window macro E@1 / E@3 / strict1) ===")
    k5 = pooled_metrics["k=5"]
    for sn in ("max-z", "TraceRCA", "BARO", "Nezha", "no LLM", "cont greedy", "ren fused"):
        print(f"  {sn:14s}: {k5[sn]['entity1'][0]:4.1f} / {k5[sn]['entity3'][0]:4.1f} / {k5[sn]['strict1'][0]:4.1f}")
    print(f"  BARO native incident 4-pair macro:     {native_4p_baro}")
    print(f"  TraceRCA native incident 4-pair macro: {native_4p_trca}")
    print("\n=== 4-pair Joint (window macro E@1 / Type / Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all"):
        sc = pooled_metrics[k_lbl]
        d = pooled_diffs[k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{sn}={sc[sn]['entity1'][0]:.1f}/{sc[sn]['type'][0]:.1f}/{sc[sn]['joint'][0]:.1f}"
            for sn in ("BARO+stat_type", "TraceRCA+stat_type", "Nezha+stat_type", "ren fused", "ren+stat_type")
        ))
        print(
            f"        diff ren+stat-BARO+stat={d['ren+stat_type - BARO+stat_type']['joint']} "
            f"| ren+stat-TRCA+stat={d['ren+stat_type - TraceRCA+stat_type']['joint']}"
        )
    print(f"\n[baseline3] wrote {out_path}")
    return summary


def selftest() -> int:
    from baselines.baro import selftest as baro_selftest
    from baselines.tracerca import selftest as trca_selftest

    baro_selftest()
    trca_selftest()
    print("[open_world_route6_baseline3] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--r4-handoff", type=pathlib.Path, default=DEFAULT_R4_HANDOFF)
    parser.add_argument("--r5-handoff", type=pathlib.Path, default=DEFAULT_R5_HANDOFF)
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--select-held", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.selftest:
        return selftest()
    if args.all or args.audit:
        run_audit(args.r4_handoff, args.r5_handoff)
    if args.all or args.select_held:
        run_select_held(args.r5_handoff, args.out_dir)
    if args.all or args.eval_test:
        run_eval_test(args.r4_handoff, args.r5_handoff, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
