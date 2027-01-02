"""Route 6 Baseline 1 runner: Nezha (ESEC/FSE 2023) vs Route 4 / Route 5 systems.

    python scripts/analysis/open_world_route6_nezha.py --selftest
    python scripts/analysis/open_world_route6_nezha.py --all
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
from baselines.nezha import NezhaConfig, NezhaModel  # noqa: E402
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

GRID_Z_THR = (3.0, 4.0, 5.0)
GRID_CALLER_DISC = (0.2, 0.4, 0.6)
GRID_EDGE_MODE = ("callee", "both")
GRID_LOG_WEIGHT = (1.0, 2.0)


def _load_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _eval_localization_windows(
    windows: Sequence[ParsedWindow],
    ranked_map: Mapping[str, Sequence[str]],
) -> Dict[str, Dict[str, float]]:
    """Compute macro and micro ``entity1 / entity3 / strict1`` for pure localization."""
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
    model: NezhaModel,
    windows: Sequence[ParsedWindow],
) -> Dict[str, Any]:
    """Run Nezha's native multi-window incident event-graph ranking per ``injection``."""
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


def run_audit(r4_dir: pathlib.Path, r5_dir: pathlib.Path) -> Dict[str, Any]:
    """Audit sanitization, zero overlap, and exact ID alignment across all 4 datasets."""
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
            entry["sanitization_test"] = san_test
            entry["overlap_normals_test"] = len(norm_ids & {w.sample_id for w in test})
            assert san_test["date_hits"] == 0 and san_test["injection_log_hits"] == 0, (ds, san_test)
            assert entry["overlap_normals_test"] == 0, (ds, entry)
        report[ds] = entry
        print(f"[audit] {ds:10s}: normals={entry['n_train_normals']} held={entry['n_held']} "
              f"test={entry.get('n_test', '-')} (zero dates, zero injection logs, zero overlap)")
    return report


def run_select_held(r5_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, Any]:
    """Select Nezha config solely on ``aiops2022 held``, sanity-check all other ``held`` sets."""
    normals_22 = load_train_normals("aiops2022")
    held_22 = load_held_windows("aiops2022", r5_dir)
    print(f"[nezha] searching {len(GRID_Z_THR)*len(GRID_CALLER_DISC)*len(GRID_EDGE_MODE)*len(GRID_LOG_WEIGHT)} "
          f"configs on aiops2022 held ({len(held_22)} windows)...")

    grid_results: List[Dict[str, Any]] = []
    best_key: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_cfg: NezhaConfig = NezhaConfig()
    for z_thr, c_disc, edge_mode, log_w in product(
        GRID_Z_THR, GRID_CALLER_DISC, GRID_EDGE_MODE, GRID_LOG_WEIGHT
    ):
        cfg = NezhaConfig(
            z_thr=z_thr,
            caller_discount=c_disc,
            edge_mode=edge_mode,
            log_weight=log_w,
        )
        model = NezhaModel(cfg).fit(normals_22)
        ranked_map = {w.sample_id: model.rank(w)[0] for w in held_22}
        res = _eval_localization_windows(held_22, ranked_map)
        e1, e3, s1 = res["macro"]["entity1"], res["macro"]["entity3"], res["macro"]["strict1"]
        grid_results.append({
            "config": {"z_thr": z_thr, "caller_discount": c_disc, "edge_mode": edge_mode, "log_weight": log_w},
            "aiops2022_held": res,
        })
        key = (e1, e3, s1)
        if key > best_key:
            best_key = key
            best_cfg = cfg

    grid_results.sort(key=lambda x: (
        -x["aiops2022_held"]["macro"]["entity1"],
        -x["aiops2022_held"]["macro"]["entity3"],
    ))
    print(f"[nezha] best on aiops2022 held: {best_cfg} -> E@1={best_key[0]:.1f} E@3={best_key[1]:.1f}")

    sanity_held: Dict[str, Any] = {}
    for ds in ALL_DATASETS:
        normals = normals_22 if ds == "aiops2022" else load_train_normals(ds)
        held = held_22 if ds == "aiops2022" else load_held_windows(ds, r5_dir)
        model = NezhaModel(best_cfg).fit(normals)
        ranked_map = {w.sample_id: model.rank(w)[0] for w in held}
        win_res = _eval_localization_windows(held, ranked_map)
        inc_res = _eval_native_incident(model, held)
        sanity_held[ds] = {
            "n_windows": len(held),
            "n_injections": inc_res["n_injections"],
            "window": win_res,
            "native_incident": {"macro": inc_res["macro"], "micro": inc_res["micro"]},
        }
        print(f"[nezha] held sanity {ds:10s}: win E@1/E@3={win_res['macro']['entity1']:.1f}/{win_res['macro']['entity3']:.1f} "
              f"| inc macro={inc_res['macro']['entity1']:.1f}/{inc_res['macro']['entity3']:.1f}")
        assert win_res["macro"]["entity1"] >= 35.0, (
            f"Nezha sanity check failed on {ds} held: E@1={win_res['macro']['entity1']} < 35.0"
        )

    frozen = {
        "baseline": "Nezha (ESEC/FSE 2023)",
        "selected_on": "aiops2022 held (window macro Entity@1, tie-break Entity@3)",
        "config": {
            "z_thr": best_cfg.z_thr,
            "span_z_thr": best_cfg.span_z_thr,
            "rare_log_p": best_cfg.rare_log_p,
            "metric_weight": best_cfg.metric_weight,
            "trace_weight": best_cfg.trace_weight,
            "log_weight": best_cfg.log_weight,
            "pair_weight": best_cfg.pair_weight,
            "caller_discount": best_cfg.caller_discount,
            "edge_mode": best_cfg.edge_mode,
            "host_link_weight": best_cfg.host_link_weight,
        },
        "held_sanity": sanity_held,
        "top5_grid_aiops2022": grid_results[:5],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "nezha_frozen.json"
    frozen_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[nezha] wrote {frozen_path}")
    return frozen


def run_eval_test(r4_dir: pathlib.Path, r5_dir: pathlib.Path, out_dir: pathlib.Path) -> Dict[str, Any]:
    """One-shot final evaluation of frozen Nezha on ``D_test`` across all 3 target datasets."""
    frozen_path = out_dir / "nezha_frozen.json"
    if not frozen_path.exists():
        raise SystemExit(f"[nezha] missing {frozen_path}; run --select-held first")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    cfg = NezhaConfig(**frozen["config"])
    frozen_r4 = json.loads((r4_dir / "frozen.json").read_text(encoding="utf-8"))
    gate_field, gate_q, gate_router = frozen_r4["detector"]

    pure_by_target: Dict[str, Any] = {}
    native_inc_by_target: Dict[str, Any] = {}
    rr_inc_by_target: Dict[str, Any] = {}
    per_type_by_target: Dict[str, Any] = {}
    e2e_out: Dict[str, Any] = {}

    # For 4-pair pooled window-level and combined-Joint bootstrap CIs
    pooled_win_parts: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
    pooled_inc_rr: Dict[str, Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)
    pooled_inc_native: Dict[Tuple[str, str], Dict[str, float]] = {}

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for ds in TEST_TARGETS:
        normals = load_train_normals(ds)
        test_wins = load_test_windows(ds, r4_dir)
        model = NezhaModel(cfg).fit(normals)

        ranked_map: Dict[str, List[str]] = {}
        weight_map: Dict[str, Dict[str, float]] = {}
        pred_rows_gz: List[str] = []
        for win in test_wins:
            ranked, weights = model.rank(win)
            ranked_map[win.sample_id] = ranked
            weight_map[win.sample_id] = weights
            top3 = ranked[:3]
            pred_rows_gz.append(json.dumps({
                "id": win.sample_id,
                "injection": win.injection,
                "true_type": win.true_type,
                "gold": list(win.gold),
                "entities": top3,
                "top3_weights": {c: weights[c] for c in top3},
            }) + "\n")
        (preds_dir / f"nezha_test_{ds}.jsonl.gz").write_bytes(
            gzip.compress("".join(pred_rows_gz).encode("utf-8"), mtime=0)
        )

        # Window-level pure localization
        win_loc = _eval_localization_windows(test_wins, ranked_map)
        # Native multi-window incident-level event graph ranking
        native_inc = _eval_native_incident(model, test_wins)
        native_inc_by_target[ds] = {
            "n_injections": native_inc["n_injections"],
            "macro": native_inc["macro"],
            "micro": native_inc["micro"],
        }
        # Reciprocal-rank aggregation of window predictions (matches Stage 0.3)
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
        rr_inc_by_target[ds] = {
            "n_injections": rr_agg["n_injections"],
            "macro": {k: rr_agg["macro"][k] for k in ("entity1", "entity3", "strict1")},
            "micro": {k: rr_agg["micro"][k] for k in ("entity1", "entity3", "strict1")},
        }
        pure_by_target[ds] = {
            "n_windows": len(test_wins),
            "n_injections": native_inc["n_injections"],
            "window": win_loc,
            "incident_rr": rr_inc_by_target[ds],
            "incident_native": native_inc_by_target[ds],
        }
        print(f"[nezha] test {ds:10s}: win E@1/E@3={win_loc['macro']['entity1']:.1f}/{win_loc['macro']['entity3']:.1f} "
              f"| inc-RR={rr_inc_by_target[ds]['macro']['entity1']:.1f}/{rr_inc_by_target[ds]['macro']['entity3']:.1f} "
              f"| inc-native={native_inc['macro']['entity1']:.1f}/{native_inc['macro']['entity3']:.1f} "
              f"(micro {native_inc['micro']['entity1']:.1f}/{native_inc['micro']['entity3']:.1f})")

        # Load Route 5 predictions + Route 4 max-z to build fair combined Joint & paired CIs
        ent_meta = {
            r["id"]: r for r in _load_jsonl_gz(r4_dir / "preds" / f"entity_{ds}.jsonl.gz")
        }
        r5_rows = _load_jsonl_gz(r5_dir / "preds" / f"test_{ds}.jsonl.gz")
        grouped_r5: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in r5_rows:
            grouped_r5[(r["run"], r["id"])][r["system"]] = r
        by_run: Dict[str, List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (run, wid), sm in grouped_r5.items():
            by_run[run].append((wid, sm))

        per_type_k5: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))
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
                "Nezha": [(ranked_map[wid][:3], "") for wid, _ in items],
                "Nezha+router_type": [(ranked_map[wid][:3], sm["routed"]["type"]) for wid, sm in items],
                "Nezha+stat_type": [(ranked_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "no LLM": [(sm["no LLM"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
                "routed": [(sm["routed"]["entities"], sm["routed"]["type"]) for _, sm in items],
                "cont greedy": [(sm["cont greedy"]["entities"], sm["cont greedy"]["type"]) for _, sm in items],
                "ren fused": [(sm["ren fused"]["entities"], sm["ren fused"]["type"]) for _, sm in items],
                "ren+stat_type": [(sm["ren fused"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
            }
            for sname, plist in systems_preds.items():
                arr = np.array([
                    grade_prediction(ents, pt, mr["true_type"], mr["gold"])
                    for (ents, pt), mr in zip(plist, meta_rows)
                ], dtype=float)
                pooled_win_parts[sname][run_key] = avg(arr)
                if k_tok == "k5" and sname in ("max-z", "Nezha+stat_type", "no LLM", "ren fused", "ren+stat_type"):
                    for mr, row_vals in zip(meta_rows, arr):
                        per_type_k5[mr["true_type"]][sname].append(row_vals.tolist())
                if sname in ("Nezha+router_type", "Nezha+stat_type", "no LLM", "ren fused", "ren+stat_type"):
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
                "n_rows": len(sm["Nezha+stat_type"]),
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
        for k_num in (1, 3, 5, 10, 0):
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            first_test = by_tk_test[f"k{k_num}-s{seeds[0]}"]
            n_fault = sum(1 for r in first_test if r["type"] != "NORMAL")
            ratio = (len(first_test) - n_fault) / n_fault
            cell: Dict[str, Any] = {}
            for sname in ("Nezha+router_type", "Nezha+stat_type", "no LLM", "ren fused", "ren+stat_type"):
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
                        if sname == "Nezha+router_type":
                            names.append(ranked_map[wid][0] if wid in ranked_map else "")
                            kinds.append(sm["routed"]["type"] if sm else "")
                        elif sname == "Nezha+stat_type":
                            names.append(ranked_map[wid][0] if wid in ranked_map else "")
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
                pooled_inc_native[(src, short)] = native_inc["macro"]

    # 4-pair pooled window-level scores and paired bootstrap diffs
    compare_pairs = (
        ("Nezha", "max-z"),
        ("cont greedy", "Nezha"),
        ("ren fused", "Nezha"),
        ("ren fused", "Nezha+router_type"),
        ("ren fused", "Nezha+stat_type"),
        ("ren+stat_type", "Nezha+stat_type"),
    )
    pooled_metrics: Dict[str, Any] = {}
    pooled_diffs: Dict[str, Any] = {}
    pooled_inc_4p: Dict[str, Any] = {}
    for k_tok in BUDGET_ORDER:
        k_num = int(k_tok[1:])
        k_lbl = BUDGET_LABEL[k_tok]
        keys = sorted(key for key in pooled_win_parts["Nezha"] if key[2] == k_num)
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

    native_4p_macro = {
        k: round(float(np.mean([pooled_inc_native[p][k] for p in TEST_PAIRS])), 1)
        for k in ("entity1", "entity3", "strict1")
    }

    summary = {
        "frozen_config": frozen["config"],
        "pure_by_target": pure_by_target,
        "native_incident_4pair_macro": native_4p_macro,
        "pooled_window_metrics": pooled_metrics,
        "pooled_window_diffs": pooled_diffs,
        "pooled_incident_rr": pooled_inc_4p,
        "per_type_k5": per_type_by_target,
        "end_to_end": e2e_out,
    }
    out_path = out_dir / "nezha_summary.json"
    out_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 4-pair Pure Localization (window macro E@1 / E@3 / strict1) ===")
    k5_sc = pooled_metrics["k=5"]
    for sn in ("max-z", "Nezha", "no LLM", "cont greedy", "ren fused"):
        print(f"  {sn:14s}: {k5_sc[sn]['entity1'][0]:4.1f} / {k5_sc[sn]['entity3'][0]:4.1f} / {k5_sc[sn]['strict1'][0]:4.1f}")
    print(f"  Nezha native incident 4-pair macro: {native_4p_macro}")
    print("\n=== 4-pair Joint (window macro E@1 / Type / Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all"):
        sc = pooled_metrics[k_lbl]
        d = pooled_diffs[k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{sn}={sc[sn]['entity1'][0]:.1f}/{sc[sn]['type'][0]:.1f}/{sc[sn]['joint'][0]:.1f}"
            for sn in ("Nezha+router_type", "Nezha+stat_type", "no LLM", "ren fused", "ren+stat_type")
        ))
        print(f"        diff ren+stat - Nezha+stat: {d['ren+stat_type - Nezha+stat_type']['joint']} "
              f"| ren fused - Nezha: E@1 {d['ren fused - Nezha']['entity1']}")
    print(f"\n[nezha] wrote {out_path}")
    return summary


def selftest() -> int:
    from baselines.nezha import selftest as nezha_selftest
    nezha_selftest()
    print("[open_world_route6_nezha] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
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
