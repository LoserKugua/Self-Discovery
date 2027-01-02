"""Route 6 Stage 0: sampling-budget curve, decoupled fusion, and incident-level benchmark.

Local handoff mode (CPU, zero GPU training):
    python scripts/analysis/open_world_route6_stage0.py \\
        --out handoff/results/open_world_route6/stage0_summary.json

Remote cluster mode (fills N=3, 5, 9 from raw Route 5 per-draw outputs):
    python scripts/analysis/open_world_route6_stage0.py \\
        --raw-r5-root results/lib/r5 \\
        --out handoff/results/open_world_route6/stage0_summary.json

    python scripts/analysis/open_world_route6_stage0.py --selftest
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.diagnosis_fusion import fuse, read_pair  # noqa: E402
from library.entity_rename import restore  # noqa: E402
from library.open_world_gate import STRATEGY_TO_FAMILY  # noqa: E402
from baselines.eval_utils import (  # noqa: E402
    METRIC_KEYS,
    aggregate_by_injection,
    bootstrap_averager,
    cluster_injections,
    pooled_draws,
    grade_prediction,
    subsample_r5_votes,
    summarize_interval,
)
from library.xfer_rl_reward import is_true_entity  # noqa: E402

TEST_PAIRS = (("25", "21"), ("22", "21"), ("25", "nz"), ("22", "25"))
HELD_PAIRS = (("25", "22"), ("25", "21"), ("25", "nz"), ("22", "25"), ("22", "21"))
SHORT_TO_DS = {"21": "aiops2021", "22": "aiops2022", "25": "aiops2025", "nz": "nezha"}
DS_TO_SHORT = {v: k for k, v in SHORT_TO_DS.items()}
TEST_TARGETS = ("aiops2021", "aiops2025", "nezha")
BUDGET_ORDER = ("k1", "k3", "k5", "k10", "k0")
BUDGET_LABEL = {"k1": "k=1", "k3": "k=3", "k5": "k=5", "k10": "k=10", "k0": "all"}
BOOT = 1000

BASE_SYSTEMS = ("no LLM", "routed", "cont greedy", "cont fused", "ren fused")
ALL_SYSTEMS = BASE_SYSTEMS + (
    "ren+stat_type",
    "ren+router_type",
    "cont+stat_type",
    "ren+adapt_type",
)
RAW_SUBSAMPLING_PLAN = (
    ("N=1 (greedy)", 1, 0, 0),
    ("N=3 (1d+1v)", 3, 1, 1),
    ("N=3 (2d+0v)", 3, 2, 0),
    ("N=5 (2d+2v)", 5, 2, 2),
    ("N=5 (4d+0v)", 5, 4, 0),
    ("N=9 (4d+4v)", 9, 4, 4),
    ("N=9 (8d+0v)", 9, 8, 0),
    ("N=11 (10d+0v)", 11, 10, 0),
    ("N=19 (10d+8v)", 19, 10, 8),
)


def _load_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _load_entity_meta(r4_dir: pathlib.Path, dataset: str) -> Dict[str, Dict[str, Any]]:
    path = r4_dir / "preds" / f"entity_{dataset}.jsonl.gz"
    return {row["id"]: row for row in _load_jsonl_gz(path)}


def _build_decoupled_records(rows: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Dict[str, Any]]]:
    """Group ``preds/*.jsonl.gz`` by ``(run, id)`` and synthesize decoupled system predictions."""
    grouped: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[(row["run"], row["id"])][row["system"]] = row
    out: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for (run, wid), sys_map in grouped.items():
        if not all(s in sys_map for s in BASE_SYSTEMS):
            continue
        k_tok = run.split("-")[2]
        entry = {s: sys_map[s] for s in BASE_SYSTEMS}
        ref = sys_map["ren fused"]
        entry["ren+stat_type"] = {
            **ref,
            "system": "ren+stat_type",
            "entities": sys_map["ren fused"]["entities"],
            "type": sys_map["no LLM"]["type"],
        }
        entry["ren+router_type"] = {
            **ref,
            "system": "ren+router_type",
            "entities": sys_map["ren fused"]["entities"],
            "type": sys_map["routed"]["type"],
        }
        entry["cont+stat_type"] = {
            **sys_map["cont fused"],
            "system": "cont+stat_type",
            "entities": sys_map["cont fused"]["entities"],
            "type": sys_map["no LLM"]["type"],
        }
        entry["ren+adapt_type"] = {
            **ref,
            "system": "ren+adapt_type",
            "entities": sys_map["ren fused"]["entities"],
            "type": sys_map["ren fused"]["type"] if k_tok == "k1" else sys_map["no LLM"]["type"],
        }
        out[(run, wid)] = entry
    return out


# --------------------------------------------------------------------------- #
# Stage 0.1: Sampling budget & N_eff curve
# --------------------------------------------------------------------------- #

def _raw_subsample_budgets(raw_r5_root: pathlib.Path, r4_dir: pathlib.Path) -> Dict[str, Any]:
    """Evaluate exact subsampled vote budgets from raw Route 5 ``.out.jsonl`` files."""
    r4_root = raw_r5_root.parent / "r4"
    results: Dict[str, Any] = {}
    for recipe in ("cont", "ren"):
        by_plan: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
        for src, short in TEST_PAIRS:
            ds = SHORT_TO_DS[short]
            prompt_dir = raw_r5_root / "prompts" / ds
            if not (prompt_dir / "test.done").exists():
                continue
            rows_meta = [json.loads(l) for l in (prompt_dir / "test.rows.jsonl").open(encoding="utf-8")]
            back = _load_json(prompt_dir / "test.back.json")
            ent_meta = _load_entity_meta(r4_dir, ds)
            for k in (3, 5, 0):
                seeds = (0, 1, 2) if k in (3, 5) else (0,)
                for seed in seeds:
                    tag = f"{src}-{short}-{recipe}-k{k}-s{seed}"
                    in_dir = prompt_dir / ("test_nrm" if recipe == "nrm" else "test")
                    paths = [in_dir / f"{m}.{tag}.out.jsonl" for m in ("cot", "cot-draws", "views")]
                    det_path = r4_root / "detect" / "test" / f"{ds}-k{k}-s{seed}.jsonl"
                    rank_path = raw_r5_root / "ranker" / "test" / f"{ds}-k{k}-s{seed}.json"
                    type_path = raw_r5_root / "types" / "test" / f"{ds}-k{k}-s{seed}.json"
                    if not all(p.exists() for p in paths + [det_path, rank_path, type_path]):
                        continue
                    greedy = {r["id"]: r["texts"] for r in map(json.loads, paths[0].open(encoding="utf-8"))}
                    draws = {r["id"]: r["texts"] for r in map(json.loads, paths[1].open(encoding="utf-8"))}
                    views = {r["id"]: r["texts"] for r in map(json.loads, paths[2].open(encoding="utf-8"))}
                    router: Dict[str, Dict[str, float]] = {}
                    for r in map(json.loads, det_path.open(encoding="utf-8")):
                        if r["type"] != "NORMAL" and r["origin"] == "test":
                            p = {STRATEGY_TO_FAMILY[s]: v for s, v in r["p"].items() if s != "H_NORM"}
                            tot = sum(p.values()) or 1.0
                            router[r["id"]] = {t: v / tot for t, v in p.items()}
                    ranker = _load_json(rank_path)
                    head = _load_json(type_path)
                    eval_rows = []
                    for rm in rows_meta:
                        wid = rm["id"]
                        if wid in router and wid in ent_meta:
                            eval_rows.append({
                                "id": wid,
                                "true_type": ent_meta[wid]["type"],
                                "gold": ent_meta[wid]["gold"],
                                "injection": ent_meta[wid]["injection"],
                            })
                    avg = bootstrap_averager(eval_rows, seed=seed, boot=BOOT)
                    for label, _, nd, nv in RAW_SUBSAMPLING_PLAN:
                        vals = []
                        for er in eval_rows:
                            wid = er["id"]
                            gp = read_pair(greedy[wid][0])
                            dp = [read_pair(t) for t in draws[wid]]
                            vp = []
                            for j in range(nv):
                                pair = read_pair(views[f"{wid}#{j}"][0])
                                vp.append(pair and (restore(pair[0], back[f"{wid}#{j}"]), pair[1]))
                            votes = subsample_r5_votes(gp, dp, vp, nd, nv)
                            names, pred_t = fuse(votes, router[wid], 0.6, ranker[wid], 0.6, head[wid], 0.6)
                            vals.append(grade_prediction(names, pred_t, er["true_type"], er["gold"]))
                        by_plan[label][(src, short, k, seed)] = avg(np.array(vals, float))
        if by_plan:
            results[recipe] = {}
            for label, n_calls, nd, nv in RAW_SUBSAMPLING_PLAN:
                parts = by_plan.get(label, {})
                entry: Dict[str, Any] = {"n_calls": n_calls, "n_draws": nd, "n_views": nv}
                for k in (3, 5, 0):
                    keys = [key for key in parts if key[2] == k]
                    if keys:
                        entry[BUDGET_LABEL[f"k{k}"]] = summarize_interval(pooled_draws(parts, keys))
                results[recipe][label] = entry
    return results


def compute_stage0_1(r5_dir: pathlib.Path, r4_dir: pathlib.Path,
                     raw_r5_root: Optional[pathlib.Path]) -> Dict[str, Any]:
    eval_test = _load_json(r5_dir / "eval_test.json")
    sys_test = _load_json(r5_dir / "system_test.json")

    saved_by_target_k: Dict[str, Dict[str, float]] = {}
    for key, entry in sys_test.items():
        ds, k_str = key.split(" ")
        first_sys = next(iter(entry.values()))
        saved_by_target_k.setdefault(ds, {})[k_str] = float(first_sys["saved"])

    # Also compute saved for targets/budgets not present in r5 system_test.json (e.g. aiops2025)
    frozen_r4 = _load_json(r4_dir / "frozen.json")
    gate_field, gate_q, gate_router = frozen_r4["detector"]
    for ds in TEST_TARGETS:
        if ds in saved_by_target_k and len(saved_by_target_k[ds]) == 5:
            continue
        det_rows = _load_jsonl_gz(r4_dir / "preds" / f"detector_{ds}.jsonl.gz")
        by_tk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in det_rows:
            if r["origin"] == "test":
                by_tk[r["tickets"]].append(r)
        for k_str in ("k=1", "k=3", "k=5", "k=10", "k=0"):
            if ds in saved_by_target_k and k_str in saved_by_target_k[ds]:
                continue
            k_num = int(k_str.split("=")[1])
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            vals = []
            for s in seeds:
                rows = by_tk.get(f"k{k_num}-s{s}", [])
                if not rows:
                    continue
                flag = np.array([r[gate_field] >= gate_q for r in rows])
                if gate_router:
                    flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
                vals.append(100.0 * (1.0 - float(flag.mean())))
            if vals:
                saved_by_target_k.setdefault(ds, {})[k_str] = round(float(np.mean(vals)), 1)

    saved_mean_by_k = {
        k_str: round(float(np.mean([saved_by_target_k[ds][k_str] for ds in TEST_TARGETS])), 1)
        for k_str in ("k=1", "k=3", "k=5", "k=10", "k=0")
    }

    local_map = [
        ("N=0 (no LLM)", 0, "no LLM|none+t1"),
        ("N=1 (cont greedy)", 1, "cont|greedy"),
        ("N=1 (ren greedy)", 1, "ren|greedy"),
        ("N=11 (cont vote+fuse)", 11, "cont|vote+r0.6+e0.6+t0.6"),
        ("N=11 (ren vote+fuse)", 11, "ren|vote+r0.6+e0.6+t0.6"),
        ("N=19 (cont all+fuse)", 19, "cont|all+r0.6+e0.6+t0.6"),
        ("N=19 (ren all+fuse)", 19, "ren|all+r0.6+e0.6+t0.6"),
    ]
    curve_local: Dict[str, Any] = {}
    for label, n_calls, r5_key in local_map:
        block = eval_test[r5_key]["by_k"]
        by_k: Dict[str, Any] = {}
        for k_num, k_label in (("3", "k=3"), ("5", "k=5"), ("0", "all")):
            sc = block[k_num]["scores"]
            saved = saved_mean_by_k[f"k={k_num}"]
            by_k[k_label] = {
                "entity1": sc["entity1"],
                "entity3": sc["entity3"],
                "type": sc["type"],
                "joint": sc["joint"],
                "n_eff_mean": round(n_calls * (1.0 - saved / 100.0), 3),
                "n_eff_by_target": {
                    ds: round(n_calls * (1.0 - saved_by_target_k[ds][f"k={k_num}"] / 100.0), 3)
                    for ds in TEST_TARGETS
                },
            }
        curve_local[label] = {"n_calls": n_calls, "r5_key": r5_key, "by_k": by_k}

    n_eff_table: Dict[str, Any] = {}
    for n_calls in (0, 1, 3, 5, 9, 11, 19):
        n_eff_table[str(n_calls)] = {
            k_str: {
                "mean": round(n_calls * (1.0 - saved_mean_by_k[k_str] / 100.0), 3),
                **{
                    ds: round(n_calls * (1.0 - saved_by_target_k[ds][k_str] / 100.0), 3)
                    for ds in TEST_TARGETS
                },
            }
            for k_str in ("k=1", "k=3", "k=5", "k=10", "k=0")
        }

    out: Dict[str, Any] = {
        "saved_pct_by_target_k": saved_by_target_k,
        "saved_pct_mean_by_k": saved_mean_by_k,
        "n_eff_table": n_eff_table,
        "local_handoff_curve": curve_local,
        "missing_intermediate_budgets": [3, 5, 9] if raw_r5_root is None else [],
    }
    if raw_r5_root is not None:
        out["raw_subsample_curve"] = _raw_subsample_budgets(raw_r5_root, r4_dir)
    else:
        out["raw_subsample_status"] = "requires_raw_r5_outputs"
    return out


# --------------------------------------------------------------------------- #
# Stage 0.2: Decoupled component/type fusion (held, test pure, test e2e)
# --------------------------------------------------------------------------- #

def _evaluate_split_predictions(
    split_name: str,
    datasets: Sequence[str],
    r5_dir: pathlib.Path,
    r4_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Evaluate all 9 systems on ``held`` or ``test`` predictions with bootstrap CIs."""
    pooled_parts: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
    per_ds_parts: Dict[str, Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    per_type_collect: Dict[Tuple[str, str, str], Dict[str, List[List[float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    all_window_preds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ds in datasets:
        path = r5_dir / "preds" / f"{split_name}_{ds}.jsonl.gz"
        rows = _load_jsonl_gz(path)
        ent_meta = _load_entity_meta(r4_dir, ds) if split_name == "test" else {}
        if split_name == "test":
            inj_map = {wid: meta["injection"] for wid, meta in ent_meta.items()}
        else:
            uniq_rows = [{"id": r["id"], "true_type": r["true_type"], "gold": r["gold"]} for r in rows]
            inj_map = cluster_injections(uniq_rows)
        grouped = _build_decoupled_records(rows)
        by_run: Dict[str, List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (run, wid), sys_map in grouped.items():
            by_run[run].append((wid, sys_map))
        for run, items in sorted(by_run.items()):
            items.sort(key=lambda x: x[0])
            src, short, k_tok, s_tok = run.split("-")
            k_num, seed = int(k_tok[1:]), int(s_tok[1:])
            run_key = (src, short, k_num, seed)
            meta_rows = [
                {
                    "id": wid,
                    "true_type": sys_map["ren fused"]["true_type"],
                    "gold": sys_map["ren fused"]["gold"],
                    "injection": inj_map[wid],
                }
                for wid, sys_map in items
            ]
            avg = bootstrap_averager(meta_rows, seed=seed, boot=BOOT)
            for sys_name in ALL_SYSTEMS:
                scores = []
                for mr, (wid, sys_map) in zip(meta_rows, items):
                    rec = sys_map[sys_name]
                    sc = grade_prediction(rec["entities"], rec["type"], mr["true_type"], mr["gold"])
                    scores.append(sc)
                    if split_name == "test" and k_tok in ("k5", "k10", "k0"):
                        per_type_collect[(ds, k_tok, mr["true_type"])][sys_name].append(sc)
                    if split_name == "test":
                        all_window_preds[ds].append({
                            "run": run,
                            "system": sys_name,
                            "id": wid,
                            "injection": mr["injection"],
                            "true_type": mr["true_type"],
                            "gold": mr["gold"],
                            "entities": rec["entities"],
                            "type": rec["type"],
                        })
                draws = avg(np.array(scores, float))
                pooled_parts[sys_name][run_key] = draws
                per_ds_parts[ds][sys_name][run_key] = draws

    target_pairs = HELD_PAIRS if split_name == "held" else TEST_PAIRS
    budgets = (3, 5, "mean") if split_name == "held" else (1, 3, 5, 10, 0, "mean")
    compare_pairs = (
        ("ren+stat_type", "ren fused"),
        ("ren+router_type", "ren fused"),
        ("ren+adapt_type", "ren fused"),
        ("cont+stat_type", "cont fused"),
        ("ren+stat_type", "no LLM"),
        ("ren+stat_type", "routed"),
        ("ren+stat_type", "cont greedy"),
    )

    pooled_out: Dict[str, Any] = {"scores": {}, "pairs": {}, "differences": {}}
    for k in budgets:
        label = {0: "all", "mean": "mean"}.get(k, f"k={k}")
        keys = sorted(
            {key for key in pooled_parts["ren fused"] if k in ("mean", key[2]) and key[:2] in target_pairs}
        )
        if not keys:
            continue
        pairs_present = sorted({"-".join(key[:2]) for key in keys})
        pooled_out["scores"][label] = {}
        pooled_out["pairs"][label] = {}
        pooled_out["differences"][label] = {}
        for sys_name in ALL_SYSTEMS:
            pooled_out["scores"][label][sys_name] = summarize_interval(pooled_draws(pooled_parts[sys_name], keys))
            pooled_out["pairs"][label][sys_name] = {
                p: dict(
                    zip(
                        METRIC_KEYS,
                        [
                            round(float(x), 1)
                            for x in np.mean(
                                [pooled_parts[sys_name][key][0] for key in keys if "-".join(key[:2]) == p],
                                axis=0,
                            )
                        ],
                    )
                )
                for p in pairs_present
            }
        for one, other in compare_pairs:
            diff_draws = pooled_draws(pooled_parts[one], keys) - pooled_draws(pooled_parts[other], keys)
            pooled_out["differences"][label][f"{one} - {other}"] = summarize_interval(diff_draws)

    per_ds_out: Dict[str, Any] = {}
    for ds, sys_dict in sorted(per_ds_parts.items()):
        per_ds_out[ds] = {}
        for k in budgets:
            label = {0: "all", "mean": "mean"}.get(k, f"k={k}")
            keys = sorted({key for key in sys_dict["ren fused"] if k in ("mean", key[2])})
            if not keys:
                continue
            per_ds_out[ds][label] = {
                sys_name: summarize_interval(pooled_draws(sys_dict[sys_name], keys))
                for sys_name in ALL_SYSTEMS
            }

    per_type_out: Dict[str, Any] = {}
    for (ds, k_tok, ftype), sys_metrics in sorted(per_type_collect.items()):
        k_label = BUDGET_LABEL[k_tok]
        per_type_out.setdefault(ds, {}).setdefault(k_label, {})[ftype] = {
            "n_rows": len(sys_metrics["ren fused"]),
            **{
                s: dict(
                    zip(
                        METRIC_KEYS,
                        [round(float(100.0 * x), 1) for x in np.mean(sys_metrics[s], axis=0)],
                    )
                )
                for s in ("no LLM", "routed", "ren fused", "ren+stat_type", "ren+router_type")
            },
        }

    # Detailed confusion on aiops2025 NETWORK fault windows (where ren fused type drops)
    aiops2025_net_conf: Dict[str, Any] = {}
    if split_name == "test" and "aiops2025" in all_window_preds:
        for k_tok in ("k5", "k10", "k0"):
            counts: Dict[str, Counter] = defaultdict(Counter)
            for wp in all_window_preds["aiops2025"]:
                if wp["run"].split("-")[2] == k_tok and wp["true_type"] == "NETWORK":
                    if wp["system"] in ("no LLM", "routed", "ren fused"):
                        counts[wp["system"]][wp["type"]] += 1
            if counts:
                aiops2025_net_conf[BUDGET_LABEL[k_tok]] = {
                    s: dict(c.most_common()) for s, c in sorted(counts.items())
                }

    summary = {
        "pooled": pooled_out,
        "per_dataset": per_ds_out,
        **({"per_type": per_type_out, "aiops2025_network_type_preds": aiops2025_net_conf}
           if split_name == "test" else {}),
    }
    return summary, all_window_preds


def _check_pure_parity(pure_test: Dict[str, Any], baselines_test: Dict[str, Any],
                       tol: float = 0.11) -> Dict[str, Any]:
    max_diff = 0.0
    failures = []
    for k_label, sys_map in baselines_test["scores"].items():
        if k_label not in pure_test["pooled"]["scores"]:
            continue
        for sys_name, ref in sys_map.items():
            got = pure_test["pooled"]["scores"][k_label][sys_name]
            for metric in ("entity1", "entity3", "type", "joint"):
                d = abs(got[metric][0] - ref[metric][0])
                max_diff = max(max_diff, d)
                if d > tol:
                    failures.append(f"{k_label} {sys_name} {metric}: got={got[metric][0]} ref={ref[metric][0]}")
    assert not failures, f"Pure attribution parity check failed: {failures[:10]}"
    return {"passed": True, "max_abs_diff_pp": round(max_diff, 3), "tol_pp": tol}


def _compute_end_to_end(r4_dir: pathlib.Path, r5_dir: pathlib.Path,
                        test_window_preds: Dict[str, List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    frozen_r4 = _load_json(r4_dir / "frozen.json")
    gate_field, gate_q, gate_router = frozen_r4["detector"]
    sys_test_r5 = _load_json(r5_dir / "system_test.json")

    def measure(rows: Sequence[Mapping[str, Any]], flag: np.ndarray, kinds: Sequence[str],
                names: Sequence[str], metas: Mapping[str, Mapping[str, Any]], ratio: float) -> List[float]:
        of = np.array([r["type"] for r in rows])
        fault = of != "NORMAL"
        fpr, hit = float(flag[~fault].mean()), float(flag[fault].mean())
        ids = [r["id"] for r in rows]
        right_type = np.array([bool(f and k == t) for f, k, t in zip(flag, kinds, of)])
        right_name = np.array([
            bool(f and t != "NORMAL" and is_true_entity(n, {"gold": metas[i]["gold"], "type": t}))
            for f, n, t, i in zip(flag, names, of, ids)
        ])

        def macro(values: np.ndarray) -> float:
            return float(np.mean([values[of == t].mean() for t in np.unique(of[fault])]))

        ad_f1 = 2.0 * hit / (2.0 * hit + ratio * fpr + 1.0 - hit)
        ad_acc = (hit + ratio * (1.0 - fpr)) / (1.0 + ratio)
        return [ad_f1, ad_acc, fpr, macro(flag), 1.0 - (hit + ratio * fpr) / (1.0 + ratio),
                macro(right_type), macro(right_name), macro(right_type & right_name)]

    e2e_metrics = ("ad_f1", "ad_acc", "fpr", "detected", "saved", "type", "entity", "joint")
    out: Dict[str, Any] = {}
    max_diff = 0.0
    failures: List[str] = []
    parity_checks = 0

    for ds in TEST_TARGETS:
        det_rows = _load_jsonl_gz(r4_dir / "preds" / f"detector_{ds}.jsonl.gz")
        ent_meta = _load_entity_meta(r4_dir, ds)
        by_tk_test: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        by_tk_fresh: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in det_rows:
            if r["origin"] == "test":
                by_tk_test[r["tickets"]].append(r)
            elif r["origin"] == "fresh":
                by_tk_fresh[r["tickets"]].append(r)

        # Lookup predictions: (run, system, id) -> (pred_type, top1_entity)
        pred_map: Dict[Tuple[str, str, str], Tuple[str, str]] = {}
        for wp in test_window_preds[ds]:
            top1 = wp["entities"][0] if wp["entities"] else ""
            pred_map[(wp["run"], wp["system"], wp["id"])] = (wp["type"], top1)

        short = DS_TO_SHORT[ds]
        primary_src = "22" if ds == "aiops2025" else "25"
        sources = (primary_src,) if ds != "aiops2021" else ("25", "22")
        for k_num in (1, 3, 5, 10, 0):
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            first_test = by_tk_test[f"k{k_num}-s{seeds[0]}"]
            n_fault = sum(1 for r in first_test if r["type"] != "NORMAL")
            ratio = (len(first_test) - n_fault) / n_fault
            fresh_vals = []
            for s in seeds:
                frows = by_tk_fresh.get(f"k{k_num}-s{s}", [])
                if frows:
                    fflag = np.array([r[gate_field] >= gate_q for r in frows])
                    if gate_router:
                        fflag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in frows])
                    fresh_vals.append(100.0 * float(fflag.mean()))
            cell: Dict[str, Any] = {
                "fresh_fpr": round(float(np.mean(fresh_vals)), 1) if fresh_vals else None,
                "systems": {},
            }
            for src in sources:
                for sys_name in ("no LLM", "routed", "cont greedy", "cont fused", "ren fused",
                                 "ren+stat_type", "ren+router_type", "ren+adapt_type"):
                    if sys_name == "no LLM" and src != primary_src:
                        continue
                    seed_vals = []
                    for s in seeds:
                        run = f"{src}-{short}-k{k_num}-s{s}"
                        rows = by_tk_test[f"k{k_num}-s{s}"]
                        flag = np.array([r[gate_field] >= gate_q for r in rows])
                        if gate_router:
                            flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
                        kinds = [pred_map.get((run, sys_name, r["id"]), ("", ""))[0] for r in rows]
                        names = [pred_map.get((run, sys_name, r["id"]), ("", ""))[1] for r in rows]
                        seed_vals.append(measure(rows, flag, kinds, names, ent_meta, ratio))
                    vals_mean = dict(zip(e2e_metrics, [round(float(x), 1) for x in 100.0 * np.mean(seed_vals, axis=0)]))
                    vals_mean["draws"] = len(seed_vals)
                    label = "no LLM" if sys_name == "no LLM" else f"{src}-{sys_name}"
                    cell["systems"][label] = vals_mean

            r5_cell_key = f"{ds} k={k_num}"
            if r5_cell_key in sys_test_r5:
                r5_cell = sys_test_r5[r5_cell_key]
                check_pairs = [("no LLM", "no LLM")]
                for src in sources:
                    check_pairs += [
                        (f"{src}-cont greedy", f"{src}-cont|greedy"),
                        (f"{src}-cont fused", f"{src}-cont|all+r0.6+e0.6+t0.6"),
                        (f"{src}-ren fused", f"{src}-ren|all+r0.6+e0.6+t0.6"),
                    ]
                for our_name, r5_name in check_pairs:
                    if r5_name not in r5_cell:
                        continue
                    got = cell["systems"][our_name]
                    ref = r5_cell[r5_name]
                    for m in ("ad_f1", "fpr", "detected", "saved", "type", "entity", "joint"):
                        d = abs(got[m] - ref[m])
                        max_diff = max(max_diff, d)
                        parity_checks += 1
                        if d > 0.11:
                            failures.append(f"{r5_cell_key} {our_name} {m}: got={got[m]} ref={ref[m]}")
            out[f"{ds} k={BUDGET_LABEL[f'k{k_num}']}"] = cell

    assert not failures, f"End-to-end parity check failed: {failures[:10]}"
    parity = {
        "passed": True,
        "checks": parity_checks,
        "max_abs_diff_pp": round(max_diff, 3),
        "tol_pp": 0.11,
        "r5_system_test_targets": sorted({k.split(" ")[0] for k in sys_test_r5}),
    }
    return out, parity


# --------------------------------------------------------------------------- #
# Stage 0.3: Injection-level (incident-level) aggregation benchmark
# --------------------------------------------------------------------------- #

def compute_stage0_3(r4_dir: pathlib.Path,
                     test_window_preds: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    eval_systems = ("max-z", "no LLM", "routed", "cont greedy", "cont fused",
                    "ren fused", "ren+stat_type", "ren+router_type")
    by_target: Dict[str, Any] = {}
    pooled_raw: Dict[Tuple[str, str], Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)
    window_raw: Dict[Tuple[str, str], Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)

    for ds in TEST_TARGETS:
        ent_meta = _load_entity_meta(r4_dir, ds)
        n_inj = len({m["injection"] for m in ent_meta.values()})
        maxz_rows = [
            {
                "id": wid,
                "injection": m["injection"],
                "true_type": m["type"],
                "gold": m["gold"],
                "entities": m["max-z"][:3],
                "type": "",
            }
            for wid, m in sorted(ent_meta.items())
        ]
        maxz_agg = aggregate_by_injection(maxz_rows)
        maxz_win_by_t: Dict[str, List[List[float]]] = defaultdict(list)
        maxz_win_all: List[List[float]] = []
        for mr in maxz_rows:
            sc = grade_prediction(mr["entities"], "", mr["true_type"], mr["gold"])
            maxz_win_by_t[mr["true_type"]].append(sc)
            maxz_win_all.append(sc)
        maxz_win_macro = dict(zip(
            METRIC_KEYS,
            [round(float(100.0 * x), 1) for x in np.mean([np.mean(maxz_win_by_t[t], axis=0) for t in sorted(maxz_win_by_t)], axis=0)],
        ))
        ds_entry: Dict[str, Any] = {
            "n_injections": n_inj,
            "n_windows": len(ent_meta),
            "max-z": {"macro": maxz_agg["macro"], "micro": maxz_agg["micro"], "window_macro": maxz_win_macro},
            "by_k": {},
        }

        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for wp in test_window_preds[ds]:
            if wp["system"] in eval_systems:
                grouped[(wp["run"], wp["system"])].append(wp)

        for k_tok in BUDGET_ORDER:
            k_label = BUDGET_LABEL[k_tok]
            k_num = int(k_tok[1:])
            cell: Dict[str, Any] = {}
            for sys_name in eval_systems:
                if sys_name == "max-z":
                    cell["max-z"] = {"macro": maxz_agg["macro"], "micro": maxz_agg["micro"]}
                    continue
                runs = sorted(r for (r, s) in grouped if s == sys_name and r.split("-")[2] == k_tok)
                if not runs:
                    continue
                macros, micros, win_macros = [], [], []
                for run in runs:
                    src, short, _, s_tok = run.split("-")
                    seed = int(s_tok[1:])
                    wpreds = grouped[(run, sys_name)]
                    agg = aggregate_by_injection(wpreds)
                    macros.append([agg["macro"][m] for m in METRIC_KEYS])
                    micros.append([agg["micro"][m] for m in METRIC_KEYS])
                    w_by_t: Dict[str, List[List[float]]] = defaultdict(list)
                    for wp in wpreds:
                        w_by_t[wp["true_type"]].append(
                            grade_prediction(wp["entities"], wp["type"], wp["true_type"], wp["gold"])
                        )
                    w_mac = [round(float(100.0 * x), 1) for x in np.mean([np.mean(w_by_t[t], axis=0) for t in sorted(w_by_t)], axis=0)]
                    win_macros.append(w_mac)
                    pooled_raw[(sys_name, "macro")][(src, short, k_num, seed)] = [agg["macro"][m] for m in METRIC_KEYS]
                    pooled_raw[(sys_name, "micro")][(src, short, k_num, seed)] = [agg["micro"][m] for m in METRIC_KEYS]
                    window_raw[(sys_name, "macro")][(src, short, k_num, seed)] = w_mac
                cell[sys_name] = {
                    "macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in np.mean(macros, axis=0)])),
                    "micro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in np.mean(micros, axis=0)])),
                    "window_macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in np.mean(win_macros, axis=0)])),
                    "delta_macro_minus_window": dict(
                        zip(METRIC_KEYS, [round(float(a - b), 1) for a, b in zip(np.mean(macros, axis=0), np.mean(win_macros, axis=0))])
                    ),
                    "runs": len(runs),
                }
            ds_entry["by_k"][k_label] = cell
        by_target[ds] = ds_entry

    # 4-pair mean across all k budgets
    pooled_out: Dict[str, Any] = {}
    for k_tok in BUDGET_ORDER:
        k_label = BUDGET_LABEL[k_tok]
        k_num = int(k_tok[1:])
        cell: Dict[str, Any] = {}
        for sys_name in eval_systems:
            if sys_name == "max-z":
                # Average over the 4 pairs (aiops2021 counted twice to match Route 4/5 4-pair mean)
                m_vals = [
                    [by_target[SHORT_TO_DS[sh]]["max-z"]["macro"][m] for m in METRIC_KEYS]
                    for _, sh in TEST_PAIRS
                ]
                mi_vals = [
                    [by_target[SHORT_TO_DS[sh]]["max-z"]["micro"][m] for m in METRIC_KEYS]
                    for _, sh in TEST_PAIRS
                ]
                cell["max-z"] = {
                    "macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in np.mean(m_vals, axis=0)])),
                    "micro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in np.mean(mi_vals, axis=0)])),
                }
                continue
            mac_parts = pooled_raw[(sys_name, "macro")]
            mic_parts = pooled_raw[(sys_name, "micro")]
            win_parts = window_raw[(sys_name, "macro")]
            keys = [key for key in mac_parts if key[2] == k_num]
            if not keys:
                continue

            def pair_mean(parts: Mapping[Tuple[str, str, int, int], List[float]]) -> np.ndarray:
                by_p: Dict[Tuple[str, str], List[List[float]]] = defaultdict(list)
                for key in keys:
                    by_p[key[:2]].append(parts[key])
                return np.mean([np.mean(v, axis=0) for v in by_p.values()], axis=0)

            mac_arr, mic_arr, win_arr = pair_mean(mac_parts), pair_mean(mic_parts), pair_mean(win_parts)
            cell[sys_name] = {
                "macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in mac_arr])),
                "micro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in mic_arr])),
                "window_macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in win_arr])),
                "delta_macro_minus_window": dict(zip(METRIC_KEYS, [round(float(a - b), 1) for a, b in zip(mac_arr, win_arr)])),
            }
        pooled_out[k_label] = cell

    return {"pooled_4pair": pooled_out, "by_target": by_target}


def selftest() -> int:
    sample_rows = [
        {"run": "25-nz-k5-s0", "id": "2022-08-22 04:52:55.209|a", "true_type": "NETWORK",
         "gold": ["checkoutservice"], "system": s, "type": t, "entities": ["checkoutservice", "frontend"]}
        for s, t in (
            ("no LLM", "NETWORK"), ("routed", "NETWORK"), ("cont greedy", "CPU"),
            ("cont fused", "CPU"), ("ren fused", "CPU"),
        )
    ]
    built = _build_decoupled_records(sample_rows)
    entry = built[("25-nz-k5-s0", "2022-08-22 04:52:55.209|a")]
    assert entry["ren+stat_type"]["type"] == "NETWORK"
    assert entry["ren+router_type"]["type"] == "NETWORK"
    assert entry["ren+adapt_type"]["type"] == "NETWORK"
    sample_k1 = [{**r, "run": "25-nz-k1-s0"} for r in sample_rows]
    entry_k1 = _build_decoupled_records(sample_k1)[("25-nz-k1-s0", "2022-08-22 04:52:55.209|a")]
    assert entry_k1["ren+adapt_type"]["type"] == "CPU"
    print("[open_world_route6_stage0] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--r4-handoff", type=pathlib.Path,
                        default=pathlib.Path("handoff/results/open_world_route4"))
    parser.add_argument("--r5-handoff", type=pathlib.Path,
                        default=pathlib.Path("handoff/results/open_world_route5"))
    parser.add_argument("--raw-r5-root", type=pathlib.Path, default=None,
                        help="Optional path to results/lib/r5 for exact N=3,5,9 subsampling")
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path("handoff/results/open_world_route6/stage0_summary.json"))
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    os.chdir(REPO_ROOT)
    stage0_1 = compute_stage0_1(args.r5_handoff, args.r4_handoff, args.raw_r5_root)
    held_summary, _ = _evaluate_split_predictions("held", ("aiops2022", "aiops2021", "aiops2025", "nezha"),
                                                  args.r5_handoff, args.r4_handoff)
    test_summary, test_window_preds = _evaluate_split_predictions("test", TEST_TARGETS,
                                                                  args.r5_handoff, args.r4_handoff)
    pure_parity = _check_pure_parity(test_summary, _load_json(args.r5_handoff / "baselines_test.json"))
    e2e_summary, e2e_parity = _compute_end_to_end(args.r4_handoff, args.r5_handoff, test_window_preds)
    stage0_3 = compute_stage0_3(args.r4_handoff, test_window_preds)

    payload = {
        "stage0_1_sampling_budget": stage0_1,
        "stage0_2_decoupled_fusion": {
            "parity_pure_test": pure_parity,
            "parity_e2e_test": e2e_parity,
            "held": held_summary,
            "test_pure": test_summary,
            "test_end_to_end": e2e_summary,
        },
        "stage0_3_injection_level": stage0_3,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[r6-stage0] pure parity: {pure_parity}")
    print(f"[r6-stage0] e2e  parity: {e2e_parity}")
    print("\n=== Stage 0.1: N_eff (3-target mean calls / total window) ===")
    for n_calls in ("0", "1", "3", "5", "9", "11", "19"):
        row = stage0_1["n_eff_table"][n_calls]
        print(f"  N={n_calls:>2s}: k=1 {row['k=1']['mean']:.2f} | k=3 {row['k=3']['mean']:.2f} | "
              f"k=5 {row['k=5']['mean']:.2f} | k=10 {row['k=10']['mean']:.2f} | all {row['k=0']['mean']:.2f}")
    print("\n=== Stage 0.2: D_test 4-pair pure attribution (E@1 / Type / Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all", "mean"):
        sc = test_summary["pooled"]["scores"][k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{s}={sc[s]['entity1'][0]:.1f}/{sc[s]['type'][0]:.1f}/{sc[s]['joint'][0]:.1f}"
            for s in ("no LLM", "ren fused", "ren+stat_type", "ren+router_type", "ren+adapt_type")
        ))
    print("\n=== Stage 0.2: D_test paired diffs (Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all", "mean"):
        d = test_summary["pooled"]["differences"][k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{pair} {d[pair]['joint'][0]:+.1f} [{d[pair]['joint'][1]:+.1f},{d[pair]['joint'][2]:+.1f}]"
            for pair in ("ren+stat_type - ren fused", "ren+adapt_type - ren fused", "ren+stat_type - no LLM")
        ))
    print("\n=== Stage 0.3: 4-pair injection-level macro vs window macro (k=5 & all) ===")
    for k_lbl in ("k=5", "all"):
        cell = stage0_3["pooled_4pair"][k_lbl]
        print(f"  {k_lbl}:")
        for s in ("max-z", "no LLM", "ren fused", "ren+stat_type"):
            m = cell[s]["macro"]
            mi = cell[s]["micro"]
            w = cell[s].get("window_macro")
            w_str = f" (win {w['entity1']:.1f}/{w['entity3']:.1f}/{w['joint']:.1f})" if w else ""
            print(f"    {s:14s}: macro {m['entity1']:.1f}/{m['entity3']:.1f}/{m['type']:.1f}/{m['joint']:.1f} | "
                  f"micro {mi['entity1']:.1f}/{mi['entity3']:.1f}/{mi['joint']:.1f}{w_str}")
    print(f"\n[r6-stage0] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
