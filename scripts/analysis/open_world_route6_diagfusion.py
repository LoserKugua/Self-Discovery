"""Route 6 Baseline 2 runner: DiagFusion / Eadro Relational-GAT vs Route 5 & Baselines 1/3/4.

Runs BOTH training paradigms across all 4 cross-system transfer pairs x 9 (k, seed) ticket draws:
  - ``DF target``: Target-Only k-shot training from scratch on ``tickets.json`` windows.
  - ``DF pretrain+ft``: Cross-System Pretrain on source anomalies (``aiops2025`` / ``aiops2022``)
    + k-shot fine-tuning on target ``tickets.json`` windows (type head reset, differential LR).
  - Native ``Eadro``-style anomaly detection head evaluated on ``D_test`` (857 normals + anomalies).

    python scripts/analysis/open_world_route6_diagfusion.py --selftest
    python scripts/analysis/open_world_route6_diagfusion.py --audit --select-held
    python scripts/analysis/open_world_route6_diagfusion.py --eval-test
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import pickle
import sys
import time
from collections import defaultdict
from itertools import product
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import DEFAULT_R4_HANDOFF, DEFAULT_R5_HANDOFF  # noqa: E402
from baselines.diagfusion import (  # noqa: E402
    DiagFusionConfig,
    FeatureScaler,
    WindowGraph,
    audit_record_text,
    build_window_graph,
    fit_normal_log_rates,
    predict_detector_probs,
    predict_graphs,
    train_diagfusion_ensemble,
    train_native_detector,
)
from baselines.eval_utils import (  # noqa: E402
    METRIC_KEYS,
    aggregate_by_injection,
    bootstrap_averager,
    cluster_injections,
    grade_prediction,
    pooled_draws,
    summarize_interval,
)
from baselines.rag_sop.retriever import load_dataset_context, resolve_manifest_path  # noqa: E402
from knowledge.eg_lite import (  # noqa: E402
    _default_evidence_path,
    load_records,
    sample_id_for,
    strip_injection_logs,
)
from library.xfer_rl_data import draw_tickets, gold_names, order_injections  # noqa: E402
from library.xfer_rl_reward import is_true_entity  # noqa: E402

TEST_PAIRS = (("25", "21"), ("22", "21"), ("25", "nz"), ("22", "25"))
TEST_TARGETS = ("aiops2021", "aiops2025", "nezha")
ALL_DATASETS = ("aiops2022", "aiops2021", "aiops2025", "nezha")
DS_TO_SHORT = {"aiops2021": "21", "aiops2022": "22", "aiops2025": "25", "nezha": "nz"}
SHORT_TO_DS = {v: k for k, v in DS_TO_SHORT.items()}
PRIMARY_SRC = {"aiops2021": "25", "aiops2025": "22", "nezha": "25"}
TYPES = {
    "aiops2022": ("CPU", "MEMORY", "DISK", "NETWORK"),
    "aiops2021": ("CPU", "MEMORY", "DISK", "NETWORK", "JVM"),
    "aiops2025": ("CPU", "MEMORY", "DISK", "NETWORK", "JVM", "CODE_ERROR", "PORT_MISCONFIG"),
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
}
DRAW_SPECS = ((0, 0), (1, 0), (3, 0), (3, 1), (3, 2), (5, 0), (5, 1), (5, 2), (10, 0))
BUDGET_ORDER = ("k1", "k3", "k5", "k10", "k0")
BUDGET_LABEL = {"k1": "k=1", "k3": "k=3", "k5": "k=5", "k10": "k=10", "k0": "all"}
BOOT = 1000
DEFAULT_OUT_DIR = pathlib.Path("handoff/results/open_world_route6")
DEFAULT_WORK_DIR = pathlib.Path("results/lib/r6/diagfusion")


def _load_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _load_or_build_graphs(
    dataset: str,
    work_dir: pathlib.Path,
    r4_dir: pathlib.Path,
) -> Dict[str, Any]:
    """Build and cache ``WindowGraph`` dicts for train anomalies, train normals, and test."""
    cache_dir = work_dir / "graphs"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{dataset}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)

    print(f"[diagfusion.graph] building graphs for {dataset}...", flush=True)
    t0 = time.monotonic()
    cfg, baseline, stats_src = load_dataset_context(dataset)
    manifest_path = resolve_manifest_path(dataset)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_recs: Dict[str, Dict[str, Any]] = {}
    for rec in load_records(_default_evidence_path(dataset, "train"), "train"):
        train_recs[sample_id_for(rec)] = strip_injection_logs(dict(rec))
    extra_path = manifest_path.parent / "extra_records.jsonl"
    if extra_path.exists():
        with extra_path.open(encoding="utf-8") as handle:
            for line in handle:
                rec = strip_injection_logs(json.loads(line))
                train_recs.setdefault(sample_id_for(rec), rec)

    norm_ids = [
        e["sample_id"]
        for e in manifest["entries"]
        if e["split"] == "train" and not e["label_has_anomaly"]
    ]
    normal_recs = [train_recs[sid] for sid in norm_ids if sid in train_recs]
    p_free_log = fit_normal_log_rates(normal_recs)

    anom_ids = sorted(sid for sid, rec in train_recs.items() if (rec.get("label") or {}).get("has_anomaly"))
    anom_meta = [
        {
            "id": sid,
            "true_type": str(train_recs[sid]["label"]["anomaly_type"]).upper(),
            "gold": gold_names(train_recs[sid]["label"]),
        }
        for sid in anom_ids
    ]
    anom_injs = cluster_injections(anom_meta)
    train_anoms: Dict[str, WindowGraph] = {}
    for m in anom_meta:
        sid = m["id"]
        train_anoms[sid] = build_window_graph(
            train_recs[sid], cfg, dataset, baseline, p_free_log,
            sample_id=sid, injection=anom_injs[sid], true_type=m["true_type"], gold=m["gold"],
        )

    train_normals: Dict[str, WindowGraph] = {}
    for sid in norm_ids:
        if sid in train_recs:
            train_normals[sid] = build_window_graph(
                train_recs[sid], cfg, dataset, baseline, p_free_log,
                sample_id=sid, injection=f"NORM|{sid}", true_type="NORMAL", gold=(),
            )

    test_all: Dict[str, WindowGraph] = {}
    if dataset in TEST_TARGETS:
        test_recs = {
            sample_id_for(r): strip_injection_logs(dict(r))
            for r in load_records(_default_evidence_path(dataset, "test"), "test")
        }
        ent_meta = {r["id"]: r for r in _load_jsonl_gz(r4_dir / "preds" / f"entity_{dataset}.jsonl.gz")}
        det_k5 = [
            r for r in _load_jsonl_gz(r4_dir / "preds" / f"detector_{dataset}.jsonl.gz")
            if r["origin"] == "test" and r["tickets"] == "k5-s0"
        ]
        needed_test_ids = sorted({r["id"] for r in det_k5} | set(ent_meta))
        for sid in needed_test_ids:
            if sid not in test_recs:
                continue
            if sid in ent_meta:
                em = ent_meta[sid]
                tp, gd, inj = em["type"], em["gold"], em["injection"]
            else:
                tp, gd, inj = "NORMAL", (), f"NORM|{sid}"
            test_all[sid] = build_window_graph(
                test_recs[sid], cfg, dataset, baseline, p_free_log,
                sample_id=sid, injection=inj, true_type=tp, gold=gd,
            )

    payload = {
        "dataset": dataset,
        "stats_source": stats_src,
        "train_anoms": train_anoms,
        "train_normals": train_normals,
        "test_all": test_all,
        "anom_injs": anom_injs,
    }
    with cache_path.open("wb") as handle:
        pickle.dump(payload, handle)
    print(
        f"[diagfusion.graph] {dataset}: anoms={len(train_anoms)} norms={len(train_normals)} "
        f"test={len(test_all)} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )
    return payload


def _eval_pred_map(
    graphs: Sequence[WindowGraph],
    pred_map: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, float]]:
    by_type: Dict[str, List[List[float]]] = defaultdict(list)
    all_rows: List[List[float]] = []
    for g in graphs:
        p = pred_map[g.sample_id]
        vals = grade_prediction(p["entities"], p["type"], g.true_type, g.gold)
        by_type[g.true_type].append(vals)
        all_rows.append(vals)
    macro_arr = 100.0 * np.mean([np.mean(by_type[t], axis=0) for t in sorted(by_type)], axis=0)
    micro_arr = 100.0 * np.mean(all_rows, axis=0)
    return {
        "macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in macro_arr])),
        "micro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in micro_arr])),
    }


def _aiops2022_held_split(
    bundle_22: Mapping[str, Any],
    r5_dir: pathlib.Path,
    k_num: int = 5,
    seed: int = 0,
) -> Tuple[List[WindowGraph], List[WindowGraph]]:
    inj_map = bundle_22["anom_injs"]
    run_name = f"25-22-k{k_num}-s{seed}"
    hrows = [
        r for r in _load_jsonl_gz(r5_dir / "preds" / "held_aiops2022.jsonl.gz")
        if r["run"] == run_name and r["system"] == "ren fused"
    ]
    held_ids = sorted(r["id"] for r in hrows)
    held_injs = {inj_map[sid] for sid in held_ids}
    blocked = set()
    for _, names in order_injections(inj_map, set(), 77).items():
        blocked |= set(names[8:])
    chosen_ids, _ = draw_tickets(inj_map, blocked, k=k_num, seed=seed, cap=8)
    if {inj_map[sid] for sid in chosen_ids} & held_injs:
        chosen_ids, _ = draw_tickets(inj_map, held_injs, k=k_num, seed=seed, cap=8)
    assert not ({inj_map[sid] for sid in chosen_ids} & held_injs)
    train_gs = [bundle_22["train_anoms"][sid] for sid in chosen_ids]
    held_gs = [bundle_22["train_anoms"][sid] for sid in held_ids]
    return train_gs, held_gs


def run_audit(r4_dir: pathlib.Path, work_dir: pathlib.Path) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for ds in ALL_DATASETS:
        bundle = _load_or_build_graphs(ds, work_dir, r4_dir)
        date_hits = 0
        inj_hits = 0
        for rec in load_records(_default_evidence_path(ds, "train"), "train"):
            aud = audit_record_text(rec)
            date_hits += aud["date_hits"]
            inj_hits += aud["injection_log_hits"]
        assert date_hits == 0 and inj_hits == 0, (ds, date_hits, inj_hits)
        n_overlap = len(set(bundle["train_anoms"]) & set(bundle["train_normals"]))
        assert n_overlap == 0, (ds, n_overlap)
        report[ds] = {
            "n_train_anoms": len(bundle["train_anoms"]),
            "n_train_normals": len(bundle["train_normals"]),
            "n_test_all": len(bundle["test_all"]),
            "date_hits": date_hits,
            "injection_log_hits": inj_hits,
            "overlap_anoms_normals": n_overlap,
        }
        print(f"[audit] {ds:10s}: anoms={report[ds]['n_train_anoms']} norms={report[ds]['n_train_normals']} "
              f"test={report[ds]['n_test_all']} (zero leaks, zero overlap)", flush=True)
    return report


def _cfg_dict(cfg: DiagFusionConfig) -> Dict[str, Any]:
    return {
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "lr": cfg.lr,
        "weight_decay": cfg.weight_decay,
        "epochs": cfg.epochs,
        "ft_epochs": cfg.ft_epochs,
        "ft_backbone_lr_mult": cfg.ft_backbone_lr_mult,
        "loc_loss_w": cfg.loc_loss_w,
        "type_loss_w": cfg.type_loss_w,
        "ensemble_seeds": cfg.ensemble_seeds,
        "det_epochs": cfg.det_epochs,
        "det_lr": cfg.det_lr,
    }


def run_select_held(
    r4_dir: pathlib.Path,
    r5_dir: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    bundle_22 = _load_or_build_graphs("aiops2022", work_dir, r4_dir)
    bundle_25 = _load_or_build_graphs("aiops2025", work_dir, r4_dir)
    tr_k5, held_k5 = _aiops2022_held_split(bundle_22, r5_dir, k_num=5, seed=0)
    tr_k3, held_k3 = _aiops2022_held_split(bundle_22, r5_dir, k_num=3, seed=0)
    kinds_22 = TYPES["aiops2022"]
    kinds_25 = TYPES["aiops2025"]

    print(f"[diagfusion.held] searching 16 Target-Only configs on aiops2022 held k=5 ({len(held_k5)} windows)...", flush=True)
    target_grid: List[Dict[str, Any]] = []
    best_key = (-1.0, -1.0, -1.0)
    best_cfg = DiagFusionConfig()
    for h_dim, n_layers, drop, lr in product((64, 128), (1, 2), (0.1, 0.3), (1e-3, 3e-3)):
        cfg = DiagFusionConfig(hidden_dim=h_dim, num_layers=n_layers, dropout=drop, lr=lr,
                               epochs=50, ensemble_seeds=2)
        models, scaler = train_diagfusion_ensemble(tr_k5, kinds_22, cfg, device=device, base_seed=0)
        preds = predict_graphs(models, scaler, held_k5, kinds_22, device)
        res = _eval_pred_map(held_k5, preds)
        m = res["macro"]
        target_grid.append({
            "config": {"hidden_dim": h_dim, "num_layers": n_layers, "dropout": drop, "lr": lr},
            "held_k5": m,
        })
        key = (m["joint"], m["entity1"], m["type"])
        if key > best_key:
            best_key = key
            best_cfg = cfg

    target_grid.sort(key=lambda x: (-x["held_k5"]["joint"], -x["held_k5"]["entity1"], -x["held_k5"]["type"]))
    print(f"[diagfusion.held] best Target-Only: {best_cfg.hidden_dim}/{best_cfg.num_layers}/"
          f"d={best_cfg.dropout}/lr={best_cfg.lr} -> E@1={best_key[1]:.1f} T={best_key[2]:.1f} J={best_key[0]:.1f}", flush=True)

    # Pretrain src25 once with winning backbone shape, then tune Pretrain+FT hyperparameters on held k=5
    src25_graphs = list(bundle_25["train_anoms"].values())
    pre_cfg = DiagFusionConfig(
        hidden_dim=best_cfg.hidden_dim,
        num_layers=best_cfg.num_layers,
        dropout=best_cfg.dropout,
        lr=best_cfg.lr,
        epochs=60,
        ensemble_seeds=3,
    )
    print(f"[diagfusion.held] pretraining src25 backbone ({len(src25_graphs)} graphs)...", flush=True)
    src25_models, src25_scaler = train_diagfusion_ensemble(src25_graphs, kinds_25, pre_cfg, device=device, base_seed=100)
    src25_states = [m.backbone_state_dict() for m in src25_models]
    bundle_pre = (src25_states, src25_scaler)

    print("[diagfusion.held] searching 6 Pretrain+FT configs on aiops2022 held k=5...", flush=True)
    ft_grid: List[Dict[str, Any]] = []
    best_ft_key = (-1.0, -1.0, -1.0)
    best_ft_cfg = pre_cfg
    for mult, ft_ep in product((0.2, 0.5, 1.0), (40, 80)):
        cfg = DiagFusionConfig(
            hidden_dim=best_cfg.hidden_dim,
            num_layers=best_cfg.num_layers,
            dropout=best_cfg.dropout,
            lr=best_cfg.lr,
            epochs=60,
            ft_epochs=ft_ep,
            ft_backbone_lr_mult=mult,
            ensemble_seeds=2,
        )
        models, scaler = train_diagfusion_ensemble(
            tr_k5, kinds_22, cfg, device=device, pretrained_bundle=bundle_pre, base_seed=200
        )
        preds = predict_graphs(models, scaler, held_k5, kinds_22, device)
        res = _eval_pred_map(held_k5, preds)
        m = res["macro"]
        ft_grid.append({
            "config": {"ft_backbone_lr_mult": mult, "ft_epochs": ft_ep},
            "held_k5": m,
        })
        key = (m["joint"], m["entity1"], m["type"])
        if key > best_ft_key:
            best_ft_key = key
            best_ft_cfg = cfg

    ft_grid.sort(key=lambda x: (-x["held_k5"]["joint"], -x["held_k5"]["entity1"], -x["held_k5"]["type"]))
    print(f"[diagfusion.held] best Pretrain+FT: mult={best_ft_cfg.ft_backbone_lr_mult} ep={best_ft_cfg.ft_epochs} "
          f"-> E@1={best_ft_key[1]:.1f} T={best_ft_key[2]:.1f} J={best_ft_key[0]:.1f}", flush=True)

    # Final 3-seed sanity check on held k=3 and k=5
    final_target_cfg = DiagFusionConfig(
        hidden_dim=best_cfg.hidden_dim,
        num_layers=best_cfg.num_layers,
        dropout=best_cfg.dropout,
        lr=best_cfg.lr,
        epochs=60,
        ft_epochs=best_ft_cfg.ft_epochs,
        ft_backbone_lr_mult=best_ft_cfg.ft_backbone_lr_mult,
        ensemble_seeds=3,
    )
    final_ft_cfg = DiagFusionConfig(
        hidden_dim=best_cfg.hidden_dim,
        num_layers=best_cfg.num_layers,
        dropout=best_cfg.dropout,
        lr=best_cfg.lr,
        epochs=60,
        ft_epochs=best_ft_cfg.ft_epochs,
        ft_backbone_lr_mult=best_ft_cfg.ft_backbone_lr_mult,
        ensemble_seeds=3,
    )
    sanity: Dict[str, Any] = {}
    for label, tr_gs, he_gs in (("k3-s0", tr_k3, held_k3), ("k5-s0", tr_k5, held_k5)):
        mt, st = train_diagfusion_ensemble(tr_gs, kinds_22, final_target_cfg, device=device, base_seed=0)
        rt = _eval_pred_map(he_gs, predict_graphs(mt, st, he_gs, kinds_22, device))["macro"]
        mf, sf = train_diagfusion_ensemble(
            tr_gs, kinds_22, final_ft_cfg, device=device, pretrained_bundle=bundle_pre, base_seed=0
        )
        rf = _eval_pred_map(he_gs, predict_graphs(mf, sf, he_gs, kinds_22, device))["macro"]
        sanity[label] = {"target_only": rt, "pretrain_ft": rf}
        print(f"[diagfusion.held] sanity {label}: Target E1/T/J={rt['entity1']:.1f}/{rt['type']:.1f}/{rt['joint']:.1f} "
              f"| Pretrain+FT E1/T/J={rf['entity1']:.1f}/{rf['type']:.1f}/{rf['joint']:.1f}", flush=True)

    frozen = {
        "baseline": "Baseline 2: DiagFusion / Eadro Relational-GAT",
        "selected_on": "aiops2022 held (25-22-k5-s0; macro Joint, tie-break E@1, Type)",
        "target_only_config": _cfg_dict(final_target_cfg),
        "pretrain_ft_config": _cfg_dict(final_ft_cfg),
        "held_sanity": sanity,
        "top5_target_grid": target_grid[:5],
        "top6_ft_grid": ft_grid,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "diagfusion_frozen.json"
    frozen_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[diagfusion.held] wrote {frozen_path}", flush=True)
    return frozen


def run_eval_test(
    r4_dir: pathlib.Path,
    r5_dir: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    device: torch.device,
) -> Dict[str, Any]:
    frozen_path = out_dir / "diagfusion_frozen.json"
    if not frozen_path.exists():
        raise SystemExit(f"[diagfusion] missing {frozen_path}; run --select-held first")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    target_cfg = DiagFusionConfig(**frozen["target_only_config"])
    ft_cfg = DiagFusionConfig(**frozen["pretrain_ft_config"])
    tickets_all = json.loads((r4_dir / "preds" / "tickets.json").read_text(encoding="utf-8"))

    # Pretrain source backbones (src25 and src22) once
    src_bundles: Dict[str, Tuple[List[Dict[str, torch.Tensor]], FeatureScaler]] = {}
    for src_short in ("25", "22"):
        src_ds = SHORT_TO_DS[src_short]
        sb = _load_or_build_graphs(src_ds, work_dir, r4_dir)
        s_graphs = list(sb["train_anoms"].values())
        print(f"[diagfusion.pretrain] src{src_short} ({src_ds}, {len(s_graphs)} graphs)...", flush=True)
        models, scaler = train_diagfusion_ensemble(s_graphs, TYPES[src_ds], ft_cfg, device=device, base_seed=100)
        src_bundles[src_short] = ([m.backbone_state_dict() for m in models], scaler)

    pooled_win_parts: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
    pooled_inc_rr: Dict[str, Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)
    per_type_by_target: Dict[str, Any] = {}
    e2e_out: Dict[str, Any] = {}
    native_det_out: Dict[str, Any] = {}

    frozen_r4 = json.loads((r4_dir / "frozen.json").read_text(encoding="utf-8"))
    gate_field, gate_q, gate_router = frozen_r4["detector"]
    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for ds in TEST_TARGETS:
        bundle = _load_or_build_graphs(ds, work_dir, r4_dir)
        short = DS_TO_SHORT[ds]
        src_primary = PRIMARY_SRC[ds]
        kinds = TYPES[ds]
        ent_meta = {r["id"]: r for r in _load_jsonl_gz(r4_dir / "preds" / f"entity_{ds}.jsonl.gz")}
        test_anom_graphs = [bundle["test_all"][sid] for sid in sorted(ent_meta)]
        norm_train_graphs = list(bundle["train_normals"].values())

        r5_rows = _load_jsonl_gz(r5_dir / "preds" / f"test_{ds}.jsonl.gz")
        grouped_r5: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in r5_rows:
            grouped_r5[(r["run"], r["id"])][r["system"]] = r
        by_run: Dict[str, List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (run, wid), sm in grouped_r5.items():
            by_run[run].append((wid, sm))

        nezha_map = {r["id"]: r["entities"] for r in _load_jsonl_gz(preds_dir / f"nezha_test_{ds}.jsonl.gz")}
        baro_map = {r["id"]: r["entities"] for r in _load_jsonl_gz(preds_dir / f"baro_test_{ds}.jsonl.gz")}
        rag_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
        rag_path = preds_dir / f"rag_sop_test_{ds}.jsonl.gz"
        if rag_path.exists():
            for r in _load_jsonl_gz(rag_path):
                rag_map[(r["run"], r["id"])] = r

        per_type_k5: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))
        df_pred_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
        saved_gz_lines: List[str] = []

        # Cache Target-Only predictions per (k, seed) since 22-21 and 25-21 share identical ticket IDs
        target_only_cache: Dict[Tuple[int, int], Dict[str, Dict[str, Any]]] = {}

        for run, items in sorted(by_run.items()):
            items.sort(key=lambda x: x[0])
            src, r_short, k_tok, s_tok = run.split("-")
            k_num, seed = int(k_tok[1:]), int(s_tok[1:])
            run_key = (src, r_short, k_num, seed)
            chosen_ids = tickets_all[f"{src}-{r_short}-cont-{k_tok}-{s_tok}"]
            train_gs = [bundle["train_anoms"][sid] for sid in chosen_ids if sid in bundle["train_anoms"]]
            # Verify zero sample-ID and global injection-chain overlap with D_test
            test_sids = {g.sample_id for g in test_anom_graphs}
            assert not ({g.sample_id for g in train_gs} & test_sids)
            glob_inj = cluster_injections([
                {"id": g.sample_id, "true_type": g.true_type, "gold": g.gold}
                for g in list(train_gs) + list(test_anom_graphs)
            ])
            assert not ({glob_inj[g.sample_id] for g in train_gs} & {glob_inj[s] for s in test_sids})

            if (k_num, seed) not in target_only_cache:
                mt, st = train_diagfusion_ensemble(
                    train_gs, kinds, target_cfg, device=device, base_seed=seed * 31 + k_num
                )
                target_only_cache[(k_num, seed)] = predict_graphs(mt, st, test_anom_graphs, kinds, device)
            pred_t = target_only_cache[(k_num, seed)]

            mf, sf = train_diagfusion_ensemble(
                train_gs, kinds, ft_cfg, device=device,
                pretrained_bundle=src_bundles[src], base_seed=seed * 31 + k_num,
            )
            pred_f = predict_graphs(mf, sf, test_anom_graphs, kinds, device)

            print(f"[diagfusion.test] {run}: tr={len(train_gs)} "
                  f"T-Only={_eval_pred_map(test_anom_graphs, pred_t)['macro']['joint']:.1f} "
                  f"Pre+FT={_eval_pred_map(test_anom_graphs, pred_f)['macro']['joint']:.1f}", flush=True)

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
                "DF target": [(pred_t[wid]["entities"], pred_t[wid]["type"]) for wid, _ in items],
                "DF pretrain+ft": [(pred_f[wid]["entities"], pred_f[wid]["type"]) for wid, _ in items],
                "DF+stat_type": [(pred_f[wid]["entities"], sm["no LLM"]["type"]) for wid, sm in items],
                "Nezha+stat_type": [(nezha_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "BARO+stat_type": [(baro_map[wid][:3], sm["no LLM"]["type"]) for wid, sm in items],
                "no LLM": [(sm["no LLM"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
                "cont greedy": [(sm["cont greedy"]["entities"], sm["cont greedy"]["type"]) for _, sm in items],
                "ren fused": [(sm["ren fused"]["entities"], sm["ren fused"]["type"]) for _, sm in items],
                "ren+stat_type": [(sm["ren fused"]["entities"], sm["no LLM"]["type"]) for _, sm in items],
            }
            if rag_map:
                systems_preds["RAG-SOP fused"] = [
                    (rag_map[(run, wid)]["fused"]["entities"], rag_map[(run, wid)]["fused"]["type"])
                    for wid, _ in items
                ]

            for wid, sm in items:
                if src == src_primary:
                    df_pred_cache[(run, wid)] = {"DF target": pred_t[wid], "DF pretrain+ft": pred_f[wid]}
                saved_gz_lines.append(json.dumps({
                    "run": run,
                    "id": wid,
                    "injection": ent_meta[wid]["injection"],
                    "true_type": sm["ren fused"]["true_type"],
                    "gold": sm["ren fused"]["gold"],
                    "target_only": {"entities": pred_t[wid]["entities"], "type": pred_t[wid]["type"]},
                    "pretrain_ft": {"entities": pred_f[wid]["entities"], "type": pred_f[wid]["type"]},
                }) + "\n")

            pt_keep = ("DF target", "DF pretrain+ft", "no LLM", "cont greedy", "ren fused")
            rr_keep = ("DF target", "DF pretrain+ft", "DF+stat_type", "no LLM", "ren fused", "ren+stat_type")
            for sname, plist in systems_preds.items():
                arr = np.array([
                    grade_prediction(ents, pt, mr["true_type"], mr["gold"])
                    for (ents, pt), mr in zip(plist, meta_rows)
                ], dtype=float)
                pooled_win_parts[sname][run_key] = avg(arr)
                if k_tok == "k5" and sname in pt_keep:
                    for mr, row_vals in zip(meta_rows, arr):
                        per_type_k5[mr["true_type"]][sname].append(row_vals.tolist())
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

        (preds_dir / f"diagfusion_test_{ds}.jsonl.gz").write_bytes(
            gzip.compress("".join(saved_gz_lines).encode("utf-8"), mtime=0)
        )
        per_type_by_target[ds] = {
            ft: {
                "n_rows": len(sm["DF pretrain+ft"]),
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

        # End-to-end behind frozen Route 4 detector gate + Eadro-style native detection head
        det_rows = _load_jsonl_gz(r4_dir / "preds" / f"detector_{ds}.jsonl.gz")
        by_tk_test: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in det_rows:
            if r["origin"] == "test":
                by_tk_test[r["tickets"]].append(r)

        test_all_graphs = list(bundle["test_all"].values())
        for k_num in (1, 3, 5, 10, 0):
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            first_test = by_tk_test[f"k{k_num}-s{seeds[0]}"]
            n_fault = sum(1 for r in first_test if r["type"] != "NORMAL")
            ratio = (len(first_test) - n_fault) / n_fault
            cell: Dict[str, Any] = {}

            # 1. Behind frozen Route 4 gate
            for sname in ("DF target", "DF pretrain+ft", "DF+stat_type", "no LLM", "ren fused", "ren+stat_type"):
                seed_vals = []
                for s in seeds:
                    run = f"{src_primary}-{short}-k{k_num}-s{s}"
                    rows = by_tk_test[f"k{k_num}-s{s}"]
                    flag = np.array([r[gate_field] >= gate_q for r in rows])
                    if gate_router:
                        flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
                    of = np.array([r["type"] for r in rows])
                    fault = of != "NORMAL"
                    fpr, hit = float(flag[~fault].mean()), float(flag[fault].mean())
                    kinds_p, names_p = [], []
                    for r in rows:
                        wid = r["id"]
                        sm = grouped_r5.get((run, wid))
                        dm = df_pred_cache.get((run, wid))
                        if sname in ("DF target", "DF pretrain+ft"):
                            names_p.append(dm[sname]["entities"][0] if dm else "")
                            kinds_p.append(dm[sname]["type"] if dm else "")
                        elif sname == "DF+stat_type":
                            names_p.append(dm["DF pretrain+ft"]["entities"][0] if dm else "")
                            kinds_p.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "ren+stat_type":
                            names_p.append(sm["ren fused"]["entities"][0] if sm and sm["ren fused"]["entities"] else "")
                            kinds_p.append(sm["no LLM"]["type"] if sm else "")
                        else:
                            names_p.append(sm[sname]["entities"][0] if sm and sm[sname]["entities"] else "")
                            kinds_p.append(sm[sname]["type"] if sm else "")
                    right_t = np.array([bool(f and k == t) for f, k, t in zip(flag, kinds_p, of)])
                    right_e = np.array([
                        bool(f and t != "NORMAL" and is_true_entity(n, {"gold": ent_meta[r["id"]]["gold"], "type": t}))
                        for f, n, t, r in zip(flag, names_p, of, rows)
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

            # 2. Native Eadro-style detection head (800 D_tr normals + k-shot tickets, 96th norm quantile)
            det_seed_vals = []
            for s in seeds:
                run = f"{src_primary}-{short}-k{k_num}-s{s}"
                chosen_ids = tickets_all[f"{src_primary}-{short}-cont-k{k_num}-s{s}"]
                ticket_gs = [bundle["train_anoms"][sid] for sid in chosen_ids if sid in bundle["train_anoms"]]
                det_model, det_scaler, thr = train_native_detector(
                    norm_train_graphs, ticket_gs, ft_cfg, device=device,
                    pretrained_bundle=src_bundles[src_primary], seed=s * 13 + k_num,
                    normal_quantile=0.96,
                )
                prob_map = predict_detector_probs(det_model, det_scaler, test_all_graphs, device)
                rows = by_tk_test[f"k{k_num}-s{s}"]
                flag = np.array([prob_map.get(r["id"], 0.0) >= thr for r in rows])
                of = np.array([r["type"] for r in rows])
                fault = of != "NORMAL"
                fpr, hit = float(flag[~fault].mean()), float(flag[fault].mean())
                kinds_p, names_p = [], []
                for r in rows:
                    dm = df_pred_cache.get((run, r["id"]))
                    names_p.append(dm["DF pretrain+ft"]["entities"][0] if dm else "")
                    kinds_p.append(dm["DF pretrain+ft"]["type"] if dm else "")
                right_t = np.array([bool(f and k == t) for f, k, t in zip(flag, kinds_p, of)])
                right_e = np.array([
                    bool(f and t != "NORMAL" and is_true_entity(n, {"gold": ent_meta[r["id"]]["gold"], "type": t}))
                    for f, n, t, r in zip(flag, names_p, of, rows)
                ])
                det_m = float(np.mean([flag[of == t].mean() for t in np.unique(of[fault])]))
                e_m = float(np.mean([right_e[of == t].mean() for t in np.unique(of[fault])]))
                j_m = float(np.mean([(right_t & right_e)[of == t].mean() for t in np.unique(of[fault])]))
                ad_f1 = 2.0 * hit / (2.0 * hit + ratio * fpr + 1.0 - hit)
                saved = 1.0 - (hit + ratio * fpr) / (1.0 + ratio)
                det_seed_vals.append([ad_f1, fpr, det_m, saved, e_m, j_m])
            d_keys = ("ad_f1", "fpr", "detected", "saved", "entity", "joint")
            native_det_out[f"{ds} k={BUDGET_LABEL[f'k{k_num}']}"] = dict(
                zip(d_keys, [round(float(x), 1) for x in 100.0 * np.mean(det_seed_vals, axis=0)])
            )

    compare_pairs = (
        ("DF pretrain+ft", "DF target"),
        ("ren fused", "DF target"),
        ("ren fused", "DF pretrain+ft"),
        ("ren+stat_type", "DF+stat_type"),
        ("DF pretrain+ft", "no LLM"),
        ("DF pretrain+ft", "Nezha+stat_type"),
        ("DF pretrain+ft", "BARO+stat_type"),
        ("DF pretrain+ft", "cont greedy"),
    )
    if "RAG-SOP fused" in pooled_win_parts:
        compare_pairs = compare_pairs + (("DF pretrain+ft", "RAG-SOP fused"),)

    pooled_metrics: Dict[str, Any] = {}
    pooled_diffs: Dict[str, Any] = {}
    pooled_inc_4p: Dict[str, Any] = {}
    for k_tok in BUDGET_ORDER:
        k_num = int(k_tok[1:])
        k_lbl = BUDGET_LABEL[k_tok]
        keys = sorted(key for key in pooled_win_parts["DF pretrain+ft"] if key[2] == k_num)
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

    summary = {
        "frozen_config": {
            "target_only": frozen["target_only_config"],
            "pretrain_ft": frozen["pretrain_ft_config"],
        },
        "pooled_window_metrics": pooled_metrics,
        "pooled_window_diffs": pooled_diffs,
        "pooled_incident_rr": pooled_inc_4p,
        "per_type_k5": per_type_by_target,
        "end_to_end": e2e_out,
        "native_detector_test": native_det_out,
    }
    out_path = out_dir / "diagfusion_summary.json"
    out_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== 4-pair Window Macro (E@1 / E@3 / Type / Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all"):
        pm = pooled_metrics[k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{sn}={pm[sn]['entity1'][0]:.1f}/{pm[sn]['type'][0]:.1f}/{pm[sn]['joint'][0]:.1f}"
            for sn in ("DF target", "DF pretrain+ft", "DF+stat_type", "no LLM", "cont greedy", "ren fused")
        ))
        d = pooled_diffs[k_lbl]
        print(f"        diff ren-DF(pre+ft) J={d['ren fused - DF pretrain+ft']['joint']} "
              f"| DF(pre+ft)-DF(tgt) J={d['DF pretrain+ft - DF target']['joint']} "
              f"| DF(pre+ft)-noLLM J={d['DF pretrain+ft - no LLM']['joint']}")
    print(f"\n[diagfusion] wrote {out_path}")
    return summary


def selftest() -> int:
    from baselines.diagfusion.__main__ import selftest as pkg_selftest

    pkg_selftest()
    print("[open_world_route6_diagfusion] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--r4-handoff", type=pathlib.Path, default=DEFAULT_R4_HANDOFF)
    parser.add_argument("--r5-handoff", type=pathlib.Path, default=DEFAULT_R5_HANDOFF)
    parser.add_argument("--work-dir", type=pathlib.Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--select-held", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.selftest:
        return selftest()
    device = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    if args.all or args.audit:
        run_audit(args.r4_handoff, args.work_dir)
    if args.all or args.select_held:
        run_select_held(args.r4_handoff, args.r5_handoff, args.work_dir, args.out_dir, device)
    if args.all or args.eval_test:
        run_eval_test(args.r4_handoff, args.r5_handoff, args.work_dir, args.out_dir, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
