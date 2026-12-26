"""Phase 0 frozen-embedding strategy selector benchmark (zero training, zero D_test).

Evaluates five untrained retrieval strategies powered by a frozen local embedding model
(default: ``LLMs/Qwen3-Embedding-8B``) strictly on ``D_tr`` (2-fold crossfit OOF) and
``D_val`` (never touching ``D_test``):

    E0-ZS-Raw      cosine(Q_raw, D_raw)                zero-shot
    E0b-ZS-RawEnr  cosine(Q_raw, D_enriched)           zero-shot (K1-enriched docs)
    E1-ZS-Verb     cosine(Q_verb, D_enriched)          zero-shot (salience verbalized)
    E2-ZS-Evid     cosine(Q_evid, D_enriched)          zero-shot (raw telemetry block)
    E3-Proto-*     normalized D_tr class centroids     read-only prototypes
    E4-kNN-*       cosine-weighted D_tr top-k voting   raw & class-balanced priors

All query renderers exclude ``p1-router`` posteriors, ``P1 Verification Card`` / ``DIS_*``
supervised rules, and calendar dates (stripped via ``strip_calendar_dates``).

    LIB_P1_MODE=1 /root/autodl-tmp/conda/mindlog/bin/python -m library.emb_selector \\
      --datasets aiops2022:results/lib/p2_hybrid_clean aiops2021:results/lib/aiops2021_p2_hybrid \\
      --model-path LLMs/Qwen3-Embedding-8B \\
      --out-dir results/lib/emb_phase0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import re
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUERY_INSTRUCTION = (
    "Given a microservice telemetry window summary, retrieve the most appropriate "
    "fault diagnosis hypothesis strategy or matching historical incident window."
)
NORMAL_DOC_DESCRIPTION = (
    "NORMAL: healthy baseline window with no supported anomaly; CPU, memory, disk, "
    "JVM, and network/trace latencies stay quiet within baseline with zero error spans "
    "and quiet logs."
)
DEFAULT_KNN_KS: Tuple[int, ...] = (5, 11, 21)
CALENDAR_DATE_RE = re.compile(r"\b(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])\b")
FORBIDDEN_QUERY_TOKENS: Tuple[str, ...] = ("p1-router", "DIS_", "P1 Verification Card")


# --------------------------------------------------------------------------- #
# frozen embedding runtime
# --------------------------------------------------------------------------- #


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Pool the final non-padding token as required by Qwen3-Embedding."""
    import torch

    if bool((attention_mask[:, -1] == 1).all()):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(
        last_hidden_states.shape[0],
        device=last_hidden_states.device,
    )
    return last_hidden_states[batch_indices, sequence_lengths]


def format_query(text: str, instruction: str = QUERY_INSTRUCTION) -> str:
    """Apply the official Qwen3-Embedding query instruction wrapper."""
    return f"Instruct: {instruction}\nQuery:{text}"


class Qwen3Embedder:
    """Frozen Qwen3-Embedding encoder on a single GPU (lazy torch/transformers import)."""

    def __init__(self, model_path: str, device: str = "cuda:0") -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.model_path = str(model_path)
        self.device = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, padding_side="left")
        dtype = torch.bfloat16 if self.device != "cpu" else torch.float32
        try:
            self.model = AutoModel.from_pretrained(self.model_path, dtype=dtype)
        except TypeError:
            self.model = AutoModel.from_pretrained(self.model_path, torch_dtype=dtype)
        self.model = self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        max_length: int = 1024,
        label: str = "",
    ) -> np.ndarray:
        import torch.nn.functional as functional

        t0 = time.time()
        batches: List[np.ndarray] = []
        total = len(texts)
        for start in range(0, total, batch_size):
            chunk = list(texts[start : start + batch_size])
            tokenized = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            tokenized = {k: v.to(self.device) for k, v in tokenized.items()}
            with self._torch.inference_mode():
                outputs = self.model(**tokenized)
                pooled = _last_token_pool(
                    outputs.last_hidden_state,
                    tokenized["attention_mask"],
                )
                normed = functional.normalize(pooled.float(), p=2, dim=1)
            batches.append(normed.cpu().numpy().astype(np.float32, copy=False))
            done = min(start + batch_size, total)
            if total >= 200 and (done == total or (start // batch_size) % 20 == 0):
                elapsed = time.time() - t0
                print(f"[emb]   {label}: {done}/{total} ({elapsed:.1f}s)", flush=True)
        return np.concatenate(batches, axis=0) if batches else np.zeros((0, 0), dtype=np.float32)

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _load_or_encode(
    cache_path: pathlib.Path,
    sample_ids: Sequence[str],
    texts: Sequence[str],
    embedder_fn: Any,
    batch_size: int,
    max_length: int,
    label: str,
    force: bool = False,
) -> np.ndarray:
    """Reuse cached normalized embeddings when sample_ids match exactly."""
    ids_arr = np.asarray(list(sample_ids), dtype=object)
    if cache_path.exists() and not force:
        try:
            data = np.load(cache_path, allow_pickle=True)
            cached_ids = data["sample_ids"]
            if len(cached_ids) == len(ids_arr) and bool(np.all(cached_ids == ids_arr)):
                emb = np.asarray(data["embeddings"], dtype=np.float32)
                print(f"[emb] loaded cache {cache_path} shape={emb.shape}", flush=True)
                return emb
        except Exception as exc:
            print(f"[emb] cache reload failed for {cache_path}: {exc}; recomputing", flush=True)

    embedder = embedder_fn()
    emb = embedder.encode(texts, batch_size=batch_size, max_length=max_length, label=label)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, sample_ids=ids_arr, embeddings=emb)
    print(f"[emb] saved cache {cache_path} shape={emb.shape}", flush=True)
    return emb


# --------------------------------------------------------------------------- #
# unsupervised query & strategy document renderers
# --------------------------------------------------------------------------- #


def _resource_bucket(pos_fz: float, pos_rel: float) -> str:
    if pos_fz < 3.0 and pos_rel < 0.25:
        return "quiet"
    if pos_fz < 8.0:
        return "mild"
    if pos_fz < 25.0:
        return "strong"
    return "extreme"


def _bucket_phrase(bucket: str) -> str:
    return {
        "quiet": "quiet within normal baseline",
        "mild": "mild rise",
        "strong": "strong surge",
        "extreme": "extreme surge",
    }[bucket]


def render_query_raw(graph: Any, eg_config: Any) -> str:
    """Unsupervised digest-p1 body only (no P1 Verification Card, no dates)."""
    from knowledge.eg_lite import render_digest
    from library.prompts import strip_calendar_dates

    body = render_digest(graph, eg_config) or "(no signal summary)"
    return strip_calendar_dates(body)


def render_query_verbalized(graph: Any, dataset: str) -> str:
    """Zero-training salience-verbalized telemetry summary from EG/P1 features only."""
    p1_ent = getattr(graph, "p1_entities", None) or {}
    p1_feats = getattr(graph, "p1_features", None) or {}
    signals = getattr(graph, "signals", None) or {}

    families: List[Tuple[str, str]] = [
        ("CPU", "CPU"),
        ("MEMORY", "Memory"),
        ("DISK", "Disk I/O"),
    ]
    if str(dataset).lower() == "aiops2021":
        families.append(("JVM", "JVM"))

    lines: List[str] = ["Window telemetry salience summary (dates stripped):"]
    elevated: List[Tuple[float, str]] = []
    strong_or_extreme: List[Tuple[float, str]] = []

    for key, display in families:
        info = p1_ent.get(key) or {}
        pos_fz = float(info.get("pos_fz", p1_feats.get(f"p1_{key.lower()}_pos_fz", 0.0)))
        pos_rel = float(info.get("pos_rel", p1_feats.get(f"p1_{key.lower()}_pos_rel", 0.0)))
        if key == "JVM":
            pos_fz = max(pos_fz, float(p1_feats.get("p1_jvm_heap_fz", 0.0)), float(p1_feats.get("p1_jvm_cpu_fz", 0.0)))
        bucket = _resource_bucket(pos_fz, pos_rel)
        phrase = _bucket_phrase(bucket)
        if bucket == "quiet":
            lines.append(f"- {display}: {phrase}.")
        else:
            entity = str(info.get("entity") or "unknown-entity")
            metric = str(info.get("metric") or key.lower())
            path_note = ", on critical latency path" if info.get("on_lat_path") else ""
            lines.append(
                f"- {display}: {phrase} on {entity} ({metric}, rel={pos_rel * 100:+.0f}%, z_norm={pos_fz:.1f}{path_note})."
            )
            elevated.append((pos_fz, f"{key} ({bucket}, z={pos_fz:.1f})"))
            if bucket in ("strong", "extreme"):
                strong_or_extreme.append((pos_fz, f"{key} ({bucket})"))

    # Network / trace topology
    topo = p1_ent.get("topology") or {}
    net_info = p1_ent.get("NETWORK") or {}
    root_ms = float(topo.get("max_root_dur_ms", p1_feats.get("p1_topo_root_dur_ms", 0.0)))
    gap_ms = float(net_info.get("callee_gap_ms", p1_feats.get("p1_topo_callee_gap_ms", 0.0)))
    gap_edge = str(net_info.get("callee_gap_edge") or "")
    net_bw_fz = float(p1_feats.get("p1_net_bw_fz", 0.0))
    if gap_ms >= 50.0:
        gap_desc = f"severe cross-pod network transit gap ({gap_ms:.1f}ms" + (f" on {gap_edge}" if gap_edge else "") + ")"
        elevated.append((max(gap_ms / 5.0, 15.0), f"NETWORK (severe gap {gap_ms:.0f}ms)"))
        strong_or_extreme.append((max(gap_ms / 5.0, 15.0), "NETWORK (severe gap)"))
    elif gap_ms >= 15.0:
        gap_desc = f"moderate transit gap ({gap_ms:.1f}ms" + (f" on {gap_edge}" if gap_edge else "") + ")"
        elevated.append((gap_ms / 5.0, f"NETWORK (moderate gap {gap_ms:.0f}ms)"))
    else:
        gap_desc = f"normal transit gap ({gap_ms:.1f}ms)"
    if root_ms >= 400.0:
        lat_desc = f"elevated end-to-end root latency ({root_ms:.1f}ms)"
    else:
        lat_desc = f"normal end-to-end root latency ({root_ms:.1f}ms)"
    if net_bw_fz >= 8.0:
        elevated.append((net_bw_fz, f"NETWORK (bandwidth z={net_bw_fz:.1f})"))
        if net_bw_fz >= 25.0:
            strong_or_extreme.append((net_bw_fz, "NETWORK (bandwidth surge)"))
        lines.append(f"- Network/Trace: {gap_desc}; {lat_desc}; network bandwidth surge (z_norm={net_bw_fz:.1f}).")
    else:
        lines.append(f"- Network/Trace: {gap_desc}; {lat_desc}.")

    # Error spans & logs
    span_entry = signals.get("node.T.err_span") or {}
    log_entry = signals.get("node.L.severity") or {}
    err_span_count = int((span_entry.get("extras") or {}).get("err_span_count", 0.0)) if span_entry.get("present") else 0
    err_log_count = int((log_entry.get("extras") or {}).get("err_log_count", 0.0)) if log_entry.get("present") else 0
    kw_hits = int((log_entry.get("extras") or {}).get("kw_hits", 0.0)) if log_entry.get("present") else 0
    gc_cnt = int(p1_feats.get("p1_log_gc_cnt", 0.0))
    if err_span_count == 0 and err_log_count == 0 and kw_hits == 0 and gc_cnt == 0:
        lines.append("- Errors/Logs: all trace spans healthy and logs quiet.")
    else:
        extras_bits = [f"{err_span_count} error spans", f"{err_log_count} WARN+ logs", f"{kw_hits} error keyword hits"]
        if gc_cnt > 0:
            extras_bits.append(f"{gc_cnt} JVM GC log hits")
        lines.append("- Errors/Logs: " + ", ".join(extras_bits) + ".")

    if not strong_or_extreme and gap_ms < 20.0 and err_span_count == 0:
        lines.append(
            "Overall: quiet window; all resource families and trace latency remain within normal baseline."
        )
    else:
        ordered = sorted(elevated, key=lambda item: -item[0])
        summary_items = ", ".join(label for _, label in ordered) if ordered else "error spans present"
        lines.append(f"Overall: elevated signals ranked by salience: {summary_items}.")
    return "\n".join(lines)


def render_query_evidence(record: Mapping[str, Any]) -> str:
    """Raw telemetry evidence block with calendar dates stripped."""
    from library.prompts import render_evidence_block

    return render_evidence_block(record, strip_dates=True)


def _k1_specs_by_name(dataset: str) -> Dict[str, Mapping[str, Any]]:
    from helper.prompt import AIOPS2021_ANOMALY_TYPE_SPECS, AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS

    specs = (
        AIOPS2021_ANOMALY_TYPE_SPECS
        if str(dataset).lower() == "aiops2021"
        else AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS
    )
    out: Dict[str, Mapping[str, Any]] = {}
    for item in specs:
        name = str(item.get("name") or "").upper()
        if name:
            out[name] = item
    return out


def render_strategy_doc(
    strategy: Any,
    enriched: bool = False,
    k1_specs: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> str:
    """Render a hypothesis strategy as a retrieval document (no Instruct: prefix)."""
    step_lines = [f"{step.index + 1}. {step.text}" for step in strategy.steps]
    parts = [
        f"Strategy {strategy.strategy_id}: {strategy.name}",
        f"Target type: {strategy.target_type}",
        f"Applies when: {strategy.applicability}",
        "Steps: " + " | ".join(step_lines),
    ]
    if enriched:
        target = str(strategy.target_type or "").upper()
        if target == "NORMAL":
            parts.append(f"Type definition: {NORMAL_DOC_DESCRIPTION}")
        elif k1_specs and target in k1_specs:
            spec = k1_specs[target]
            definition = str(spec.get("definition") or "").strip()
            strong = " ".join(str(x) for x in (spec.get("strong_examples") or ()))
            weak = " ".join(str(x) for x in (spec.get("weak_examples") or ()))
            parts.append(f"Type definition: {definition}")
            if strong:
                parts.append(f"Strong evidence: {strong}")
            if weak:
                parts.append(f"Weak/insufficient evidence: {weak}")
    return "\n".join(parts)


def assert_queries_clean(texts: Sequence[str], tag: str) -> Dict[str, int]:
    """Assert zero router/rule/date leakage in unsupervised query texts."""
    token_hits = {tok: 0 for tok in FORBIDDEN_QUERY_TOKENS}
    date_hits = 0
    for text in texts:
        for tok in FORBIDDEN_QUERY_TOKENS:
            if tok in text:
                token_hits[tok] += 1
        if CALENDAR_DATE_RE.search(text):
            date_hits += 1
    bad = {k: v for k, v in token_hits.items() if v > 0}
    if bad or date_hits > 0:
        raise AssertionError(
            f"[emb] leakage detected in {tag}: forbidden_tokens={bad}, calendar_dates={date_hits}"
        )
    return {**token_hits, "calendar_dates": date_hits}


# --------------------------------------------------------------------------- #
# zero-training retrieval rankers
# --------------------------------------------------------------------------- #


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def cosine_zero_shot(q_emb: np.ndarray, d_emb: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix (N, K)."""
    return _row_normalize(q_emb) @ _row_normalize(d_emb).T


def compute_prototypes(
    q_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    q_val: np.ndarray,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalized class centroids per fold on D_tr OOF, and on full D_tr for D_val."""
    q_tr_n = _row_normalize(q_tr)
    q_val_n = _row_normalize(q_val)

    def _fit_centroids(emb: np.ndarray, labels: np.ndarray) -> np.ndarray:
        centroids = np.zeros((num_classes, emb.shape[1]), dtype=np.float32)
        for c in range(num_classes):
            mask = labels == c
            if np.any(mask):
                centroids[c] = emb[mask].mean(axis=0)
        return _row_normalize(centroids)

    oof_sims = np.zeros((len(q_tr_n), num_classes), dtype=np.float32)
    unique_folds = sorted(set(int(f) for f in folds_tr))
    for fold in unique_folds:
        val_mask = folds_tr == fold
        tr_mask = ~val_mask
        centroids = _fit_centroids(q_tr_n[tr_mask], y_tr[tr_mask])
        oof_sims[val_mask] = q_tr_n[val_mask] @ centroids.T

    full_centroids = _fit_centroids(q_tr_n, y_tr)
    val_sims = q_val_n @ full_centroids.T
    return oof_sims, val_sims


def compute_knn_votes(
    q_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    q_val: np.ndarray,
    num_classes: int,
    k: int,
    balanced: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cosine-weighted top-k voting with strict crossfit isolation on D_tr."""
    q_tr_n = _row_normalize(q_tr)
    q_val_n = _row_normalize(q_val)

    def _vote(sim: np.ndarray, mem_labels: np.ndarray) -> np.ndarray:
        eff_k = min(int(k), sim.shape[1])
        top_idx = np.argpartition(-sim, eff_k - 1, axis=1)[:, :eff_k]
        top_sim = np.take_along_axis(sim, top_idx, axis=1)
        top_lbl = mem_labels[top_idx]
        # Shift/clip cosine similarities to non-negative weights
        weights = np.clip(top_sim, 0.0, None)
        if balanced:
            counts = np.bincount(mem_labels, minlength=num_classes).astype(np.float32)
            inv_freq = np.where(counts > 0, 1.0 / counts, 0.0)
            weights = weights * inv_freq[top_lbl]
        votes = np.zeros((sim.shape[0], num_classes), dtype=np.float32)
        rows = np.arange(sim.shape[0])[:, None]
        np.add.at(votes, (rows, top_lbl), weights)
        row_sum = np.maximum(votes.sum(axis=1, keepdims=True), 1e-12)
        return votes / row_sum

    oof_sims = np.zeros((len(q_tr_n), num_classes), dtype=np.float32)
    unique_folds = sorted(set(int(f) for f in folds_tr))
    for fold in unique_folds:
        val_mask = folds_tr == fold
        tr_mask = ~val_mask
        sim_oof = q_tr_n[val_mask] @ q_tr_n[tr_mask].T
        oof_sims[val_mask] = _vote(sim_oof, y_tr[tr_mask])

    sim_val = q_val_n @ q_tr_n.T
    val_sims = _vote(sim_val, y_tr)
    return oof_sims, val_sims


def eval_router_reference(
    run_dir: pathlib.Path,
    graphs_by_id: Mapping[str, Any],
    tr_ids: Sequence[str],
    tr_folds: Sequence[int],
    val_ids: Sequence[str],
    strategy_ids: Sequence[str],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Score existing frozen router.json (D_val) & router_fold{0,1}.json (D_tr OOF)."""
    from knowledge.eg_lite import graph_vector_for_dimensions
    from library.router import Router

    router_path = run_dir / "router.json"
    fold0_path = run_dir / "router_fold0.json"
    fold1_path = run_dir / "router_fold1.json"
    if not router_path.exists():
        return None, None, None, None

    router = Router.load(router_path)
    p1_rules: List[Any] = []
    rules_path = run_dir / "knowledge_rules.json"
    if rules_path.exists():
        from library.rules import RuleSet

        p1_rules = list(RuleSet.load(rules_path).rules)

    def _run_router(
        active_router: Any,
        sids: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        mat = np.zeros((len(sids), len(strategy_ids)), dtype=np.float32)
        guard_mask = np.zeros(len(sids), dtype=bool)
        for i, sid in enumerate(sids):
            g = graphs_by_id[sid]
            vec = graph_vector_for_dimensions(g, getattr(active_router, "dimension_names", None))
            p1_disc_fired = False
            if p1_rules:
                from library.knowledge_rules import _rule_triggers

                p1_disc_fired = any(
                    _rule_triggers(rule, g)
                    for rule in p1_rules
                    if rule.role == "discriminative" and rule.admitted
                )
            dec = active_router.route(sid, vec, p1_disc_fired=p1_disc_fired)
            probs = dict(dec.probabilities or {})
            for j, st_id in enumerate(strategy_ids):
                mat[i, j] = float(probs.get(st_id, 0.0))
            guard_mask[i] = dec.branch == "guard"
        return mat, guard_mask

    val_sims, val_guard = _run_router(router, val_ids)
    oof_sims: Optional[np.ndarray] = None
    oof_guard: Optional[np.ndarray] = None
    if fold0_path.exists() and fold1_path.exists():
        fold_routers = {0: Router.load(fold0_path), 1: Router.load(fold1_path)}
        oof_sims = np.zeros((len(tr_ids), len(strategy_ids)), dtype=np.float32)
        oof_guard = np.zeros(len(tr_ids), dtype=bool)
        for fold in (0, 1):
            idxs = [i for i, f in enumerate(tr_folds) if f == fold]
            sub_ids = [tr_ids[i] for i in idxs]
            sub_mat, sub_guard = _run_router(fold_routers[fold], sub_ids)
            for local_i, global_i in enumerate(idxs):
                oof_sims[global_i] = sub_mat[local_i]
                oof_guard[global_i] = sub_guard[local_i]
    return oof_sims, oof_guard, val_sims, val_guard


# --------------------------------------------------------------------------- #
# evaluation metrics
# --------------------------------------------------------------------------- #


def evaluate_affinities(
    affinities: np.ndarray,
    gt_is_anomaly: Sequence[bool],
    gt_types: Sequence[Optional[str]],
    sample_ids: Sequence[str],
    dates: Sequence[str],
    strategy_ids: Sequence[str],
    strategy_targets: Sequence[str],
    dataset: str,
    target_neg_pos_ratio: float,
    guard_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute official weighted quadruple and retrieval recall metrics."""
    from library.metrics import (
        SamplePrediction,
        anomaly_types_for,
        compute,
        effective_normal_weight,
    )

    norm_idx = strategy_targets.index("NORMAL")
    norm_id = strategy_ids[norm_idx]
    target_to_idx = {t: i for i, t in enumerate(strategy_targets)}
    anomaly_types = anomaly_types_for(dataset)

    preds: List[SamplePrediction] = []
    top1_hits_all = 0
    top1_hits_anom = 0
    r2_hits_all = 0
    r2_hits_anom = 0
    r2n_hits_all = 0
    r2n_hits_anom = 0
    r3_hits_anom = 0
    anom_total = 0
    cand_k_sum = 0
    per_class_total: Counter[str] = Counter()
    per_class_top1: Counter[str] = Counter()
    per_class_r2n: Counter[str] = Counter()

    order = np.argsort(-affinities, axis=1)
    for i in range(len(sample_ids)):
        gt_anom = bool(gt_is_anomaly[i])
        gt_t = str(gt_types[i]).upper() if (gt_anom and gt_types[i]) else None
        gt_layer = gt_t if gt_anom else "NORMAL"
        gt_idx = target_to_idx[gt_layer]

        ranked = [int(x) for x in order[i]]
        top1_idx = norm_idx if (guard_mask is not None and bool(guard_mask[i])) else ranked[0]
        pred_target = strategy_targets[top1_idx]
        pred_is_anom = pred_target != "NORMAL"
        pred_type = pred_target if pred_is_anom else None

        preds.append(
            SamplePrediction(
                sample_id=sample_ids[i],
                gt_is_anomaly=gt_anom,
                gt_type=gt_t,
                pred_is_anomaly=pred_is_anom,
                pred_type=pred_type,
                date=dates[i],
            )
        )

        top2 = set(ranked[:2])
        top3 = set(ranked[:3])
        top2_norm = set(top2) | {norm_idx}
        cand_k_sum += len(top2_norm)

        is_top1 = top1_idx == gt_idx
        is_r2 = gt_idx in top2
        is_r2n = gt_idx in top2_norm
        top1_hits_all += int(is_top1)
        r2_hits_all += int(is_r2)
        r2n_hits_all += int(is_r2n)

        per_class_total[gt_layer] += 1
        per_class_top1[gt_layer] += int(is_top1)
        per_class_r2n[gt_layer] += int(is_r2n)

        if gt_anom:
            anom_total += 1
            top1_hits_anom += int(is_top1)
            r2_hits_anom += int(is_r2)
            r2n_hits_anom += int(is_r2n)
            r3_hits_anom += int(gt_idx in top3)

    n = max(len(sample_ids), 1)
    n_anom = max(anom_total, 1)
    eff_w = effective_normal_weight(preds, target_neg_pos_ratio)
    quad_w = compute(preds, weighted=True, normal_weight=eff_w, anomaly_types=anomaly_types)
    quad_u = compute(preds, weighted=False, anomaly_types=anomaly_types)

    per_class_top1_rec = {
        cls: round(per_class_top1[cls] / max(per_class_total[cls], 1), 4)
        for cls in strategy_targets
    }
    per_class_r2n_rec = {
        cls: round(per_class_r2n[cls] / max(per_class_total[cls], 1), 4)
        for cls in strategy_targets
    }
    return {
        "n": len(sample_ids),
        "n_anom": anom_total,
        "quad_weighted": {k: round(v, 4) for k, v in quad_w.to_dict().items()},
        "quad_unweighted": {k: round(v, 4) for k, v in quad_u.to_dict().items()},
        "top1_acc_all": round(top1_hits_all / n, 4),
        "top1_acc_anom": round(top1_hits_anom / n_anom, 4),
        "recall_at_2_all": round(r2_hits_all / n, 4),
        "recall_at_2_anom": round(r2_hits_anom / n_anom, 4),
        "recall_at_2_plus_norm_all": round(r2n_hits_all / n, 4),
        "recall_at_2_plus_norm_anom": round(r2n_hits_anom / n_anom, 4),
        "recall_at_3_anom": round(r3_hits_anom / n_anom, 4),
        "avg_cand_k_top2_norm": round(cand_k_sum / n, 3),
        "norm_id": norm_id,
        "per_class_top1_recall": per_class_top1_rec,
        "per_class_r2n_recall": per_class_r2n_rec,
    }


def _export_rankings(
    path: pathlib.Path,
    sample_ids: Sequence[str],
    affinities: np.ndarray,
    strategy_ids: Sequence[str],
    norm_id: str,
) -> None:
    order = np.argsort(-affinities, axis=1)
    payload: Dict[str, Any] = {}
    for i, sid in enumerate(sample_ids):
        ranked_ids = [strategy_ids[int(j)] for j in order[i]]
        top2 = ranked_ids[:2]
        top2_norm = list(top2)
        if norm_id not in top2_norm:
            top2_norm.append(norm_id)
        payload[sid] = {
            "top1": ranked_ids[0],
            "ranked_ids": ranked_ids,
            "top2_plus_norm": top2_norm,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# dataset runner & markdown report
# --------------------------------------------------------------------------- #


def _load_train_records(dataset: str) -> Dict[str, Mapping[str, Any]]:
    from knowledge.eg_lite import _default_evidence_path, load_records, sample_id_for

    ev_path = _default_evidence_path(dataset, "train")
    if not ev_path.exists():
        raise SystemExit(
            f"[emb] missing evidence file: {ev_path}\n"
            f"fix: verify dataset/ symlink and preprocessing outputs for {dataset}"
        )
    records = load_records(ev_path, "train")
    return {sample_id_for(rec): rec for rec in records}


def run_dataset(
    dataset: str,
    run_dir: pathlib.Path,
    model_path: str,
    out_dir: pathlib.Path,
    device: str,
    knn_ks: Sequence[int],
    force_encode: bool = False,
) -> Dict[str, Any]:
    from knowledge.eg_lite import (
        assert_no_test,
        assert_no_val,
        eg_config_from_profile,
        load_eg_split,
    )
    from library.profile import load_profile
    from library.split import SplitManifest
    from library.strategy import Library

    print(f"\n==================== {dataset} ({run_dir}) ====================", flush=True)
    manifest_path = run_dir / "split_manifest.json"
    eg_path = run_dir / "eg.jsonl"
    lib_path = run_dir / "library_it0.json"
    for req in (manifest_path, eg_path, lib_path):
        if not req.exists():
            raise SystemExit(f"[emb] missing required file: {req}")

    manifest = SplitManifest.load(manifest_path)
    profile = load_profile("2gpu")
    # Force digest-p1 so p1-entities and p1-topology appear in Q_raw even if caller forgot LIB_P1_MODE=1.
    eg_config = eg_config_from_profile(profile, run_dir, dataset=dataset)
    if getattr(eg_config, "digest_version", "") != "digest-p1":
        from dataclasses import replace

        eg_config = replace(eg_config, digest_version="digest-p1")

    library = Library.load(lib_path)
    hyp_strategies = [s for s in library.strategies if getattr(s, "target_type", None)]
    strategy_ids = [s.strategy_id for s in hyp_strategies]
    strategy_targets = [str(s.target_type).upper() for s in hyp_strategies]
    target_to_idx = {t: i for i, t in enumerate(strategy_targets)}
    norm_id = strategy_ids[target_to_idx["NORMAL"]]
    print(f"[emb] hypothesis strategies ({len(strategy_ids)}): {list(zip(strategy_ids, strategy_targets))}", flush=True)

    graphs_list = load_eg_split(eg_path, manifest)
    graphs_by_id = {g.sample_id: g for g in graphs_list}
    records_by_id = _load_train_records(dataset)

    tr_entries = sorted(manifest.by_split("train"), key=lambda e: e.sample_id)
    val_entries = sorted(manifest.by_split("val"), key=lambda e: e.sample_id)

    # Hard split discipline assertions (zero D_test access; prototypes/kNN use D_tr only)
    assert_no_val([graphs_by_id[e.sample_id] for e in tr_entries], context=f"{dataset}:emb_tr")
    assert_no_test([graphs_by_id[e.sample_id] for e in tr_entries], context=f"{dataset}:emb_tr")
    assert_no_test([graphs_by_id[e.sample_id] for e in val_entries], context=f"{dataset}:emb_val")

    tr_ids = [e.sample_id for e in tr_entries]
    val_ids = [e.sample_id for e in val_entries]
    tr_folds = np.asarray([int(manifest.crossfit_fold_of(sid)) for sid in tr_ids], dtype=np.int64)
    if np.any(tr_folds < 0):
        raise SystemExit(f"[emb] unexpected crossfit_fold < 0 in {dataset} D_tr")

    tr_gt_anom = [bool(e.label_has_anomaly) for e in tr_entries]
    tr_gt_type = [str(e.anomaly_type).upper() if e.label_has_anomaly else None for e in tr_entries]
    tr_dates = [str(e.date) for e in tr_entries]
    tr_y = np.asarray(
        [target_to_idx[t if a else "NORMAL"] for a, t in zip(tr_gt_anom, tr_gt_type)],
        dtype=np.int64,
    )

    val_gt_anom = [bool(e.label_has_anomaly) for e in val_entries]
    val_gt_type = [str(e.anomaly_type).upper() if e.label_has_anomaly else None for e in val_entries]
    val_dates = [str(e.date) for e in val_entries]

    print(
        f"[emb] splits: D_tr={len(tr_ids)} (folds={dict(Counter(int(x) for x in tr_folds))}), "
        f"D_val={len(val_ids)}, w_test={manifest.normal_weight:.4f}",
        flush=True,
    )

    # Render unsupervised queries & strategy documents
    k1_specs = _k1_specs_by_name(dataset)
    docs_raw = [render_strategy_doc(s, enriched=False) for s in hyp_strategies]
    docs_enr = [render_strategy_doc(s, enriched=True, k1_specs=k1_specs) for s in hyp_strategies]

    tr_q_raw = [render_query_raw(graphs_by_id[sid], eg_config) for sid in tr_ids]
    val_q_raw = [render_query_raw(graphs_by_id[sid], eg_config) for sid in val_ids]
    tr_q_verb = [render_query_verbalized(graphs_by_id[sid], dataset) for sid in tr_ids]
    val_q_verb = [render_query_verbalized(graphs_by_id[sid], dataset) for sid in val_ids]
    tr_q_evid = [render_query_evidence(records_by_id[sid]) for sid in tr_ids]
    val_q_evid = [render_query_evidence(records_by_id[sid]) for sid in val_ids]

    leakage_checks = {
        "tr_q_raw": assert_queries_clean(tr_q_raw, f"{dataset}/tr_q_raw"),
        "val_q_raw": assert_queries_clean(val_q_raw, f"{dataset}/val_q_raw"),
        "tr_q_verb": assert_queries_clean(tr_q_verb, f"{dataset}/tr_q_verb"),
        "val_q_verb": assert_queries_clean(val_q_verb, f"{dataset}/val_q_verb"),
        "tr_q_evid": assert_queries_clean(tr_q_evid, f"{dataset}/tr_q_evid"),
        "val_q_evid": assert_queries_clean(val_q_evid, f"{dataset}/val_q_evid"),
    }
    print("[emb] leakage checks: 0 forbidden tokens, 0 calendar dates across all splits", flush=True)

    # Lazy single GPU embedder load (only instantiated if any cache is missing)
    embedder_holder: List[Qwen3Embedder] = []

    def get_embedder() -> Qwen3Embedder:
        if not embedder_holder:
            print(f"[emb] loading frozen {model_path} on {device} ...", flush=True)
            embedder_holder.append(Qwen3Embedder(model_path, device=device))
        return embedder_holder[0]

    ds_dir = out_dir / dataset
    try:
        emb_docs_raw = _load_or_encode(
            ds_dir / "emb_docs_raw.npz", strategy_ids, docs_raw, get_embedder, 16, 1024, f"{dataset}:docs_raw", force_encode
        )
        emb_docs_enr = _load_or_encode(
            ds_dir / "emb_docs_enr.npz", strategy_ids, docs_enr, get_embedder, 16, 1024, f"{dataset}:docs_enr", force_encode
        )
        emb_tr_raw = _load_or_encode(
            ds_dir / "emb_tr_q_raw.npz", tr_ids, [format_query(t) for t in tr_q_raw], get_embedder, 32, 1024, f"{dataset}:tr_q_raw", force_encode
        )
        emb_val_raw = _load_or_encode(
            ds_dir / "emb_val_q_raw.npz", val_ids, [format_query(t) for t in val_q_raw], get_embedder, 32, 1024, f"{dataset}:val_q_raw", force_encode
        )
        emb_tr_verb = _load_or_encode(
            ds_dir / "emb_tr_q_verb.npz", tr_ids, [format_query(t) for t in tr_q_verb], get_embedder, 32, 1024, f"{dataset}:tr_q_verb", force_encode
        )
        emb_val_verb = _load_or_encode(
            ds_dir / "emb_val_q_verb.npz", val_ids, [format_query(t) for t in val_q_verb], get_embedder, 32, 1024, f"{dataset}:val_q_verb", force_encode
        )
        emb_tr_evid = _load_or_encode(
            ds_dir / "emb_tr_q_evid.npz", tr_ids, [format_query(t) for t in tr_q_evid], get_embedder, 8, 4096, f"{dataset}:tr_q_evid", force_encode
        )
        emb_val_evid = _load_or_encode(
            ds_dir / "emb_val_q_evid.npz", val_ids, [format_query(t) for t in val_q_evid], get_embedder, 8, 4096, f"{dataset}:val_q_evid", force_encode
        )
    finally:
        if embedder_holder:
            embedder_holder[0].close()

    num_classes = len(strategy_ids)
    methods: Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = {}

    # E0 / E0b / E1 / E2 zero-shot
    methods["E0-ZS-Raw"] = (
        cosine_zero_shot(emb_tr_raw, emb_docs_raw),
        cosine_zero_shot(emb_val_raw, emb_docs_raw),
        None,
        None,
    )
    methods["E0b-ZS-RawEnr"] = (
        cosine_zero_shot(emb_tr_raw, emb_docs_enr),
        cosine_zero_shot(emb_val_raw, emb_docs_enr),
        None,
        None,
    )
    methods["E1-ZS-Verb"] = (
        cosine_zero_shot(emb_tr_verb, emb_docs_enr),
        cosine_zero_shot(emb_val_verb, emb_docs_enr),
        None,
        None,
    )
    methods["E2-ZS-Evid"] = (
        cosine_zero_shot(emb_tr_evid, emb_docs_enr),
        cosine_zero_shot(emb_val_evid, emb_docs_enr),
        None,
        None,
    )

    # E3 prototypes
    for tag, q_tr, q_val in (
        ("E3-Proto-Raw", emb_tr_raw, emb_val_raw),
        ("E3-Proto-Verb", emb_tr_verb, emb_val_verb),
        ("E3-Proto-Evid", emb_tr_evid, emb_val_evid),
    ):
        oof_s, val_s = compute_prototypes(q_tr, tr_y, tr_folds, q_val, num_classes)
        methods[tag] = (oof_s, val_s, None, None)

    # E4 kNN (raw and class-balanced priors)
    for q_tag, q_tr, q_val in (
        ("Raw", emb_tr_raw, emb_val_raw),
        ("Verb", emb_tr_verb, emb_val_verb),
        ("Evid", emb_tr_evid, emb_val_evid),
    ):
        for k in knn_ks:
            for bal in (False, True):
                mode = "bal" if bal else "raw"
                name = f"E4-kNN-{q_tag}-k{k}-{mode}"
                oof_s, val_s = compute_knn_votes(q_tr, tr_y, tr_folds, q_val, num_classes, k=k, balanced=bal)
                methods[name] = (oof_s, val_s, None, None)

    # Reference trained router ceiling
    r_oof, r_oof_g, r_val, r_val_g = eval_router_reference(
        run_dir, graphs_by_id, tr_ids, tr_folds.tolist(), val_ids, strategy_ids
    )
    if r_oof is not None and r_val is not None:
        methods["REF-Router-Argmax"] = (r_oof, r_val, None, None)
        methods["REF-Router+Guard"] = (r_oof, r_val, r_oof_g, r_val_g)

    results: Dict[str, Any] = {}
    rankings_dir = ds_dir / "rankings"
    for name, (oof_s, val_s, oof_g, val_g) in methods.items():
        m_tr = evaluate_affinities(
            oof_s,
            tr_gt_anom,
            tr_gt_type,
            tr_ids,
            tr_dates,
            strategy_ids,
            strategy_targets,
            dataset,
            manifest.normal_weight,
            guard_mask=oof_g,
        )
        m_val = evaluate_affinities(
            val_s,
            val_gt_anom,
            val_gt_type,
            val_ids,
            val_dates,
            strategy_ids,
            strategy_targets,
            dataset,
            manifest.normal_weight,
            guard_mask=val_g,
        )
        results[name] = {"tr_oof": m_tr, "val": m_val}
        if not name.startswith("REF-"):
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
            _export_rankings(rankings_dir / f"{safe}_tr_oof.json", tr_ids, oof_s, strategy_ids, norm_id)
            _export_rankings(rankings_dir / f"{safe}_val.json", val_ids, val_s, strategy_ids, norm_id)

    # Persist one sample query of each renderer for inspection
    samples_payload = {
        "q_raw_first_anom": next(
            (q for q, a in zip(val_q_raw, val_gt_anom) if a), val_q_raw[0] if val_q_raw else ""
        ),
        "q_verb_first_anom": next(
            (q for q, a in zip(val_q_verb, val_gt_anom) if a), val_q_verb[0] if val_q_verb else ""
        ),
        "q_verb_first_norm": next(
            (q for q, a in zip(val_q_verb, val_gt_anom) if not a), ""
        ),
        "doc_enr_normal": docs_enr[target_to_idx["NORMAL"]],
    }
    (ds_dir / "sample_queries.json").write_text(
        json.dumps(samples_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "model_path": model_path,
        "n_train": len(tr_ids),
        "n_val": len(val_ids),
        "n_test_touched": 0,
        "w_test": round(float(manifest.normal_weight), 6),
        "strategy_ids": strategy_ids,
        "strategy_targets": strategy_targets,
        "leakage_checks": leakage_checks,
        "methods": results,
    }


def _fmt_pp(val: float) -> str:
    return f"{val * 100:.2f}"


def render_markdown_report(all_reports: Mapping[str, Any]) -> str:
    lines: List[str] = [
        "# Phase 0 冻结 Embedding 选策略离线基准报告（零训练，零 D_test）",
        "",
        "模型：`LLMs/Qwen3-Embedding-8B`（权重完全冻结，零梯度训练）。所有 Query 均已剥离 `p1-router`、`P1 Verification Card`（`DIS_*` 规则）与日历日期。",
        "",
    ]
    for dataset, rep in all_reports.items():
        lines.append(
            f"## {dataset}（`D_tr={rep['n_train']}` 2-fold crossfit OOF / `D_val={rep['n_val']}`，`w_test={rep['w_test']}`，`n_test_touched=0`）"
        )
        lines.append("")
        for split_key, split_title in (("val", "D_val（主评测）"), ("tr_oof", "D_tr 2-fold OOF")):
            lines.append(f"### {split_title}")
            lines.append("")
            lines.append(
                "| 方法 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_mf1` | Top-1(all) | Top-1(anom) | R@2(anom) | **R@2+N(anom)** | avgK | 逐类 Top-1 Recall |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
            for name, entry in rep["methods"].items():
                m = entry[split_key]
                qw = m["quad_weighted"]
                pc = " ".join(
                    f"{k}:{v * 100:.0f}%"
                    for k, v in m["per_class_top1_recall"].items()
                )
                lines.append(
                    f"| `{name}` | {_fmt_pp(qw['ad_f1'])} | {_fmt_pp(qw['ad_acc'])} | "
                    f"{_fmt_pp(qw['ati_acc'])} | {_fmt_pp(qw['ati_macro_f1'])} | "
                    f"{m['top1_acc_all'] * 100:.1f}% | {m['top1_acc_anom'] * 100:.1f}% | "
                    f"{m['recall_at_2_anom'] * 100:.1f}% | **{m['recall_at_2_plus_norm_anom'] * 100:.1f}%** | "
                    f"{m['avg_cand_k_top2_norm']:.2f} | {pc} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def _parse_dataset_arg(items: Sequence[str]) -> List[Tuple[str, pathlib.Path]]:
    parsed: List[Tuple[str, pathlib.Path]] = []
    for item in items:
        if ":" not in item:
            raise SystemExit(
                f"[emb] invalid --datasets entry {item!r}; expected <dataset>:<run_dir>"
            )
        ds, path_s = item.split(":", 1)
        parsed.append((ds.strip(), pathlib.Path(path_s.strip())))
    return parsed


def _parse_knn_method(method: str) -> Tuple[str, int, bool]:
    """Parse ``E4-kNN-<Raw|Verb|Evid>-k<N>-<raw|bal>`` into ``(q_tag, k, balanced)``."""
    match = re.fullmatch(r"E4-kNN-(Raw|Verb|Evid)-k(\d+)-(raw|bal)", str(method or "").strip())
    if not match:
        raise SystemExit(
            f"[emb] unsupported --method {method!r} for --export-test-routes; "
            "expected E4-kNN-<Raw|Verb|Evid>-k<N>-<raw|bal>"
        )
    return match.group(1), int(match.group(2)), match.group(3) == "bal"


def export_test_routes(
    dataset: str,
    run_dir: pathlib.Path,
    model_path: str,
    out_dir: pathlib.Path,
    device: str,
    method: str = "E4-kNN-Raw-k5-bal",
    force_encode: bool = False,
) -> Dict[str, Any]:
    """Export frozen-embedding kNN test routes using D_tr as the read-only memory bank."""
    from dataclasses import replace

    from knowledge.eg_lite import (
        EvidenceGraph,
        assert_no_test,
        assert_no_val,
        eg_config_from_profile,
        load_eg_split,
    )
    from library.enforce import final_test_flag
    from library.profile import load_profile
    from library.split import SplitManifest
    from library.strategy import Library

    if not final_test_flag():
        raise PermissionError(
            "exporting D_test embedding routes requires FINAL_TEST=1"
        )

    q_tag, k, balanced = _parse_knn_method(method)
    if q_tag != "Raw":
        raise SystemExit(
            f"[emb] --export-test-routes currently supports q_tag='Raw', got {q_tag!r}"
        )

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    profile = load_profile("2gpu")
    eg_config = eg_config_from_profile(profile, run_dir, dataset=dataset)
    if getattr(eg_config, "digest_version", "") != "digest-p1":
        eg_config = replace(eg_config, digest_version="digest-p1")

    library = Library.load(run_dir / "library_it0.json")
    hyp_strategies = [s for s in library.strategies if getattr(s, "target_type", None)]
    strategy_ids = [s.strategy_id for s in hyp_strategies]
    strategy_targets = [str(s.target_type).upper() for s in hyp_strategies]
    target_to_idx = {t: i for i, t in enumerate(strategy_targets)}
    norm_id = strategy_ids[target_to_idx["NORMAL"]]
    num_classes = len(strategy_ids)

    # Read-only D_tr memory bank with strict split guards
    tr_graphs = load_eg_split(run_dir / "eg.jsonl", manifest)
    tr_graphs_by_id = {g.sample_id: g for g in tr_graphs}
    tr_entries = sorted(manifest.by_split("train"), key=lambda e: e.sample_id)
    assert_no_val([tr_graphs_by_id[e.sample_id] for e in tr_entries], context=f"{dataset}:emb_test_mem")
    assert_no_test([tr_graphs_by_id[e.sample_id] for e in tr_entries], context=f"{dataset}:emb_test_mem")

    tr_ids = [e.sample_id for e in tr_entries]
    tr_y = np.asarray(
        [
            target_to_idx[str(e.anomaly_type).upper() if e.label_has_anomaly else "NORMAL"]
            for e in tr_entries
        ],
        dtype=np.int64,
    )

    # Load D_test EG cache
    eg_test_path = run_dir / "eg_test.jsonl"
    if not eg_test_path.exists():
        raise SystemExit(
            f"[emb] missing {eg_test_path}; build test EG cache before --export-test-routes"
        )
    test_graphs_by_id: Dict[str, Any] = {}
    for line in eg_test_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            g = EvidenceGraph.from_dict(json.loads(line))
            test_graphs_by_id[g.sample_id] = g

    test_entries = sorted(manifest.by_split("test"), key=lambda e: e.sample_id)
    test_ids = [e.sample_id for e in test_entries]
    missing_ids = [sid for sid in test_ids if sid not in test_graphs_by_id]
    if missing_ids:
        raise SystemExit(f"[emb] {len(missing_ids)} test sample_ids missing from {eg_test_path}")

    test_gt_anom = [bool(e.label_has_anomaly) for e in test_entries]
    test_gt_type = [str(e.anomaly_type).upper() if e.label_has_anomaly else None for e in test_entries]
    test_dates = [str(e.date) for e in test_entries]

    test_q_raw = [render_query_raw(test_graphs_by_id[sid], eg_config) for sid in test_ids]
    leak_info = assert_queries_clean(test_q_raw, f"{dataset}/test_q_raw")
    print(f"[emb] {dataset} test_q_raw leakage check: ALL ZERO ({leak_info})", flush=True)

    embedder_holder: List[Qwen3Embedder] = []

    def get_embedder() -> Qwen3Embedder:
        if not embedder_holder:
            print(f"[emb] loading frozen {model_path} on {device} ...", flush=True)
            embedder_holder.append(Qwen3Embedder(model_path, device=device))
        return embedder_holder[0]

    ds_dir = out_dir / dataset
    try:
        tr_cache = ds_dir / "emb_tr_q_raw.npz"
        if not tr_cache.exists():
            tr_q_raw = [render_query_raw(tr_graphs_by_id[sid], eg_config) for sid in tr_ids]
            assert_queries_clean(tr_q_raw, f"{dataset}/tr_q_raw")
            emb_tr = _load_or_encode(
                tr_cache, tr_ids, [format_query(t) for t in tr_q_raw], get_embedder, 32, 1024, f"{dataset}:tr_q_raw", force_encode
            )
        else:
            emb_tr = _load_or_encode(
                tr_cache, tr_ids, [], get_embedder, 32, 1024, f"{dataset}:tr_q_raw", False
            )
        emb_test = _load_or_encode(
            ds_dir / "emb_test_q_raw.npz",
            test_ids,
            [format_query(t) for t in test_q_raw],
            get_embedder,
            32,
            1024,
            f"{dataset}:test_q_raw",
            force_encode,
        )
    finally:
        if embedder_holder:
            embedder_holder[0].close()

    q_tr_n = _row_normalize(emb_tr)
    q_test_n = _row_normalize(emb_test)
    sim_mat = q_test_n @ q_tr_n.T
    eff_k = min(int(k), sim_mat.shape[1])
    top_idx = np.argpartition(-sim_mat, eff_k - 1, axis=1)[:, :eff_k]
    top_sim = np.take_along_axis(sim_mat, top_idx, axis=1)
    top_lbl = tr_y[top_idx]
    weights = np.clip(top_sim, 0.0, None)
    if balanced:
        counts = np.bincount(tr_y, minlength=num_classes).astype(np.float32)
        inv_freq = np.where(counts > 0, 1.0 / counts, 0.0)
        weights = weights * inv_freq[top_lbl]
    votes = np.zeros((sim_mat.shape[0], num_classes), dtype=np.float32)
    rows_idx = np.arange(sim_mat.shape[0])[:, None]
    np.add.at(votes, (rows_idx, top_lbl), weights)
    row_sum = np.maximum(votes.sum(axis=1, keepdims=True), 1e-12)
    affinities = votes / row_sum

    safe_method = re.sub(r"[^A-Za-z0-9_.-]+", "_", method)
    route_out = ds_dir / "rankings" / f"{safe_method}_test.json"
    _export_rankings(route_out, test_ids, affinities, strategy_ids, norm_id)
    metrics_test = evaluate_affinities(
        affinities,
        test_gt_anom,
        test_gt_type,
        test_ids,
        test_dates,
        strategy_ids,
        strategy_targets,
        dataset,
        manifest.normal_weight,
    )
    payload = {
        "dataset": dataset,
        "method": method,
        "route_file": str(route_out),
        "n_mem_d_tr": len(tr_ids),
        "n_test": len(test_ids),
        "leakage_checks": leak_info,
        "test": metrics_test,
    }
    base_out = ds_dir / "test_emb_baseline.json"
    base_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    qw = metrics_test["quad_weighted"]
    print(
        f"[emb] exported {route_out} and {base_out}\n"
        f"[emb] {dataset} D_test standalone {method}: "
        f"ad_f1={qw['ad_f1']*100:.2f} ad_acc={qw['ad_acc']*100:.2f} "
        f"ati_acc={qw['ati_acc']*100:.2f} ati_mf1={qw['ati_macro_f1']*100:.2f} "
        f"R@2+N(anom)={metrics_test['recall_at_2_plus_norm_anom']*100:.1f}% "
        f"avgK={metrics_test['avg_cand_k_top2_norm']:.2f}",
        flush=True,
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="list of <dataset>:<run_dir> pairs",
    )
    parser.add_argument(
        "--model-path",
        default="LLMs/Qwen3-Embedding-8B",
        help="local frozen embedding model path",
    )
    parser.add_argument(
        "--out-dir",
        default="results/lib/emb_phase0",
        help="output directory for cached embeddings, rankings, and report",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--knn-ks",
        nargs="+",
        type=int,
        default=list(DEFAULT_KNN_KS),
    )
    parser.add_argument("--force-encode", action="store_true")
    parser.add_argument(
        "--export-test-routes",
        action="store_true",
        help="export D_test kNN routes using D_tr memory bank (requires FINAL_TEST=1)",
    )
    parser.add_argument(
        "--method",
        default="E4-kNN-Raw-k5-bal",
        help="kNN method tag for --export-test-routes",
    )
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = _parse_dataset_arg(args.datasets)

    if args.export_test_routes:
        for dataset, run_dir in pairs:
            export_test_routes(
                dataset=dataset,
                run_dir=run_dir,
                model_path=args.model_path,
                out_dir=out_dir,
                device=args.device,
                method=args.method,
                force_encode=args.force_encode,
            )
        return 0

    all_reports: Dict[str, Any] = {}
    for dataset, run_dir in pairs:
        all_reports[dataset] = run_dataset(
            dataset=dataset,
            run_dir=run_dir,
            model_path=args.model_path,
            out_dir=out_dir,
            device=args.device,
            knn_ks=args.knn_ks,
            force_encode=args.force_encode,
        )

    report_json = out_dir / "phase0_report.json"
    report_md = out_dir / "phase0_report.md"
    report_json.write_text(
        json.dumps(all_reports, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_text = render_markdown_report(all_reports)
    report_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print(f"[emb] wrote {report_json} and {report_md}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
