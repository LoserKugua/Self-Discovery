"""Batched training, cross-system transfer, ensemble prediction, and Eadro-style detector routines."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from baselines.diagfusion.graph import FeatureScaler, N_RELATIONS, WindowGraph
from baselines.diagfusion.model import DiagFusionConfig, DiagFusionNet
from library.type_head import ticket_weights


def _pack_graphs(
    graphs: Sequence[WindowGraph],
    scaler: FeatureScaler,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Pack variable-size graphs into padded dense tensors on ``device`` once."""
    b = len(graphs)
    n_max = max(len(g.nodes) for g in graphs)
    arr0 = scaler.transform_arrays(graphs[0])
    xm = np.zeros((b, n_max, arr0["x_metric"].shape[1]), dtype=np.float32)
    xt = np.zeros((b, n_max, arr0["x_trace"].shape[1]), dtype=np.float32)
    xl = np.zeros((b, n_max, arr0["x_log"].shape[1]), dtype=np.float32)
    xc = np.zeros((b, n_max, arr0["x_ctx"].shape[1]), dtype=np.float32)
    gp = np.zeros((b, arr0["global_phys"].shape[0]), dtype=np.float32)
    adj = np.zeros((b, N_RELATIONS, n_max, n_max), dtype=np.float32)
    host_mask = np.zeros((b, n_max), dtype=bool)
    node_mask = np.zeros((b, n_max), dtype=bool)
    gold_mask = np.zeros((b, n_max), dtype=np.float32)
    for i, g in enumerate(graphs):
        arr = arr0 if i == 0 else scaler.transform_arrays(g)
        n = len(g.nodes)
        xm[i, :n] = arr["x_metric"]
        xt[i, :n] = arr["x_trace"]
        xl[i, :n] = arr["x_log"]
        xc[i, :n] = arr["x_ctx"]
        gp[i] = arr["global_phys"]
        adj[i, :, :n, :n] = g.adj
        host_mask[i, :n] = g.x_ctx[:, 0] > 0.5
        node_mask[i, :n] = True
        gold_mask[i, :n] = g.gold_mask
    return {
        "x_metric": torch.from_numpy(xm).to(device),
        "x_trace": torch.from_numpy(xt).to(device),
        "x_log": torch.from_numpy(xl).to(device),
        "x_ctx": torch.from_numpy(xc).to(device),
        "global_phys": torch.from_numpy(gp).to(device),
        "adj": torch.from_numpy(adj).to(device),
        "host_mask": torch.from_numpy(host_mask).to(device),
        "node_mask": torch.from_numpy(node_mask).to(device),
        "gold_mask": torch.from_numpy(gold_mask).to(device),
    }


def _slice_pack(packed: Mapping[str, torch.Tensor], idx: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    return (
        packed["x_metric"][idx],
        packed["x_trace"][idx],
        packed["x_log"][idx],
        packed["x_ctx"][idx],
        packed["global_phys"][idx],
        packed["adj"][idx],
        packed["host_mask"][idx],
        packed["node_mask"][idx],
    )


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single(
    train_graphs: Sequence[WindowGraph],
    packed: Mapping[str, torch.Tensor],
    y_type_all: torch.Tensor,
    w_all: torch.Tensor,
    kinds: Sequence[str],
    cfg: DiagFusionConfig,
    *,
    device: torch.device,
    pretrained_backbone: Optional[Mapping[str, torch.Tensor]] = None,
    seed: int = 0,
) -> DiagFusionNet:
    _seed_all(seed)
    model = DiagFusionNet(len(kinds), cfg).to(device)
    if pretrained_backbone is not None:
        model.load_state_dict(pretrained_backbone, strict=False)
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("type_head.")]
        head_params = [p for n, p in model.named_parameters() if n.startswith("type_head.")]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": cfg.lr * cfg.ft_backbone_lr_mult},
            {"params": head_params, "lr": cfg.lr},
        ], weight_decay=cfg.weight_decay)
        n_epochs = cfg.ft_epochs
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        n_epochs = cfg.epochs

    n = len(train_graphs)
    batch_size = min(max(32, n // 4), 128)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
    gold_all = packed["gold_mask"]
    has_gold_all = gold_all.sum(dim=1) > 0
    gen = torch.Generator(device="cpu").manual_seed(seed)

    model.train()
    for _ in range(n_epochs):
        perm = torch.randperm(n, generator=gen).to(device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            loc_logits, type_logits, _ = model.forward_batch(*_slice_pack(packed, idx))
            w = w_all[idx]
            g_mask = gold_all[idx]
            has_g = has_gold_all[idx]
            y_t = y_type_all[idx]
            has_t = y_t >= 0

            g_loss = torch.zeros(len(idx), device=device)
            if bool(has_g.any()):
                probs = F.softmax(loc_logits, dim=-1)
                hit_prob = (probs * g_mask).sum(dim=-1).clamp(min=1e-7)
                loc_l = -torch.log(hit_prob)
                g_loss = g_loss + cfg.loc_loss_w * torch.where(has_g, loc_l, torch.zeros_like(loc_l))
            if bool(has_t.any()):
                y_safe = torch.where(has_t, y_t, torch.zeros_like(y_t))
                ce_l = F.cross_entropy(type_logits, y_safe, reduction="none")
                g_loss = g_loss + cfg.type_loss_w * torch.where(has_t, ce_l, torch.zeros_like(ce_l))

            loss = (w * g_loss).sum() / w.sum().clamp(min=1e-9)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
    model.eval()
    return model


def train_diagfusion_ensemble(
    train_graphs: Sequence[WindowGraph],
    kinds: Sequence[str],
    cfg: DiagFusionConfig,
    *,
    device: torch.device,
    pretrained_bundle: Optional[Tuple[List[Dict[str, torch.Tensor]], FeatureScaler]] = None,
    base_seed: int = 0,
) -> Tuple[List[DiagFusionNet], FeatureScaler]:
    """Train an ensemble of ``cfg.ensemble_seeds`` models from scratch or pretrained states."""
    if pretrained_bundle is not None:
        states, scaler = pretrained_bundle
    else:
        states = None
        scaler = FeatureScaler().fit(train_graphs)

    packed = _pack_graphs(train_graphs, scaler, device)
    kind_to_idx = {k: i for i, k in enumerate(kinds)}
    y_type_all = torch.tensor([kind_to_idx.get(g.true_type, -1) for g in train_graphs],
                              device=device, dtype=torch.long)
    raw_w = ticket_weights([g.true_type for g in train_graphs], [g.injection for g in train_graphs])
    mean_w = float(np.mean(raw_w)) if raw_w else 1.0
    w_all = torch.tensor([float(w / max(mean_w, 1e-9)) for w in raw_w],
                         device=device, dtype=torch.float32)

    models = [
        _train_single(
            train_graphs, packed, y_type_all, w_all, kinds, cfg,
            device=device,
            pretrained_backbone=(states[i % len(states)] if states is not None else None),
            seed=base_seed + i * 17,
        )
        for i in range(cfg.ensemble_seeds)
    ]
    return models, scaler


@torch.no_grad()
def predict_graphs(
    models: Sequence[DiagFusionNet],
    scaler: FeatureScaler,
    graphs: Sequence[WindowGraph],
    kinds: Sequence[str],
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Dict[str, Any]]:
    """Average ensemble softmax probabilities for component ranking and fault-type classification."""
    for m in models:
        m.eval()
    n_models = float(len(models))
    out: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(graphs), batch_size):
        chunk = graphs[start : start + batch_size]
        packed = _pack_graphs(chunk, scaler, device)
        idx = torch.arange(len(chunk), device=device)
        loc_acc = np.zeros((len(chunk), packed["x_metric"].shape[1]), dtype=np.float64)
        type_acc = np.zeros((len(chunk), len(kinds)), dtype=np.float64)
        for m in models:
            loc_logits, type_logits, _ = m.forward_batch(*_slice_pack(packed, idx))
            loc_acc += F.softmax(loc_logits, dim=-1).cpu().numpy()
            type_acc += F.softmax(type_logits, dim=-1).cpu().numpy()
        loc_acc /= n_models
        type_acc /= n_models
        for bi, g in enumerate(chunk):
            n = len(g.nodes)
            probs = loc_acc[bi, :n]
            order = sorted(range(n), key=lambda i: (-float(probs[i]), g.nodes[i]))
            ranked = [g.nodes[i] for i in order]
            best_t_idx = int(np.argmax(type_acc[bi]))
            out[g.sample_id] = {
                "entities": ranked[:3],
                "type": kinds[best_t_idx],
                "node_probs": {g.nodes[i]: round(float(probs[i]), 5) for i in order[:5]},
                "type_probs": {kinds[i]: round(float(type_acc[bi, i]), 5) for i in range(len(kinds))},
            }
    return out


def train_native_detector(
    normal_graphs: Sequence[WindowGraph],
    ticket_graphs: Sequence[WindowGraph],
    cfg: DiagFusionConfig,
    *,
    device: torch.device,
    pretrained_bundle: Optional[Tuple[List[Dict[str, torch.Tensor]], FeatureScaler]] = None,
    seed: int = 0,
    normal_quantile: float = 0.96,
) -> Tuple[DiagFusionNet, FeatureScaler, float]:
    """Train an Eadro-style binary anomaly detection head strictly on ``D_tr`` normals + tickets."""
    _seed_all(seed)
    all_train = list(normal_graphs) + list(ticket_graphs)
    if pretrained_bundle is not None:
        states, scaler = pretrained_bundle
        model = DiagFusionNet(1, cfg).to(device)
        model.load_state_dict(states[0], strict=False)
        backbone_params = [p for n, p in model.named_parameters() if not n.startswith("det_head.")]
        head_params = [p for n, p in model.named_parameters() if n.startswith("det_head.")]
        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": cfg.det_lr * 0.25},
            {"params": head_params, "lr": cfg.det_lr},
        ], weight_decay=cfg.weight_decay)
    else:
        scaler = FeatureScaler().fit(all_train)
        model = DiagFusionNet(1, cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.det_lr, weight_decay=cfg.weight_decay)

    pos_w = min(max(float(len(normal_graphs)) / max(float(len(ticket_graphs)), 1.0), 1.0), 20.0)
    packed = _pack_graphs(all_train, scaler, device)
    n_norm = len(normal_graphs)
    n_tot = len(all_train)
    y_all = torch.cat([
        torch.zeros(n_norm, device=device, dtype=torch.float32),
        torch.ones(n_tot - n_norm, device=device, dtype=torch.float32),
    ])
    w_all = torch.cat([
        torch.ones(n_norm, device=device, dtype=torch.float32),
        torch.full((n_tot - n_norm,), pos_w, device=device, dtype=torch.float32),
    ])

    batch_size = 128
    gen = torch.Generator(device="cpu").manual_seed(seed)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.det_epochs, 1))
    model.train()
    for _ in range(cfg.det_epochs):
        perm = torch.randperm(n_tot, generator=gen).to(device)
        for start in range(0, n_tot, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            _, _, det_logit = model.forward_batch(*_slice_pack(packed, idx))
            bce = F.binary_cross_entropy_with_logits(det_logit, y_all[idx], reduction="none")
            loss = (w_all[idx] * bce).sum() / w_all[idx].sum().clamp(min=1e-9)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        norm_probs: List[float] = []
        for start in range(0, n_norm, 256):
            idx = torch.arange(start, min(start + 256, n_norm), device=device)
            _, _, det_logit = model.forward_batch(*_slice_pack(packed, idx))
            norm_probs.extend(torch.sigmoid(det_logit).cpu().tolist())
    thr = float(np.quantile(norm_probs, normal_quantile))
    return model, scaler, thr


@torch.no_grad()
def predict_detector_probs(
    model: DiagFusionNet,
    scaler: FeatureScaler,
    graphs: Sequence[WindowGraph],
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Return ``{sample_id: anomaly_probability}`` from the native detection head."""
    model.eval()
    out: Dict[str, float] = {}
    for start in range(0, len(graphs), batch_size):
        chunk = graphs[start : start + batch_size]
        packed = _pack_graphs(chunk, scaler, device)
        idx = torch.arange(len(chunk), device=device)
        _, _, det_logit = model.forward_batch(*_slice_pack(packed, idx))
        probs = torch.sigmoid(det_logit).cpu().tolist()
        for g, p in zip(chunk, probs):
            out[g.sample_id] = float(p)
    return out
