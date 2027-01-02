"""Component-count-agnostic Relational GAT for Baseline 2 (DiagFusion / Eadro)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.diagfusion.graph import (
    CTX_DIM,
    GLOBAL_DIM,
    LOG_DIM,
    METRIC_DIM,
    N_RELATIONS,
    TRACE_DIM,
)


@dataclass(frozen=True)
class DiagFusionConfig:
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 2e-3
    weight_decay: float = 1e-3
    epochs: int = 60
    ft_epochs: int = 60
    ft_backbone_lr_mult: float = 0.3
    loc_loss_w: float = 1.0
    type_loss_w: float = 1.0
    ensemble_seeds: int = 3
    det_epochs: int = 25
    det_lr: float = 1e-3


class RelationalGATLayer(nn.Module):
    """Dense multi-relation graph attention layer (zero PyG dependency)."""

    def __init__(self, d_hid: int, n_rels: int = N_RELATIONS, dropout: float = 0.2) -> None:
        super().__init__()
        self.n_rels = n_rels
        self.rel_proj = nn.ModuleList([nn.Linear(d_hid, d_hid, bias=False) for _ in range(n_rels)])
        self.attn_src = nn.ParameterList([nn.Parameter(torch.empty(d_hid)) for _ in range(n_rels)])
        self.attn_dst = nn.ParameterList([nn.Parameter(torch.empty(d_hid)) for _ in range(n_rels)])
        self.rel_gate = nn.Parameter(torch.ones(n_rels) / n_rels)
        self.norm1 = nn.LayerNorm(d_hid)
        self.norm2 = nn.LayerNorm(d_hid)
        self.ffn = nn.Sequential(
            nn.Linear(d_hid, d_hid * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid * 2, d_hid),
        )
        self.drop = nn.Dropout(dropout)
        for p in self.attn_src:
            nn.init.normal_(p, std=0.05)
        for p in self.attn_dst:
            nn.init.normal_(p, std=0.05)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """``h``: ``(N, D)`` or ``(B, N, D)``; ``adj``: ``(R, N, N)`` or ``(B, R, N, N)``."""
        if h.dim() == 2:
            return self.forward(h.unsqueeze(0), adj.unsqueeze(0)).squeeze(0)
        # h: (B, N, D), adj: (B, R, N, N)
        rel_weights = F.softmax(self.rel_gate, dim=0)
        agg = torch.zeros_like(h)
        for r in range(self.n_rels):
            mask = adj[:, r] > 0  # (B, N, N)
            if not bool(mask.any()):
                continue
            z = self.rel_proj[r](h)  # (B, N, D)
            e_src = (z * self.attn_src[r]).sum(dim=-1, keepdim=True)  # (B, N, 1)
            e_dst = (z * self.attn_dst[r]).sum(dim=-1, keepdim=True).transpose(1, 2)  # (B, 1, N)
            attn_logits = F.leaky_relu(e_src + e_dst, negative_slope=0.2)
            attn_logits = attn_logits.masked_fill(~mask, -1e9)
            alpha = F.softmax(attn_logits, dim=-1)
            alpha = torch.where(mask, alpha, torch.zeros_like(alpha))
            msg = torch.bmm(alpha, z)
            agg = agg + rel_weights[r] * msg
        h = self.norm1(h + self.drop(agg))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h


class DiagFusionNet(nn.Module):
    """Multimodal relational-GAT joint localizer, type classifier, and Eadro-style detector."""

    def __init__(self, num_classes: int, cfg: DiagFusionConfig = DiagFusionConfig()) -> None:
        super().__init__()
        d = cfg.hidden_dim
        self.cfg = cfg
        self.num_classes = num_classes

        self.enc_metric = nn.Sequential(nn.Linear(METRIC_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.enc_trace = nn.Sequential(nn.Linear(TRACE_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.enc_log = nn.Sequential(nn.Linear(LOG_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))
        self.enc_ctx = nn.Sequential(nn.Linear(CTX_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))

        # Learned per-node modality attention gate fusing the 4 modality embeddings
        self.mod_gate = nn.Sequential(nn.Linear(d * 4, 4), nn.Softmax(dim=-1))
        self.fuse_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        self.gnn_layers = nn.ModuleList([
            RelationalGATLayer(d, n_rels=N_RELATIONS, dropout=cfg.dropout)
            for _ in range(cfg.num_layers)
        ])

        self.pool_attn = nn.Linear(d, 1)
        self.glob_proj = nn.Sequential(
            nn.Linear(GLOBAL_DIM, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.graph_fuse = nn.Sequential(
            nn.Linear(d * 5, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout)
        )

        # Transferable node-level localization head (independent of N)
        self.loc_head = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, 1),
        )
        # Task-specific fault-type classification head
        self.type_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, num_classes),
        )
        # Eadro-style binary anomaly detection head
        self.det_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d // 2, 1),
        )

    def reset_type_head(self, new_num_classes: int) -> None:
        d = self.cfg.hidden_dim
        self.num_classes = new_num_classes
        self.type_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, new_num_classes),
        )

    def encode_graph_batch(
        self,
        x_metric: torch.Tensor,
        x_trace: torch.Tensor,
        x_log: torch.Tensor,
        x_ctx: torch.Tensor,
        global_phys: torch.Tensor,
        adj: torch.Tensor,
        is_host_mask: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched encoding for padded ``(B, N, D)`` graphs with boolean ``node_mask``."""
        em = self.enc_metric(x_metric)
        et = self.enc_trace(x_trace)
        el = self.enc_log(x_log)
        ec = self.enc_ctx(x_ctx)

        cat4 = torch.cat([em, et, el, ec], dim=-1)
        mw = self.mod_gate(cat4)  # (B, N, 4)
        stacked = torch.stack([em, et, el, ec], dim=2)  # (B, N, 4, D)
        gated = (mw.unsqueeze(-1) * stacked).sum(dim=2)
        h0 = self.fuse_proj(torch.cat([gated, ec], dim=-1))

        h = h0
        for layer in self.gnn_layers:
            h = layer(h, adj)

        pa_logits = self.pool_attn(h).squeeze(-1).masked_fill(~node_mask, -1e9)
        pa = F.softmax(pa_logits, dim=-1)
        pa = torch.where(node_mask, pa, torch.zeros_like(pa))
        g_attn = (pa.unsqueeze(-1) * h).sum(dim=1)  # (B, D)

        h_masked = h.masked_fill(~node_mask.unsqueeze(-1), -1e9)
        g_max = h_masked.max(dim=1).values
        g_max = torch.where(node_mask.any(dim=1, keepdim=True), g_max, torch.zeros_like(g_max))

        host_valid = node_mask & is_host_mask
        h_host = h.masked_fill(~host_valid.unsqueeze(-1), -1e9).max(dim=1).values
        g_host = torch.where(host_valid.any(dim=1, keepdim=True), h_host, torch.zeros_like(h_host))

        svc_valid = node_mask & (~is_host_mask)
        h_svc = h.masked_fill(~svc_valid.unsqueeze(-1), -1e9).max(dim=1).values
        g_svc = torch.where(svc_valid.any(dim=1, keepdim=True), h_svc, torch.zeros_like(h_svc))

        g_phys = self.glob_proj(global_phys)
        g_repr = self.graph_fuse(torch.cat([g_attn, g_max, g_host, g_svc, g_phys], dim=-1))
        return h0, h, g_repr

    def forward_batch(
        self,
        x_metric: torch.Tensor,
        x_trace: torch.Tensor,
        x_log: torch.Tensor,
        x_ctx: torch.Tensor,
        global_phys: torch.Tensor,
        adj: torch.Tensor,
        is_host_mask: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(node_logits (B, N), type_logits (B, C), det_logit (B,))``."""
        h0, h, g_repr = self.encode_graph_batch(
            x_metric, x_trace, x_log, x_ctx, global_phys, adj, is_host_mask, node_mask
        )
        h_masked = h.masked_fill(~node_mask.unsqueeze(-1), -1e9)
        h_max = h_masked.max(dim=1, keepdim=True).values.expand_as(h)
        g_exp = g_repr.unsqueeze(1).expand_as(h)
        loc_logits = self.loc_head(torch.cat([h, h0, h - h_max, g_exp], dim=-1)).squeeze(-1)
        loc_logits = loc_logits.masked_fill(~node_mask, -1e9)
        type_logits = self.type_head(g_repr)
        det_logit = self.det_head(g_repr).squeeze(-1)
        return loc_logits, type_logits, det_logit

    def encode_graph(
        self,
        x_metric: torch.Tensor,
        x_trace: torch.Tensor,
        x_log: torch.Tensor,
        x_ctx: torch.Tensor,
        global_phys: torch.Tensor,
        adj: torch.Tensor,
        is_host_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        node_mask = torch.ones(x_metric.shape[0], dtype=torch.bool, device=x_metric.device)
        h0, h, g_repr = self.encode_graph_batch(
            x_metric.unsqueeze(0), x_trace.unsqueeze(0), x_log.unsqueeze(0), x_ctx.unsqueeze(0),
            global_phys.unsqueeze(0), adj.unsqueeze(0), is_host_mask.unsqueeze(0), node_mask.unsqueeze(0),
        )
        return h0.squeeze(0), h.squeeze(0), g_repr.squeeze(0)

    def forward(
        self,
        x_metric: torch.Tensor,
        x_trace: torch.Tensor,
        x_log: torch.Tensor,
        x_ctx: torch.Tensor,
        global_phys: torch.Tensor,
        adj: torch.Tensor,
        is_host_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(node_logits (N,), type_logits (C,), det_logit (1,))``."""
        node_mask = torch.ones(x_metric.shape[0], dtype=torch.bool, device=x_metric.device)
        loc, tp, dt = self.forward_batch(
            x_metric.unsqueeze(0), x_trace.unsqueeze(0), x_log.unsqueeze(0), x_ctx.unsqueeze(0),
            global_phys.unsqueeze(0), adj.unsqueeze(0), is_host_mask.unsqueeze(0), node_mask.unsqueeze(0),
        )
        return loc.squeeze(0), tp.squeeze(0), dt.squeeze(0)

    def backbone_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract transferable weights (everything except task-specific ``type_head``)."""
        return {
            k: v.detach().cpu().clone()
            for k, v in self.state_dict().items()
            if not k.startswith("type_head.")
        }
