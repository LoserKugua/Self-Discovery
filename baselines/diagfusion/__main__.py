"""CLI self-test for ``python -m baselines.diagfusion --selftest``."""

from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from baselines.diagfusion.graph import (
    CTX_DIM,
    GLOBAL_DIM,
    LOG_DIM,
    METRIC_DIM,
    N_RELATIONS,
    TRACE_DIM,
    WindowGraph,
)
from baselines.diagfusion.model import DiagFusionConfig
from baselines.diagfusion.trainer import (
    predict_graphs,
    train_diagfusion_ensemble,
)


def _synth_graph(
    sample_id: str,
    fault_kind: str,
    nodes: list[str],
    gold_name: str,
    rng: np.random.Generator,
) -> WindowGraph:
    n = len(nodes)
    xm = rng.normal(0.0, 0.08, size=(n, METRIC_DIM)).astype(np.float32)
    xt = rng.normal(0.0, 0.08, size=(n, TRACE_DIM)).astype(np.float32)
    xl = rng.normal(0.0, 0.08, size=(n, LOG_DIM)).astype(np.float32)
    xc = np.zeros((n, CTX_DIM), dtype=np.float32)
    gp = rng.normal(0.0, 0.08, size=(GLOBAL_DIM,)).astype(np.float32)
    adj = np.zeros((N_RELATIONS, n, n), dtype=np.float32)
    np.fill_diagonal(adj[0], 1.0)
    # Chain: nodes[0] -> nodes[1] -> nodes[2]
    adj[1, 0, 1] = 1.0
    adj[2, 1, 0] = 1.0
    adj[1, 1, 2] = 1.0
    adj[2, 2, 1] = 1.0
    # Deploy: last node is host for nodes[2]
    host_idx = n - 1
    adj[3, 2, host_idx] = 1.0
    adj[3, host_idx, 2] = 1.0
    xc[host_idx, 0] = 1.0
    xc[:, 1] = 1.0 / n

    gi = nodes.index(gold_name)
    if fault_kind == "DISK":
        xm[gi, 3] += 4.0  # z_disk
        xm[gi, 6] += 4.0  # z_any
        xm[gi, 7] = 1.0   # z_top
        xm[gi, 10] += 3.5
        gp[3] += 4.0
    elif fault_kind == "NETWORK":
        xt[gi, 0] += 4.0  # slow
        xt[gi, 1] = 1.0   # slow_top
        xt[gi, 3] = 1.0   # failed
        xt[gi, 4] = 1.0   # failed_leaf
        # Propagated caller symptoms on nodes[0]
        xt[0, 3] = 1.0
        xt[0, 8] += 1.0
        gp[8] += 4.0
    elif fault_kind == "CODE_ERROR":
        xl[gi, 0] += 4.0  # err_logs
        xl[gi, 2] = 1.0
        xl[gi, 3] += 3.0
        xl[gi, 8] += 3.0  # exception bucket
        gp[12] += 4.0

    gold_mask = np.zeros(n, dtype=np.float32)
    gold_mask[gi] = 1.0
    return WindowGraph(
        sample_id=sample_id,
        dataset="synth",
        injection=f"{fault_kind}|{gold_name}|0",
        true_type=fault_kind,
        gold=(gold_name,),
        nodes=nodes,
        x_metric=xm,
        x_trace=xt,
        x_log=xl,
        x_ctx=xc,
        global_phys=gp,
        adj=adj,
        gold_mask=gold_mask,
    )


def selftest() -> int:
    rng = np.random.default_rng(42)
    src_nodes = ["frontend", "checkoutservice", "cartservice", "node-1", "node-2"]
    src_kinds = ("CODE_ERROR", "DISK", "NETWORK")
    src_graphs = []
    for i in range(6):
        src_graphs.append(_synth_graph(f"s-d-{i}", "DISK", src_nodes, "node-2", rng))
        src_graphs.append(_synth_graph(f"s-n-{i}", "NETWORK", src_nodes, "checkoutservice", rng))
        src_graphs.append(_synth_graph(f"s-e-{i}", "CODE_ERROR", src_nodes, "cartservice", rng))

    cfg = DiagFusionConfig(hidden_dim=32, num_layers=2, dropout=0.1, epochs=35, ft_epochs=25, ensemble_seeds=2)
    device = torch.device("cpu")
    src_models, src_scaler = train_diagfusion_ensemble(src_graphs, src_kinds, cfg, device=device, base_seed=0)

    # Evaluate on held-out synthetic 5-node graphs across all 3 fault families
    test_src = [
        _synth_graph("t-d", "DISK", src_nodes, "node-2", rng),
        _synth_graph("t-n", "NETWORK", src_nodes, "checkoutservice", rng),
        _synth_graph("t-e", "CODE_ERROR", src_nodes, "cartservice", rng),
    ]
    preds_src = predict_graphs(src_models, src_scaler, test_src, src_kinds, device)
    for g in test_src:
        p = preds_src[g.sample_id]
        assert p["entities"][0] == g.gold[0], (g.sample_id, p, g.gold)
        assert p["type"] == g.true_type, (g.sample_id, p, g.true_type)

    # Transfer pretrained backbone to a DIFFERENT 7-node graph with different type count (C=2)
    tgt_nodes = ["gw", "svc-a", "svc-b", "svc-c", "svc-d", "host-1", "host-2"]
    tgt_kinds = ("DISK", "NETWORK")
    tgt_train = [
        _synth_graph("tg-d1", "DISK", tgt_nodes, "host-2", rng),
        _synth_graph("tg-d2", "DISK", tgt_nodes, "host-2", rng),
        _synth_graph("tg-n1", "NETWORK", tgt_nodes, "svc-b", rng),
        _synth_graph("tg-n2", "NETWORK", tgt_nodes, "svc-b", rng),
    ]
    states = [m.backbone_state_dict() for m in src_models]
    tgt_models, tgt_scaler = train_diagfusion_ensemble(
        tgt_train, tgt_kinds, cfg, device=device,
        pretrained_bundle=(states, src_scaler), base_seed=10,
    )
    tgt_test = [
        _synth_graph("te-d", "DISK", tgt_nodes, "host-2", rng),
        _synth_graph("te-n", "NETWORK", tgt_nodes, "svc-b", rng),
    ]
    preds_tgt = predict_graphs(tgt_models, tgt_scaler, tgt_test, tgt_kinds, device)
    for g in tgt_test:
        p = preds_tgt[g.sample_id]
        assert p["entities"][0] == g.gold[0], (g.sample_id, p, g.gold)
        assert p["type"] == g.true_type, (g.sample_id, p, g.true_type)

    print("[baselines.diagfusion] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DiagFusion baseline self-test")
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
