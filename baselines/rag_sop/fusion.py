"""Small-model reconstruction and Route 5-parity multi-view fusion for Baseline 4."""

from __future__ import annotations

import gzip
import json
import pathlib
import sys
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.eval_utils import cluster_injections, subsample_r5_votes  # noqa: E402
from library.component_ranker import (  # noqa: E402
    Baseline,
    features,
    fit as fit_ranker,
    log_softmax,
    matrix,
)
from library.diagnosis_fusion import Pair, fuse, mix, shares  # noqa: E402
from library.open_world_attrib import entity_match  # noqa: E402
from library.open_world_gate import STRATEGY_TO_FAMILY  # noqa: E402
from library.type_head import fit as fit_type_head, ticket_weights, vector as type_vector  # noqa: E402
from library.xfer_rl_data import gold_names  # noqa: E402

RIDGE = 30.0
SURE = 0.85
FUSION_W = 0.6


def load_router_posteriors(
    dataset: str,
    k_num: int,
    seed: int,
    r4_handoff: pathlib.Path = pathlib.Path("handoff/results/open_world_route4"),
) -> Dict[str, Dict[str, float]]:
    """Load normalized non-NORMAL fault-type router posteriors for ``D_test``."""
    det_path = r4_handoff / "preds" / f"detector_{dataset}.jsonl.gz"
    tag = f"k{k_num}-s{seed}"
    out: Dict[str, Dict[str, float]] = {}
    with gzip.open(det_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["origin"] != "test" or row["tickets"] != tag or row["type"] == "NORMAL":
                continue
            probs = {
                STRATEGY_TO_FAMILY[s]: float(v)
                for s, v in row["p"].items()
                if s != "H_NORM" and s in STRATEGY_TO_FAMILY
            }
            tot = sum(probs.values()) or 1.0
            out[row["id"]] = {t: v / tot for t, v in probs.items()}
    return out


def fit_small_models_for_draw(
    ticket_ids: Sequence[str],
    ticket_recs: Mapping[str, Mapping[str, Any]],
    ticket_types: Mapping[str, str],
    ticket_injs: Mapping[str, str],
    ticket_golds: Mapping[str, Sequence[str]],
    test_ids: Sequence[str],
    test_feats: Mapping[str, Dict[str, Dict[str, float]]],
    router_map: Mapping[str, Dict[str, float]],
    kinds: Sequence[str],
    cfg: Any,
    dataset: str,
    baseline: Baseline,
    feat_cache: Dict[str, Dict[str, Dict[str, float]]],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Fit Route 5 ``component_ranker`` and ``type_head`` strictly on ``ticket_ids``."""
    for sid in ticket_ids:
        if sid not in feat_cache:
            feat_cache[sid] = features(ticket_recs[sid], cfg, dataset, baseline)

    size = Counter((ticket_types[i], ticket_injs[i]) for i in ticket_ids)
    per_type = Counter(tp for tp, _ in size)
    train_rows = []
    for i in ticket_ids:
        tp = ticket_types[i]
        gd = ticket_golds[i]
        odds = {t: SURE if t == tp else (1.0 - SURE) / (len(kinds) - 1) for t in kinds}
        truth = np.array([any(entity_match(n, g) for g in gd) for n in feat_cache[i]])
        w = 1.0 / (per_type[tp] * size[(tp, ticket_injs[i])])
        train_rows.append((matrix(feat_cache[i], odds), truth, w))
    beta = fit_ranker(train_rows, RIDGE)

    t_kinds = [ticket_types[i] for i in ticket_ids]
    t_injs = [ticket_injs[i] for i in ticket_ids]
    pred_fn = fit_type_head(
        np.array([type_vector(feat_cache[i]) for i in ticket_ids]),
        t_kinds,
        ticket_weights(t_kinds, t_injs),
        RIDGE,
    )
    t_odds_list = pred_fn(np.array([type_vector(test_feats[sid]) for sid in test_ids]))

    ranker_out: Dict[str, Dict[str, float]] = {}
    type_out: Dict[str, Dict[str, float]] = {}
    for sid, t_odds in zip(test_ids, t_odds_list):
        post = router_map[sid]
        chance = np.exp(log_softmax(matrix(test_feats[sid], post) @ beta))
        ranker_out[sid] = {n: round(float(p), 4) for n, p in zip(test_feats[sid], chance)}
        type_out[sid] = {t: round(float(p), 4) for t, p in t_odds.items()}
    return ranker_out, type_out


def decode_rag_sop(
    greedy_pair: Optional[Pair],
    draw_pairs: Sequence[Optional[Pair]],
    view_pairs: Sequence[Optional[Pair]],
    router: Mapping[str, float],
    ranker: Mapping[str, float],
    type_head: Mapping[str, float],
) -> Dict[str, Tuple[List[str], str]]:
    """Decode all Route 6 Baseline 4 variants from the same 19 raw answers."""
    # N=1 greedy (no fusion)
    g_out: Tuple[List[str], str] = ([greedy_pair[0]], greedy_pair[1]) if greedy_pair else ([], "")
    # no LLM baseline
    nollm_out = fuse({}, router, 0.0, ranker, 0.0, type_head, 1.0)
    # N=19 votes+views without small models
    all_votes = mix([
        (1.0, shares([greedy_pair] * 2 + list(draw_pairs))),
        (1.0, shares(list(view_pairs))),
    ])
    all_nofuse = fuse(all_votes) if all_votes else ([], "")
    # N=5 (1 greedy + 2 draws + 2 views) + r0.6+e0.6+t0.6
    n5_votes = subsample_r5_votes(greedy_pair, draw_pairs, view_pairs, n_draws=2, n_views=2)
    n5_fused = fuse(n5_votes, router, FUSION_W, ranker, FUSION_W, type_head, FUSION_W)
    # N=19 (1 greedy + 10 draws + 8 views) + r0.6+e0.6+t0.6 (exact Route 5 decoder)
    all_fused = fuse(all_votes, router, FUSION_W, ranker, FUSION_W, type_head, FUSION_W)
    # Decoupled: RAG-SOP fused entities + stat_type
    all_stat = (all_fused[0], nollm_out[1])
    return {
        "no LLM": nollm_out,
        "RAG-SOP greedy": g_out,
        "RAG-SOP all": all_nofuse,
        "RAG-SOP N=5 fused": n5_fused,
        "RAG-SOP fused": all_fused,
        "RAG-SOP+stat_type": all_stat,
    }


def ticket_meta_for_ids(
    ticket_ids: Sequence[str],
    recs_by_id: Mapping[str, Mapping[str, Any]],
) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, str]]:
    """Return ``(types_by_id, golds_by_id, injections_by_id)`` for a ticket ID list."""
    types_by_id: Dict[str, str] = {}
    golds_by_id: Dict[str, List[str]] = {}
    rows = []
    for sid in ticket_ids:
        label = recs_by_id[sid]["label"]
        tp = str(label["anomaly_type"]).upper()
        gd = gold_names(label)
        types_by_id[sid] = tp
        golds_by_id[sid] = gd
        rows.append({"id": sid, "true_type": tp, "gold": gd})
    inj_map = cluster_injections(rows)
    return types_by_id, golds_by_id, inj_map
