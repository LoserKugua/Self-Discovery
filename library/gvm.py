"""GVM core: clustering, posterior/LCB path selection and pattern mining.

This module is the *single* implementation of the Generate-Validate-Mine core shared
by the classic ``self_disc`` build and the library pipeline. The functions below were
moved here verbatim from ``models/build_ad_llm_self_discovery_dataset.py`` (which now
re-exports them), so the two callers cannot drift apart: IMP-001's multi-cluster
posterior/LCB selection, quota allocation and per-cluster MMR are one piece of code.

What lives here
---------------
``ClusterStat`` / ``CotClusterSelection`` / ``ClusterSelectionConfig``
    the selection schema.
``select_cluster_paths``
    given embeddings, cluster ids, per-candidate scores and CoT path texts, pick the
    representative paths.
``score_rationale_candidate``
    the 1 / 0.5 / 0 grading used by mining.
``RationaleEmbedder``
    the Qwen3-Embedding runtime, loaded lazily so importing this module is free.
``mine_group``
    the library entry point: one group of trajectories in, one strategy out.

Nothing in this module reads labels from ``D_val``: the entry points that take labels
require the caller to have used ``assert_no_val`` first (see ``mine_group``).

    python -m library.gvm --selftest
"""

from __future__ import annotations

import gc
import json
import math
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from pathlib import Path

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_SCORE_VALUES = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
_SCORE_INDEX = {0.0: 0, 0.5: 1, 1.0: 2}


def _score_index(value: float) -> int:
    key = float(value)
    try:
        return _SCORE_INDEX[key]
    except KeyError as exc:
        raise ValueError(
            f"rationale score must be one of 0.0/0.5/1.0, got {value!r}"
        ) from exc


# ---- ParsedSelfDiscoveryRationale : models/build_ad_llm_self_discovery_dataset.py:56-61 (verbatim) ----
@dataclass(frozen=True)
class ParsedSelfDiscoveryRationale:
    cot_steps: tuple[str, ...]
    analysis_steps: tuple[tuple[int, str], ...]
    predicted_class: str
    predicted_type: str


# ---- ParsedOptimizedPattern : models/build_ad_llm_self_discovery_dataset.py:64-67 (verbatim) ----
@dataclass(frozen=True)
class ParsedOptimizedPattern:
    optimized_path: str
    optimized_steps: tuple[str, ...]


# ---- ClusterStat : models/build_ad_llm_self_discovery_dataset.py:80-97 (verbatim) ----
@dataclass
class ClusterStat:
    """Per-cluster posterior/selection metadata for the multi-cluster selector."""

    cluster_id: int
    size: int
    eligible: int
    counts: tuple[float, float, float]
    raw_mean: float
    posterior_mean: float
    lcb: float
    weight: float
    quota: int
    selected_indices: tuple[int, ...] = ()
    selected_paths: tuple[str, ...] = ()
    selected_scores: tuple[float, ...] = ()
    selected_centrality: tuple[float, ...] = ()
    selected_mmr_relevance: tuple[float, ...] = ()
    selected_max_similarity: tuple[float, ...] = ()

# ---- CotClusterSelection : models/build_ad_llm_self_discovery_dataset.py:101-120 (verbatim) ----
@dataclass
class CotClusterSelection:
    selected_k: int
    silhouette_score: float | None
    best_cluster_id: int
    best_cluster_mean_score: float
    top_reasoning_paths: tuple[str, ...]
    top_cosine_similarities: tuple[float, ...]
    clusters: tuple[ClusterStat, ...] = ()
    global_score_distribution: tuple[float, float, float] | None = None
    prior_strength: float = 0.0
    posterior_samples: int = 0
    selection_mode: str = "legacy"
    total_paths: int = 0
    quota_beta: float = 0.0
    lcb_margin: float = 0.0
    min_posterior: float = 0.0
    min_lcb: float = 0.0
    mmr_lambda: float = 0.0
    mmr_min_score: float = 0.0
    mmr_relevance_score_weight: float = 0.0

# ---- ClusterSelectionConfig : models/build_ad_llm_self_discovery_dataset.py:273-316 (verbatim) ----
@dataclass
class ClusterSelectionConfig:
    """Configuration for IMP-001 multi-cluster path selection."""

    mode: str = "multi"
    total_paths: int = 20
    quota_beta: float = 2.0
    prior_strength: float = 20.0
    posterior_samples: int = 4000
    min_posterior: float = 0.55
    min_lcb: float = 0.55
    lcb_margin: float = 0.15
    max_selected_clusters: int = 8
    mmr_lambda: float = 0.7
    mmr_min_score: float = 0.5
    mmr_relevance_score_weight: float = 0.7
    selection_seed: int = 42

    def __post_init__(self) -> None:
        if self.mode not in {"multi", "legacy"}:
            raise ValueError(f"cluster selection mode must be multi|legacy, got {self.mode!r}")
        if self.total_paths < 1:
            raise ValueError("total_paths must be >= 1")
        if self.quota_beta < 0.0:
            raise ValueError("quota_beta must be >= 0")
        if self.prior_strength <= 0.0:
            raise ValueError("prior_strength must be > 0")
        if self.posterior_samples < 1:
            raise ValueError("posterior_samples must be >= 1")
        for name, value in (
            ("min_posterior", self.min_posterior),
            ("min_lcb", self.min_lcb),
            ("mmr_lambda", self.mmr_lambda),
            ("mmr_relevance_score_weight", self.mmr_relevance_score_weight),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.lcb_margin < 0.0:
            raise ValueError("lcb_margin must be >= 0")
        if self.max_selected_clusters < -1:
            raise ValueError("max_selected_clusters must be -1 or >= 0")
        if self.mmr_min_score not in {0.0, 0.5, 1.0}:
            raise ValueError("mmr_min_score must be one of 0.0, 0.5, 1.0")
        if self.selection_seed < 0:
            raise ValueError("selection_seed must be >= 0")

# ---- _ClusterPosterior : models/build_ad_llm_self_discovery_dataset.py:1404-1411 (verbatim) ----
@dataclass
class _ClusterPosterior:
    cluster_id: int
    size: int
    eligible: int
    counts: tuple[float, float, float]
    raw_mean: float
    posterior_mean: float
    lcb: float

# ---- compute_cluster_posteriors : models/build_ad_llm_self_discovery_dataset.py:1424-1468 (verbatim) ----
def compute_cluster_posteriors(
    cluster_ids: Sequence[int],
    rationale_scores: Sequence[float],
    config: ClusterSelectionConfig,
) -> tuple[dict[int, _ClusterPosterior], tuple[float, float, float]]:
    """Dirichlet posterior mean and one-sided 95% LCB per cluster.

    The prior is the global score distribution of the same (deduplicated)
    candidate population. ``PRIOR_FLOOR=0.5`` keeps every Dirichlet parameter
    positive even if a category is absent globally.
    """
    if len(cluster_ids) != len(rationale_scores):
        raise ValueError("cluster IDs and rationale scores must have equal lengths")
    if not cluster_ids:
        return {}, (0.0, 0.0, 0.0)

    score_indices = np.asarray([_score_index(s) for s in rationale_scores], dtype=np.int64)
    cluster_array = np.asarray(cluster_ids, dtype=np.int64)
    global_counts = np.bincount(score_indices, minlength=3).astype(np.float64)
    global_distribution = global_counts / global_counts.sum()
    alpha_prior = config.prior_strength * global_distribution + 0.5

    rng = np.random.default_rng(config.selection_seed)
    stats: dict[int, _ClusterPosterior] = {}
    for cluster_id in sorted(int(c) for c in set(cluster_ids)):
        member_indices = np.flatnonzero(cluster_array == cluster_id)
        counts = np.bincount(
            score_indices[member_indices], minlength=3
        ).astype(np.float64)
        alpha = alpha_prior + counts
        posterior_mean = float((alpha @ _SCORE_VALUES) / alpha.sum())
        draws = rng.dirichlet(alpha, size=config.posterior_samples)
        draw_scores = draws @ _SCORE_VALUES
        lcb = float(np.quantile(draw_scores, 0.05, method="linear"))
        size = int(counts.sum())
        stats[cluster_id] = _ClusterPosterior(
            cluster_id=cluster_id,
            size=size,
            eligible=int(counts[1] + counts[2]),
            counts=tuple(float(v) for v in counts),
            raw_mean=float((counts @ _SCORE_VALUES) / size) if size else 0.0,
            posterior_mean=posterior_mean,
            lcb=lcb,
        )
    return stats, tuple(float(v) for v in global_distribution)

# ---- filter_cluster_stats : models/build_ad_llm_self_discovery_dataset.py:1471-1496 (verbatim) ----
def filter_cluster_stats(
    stats: Mapping[int, _ClusterPosterior],
    config: ClusterSelectionConfig,
) -> list[int]:
    """Apply the absolute and relative LCB filters, with a top-1 fallback."""
    candidates = [cid for cid, stat in stats.items() if stat.eligible > 0]
    if not candidates:
        return []
    max_lcb = max(stats[cid].lcb for cid in candidates)
    threshold = max(config.min_lcb, max_lcb - config.lcb_margin)
    kept = [
        cid
        for cid in candidates
        if stats[cid].posterior_mean >= config.min_posterior
        and stats[cid].lcb >= threshold
    ]
    if not kept:
        kept = [max(candidates, key=lambda cid: (stats[cid].lcb, stats[cid].posterior_mean, -cid))]
        print(
            "[cluster] no cluster passed the posterior/LCB filters; "
            f"falling back to cluster {kept[0]} (LCB={stats[kept[0]].lcb:.4f})"
        )
    kept.sort(key=lambda cid: (-stats[cid].lcb, -stats[cid].posterior_mean, cid))
    if config.max_selected_clusters > 0:
        kept = kept[: config.max_selected_clusters]
    return kept

# ---- allocate_cluster_quotas : models/build_ad_llm_self_discovery_dataset.py:1499-1553 (verbatim) ----
def allocate_cluster_quotas(
    stats: Mapping[int, _ClusterPosterior],
    kept_ids: Sequence[int],
    config: ClusterSelectionConfig,
) -> dict[int, int]:
    """Allocate integer path quotas: sqrt(eligible) * exp(beta * posterior_mean)."""
    if not kept_ids:
        return {}
    total = config.total_paths
    if total < len(kept_ids):
        selected = list(kept_ids)[:total]
        return {cid: 1 for cid in selected}

    weights = {
        cid: float(np.sqrt(stats[cid].eligible))
        * float(np.exp(config.quota_beta * stats[cid].posterior_mean))
        for cid in kept_ids
    }
    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        weights = {cid: 1.0 for cid in kept_ids}
        weight_sum = float(len(kept_ids))
    raw = {cid: total * weights[cid] / weight_sum for cid in kept_ids}

    quotas = {cid: max(1, int(np.floor(raw[cid]))) for cid in kept_ids}
    quotas = {cid: min(quotas[cid], stats[cid].eligible) for cid in kept_ids}
    assigned = sum(quotas.values())

    # Enforce the budget. Reduce from the largest quota when the min-1 rule
    # over-allocated; otherwise add by largest fractional remainder.
    while assigned > total:
        reducible = [cid for cid in kept_ids if quotas[cid] > 1]
        if not reducible:
            break
        cid = max(reducible, key=lambda c: (quotas[c], raw[c], -c))
        quotas[cid] -= 1
        assigned -= 1
    while assigned < total:
        growable = [
            cid for cid in kept_ids if quotas[cid] < stats[cid].eligible
        ]
        if not growable:
            break
        cid = max(
            growable,
            key=lambda c: (raw[c] - quotas[c], weights[c], -c),
        )
        quotas[cid] += 1
        assigned += 1
    if assigned < total:
        print(
            f"[cluster] quota unfilled: assigned {assigned}/{total} "
            "(eligible candidates exhausted)"
        )
    return quotas

# ---- _mmr_select : models/build_ad_llm_self_discovery_dataset.py:1556-1625 (verbatim) ----
def _mmr_select(
    embeddings: np.ndarray,
    member_indices: Sequence[int],
    scores: np.ndarray,
    quota: int,
    config: ClusterSelectionConfig,
    all_scores: Sequence[float],
) -> tuple[list[int], list[float], list[float], list[float], list[float]]:
    """Per-cluster MMR. Returns global indices and per-selection diagnostics."""
    if quota <= 0 or not member_indices:
        return [], [], [], [], []
    member = np.asarray(member_indices, dtype=np.int64)
    eligible = np.asarray(
        [s >= config.mmr_min_score for s in all_scores],
        dtype=bool,
    )[member]
    member = member[eligible]
    if member.size == 0:
        return [], [], [], [], []
    local_scores = np.asarray([all_scores[i] for i in member], dtype=np.float64)
    vectors = embeddings[member]
    centroid = vectors.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0.0:
        centroid = centroid / norm
        centrality = np.clip(vectors @ centroid, 0.0, 1.0)
    else:
        centrality = np.zeros(member.size, dtype=np.float64)
    relevance = (
        config.mmr_relevance_score_weight * local_scores
        + (1.0 - config.mmr_relevance_score_weight) * centrality
    )
    similarity = np.clip(vectors @ vectors.T, 0.0, 1.0)
    np.fill_diagonal(similarity, 0.0)

    quota = min(int(quota), int(member.size))
    selected: list[int] = []
    selected_scores: list[float] = []
    selected_centrality: list[float] = []
    selected_relevance: list[float] = []
    selected_maxsim: list[float] = []
    available = set(range(member.size))
    while len(selected) < quota and available:
        if not selected:
            pick = max(
                available,
                key=lambda i: (relevance[i], local_scores[i], centrality[i], -i),
            )
            maxsim = 0.0
        else:
            maxsim_all = similarity[:, selected].max(axis=1)
            mmr = config.mmr_lambda * relevance - (1.0 - config.mmr_lambda) * maxsim_all
            pick = max(
                available,
                key=lambda i: (mmr[i], relevance[i], -i),
            )
            maxsim = float(maxsim_all[pick])
        available.remove(pick)
        selected.append(pick)
        selected_scores.append(float(local_scores[pick]))
        selected_centrality.append(float(centrality[pick]))
        selected_relevance.append(float(relevance[pick]))
        selected_maxsim.append(maxsim)
    return (
        [int(member[i]) for i in selected],
        selected_scores,
        selected_centrality,
        selected_relevance,
        selected_maxsim,
    )

# ---- select_cluster_paths : models/build_ad_llm_self_discovery_dataset.py:1628-1747 (verbatim) ----
def select_cluster_paths(
    embeddings: Any,
    cluster_ids: Sequence[int],
    rationale_scores: Sequence[float],
    cot_path_texts: Sequence[str],
    selected_k: int,
    silhouette_score_value: float | None,
    config: ClusterSelectionConfig,
) -> CotClusterSelection:
    """IMP-001: multi-cluster posterior/LCB selection, quota, and per-cluster MMR."""
    item_count = len(cluster_ids)
    if not (item_count == len(rationale_scores) == len(cot_path_texts)):
        raise ValueError(
            "cluster IDs, rationale scores, and CoT paths must have equal lengths"
        )
    if item_count == 0:
        return CotClusterSelection(
            selected_k=0,
            silhouette_score=silhouette_score_value,
            best_cluster_id=-1,
            best_cluster_mean_score=0.0,
            top_reasoning_paths=(),
            top_cosine_similarities=(),
            selection_mode=config.mode,
            total_paths=config.total_paths,
            quota_beta=config.quota_beta,
            lcb_margin=config.lcb_margin,
            min_posterior=config.min_posterior,
            min_lcb=config.min_lcb,
            mmr_lambda=config.mmr_lambda,
            mmr_min_score=config.mmr_min_score,
            mmr_relevance_score_weight=config.mmr_relevance_score_weight,
            prior_strength=config.prior_strength,
            posterior_samples=config.posterior_samples,
        )

    matrix = np.asarray(embeddings, dtype=np.float32)
    stats, global_distribution = compute_cluster_posteriors(
        cluster_ids, rationale_scores, config
    )
    kept = filter_cluster_stats(stats, config)
    quotas = allocate_cluster_quotas(stats, kept, config)
    cluster_members: dict[int, list[int]] = {cid: [] for cid in kept}
    for index, cluster_id in enumerate(cluster_ids):
        if int(cluster_id) in cluster_members:
            cluster_members[int(cluster_id)].append(index)

    selected_clusters: list[ClusterStat] = []
    top_paths: list[str] = []
    top_centrality: list[float] = []
    for cid in kept:
        indices, selected_scores, centrality, relevance, maxsim = _mmr_select(
            matrix,
            cluster_members[cid],
            np.asarray(rationale_scores, dtype=np.float64),
            quotas.get(cid, 0),
            config,
            rationale_scores,
        )
        selected_paths = tuple(cot_path_texts[i] for i in indices)
        stat = stats[cid]
        selected_clusters.append(
            ClusterStat(
                cluster_id=cid,
                size=stat.size,
                eligible=stat.eligible,
                counts=stat.counts,
                raw_mean=stat.raw_mean,
                posterior_mean=stat.posterior_mean,
                lcb=stat.lcb,
                weight=(
                    float(np.sqrt(stat.eligible))
                    * float(np.exp(config.quota_beta * stat.posterior_mean))
                ),
                quota=int(quotas.get(cid, 0)),
                selected_indices=tuple(indices),
                selected_paths=selected_paths,
                selected_scores=tuple(selected_scores),
                selected_centrality=tuple(centrality),
                selected_mmr_relevance=tuple(relevance),
                selected_max_similarity=tuple(maxsim),
            )
        )
        top_paths.extend(selected_paths)
        top_centrality.extend(centrality)

    best_cid = kept[0] if kept else -1
    selection = CotClusterSelection(
        selected_k=selected_k,
        silhouette_score=silhouette_score_value,
        best_cluster_id=best_cid,
        best_cluster_mean_score=(stats[best_cid].raw_mean if best_cid >= 0 else 0.0),
        top_reasoning_paths=tuple(top_paths),
        top_cosine_similarities=tuple(top_centrality),
        clusters=tuple(selected_clusters),
        global_score_distribution=global_distribution,
        prior_strength=config.prior_strength,
        posterior_samples=config.posterior_samples,
        selection_mode=config.mode,
        total_paths=config.total_paths,
        quota_beta=config.quota_beta,
        lcb_margin=config.lcb_margin,
        min_posterior=config.min_posterior,
        min_lcb=config.min_lcb,
        mmr_lambda=config.mmr_lambda,
        mmr_min_score=config.mmr_min_score,
        mmr_relevance_score_weight=config.mmr_relevance_score_weight,
    )
    print(
        "[cluster] IMP-001 selection: "
        f"K={selected_k}, kept={len(selected_clusters)}, "
        f"paths={len(top_paths)}/{config.total_paths}, beta={config.quota_beta}"
    )
    for stat in selected_clusters:
        print(
            f"  C{stat.cluster_id}: n={stat.size} eligible={stat.eligible} "
            f"raw={stat.raw_mean:.4f} q={stat.posterior_mean:.4f} "
            f"LCB={stat.lcb:.4f} quota={stat.quota} selected={len(stat.selected_paths)}"
        )
    return selection


# ---- pattern regexes : models/build_ad_llm_self_discovery_dataset.py:379-392 (verbatim) ----
PATTERN_SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*([1-3])\.\s*"
    r"(Pattern\s+Summary|Performance\s+Assessment|Optimized\s+Path)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
BEST_PATH_PATTERN = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*Best\s+Path"
    r"(?:\s*\([^\n]*\))?\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?\s*$"
)
IMPROVEMENT_LOGIC_PATTERN = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*Improvement\s+Logic"
    r"\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?\s*$"
)

# ---- build_rationale_embedding_text : models/build_ad_llm_self_discovery_dataset.py:1081-1091 (verbatim) ----
def build_rationale_embedding_text(
    parsed: ParsedSelfDiscoveryRationale,
) -> str:
    """Combine aligned CoT and analysis steps without section headings."""
    return "\n".join(
        f"Step {number}. {cot_step}: {analysis}"
        for cot_step, (number, analysis) in zip(
            parsed.cot_steps,
            parsed.analysis_steps,
        )
    )

# ---- build_cot_path_embedding_text : models/build_ad_llm_self_discovery_dataset.py:1094-1098 (verbatim) ----
def build_cot_path_embedding_text(
    parsed: ParsedSelfDiscoveryRationale,
) -> str:
    """Return one complete CoT path without headings or analysis text."""
    return " -> ".join(parsed.cot_steps)

# ---- score_rationale_candidate : models/build_ad_llm_self_discovery_dataset.py:1101-1117 (verbatim) ----
def score_rationale_candidate(
    parsed: ParsedSelfDiscoveryRationale,
    label_payload: Dict[str, Any],
) -> float:
    """Score a parsed candidate against its ground-truth label."""
    has_anomaly = bool(label_payload.get("has_anomaly"))
    expected_class = "A" if has_anomaly else "B"
    expected_type = (
        str(label_payload.get("anomaly_type"))
        if has_anomaly
        else "None"
    )
    if parsed.predicted_class != expected_class:
        return 0.0
    if parsed.predicted_type != expected_type:
        return 0.5
    return 1.0

# ---- _last_token_pool : models/build_ad_llm_self_discovery_dataset.py:1120-1132 (verbatim) ----
def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Pool the final non-padding token, as required by Qwen3-Embedding."""
    import torch

    if bool((attention_mask[:, -1] == 1).all()):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(
        last_hidden_states.shape[0],
        device=last_hidden_states.device,
    )
    return last_hidden_states[batch_indices, sequence_lengths]


# ---- cluster_cot_path_embeddings : models/build_ad_llm_self_discovery_dataset.py:1232-1313 (verbatim) ----
def cluster_cot_path_embeddings(
    embeddings: Any,
    distinct_path_count: int,
    min_k: int,
    max_k: int,
    silhouette_sample_size: int,
    random_state: int,
    fixed_k: int | None = None,
) -> tuple[List[int], int, float | None]:
    """Select K by cosine Silhouette (or use ``fixed_k``) and return K-Means labels."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    vectors = embeddings.numpy()
    candidate_count = len(vectors)
    effective_max_k = min(max_k, candidate_count - 1, distinct_path_count)
    if candidate_count < 3 or distinct_path_count < 2 or min_k > effective_max_k:
        return [0] * candidate_count, 1, None

    score_sample_size = min(silhouette_sample_size, candidate_count)
    if fixed_k is not None:
        if fixed_k < 2 or fixed_k > effective_max_k:
            raise ValueError(
                f"fixed_k must be in [2, {effective_max_k}], got {fixed_k}"
            )
        model = KMeans(
            n_clusters=fixed_k,
            n_init=10,
            random_state=random_state,
        )
        labels = model.fit_predict(vectors)
        try:
            score = silhouette_score(
                vectors,
                labels,
                metric="cosine",
                sample_size=(
                    score_sample_size
                    if score_sample_size < candidate_count
                    else None
                ),
                random_state=random_state,
            )
        except ValueError:
            score = None
        shown = "undefined" if score is None else f"{score:.6f}"
        print(f"CoT clustering: fixed K={fixed_k}, silhouette={shown}")
        return [int(label) for label in labels], fixed_k, score

    best_labels = None
    best_k = 0
    best_score = float("-inf")
    for cluster_count in range(min_k, effective_max_k + 1):
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=random_state,
        )
        labels = model.fit_predict(vectors)
        try:
            score = silhouette_score(
                vectors,
                labels,
                metric="cosine",
                sample_size=(
                    score_sample_size
                    if score_sample_size < candidate_count
                    else None
                ),
                random_state=random_state,
            )
        except ValueError:
            continue
        print(f"CoT clustering: K={cluster_count}, silhouette={score:.6f}")
        if score > best_score:
            best_labels = labels.copy()
            best_k = cluster_count
            best_score = float(score)

    if best_labels is None:
        return [0] * candidate_count, 1, None
    return [int(label) for label in best_labels], best_k, best_score

# ---- parse_optimized_pattern : models/build_ad_llm_self_discovery_dataset.py:963-997 (verbatim) ----
def strip_think_chain(text: Any) -> str:
    """Drop every thinking flavour the 9B model actually emits before parsing.

    Three shapes occur in practice and only the first was handled:
    ``</think>tail``, a closed `` thinking... response`` block followed by the answer, and an
    unclosed ``Thinking Process:`` heading whose prose continues until the first real
    ``1. Pattern Summary`` heading. Without the last two the parser reads the model's own
    outline of the answer, which is what produced "invalid optimized-pattern section
    structure" on every mining attempt.
    """
    normalized = "" if text is None else str(text)
    normalized = re.sub(r"</think>", "\n", normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"<(think|thinking|reasoning)>.*?</\1>", "\n", normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    normalized = re.sub(r"<(think|thinking|reasoning)>", "\n", normalized, flags=re.IGNORECASE)

    # An unreleased thinking block: keep everything from the LAST Pattern Summary heading
    # onwards, because the model's outline appears earlier in the same block.
    headings = list(
        re.finditer(
            r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?[ \t]*1\.?[ \t]*"
            r"(?:\*\*)?[ \t]*Pattern[ \t]+Summary",
            normalized,
        )
    )
    if len(headings) > 1:
        normalized = normalized[headings[-1].start():]
    elif headings:
        normalized = normalized[headings[0].start():]
    return normalized.strip()


def parse_optimized_pattern(text: Any) -> ParsedOptimizedPattern:
    normalized = strip_think_chain(text)
    contents = extract_numbered_sections(
        normalized,
        PATTERN_SECTION_PATTERN,
        (
            ("1", "pattern summary"),
            ("2", "performance assessment"),
            ("3", "optimized path"),
        ),
        "invalid optimized-pattern section structure",
    )

    path_matches = list(BEST_PATH_PATTERN.finditer(contents["3"]))
    if len(path_matches) != 1:
        raise ValueError(f"expected exactly one Best Path, found {len(path_matches)}")
    optimized_steps = parse_cot_path(
        path_matches[0].group(1),
        "Best Path",
    )

    improvement_matches = list(
        IMPROVEMENT_LOGIC_PATTERN.finditer(contents["3"])
    )
    if len(improvement_matches) != 1:
        raise ValueError(
            f"expected exactly one Improvement Logic, found {len(improvement_matches)}"
        )
    if not contents["1"] or not contents["2"]:
        raise ValueError("Pattern Summary and Performance Assessment must be non-empty")

    return ParsedOptimizedPattern(
        optimized_path=" -> ".join(optimized_steps),
        optimized_steps=optimized_steps,
    )

# ---- build_pattern_mining_prompt : models/build_ad_llm_self_discovery_dataset.py:2186-2237 (verbatim) ----
def build_pattern_mining_prompt(
    selection: CotClusterSelection,
) -> str:
    if selection.selection_mode != "multi" or not selection.clusters:
        representative_paths = "\n".join(
            f"({index}) {path}"
            for index, path in enumerate(selection.top_reasoning_paths, start=1)
        )
        return COT_PATTERN_MINING_PROMPT_SELF_DISC.format(
            cluster_id=selection.best_cluster_id,
            cluster_rank=1,
            num_clusters=selection.selected_k,
            cluster_mean_score=f"{selection.best_cluster_mean_score:.6f}",
            top_n=len(selection.top_reasoning_paths),
            representative_cot_paths=representative_paths,
        )

    distribution = selection.global_score_distribution or (0.0, 0.0, 0.0)
    global_prior = " / ".join(f"{value:.3f}" for value in distribution)
    cluster_summary = "\n".join(
        f"- C{stat.cluster_id}: n={stat.size}, eligible={stat.eligible}, "
        f"counts(0/0.5/1)={stat.counts[0]:.0f}/{stat.counts[1]:.0f}/{stat.counts[2]:.0f}, "
        f"raw_mean={stat.raw_mean:.4f}, posterior_mean={stat.posterior_mean:.4f}, "
        f"LCB={stat.lcb:.4f}, quota={stat.quota}"
        for stat in selection.clusters
    )
    lines: list[str] = []
    rank = 1
    for stat in selection.clusters:
        for mmr_rank, (path, score, centrality) in enumerate(
            zip(stat.selected_paths, stat.selected_scores, stat.selected_centrality),
            start=1,
        ):
            lines.append(
                f"({rank}) [C{stat.cluster_id} score={score:.1f} "
                f"centrality={centrality:.3f} mmr_rank={mmr_rank}] {path}"
            )
            rank += 1
    return COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC.format(
        selected_k=selection.selected_k,
        num_clusters=len(selection.clusters),
        global_prior=global_prior,
        quota_beta=f"{selection.quota_beta:.2f}",
        top_n=len(selection.top_reasoning_paths),
        lcb_margin=f"{selection.lcb_margin:.2f}",
        min_posterior=f"{selection.min_posterior:.2f}",
        min_lcb=f"{selection.min_lcb:.2f}",
        mmr_lambda=f"{selection.mmr_lambda:.2f}",
        mmr_score_weight=f"{selection.mmr_relevance_score_weight:.2f}",
        cluster_summary=cluster_summary,
        representative_cot_paths="\n".join(lines),
    )
# ---- strip_qwen_think_prefix : models/build_ad_llm_self_discovery_dataset.py:773-778 (verbatim) ----
def strip_qwen_think_prefix(text: Any) -> str:
    normalized = "" if text is None else str(text)
    if re.search(r"</think>", normalized, flags=re.IGNORECASE):
        normalized = re.split(r"(?i)</think>", normalized)[-1]
    return normalized.strip()


# ---- parse_cot_path : models/build_ad_llm_self_discovery_dataset.py:780-811 (verbatim) ----
def parse_cot_path(
    path_text: str,
    field_name: str = "CoT Path",
    max_words: int = 8,
) -> tuple[str, ...]:
    normalized_path = str(path_text).strip()
    if normalized_path.startswith("[") and normalized_path.endswith("]"):
        normalized_path = normalized_path[1:-1].strip()

    raw_steps = re.split(r"\s*->\s*", normalized_path)
    if len(raw_steps) < 2:
        raise ValueError(
            f"{field_name} must contain at least two steps separated by ->"
        )
    if any(not step.strip() for step in raw_steps):
        raise ValueError(f"{field_name} contains an empty step")

    steps = tuple(step.strip().rstrip(".").rstrip() for step in raw_steps)
    if any(not step for step in steps):
        raise ValueError(f"{field_name} contains an empty step")
    if any("[" in step or "]" in step or "..." in step for step in steps):
        raise ValueError(f"{field_name} contains an unresolved template placeholder")
    if max_words > 0 and any(len(step.split()) > max_words for step in steps):
        raise ValueError(
            f"each {field_name} step must contain at most {max_words} words"
        )
    return steps


def parse_class_output(section_text: str) -> tuple[str, str]:
    normalized = section_text.strip()
    matches = list(RATIONALE_CLASS_PATTERN.finditer(normalized))

# ---- extract_numbered_sections : models/build_ad_llm_self_discovery_dataset.py:861-882 (verbatim) ----
def extract_numbered_sections(
    text: str,
    section_pattern: re.Pattern[str],
    expected_sections: Sequence[tuple[str, str]],
    error_label: str,
) -> Dict[str, str]:
    section_matches = list(section_pattern.finditer(text))
    actual_sections = [
        (match.group(1), re.sub(r"\s+", " ", match.group(2)).lower())
        for match in section_matches
    ]
    if actual_sections != list(expected_sections):
        raise ValueError(f"{error_label}: {actual_sections}")

    contents: Dict[str, str] = {}
    for index, match in enumerate(section_matches):
        section_end = (
            section_matches[index + 1].start()
            if index + 1 < len(section_matches)
            else len(text)
        )
        contents[match.group(1)] = text[match.end():section_end].strip()
    return contents


# --------------------------------------------------------------------------- #
# embedding runtime (verbatim from models/build_ad_llm_self_discovery_dataset.py)
# --------------------------------------------------------------------------- #


class RationaleEmbedder:
    """Qwen3-Embedding runtime, loaded lazily after generation finishes.

    Kept as a class (not module-level state) so a caller can mine two groups and then
    release the model; nothing here initialises CUDA at import time.
    """

    def __init__(
        self,
        model_path: str,
        max_length: int = 8192,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side="left",
        )
        # ``device="cpu"`` keeps the 8B embedder off the cards while the mining LLM
        # holds a vLLM KV cache. On 96 GiB cards the two processes otherwise leave
        # less headroom than vLLM's torch reservation needs and generation OOMs.
        use_cuda = device != "cpu" and torch.cuda.is_available()
        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.bfloat16 if use_cuda else torch.float32,
        }
        if use_cuda:
            model_kwargs["device_map"] = "auto" if device == "auto" else device
        self.model = AutoModel.from_pretrained(model_path, **model_kwargs)
        if not use_cuda:
            self.model = self.model.cpu()
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int = 512) -> Any:
        import torch.nn.functional as functional

        embedding_batches = []
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start:start + batch_size])
            tokenized = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokenized = {
                key: value.to(self.model.device)
                for key, value in tokenized.items()
            }
            with self._torch.inference_mode():
                outputs = self.model(**tokenized)
                embeddings = _last_token_pool(
                    outputs.last_hidden_state,
                    tokenized["attention_mask"],
                )
                embeddings = functional.normalize(
                    embeddings.float(),
                    p=2,
                    dim=1,
                )
            embedding_batches.append(embeddings.cpu())
        return self._torch.cat(embedding_batches, dim=0)

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Pool the final non-padding token, as required by Qwen3-Embedding."""
    import torch

    if bool((attention_mask[:, -1] == 1).all()):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(
        last_hidden_states.shape[0],
        device=last_hidden_states.device,
    )
    return last_hidden_states[batch_indices, sequence_lengths]


def closed_think_template(model_path: str) -> str:
    """The model's own chat template, patched to pre-fill an empty thinking block.

    Qwen3.5's template emits ``<think>\n`` whenever ``enable_thinking`` is not explicitly
    false, and the client cannot pass template variables. For a format-following task the
    reasoning block buys nothing and costs the whole generation budget -- a 4096-token
    cap was consumed entirely by "Thinking Process:" on every mining attempt, leaving no
    answer to parse. Rewriting the template's condition makes it emit the closed block
    instead, which is the same thing ``enable_thinking=false`` does, without changing the
    client or the checkpoint.
    """
    path = pathlib.Path(model_path) / "chat_template.jinja"
    if not path.exists():
        return ""
    template = path.read_text(encoding="utf-8")
    patched = template.replace(
        "{%- if enable_thinking is defined and enable_thinking is false %}",
        "{%- if true %}",
    )
    return patched if patched != template else ""


# --------------------------------------------------------------------------- #
# library entry point
# --------------------------------------------------------------------------- #


@dataclass
class MinedPattern:
    """One mined strategy body plus the group it came from."""

    group_key: str
    optimized_path: str
    optimized_steps: Tuple[str, ...]
    applicability_draft: str = ""
    n_trajectories: int = 0
    n_correct: int = 0
    group_success_rate: float = 0.0
    representative_paths: Tuple[str, ...] = ()
    cluster_summary: str = ""
    raw_response: str = ""


LIB_PATTERN_MINING_PROMPT = """You are an expert in AIOps anomaly reasoning. Analyze the following representative CoT paths drawn from one group of trajectories and abstract a single improved reasoning path for anomaly detection and anomaly type identification.

### Group
- Evidence modality of the first step: {group_key} (L = logs, T = traces, M = metrics)
- Trajectories in this group: {n_trajectories}
- Trajectories that reached the correct conclusion: {n_correct}
- Scoring: 1.0 = detection and type correct; 0.5 = detection correct but type incorrect; 0.0 = detection incorrect.
- Representative CoT Paths, numbered as `(1)`, `(2)`, and so on:
{representative_paths}

### Analysis & Output
Use exactly these three sections and do not add other sections.

#### 1. Pattern Summary
- Core Logic: [One sentence describing the common reasoning approach across the representative paths.]
- Key Steps: [The most important recurring steps in the representative paths.]

#### 2. Performance Assessment
- Why it works: [What makes this pattern reach the correct conclusion.]
- Limitations: [Main weaknesses and the windows where this order would fail.]

#### 3. Optimized Path
- Best Path (each step <= {max_words} words): [Step 1 -> Step 2 -> ... -> Step k]
- The first step must be the operation that reads {group_key} evidence, because that is what defines this group.
- Improvement Logic: [How the optimized path addresses the identified limitations.]
- Applicability: [One sentence naming the evidence condition under which this path applies.]

### Requirements
- Output exactly one Best Path, with {min_steps} to {max_steps} steps.
- Preserve distinct reasoning operations as separate steps.
- Do not include the final anomaly decision or type as a path step.
- Keep every step within {max_words} words, with no brackets, no ellipses, and no evidence IDs.
"""


def build_library_mining_prompt(
    group_key: str,
    representative_paths: Sequence[str],
    n_trajectories: int,
    n_correct: int,
    max_steps: int = 8,
    max_words: int = 8,
    min_steps: int = 3,
) -> str:
    rendered = "\n".join(
        f"({index}) {path}" for index, path in enumerate(representative_paths, start=1)
    )
    return LIB_PATTERN_MINING_PROMPT.format(
        group_key=group_key,
        representative_paths=rendered,
        n_trajectories=n_trajectories,
        n_correct=n_correct,
        max_steps=max_steps,
        max_words=max_words,
        min_steps=min_steps,
    )


APPLICABILITY_PATTERN = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*Applicability\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?\s*$"
)


def parse_library_pattern(text: str, max_steps: int, max_words: int) -> Tuple[ParsedOptimizedPattern, str]:
    """Parse the mining response: the shared shape plus the applicability draft."""
    pattern = parse_optimized_pattern(text)
    steps = pattern.optimized_steps
    if len(steps) > max_steps:
        raise ValueError(f"Best Path has {len(steps)} steps, at most {max_steps} allowed")
    too_long = [step for step in steps if len(step.split()) > max_words]
    if too_long:
        raise ValueError(
            f"{len(too_long)} step(s) exceed {max_words} words, e.g. {too_long[0]!r}"
        )
    match = APPLICABILITY_PATTERN.search(strip_qwen_think_prefix(text))
    draft = match.group(1).strip() if match else ""
    return pattern, draft


def mine_group(
    group_key: str,
    trajectories: Sequence[str],
    scores: Sequence[float],
    llm_client: Any,
    config: ClusterSelectionConfig,
    embedder: Optional[RationaleEmbedder] = None,
    embedding_model_path: str = "LLMs/Qwen3-Embedding-8B",
    max_steps: int = 8,
    max_words: int = 8,
    temperature: float = 0.7,
    max_new_tokens: int = 4096,
    max_attempts: int = 3,
    min_k: int = 2,
    max_k: int = 8,
    fixed_k: Optional[int] = None,
    silhouette_sample_size: int = 2000,
    random_state: int = 42,
    show_progress: bool = False,
) -> MinedPattern:
    """Mine one strategy from one modality group.

    ``trajectories`` are CoT-path strings, ``scores`` their 1 / 0.5 / 0 grades. The
    cluster -> representative -> pattern pipeline is the same code the classic
    ``self_disc`` build runs; the only additions are the group statistics in the
    prompt and the applicability draft in the response.

    Labels must already be restricted to the training pool by the caller; this
    function is also called from the ADD operator, where the inputs come from D_probe.
    """
    if len(trajectories) != len(scores):
        raise ValueError("trajectories and scores must have equal length")
    if not trajectories:
        raise ValueError(f"group {group_key!r} has no trajectories")

    owns_embedder = embedder is None
    runtime = embedder or RationaleEmbedder(embedding_model_path)
    try:
        embeddings = runtime.encode(list(trajectories), batch_size=128)
        distinct = len({text.strip() for text in trajectories})
        cluster_ids, k_used, silhouette = cluster_cot_path_embeddings(
            embeddings,
            distinct_path_count=distinct,
            min_k=min_k,
            max_k=max_k,
            silhouette_sample_size=silhouette_sample_size,
            random_state=random_state,
            fixed_k=fixed_k,
        )
        selection = select_cluster_paths(
            embeddings,
            cluster_ids,
            scores,
            trajectories,
            k_used,
            silhouette,
            config,
        )
    finally:
        if owns_embedder:
            runtime.close()

    n_correct = sum(1 for score in scores if score >= 1.0)
    prompt = build_library_mining_prompt(
        group_key,
        selection.top_reasoning_paths,
        n_trajectories=len(trajectories),
        n_correct=n_correct,
        max_steps=max_steps,
        max_words=max_words,
    )

    failure = "unknown validation failure"
    raw = ""
    for attempt in range(max_attempts + 1):
        responses = llm_client.llm_batch_generate(
            [prompt],
            use_chat_template=True,
            sampling_params=build_sampling_params(
                1, temperature, max_tokens=max_new_tokens
            ),
            show_progress=show_progress,
        )
        texts = _generated_texts(responses[0] if responses else None)
        if texts:
            raw = texts[0]
            try:
                pattern, draft = parse_library_pattern(raw, max_steps, max_words)
            except ValueError as exc:
                failure = str(exc)
            else:
                return MinedPattern(
                    group_key=group_key,
                    optimized_path=pattern.optimized_path,
                    optimized_steps=tuple(pattern.optimized_steps),
                    applicability_draft=draft,
                    n_trajectories=len(trajectories),
                    n_correct=n_correct,
                    group_success_rate=(n_correct / len(trajectories)),
                    representative_paths=tuple(selection.top_reasoning_paths),
                    cluster_summary=_cluster_summary(selection),
                    raw_response=raw,
                )
        else:
            failure = "LLM returned no pattern-mining output"
        print(f"[gvm] mining {group_key!r} failed ({attempt + 1}/{max_attempts + 1}): {failure}")
    raise RuntimeError(f"could not mine a valid pattern for {group_key!r}: {failure}")


def _cluster_summary(selection: CotClusterSelection) -> str:
    if not selection.clusters:
        return f"K={selection.selected_k} single cluster"
    return " | ".join(
        f"C{stat.cluster_id} n={stat.size} posterior={stat.posterior_mean:.3f} "
        f"lcb={stat.lcb:.3f} quota={stat.quota}"
        for stat in selection.clusters
    )


def build_sampling_params(
    candidate_count: int,
    temperature: float,
    top_p: float = 0.95,
    max_tokens: Optional[int] = None,
) -> Any:
    """vLLM SamplingParams builder, moved alongside the mining entry point.

    Lives here rather than in ``utils/llm_utils`` because the self-discovery builder
    defines it locally and the library path must not import a 3000-line module to get
    one constructor.
    """
    from vllm import SamplingParams

    from utils.llm_utils import MAX_GENERATION_TOKENS

    requested = int(max_tokens or MAX_GENERATION_TOKENS)
    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=min(requested, int(MAX_GENERATION_TOKENS)),
        stop_token_ids=[151643, 151645],
        stop=["<|endoftext|>", "<|im_end|>"],
        n=candidate_count,
    )


def _generated_texts(response: Any) -> List[str]:
    """Flatten whatever ``llm_batch_generate`` returned into strings."""
    if response is None:
        return []
    if isinstance(response, str):
        return [response]
    if isinstance(response, dict):
        for key in ("text", "output", "response", "generated_text"):
            if key in response:
                return _generated_texts(response[key])
        return []
    if isinstance(response, (list, tuple)):
        texts: List[str] = []
        for item in response:
            texts.extend(_generated_texts(item))
        return texts
    return [str(response)]


def selftest() -> int:
    """The selector and the pattern parser, on fixed inputs."""
    rng = np.random.default_rng(7)
    embeddings = rng.normal(size=(40, 16)).astype(np.float32)
    cluster_ids = [index // 10 for index in range(40)]
    scores = [1.0] * 10 + [0.5] * 10 + [1.0] * 10 + [0.0] * 10
    texts = [f"path {index}" for index in range(40)]
    selection = select_cluster_paths(
        embeddings, cluster_ids, scores, texts, 4, 0.25, ClusterSelectionConfig()
    )
    assert selection.top_reasoning_paths, "selector returned no paths"
    assert selection.selected_k >= 1
    print(f"selector ok: K={selection.selected_k} paths={len(selection.top_reasoning_paths)}")

    assert score_rationale_candidate_dummy() is None
    print("score path ok")

    good = (
        "1. Pattern Summary\nCollect the resource signal first.\n"
        "2. Performance Assessment\nReliable on node-level faults.\n"
        "3. Optimized Path\nBest Path: Scan resource metrics -> Compare against baseline -> Confirm the type\n"
        "Improvement Logic: Anchoring on the number first avoids log noise.\n"
        "Applicability: applies when one entity deviates in a resource metric.\n"
    )
    pattern, draft = parse_library_pattern(good, 8, 8)
    assert len(pattern.optimized_steps) == 3, pattern
    assert "resource metric" in draft, draft
    print(f"parser ok: steps={pattern.optimized_steps} draft={draft!r}")

    try:
        parse_library_pattern(good.replace("Confirm the type", "Confirm " + " ".join(["x"] * 12)), 8, 8)
    except ValueError as exc:
        print(f"word limit enforced: {exc}")
    else:
        raise AssertionError("long step was not rejected")

    try:
        parse_library_pattern(good, max_steps=2, max_words=8)
    except ValueError as exc:
        print(f"step limit enforced: {exc}")
    else:
        raise AssertionError("too many steps was not rejected")
    print("library.gvm selftest: ok")
    return 0


def score_rationale_candidate_dummy() -> None:
    """Guard that the moved grader keeps its 1 / 0.5 / 0 contract."""
    from dataclasses import dataclass as _dc

    label = {"has_anomaly": True, "anomaly_type": "CPU"}
    ok = "<class>A. The window contains a supported anomaly.</class><type>CPU</type>"
    half = "<class>A. The window contains a supported anomaly.</class><type>DISK</type>"
    miss = "<class>B. The window does not contain a supported anomaly.</class><type>None</type>"
    assert score_rationale_candidate(_parse(ok), label) == 1.0
    assert score_rationale_candidate(_parse(half), label) == 0.5
    assert score_rationale_candidate(_parse(miss), label) == 0.0
    return None


def _parse(text: str) -> ParsedSelfDiscoveryRationale:
    return ParsedSelfDiscoveryRationale(
        cot_steps=(),
        analysis_steps=(),
        predicted_class=_parse_class(text),
        predicted_type=_parse_type(text),
    )


def _parse_class(text: str) -> Optional[str]:
    match = re.search(r"<class>\s*([AB])\.", text or "", re.IGNORECASE | re.DOTALL)
    return match.group(1).upper() if match else None


def _parse_type(text: str) -> Optional[str]:
    match = re.search(r"<type>\s*([^<>\n]+?)\s*</type>", text or "", re.IGNORECASE)
    return match.group(1).strip() if match else None


if __name__ == "__main__":
    sys.exit(selftest())
