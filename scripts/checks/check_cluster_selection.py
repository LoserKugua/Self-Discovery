#!/usr/bin/env python
"""Pure-CPU checks for IMP-001 (multi-cluster posterior/LCB selection + MMR).

    python scripts/checks/check_cluster_selection.py

No GPU, no dataset, no embedding model. Exercises the math and the edge cases
that a full pipeline run would only reveal hours later:
  * posterior mean sits between the raw mean and the global prior, and the LCB
    is below the posterior mean and tightens with cluster size;
  * filtering honours the absolute thresholds and the max-LCB margin, and falls
    back to the top cluster when everything is filtered out;
  * quotas are integers, sum to ``total_paths``, are at least 1 per kept
    cluster, and never exceed the eligible candidate count;
  * MMR prefers the diverse path over a near-duplicate at lambda=0.7, degenerates
    to pure relevance at lambda=1, and is deterministic;
  * the legacy selector still equals its previous behaviour (Top-N inside the
    highest-mean cluster, ranked by centroid similarity).
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.build_ad_llm_self_discovery_dataset import (  # noqa: E402
    ClusterSelectionConfig,
    allocate_cluster_quotas,
    cluster_cot_path_embeddings,
    compute_cluster_posteriors,
    filter_cluster_stats,
    select_best_cluster_paths,
    select_cluster_paths,
)

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  [ OK ] {message}")
    else:
        print(f"  [FAIL] {message}")
        FAILURES.append(message)


def synthetic_clusters(
    spec: dict[int, tuple[int, float]],
) -> tuple[list[int], list[float]]:
    """(size, accuracy) per cluster -> (cluster_ids, scores)."""
    cluster_ids: list[int] = []
    scores: list[float] = []
    for cluster_id, (size, accuracy) in spec.items():
        correct = int(round(size * accuracy))
        cluster_ids.extend([cluster_id] * size)
        scores.extend([1.0] * correct + [0.0] * (size - correct))
    return cluster_ids, scores


def unit_vectors(ids: list[int], dim: int = 8, seed: int = 0) -> np.ndarray:
    """Slightly perturbed unit vectors so clusters are separable."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(max(ids) + 1, dim))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    vectors = np.asarray([base[i] + 0.05 * rng.normal(size=dim) for i in ids])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_posterior() -> None:
    print("posterior / LCB")
    config = ClusterSelectionConfig()
    cluster_ids, scores = synthetic_clusters({0: (200, 0.95), 1: (10, 0.5)})
    stats, distribution = compute_cluster_posteriors(cluster_ids, scores, config)
    check(len(stats) == 2, "one stat per cluster")
    check(abs(sum(distribution) - 1.0) < 1e-9, "global distribution sums to 1")
    big, small = stats[0], stats[1]
    check(big.posterior_mean < big.raw_mean, "large cluster shrinks toward the prior")
    check(small.posterior_mean > small.raw_mean, "weak cluster is pulled up by the prior")
    check(big.lcb < big.posterior_mean, "LCB below posterior mean (C0)")
    check(small.lcb < small.posterior_mean, "LCB below posterior mean (C1)")
    check(
        (big.posterior_mean - big.lcb) < (small.posterior_mean - small.lcb),
        "LCB is tighter for the larger cluster",
    )
    again, _ = compute_cluster_posteriors(cluster_ids, scores, config)
    check(again[0].lcb == big.lcb, "posterior sampling is deterministic for a fixed seed")


def test_filtering() -> None:
    print("filtering")
    config = ClusterSelectionConfig()
    cluster_ids, scores = synthetic_clusters({0: (300, 0.95), 1: (200, 0.80), 2: (20, 0.05)})
    stats, _ = compute_cluster_posteriors(cluster_ids, scores, config)
    kept = filter_cluster_stats(stats, config)
    check(0 in kept, "best cluster is kept")
    check(2 not in kept, "tiny bad cluster is filtered")
    loose = ClusterSelectionConfig(min_posterior=0.0, min_lcb=0.0, lcb_margin=1.0)
    kept_loose = filter_cluster_stats(stats, loose)
    check(len(kept_loose) == 3, "loose thresholds keep everything eligible")

    impossible = ClusterSelectionConfig(min_posterior=0.99, min_lcb=0.99)
    fallback = filter_cluster_stats(stats, impossible)
    check(fallback == [0], "impossible thresholds fall back to the top-LCB cluster")

    capped = ClusterSelectionConfig(max_selected_clusters=1)
    check(filter_cluster_stats(stats, capped) == [0], "max_selected_clusters truncates")

    empty_stats, _ = compute_cluster_posteriors([0, 0], [0.0, 0.0], config)
    check(filter_cluster_stats(empty_stats, config) == [], "no eligible cluster -> empty")


def test_quotas() -> None:
    print("quota allocation")
    config = ClusterSelectionConfig()
    cluster_ids, scores = synthetic_clusters({0: (400, 0.9), 1: (200, 0.85), 2: (100, 0.8)})
    stats, _ = compute_cluster_posteriors(cluster_ids, scores, config)
    kept = [0, 1, 2]
    quotas = allocate_cluster_quotas(stats, kept, config)
    check(sum(quotas.values()) == config.total_paths, "quotas sum to total_paths")
    check(all(value >= 1 for value in quotas.values()), "each kept cluster gets >= 1")
    check(
        all(quotas[cid] <= stats[cid].eligible for cid in kept),
        "quota never exceeds eligible candidates",
    )
    check(quotas[0] >= quotas[1] >= quotas[2], "larger/better clusters get more paths")

    tight = ClusterSelectionConfig(total_paths=2)
    quotas = allocate_cluster_quotas(stats, kept, tight)
    check(sum(quotas.values()) == 2, "total_paths < kept clusters still respects the budget")

    scarce_ids, scarce_scores = synthetic_clusters({0: (3, 1.0), 1: (200, 1.0)})
    scarce_stats, _ = compute_cluster_posteriors(scarce_ids, scarce_scores, config)
    quotas = allocate_cluster_quotas(scarce_stats, [0, 1], config)
    check(quotas[0] <= 3, "small cluster is capped by its eligible count")

    check(allocate_cluster_quotas(stats, [], config) == {}, "no kept clusters -> empty quota")


def _mmr_fixture() -> tuple[np.ndarray, list[int], list[float], list[str]]:
    """Three near-identical unit vectors plus one orthogonal vector."""
    dim = 8
    anchor = np.zeros(dim)
    anchor[0] = 1.0
    other = np.zeros(dim)
    other[1] = 1.0
    vectors = np.asarray(
        [
            anchor,
            anchor + 0.001 * np.asarray([0.0, 1.0] + [0.0] * (dim - 2)),
            anchor + 0.001 * np.asarray([0.0, 0.0, 1.0] + [0.0] * (dim - 3)),
            other,
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, [0, 0, 0, 0], ["a", "a'", "a''", "b"]


def test_mmr() -> None:
    print("MMR")
    vectors, cluster_ids, paths = _mmr_fixture()

    # Equal scores: diversity must break the near-duplicate.
    config = ClusterSelectionConfig(total_paths=2)
    selection = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 1.0], paths, 1, None, config
    )
    stat = selection.clusters[0]
    check(stat.selected_paths[0] in {"a", "a'", "a''"}, "first pick comes from the anchor group")
    check(stat.selected_paths[1] == "b", "second pick is the diverse path at equal scores")
    check(stat.selected_max_similarity[0] == 0.0, "first pick has no similarity penalty")
    check(
        stat.selected_max_similarity[1] < 0.2,
        f"second pick has low max-similarity ({stat.selected_max_similarity[1]:.3f})",
    )
    three = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 1.0], paths, 1, None,
        ClusterSelectionConfig(total_paths=3),
    )
    check(
        three.clusters[0].selected_max_similarity[2] > 0.99,
        "third pick is admitted only after the diverse path is taken",
    )

    # Score gap must protect quality: a 0.5 path does not win on diversity alone.
    gap = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 0.5], paths, 1, None,
        ClusterSelectionConfig(total_paths=2),
    )
    check(
        gap.clusters[0].selected_paths[1] in {"a", "a'", "a''"},
        "lambda=0.7 keeps quality: 0.5 path does not displace a 1.0 near-duplicate",
    )
    aggressive = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 0.5], paths, 1, None,
        ClusterSelectionConfig(total_paths=2, mmr_lambda=0.5),
    )
    check(
        aggressive.clusters[0].selected_paths[1] == "b",
        "lambda=0.5 lets the diverse 0.5 path win",
    )

    greedy = ClusterSelectionConfig(mmr_lambda=1.0, total_paths=2)
    selection = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 1.0], paths, 1, None, greedy
    )
    check(
        selection.clusters[0].selected_max_similarity[1] > 0.99,
        "lambda=1 degenerates to pure relevance (near-duplicate admitted)",
    )

    again = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 1.0], paths, 1, None, config
    )
    check(
        again.clusters[0].selected_indices == stat.selected_indices,
        "MMR selection is deterministic",
    )

    zero_only = ClusterSelectionConfig(mmr_min_score=1.0, total_paths=2)
    selection = select_cluster_paths(
        vectors, cluster_ids, [1.0, 1.0, 1.0, 0.5], paths, 1, None, zero_only
    )
    check(
        all(score == 1.0 for score in selection.clusters[0].selected_scores),
        "mmr_min_score excludes 0.5 candidates",
    )


def test_end_to_end_shapes() -> None:
    print("end-to-end selection")
    config = ClusterSelectionConfig()
    cluster_ids, scores = synthetic_clusters({0: (120, 0.95), 1: (80, 0.9)})
    vectors = unit_vectors(cluster_ids)
    paths = [f"path-{i}" for i in range(len(cluster_ids))]
    selection = select_cluster_paths(vectors, cluster_ids, scores, paths, 2, 0.31, config)
    check(selection.selection_mode == "multi", "mode recorded")
    check(selection.selected_k == 2, "selected_k preserved")
    check(len(selection.clusters) >= 1, "at least one cluster selected")
    check(
        len(selection.top_reasoning_paths)
        == sum(len(stat.selected_paths) for stat in selection.clusters),
        "top_reasoning_paths concatenates cluster selections",
    )
    check(
        len(selection.top_cosine_similarities) == len(selection.top_reasoning_paths),
        "similarity list matches path list",
    )
    check(
        selection.best_cluster_id == selection.clusters[0].cluster_id,
        "best_cluster_id is the highest-LCB kept cluster",
    )
    check(selection.global_score_distribution is not None, "global prior recorded")

    empty = select_cluster_paths(
        np.zeros((0, 0), dtype=np.float32), [], [], [], 0, None, config
    )
    check(empty.best_cluster_id == -1 and not empty.top_reasoning_paths, "empty input is safe")


def test_legacy_equivalence() -> None:
    print("legacy selector")
    cluster_ids, scores = synthetic_clusters({0: (60, 1.0), 1: (40, 0.0)})
    vectors = unit_vectors(cluster_ids)
    paths = [f"path-{i}" for i in range(len(cluster_ids))]
    import torch

    legacy = select_best_cluster_paths(
        torch.tensor(vectors), cluster_ids, scores, paths, selected_k=2,
        silhouette_score_value=0.2, top_n=5,
    )
    check(legacy.best_cluster_id == 0, "legacy picks the highest-mean cluster")
    check(len(legacy.top_reasoning_paths) == 5, "legacy returns top_n paths")
    check(legacy.selection_mode == "legacy", "legacy mode recorded")
    check(legacy.clusters == (), "legacy does not populate cluster stats")
    similarities = list(legacy.top_cosine_similarities)
    check(
        similarities == sorted(similarities, reverse=True),
        "legacy paths are ordered by centroid similarity",
    )

    from models.build_ad_llm_self_discovery_dataset import build_pattern_mining_prompt

    prompt = build_pattern_mining_prompt(legacy)
    check(
        "highest-ranked cluster" in prompt,
        "legacy prompt template is still used for legacy selections",
    )


def test_fixed_k() -> None:
    print("fixed K diagnostic")
    cluster_ids, _ = synthetic_clusters({i: (20, 0.5) for i in range(4)})
    vectors = unit_vectors(cluster_ids, seed=3)
    labels, k, _ = cluster_cot_path_embeddings(
        __import__("torch").tensor(vectors),
        distinct_path_count=len(set(cluster_ids)),
        min_k=2,
        max_k=8,
        silhouette_sample_size=200,
        random_state=42,
        fixed_k=3,
    )
    check(k == 3, "fixed_k is honoured")
    check(len(set(labels)) == 3, "fixed_k produces exactly K clusters")


def main() -> int:
    test_posterior()
    test_filtering()
    test_quotas()
    test_mmr()
    test_end_to_end_shapes()
    test_legacy_equivalence()
    test_fixed_k()
    print()
    if FAILURES:
        print(f"[FAIL] {len(FAILURES)} check(s) failed")
        return 1
    print("[ OK ] all IMP-001 checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
