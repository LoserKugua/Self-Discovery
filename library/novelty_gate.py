"""Novelty scores for the open-world gate, calibrated without any unseen-fault window.

Every score answers "how unlike the normal training windows is this window", larger being
stranger. Scores are fitted on ``D_tr`` only and are put on one scale by the empirical
distribution of out-of-fold ``D_tr`` NORMAL windows (time-ordered folds, so a slow drift
between days widens the reference instead of causing false alarms at test time):

    env      largest per-dimension excess over the 99.5 % normal envelope
    maha     Mahalanobis distance with Ledoit-Wolf shrinkage
    pca      reconstruction error outside the 90 % variance subspace
    iforest  isolation forest
    knn      distance to the fifth nearest normal window
    det      gradient boosting "any seen fault vs normal", blind to the fault type

``mix_*`` averages the calibrated ranks of several scores. The decision rule is
``escalate = router says fault or calibrated score > q``.

``familiarity`` answers the next question for an escalated window: does it resemble any seen
fault. It is the distance to the nearest training fault, on the scale of the distances
between training faults of different injections, so several windows cut from one injection
do not make the reference look closer than a new fault of a seen type would be.

    python -m library.novelty_gate --selftest
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

UNSUPERVISED = ("env", "maha", "pca", "iforest", "knn")
SCORES = (*UNSUPERVISED, "det")
MIXES: Dict[str, Tuple[str, ...]] = {
    "mix_unsup": ("maha", "pca", "iforest", "knn"),
    "mix_env_knn": ("env", "knn"),
    "mix_det_knn": ("det", "knn"),
    "mix_all": SCORES,
}


# The same mixes, but a window must stand out from every time block of the training normals.
ROBUST = tuple(f"{name}_blocks" for name in MIXES)


def feature_names(graphs: Sequence[Any]) -> List[str]:
    names = {str(n) for g in graphs for n in g.dimension_names}
    names |= {str(n) for g in graphs for n in (g.p1_features or {})}
    return sorted(names)


def feature_matrix(graphs: Sequence[Any], names: Sequence[str]) -> np.ndarray:
    rows = []
    for graph in graphs:
        lookup = dict(zip(graph.dimension_names, graph.signature))
        lookup.update(graph.p1_features or {})
        rows.append([float(lookup.get(n, 0.0)) for n in names])
    raw = np.nan_to_num(np.asarray(rows, dtype=float), posinf=1e6, neginf=-1e6)
    return np.sign(raw) * np.log1p(np.abs(raw))


def time_folds(stamps: Sequence[str], folds: int = 5) -> np.ndarray:
    """Contiguous blocks in time order."""
    order = np.argsort(np.asarray(stamps, dtype=str), kind="stable")
    out = np.empty(len(order), dtype=int)
    out[order] = np.arange(len(order)) * folds // max(len(order), 1)
    return out


class Scorer:
    """All raw scores fitted on normal rows (``det`` also on seen-fault rows)."""

    def __init__(self, normal: np.ndarray, faults: np.ndarray, seed: int = 0) -> None:
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
        from sklearn.neighbors import NearestNeighbors

        self.center = np.median(normal, axis=0)
        spread = np.percentile(normal, 95, axis=0) - np.percentile(normal, 5, axis=0)
        # A dimension that is constant in normal windows keeps a unit scale in log space.
        self.scale = np.where(spread > 1e-6, spread, 1.0)
        z = self._z(normal)
        self.median = np.median(normal, axis=0)
        self.high = np.percentile(normal, 99.5, axis=0)
        self.width = np.maximum(self.high - self.median, 0.25)
        self.cov = LedoitWolf().fit(z)
        self.pca = PCA(n_components=0.9, svd_solver="full").fit(z)
        self.forest = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(z)
        self.knn = NearestNeighbors(n_neighbors=5).fit(z)
        self.det = None
        if len(faults):
            x = np.vstack([normal, faults])
            y = np.r_[np.zeros(len(normal)), np.ones(len(faults))]
            self.det = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0,
                random_state=seed).fit(x, y)

    def _z(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.center) / self.scale, -8.0, 8.0)

    def raw(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        z = self._z(x)
        residual = z - self.pca.inverse_transform(self.pca.transform(z))
        return {
            "env": ((x - self.high) / self.width).max(axis=1),
            "maha": self.cov.mahalanobis(z),
            "pca": (residual ** 2).sum(axis=1),
            "iforest": -self.forest.score_samples(z),
            "knn": self.knn.kneighbors(z)[0][:, -1],
            "det": (self.det.predict_proba(x)[:, 1] if self.det is not None
                    else np.zeros(len(x))),
        }


def calibrated_rank(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of reference normals below the value; above the maximum it keeps growing."""
    ordered = np.sort(reference)
    rank = np.searchsorted(ordered, values, side="right") / (len(ordered) + 1)
    spread = max(float(ordered[-1] - np.median(ordered)), 1e-9)
    beyond = np.clip((values - ordered[-1]) / spread, 0.0, 10.0)
    return rank + np.where(values > ordered[-1], beyond, 0.0)


def fit_transform(
    normal: np.ndarray, normal_stamps: Sequence[str], faults: np.ndarray,
    targets: Mapping[str, np.ndarray], folds: int = 5, seed: int = 0,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Calibrated scores of every target matrix, plus ``oof`` for the training normals."""
    block = time_folds(normal_stamps, folds)
    fault_block = np.random.default_rng(seed).integers(0, folds, len(faults))
    oof = {name: np.empty(len(normal)) for name in SCORES}
    for fold in range(folds):
        held = block == fold
        part = Scorer(normal[~held], faults[fault_block != fold], seed).raw(normal[held])
        for name in SCORES:
            oof[name][held] = part[name]
    final = Scorer(normal, faults, seed)
    raw = {key: final.raw(x) for key, x in targets.items()}
    raw["oof"] = oof
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for key, table in raw.items():
        out[key] = {name: calibrated_rank(oof[name], table[name]) for name in SCORES}
    # A mean of ranks is not uniform any more, so the mixes are calibrated once again.
    means = {key: {mix: np.mean([np.minimum(t[p], 2.0) for p in parts], axis=0)
                   for mix, parts in MIXES.items()} for key, t in out.items()}
    for key in out:
        for mix in MIXES:
            out[key][mix] = calibrated_rank(means["oof"][mix], means[key][mix])
            out[key][f"{mix}_blocks"] = np.min([
                calibrated_rank(means["oof"][mix][block == b], means[key][mix])
                for b in np.unique(block)], axis=0)
    return out


def same_injection(
    keys_a: Sequence[Tuple[str, float]], keys_b: Sequence[Tuple[str, float]],
    gap_seconds: float = 1200.0,
) -> np.ndarray:
    """Pairs with equal ``type|entity`` label that start within ``gap_seconds``."""
    names_a, names_b = (np.array([k for k, _ in keys]) for keys in (keys_a, keys_b))
    time_a, time_b = (np.array([t for _, t in keys], dtype=float) for keys in (keys_a, keys_b))
    return ((names_a[:, None] == names_b[None])
            & (np.abs(time_a[:, None] - time_b[None]) <= gap_seconds))


def familiarity(
    normal: np.ndarray, faults: np.ndarray, fault_keys: Sequence[Tuple[str, float]],
    target: np.ndarray, target_keys: Sequence[Tuple[str, float]],
) -> Dict[str, np.ndarray]:
    """Calibrated distance to the nearest seen fault; larger is less familiar.

    ``fam`` uses every training fault. ``fam_strict`` ignores faults of the window's own
    injection and ``shared`` marks the windows that have one; both need labels and serve
    evaluation only.
    """
    both = np.vstack([normal, faults])
    spread = np.percentile(both, 95, axis=0) - np.percentile(both, 5, axis=0)
    scale = np.where(spread > 1e-6, spread, 1.0)
    center = np.median(normal, axis=0)

    def distances(x: np.ndarray) -> np.ndarray:
        a, b = (np.clip((m - center) / scale, -5.0, 5.0) for m in (x, faults))
        return np.linalg.norm(a[:, None] - b[None], axis=2)

    own = distances(faults)
    own[same_injection(fault_keys, fault_keys)] = np.inf
    nearest = own.min(axis=1)
    reference = nearest[np.isfinite(nearest)]
    table = distances(target)
    shared = same_injection(target_keys, fault_keys)
    strict = np.where(shared, np.inf, table).min(axis=1)
    strict = np.where(np.isfinite(strict), strict, table.max())
    return {"fam": calibrated_rank(reference, table.min(axis=1)),
            "fam_strict": calibrated_rank(reference, strict),
            "shared": shared.any(axis=1)}


def selftest() -> int:
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(400, 8))
    faults = rng.normal(size=(80, 8))
    faults[:, 0] += 6
    novel = rng.normal(size=(60, 8))
    novel[:, 3] += 9
    fresh = rng.normal(size=(300, 8))
    stamps = [f"{i:05d}" for i in range(400)]
    table = fit_transform(normal, stamps, faults, {"novel": novel, "fresh": fresh})
    again = fit_transform(normal, stamps, faults, {"novel": novel, "fresh": fresh})
    for name in (*SCORES, *MIXES, *ROBUST):
        assert np.array_equal(table["novel"][name], again["novel"][name]), name
        false_alarm = float((table["fresh"][name] > 0.98).mean())
        assert false_alarm < 0.07, (name, false_alarm)
    for name in ("env", "maha", "pca", "knn", "mix_unsup"):
        assert float((table["novel"][name] > 0.98).mean()) > 0.9, name
    assert float((table["novel"]["det"] > 0.98).mean()) < 0.5  # blind to a new direction
    blocks = time_folds(["b", "a", "d", "c"], 2)
    assert blocks.tolist() == [0, 0, 1, 1]
    keys = [(f"A|{i // 4}", 0.0) for i in range(80)]
    fam = familiarity(normal, faults, keys, np.vstack([faults[:20], novel[:20]]),
                      [*keys[:20], *[("B|x", 0.0)] * 20])
    assert fam["shared"].tolist() == [True] * 20 + [False] * 20
    assert (fam["fam"][:20] == 0).all() and np.median(fam["fam_strict"][:20]) < 0.8
    assert np.median(fam["fam"][20:]) > 0.9
    print("[novelty] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
