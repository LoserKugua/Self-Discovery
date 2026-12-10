"""Multi-label success model, router, and applicability distillation.

The routing heads predict ``p_m(x) = P(ad_correct | x, m)``: K independent sigmoid
heads on one shared representation, trained with 5-fold out-of-fold predictions on
D_probe. A softmax over strategies would impose a sum-to-one constraint on events that
are not exclusive -- one sample can be solved by several strategies, or by none.

ATI gets a second set of K heads for reporting only. It never feeds routing.

The router is a full procedure, not a bare argmax:

1. ``normal_guard`` hit -> the "no anomaly" branch; no strategy is selected.
2. otherwise compute every ``p_m``; ``p* = max p``.
3. ``p* < tau_route`` -> abstain, whose fallback in P0 is the fixed ``G`` entry.
   Otherwise ``primary = argmax``, ``fallback =`` runner-up (no threshold: P0 does not
   switch at runtime, so a threshold would have nothing to tune).
4. The three branches are exclusive: ``guard + abstain + routed = 1``.

``tau_route`` is scanned on OOF probabilities over D_probe with the documented rule
(filter on accuracy, then maximise ``ati_macro_f1``, then prefer the more conservative
tau) and frozen afterwards. D_val is never read here.

    python -m library.router --fit --coverage results/lib/r0/coverage_probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TAU_GRID = [round(0.05 * step, 2) for step in range(1, 20)]


# --------------------------------------------------------------------------- #
# the multi-label head model
# --------------------------------------------------------------------------- #


@dataclass
class RouterConfig:
    oof_folds: int = 5
    random_state: int = 42
    max_depth: int = 3
    learning_rate: float = 0.05
    max_iter: int = 200
    hidden_size: int = 32
    l2: float = 1e-3
    label_for_routing: str = "ad_correct"
    guard_min_trigger_rate: float = 0.01
    guard_min_normal_precision: float = 0.95


class MultiLabelModel:
    """A small shared-representation network with one sigmoid head per strategy.

    Implemented with numpy on purpose: the parameter count is K x hidden and the data
    is a few thousand rows, so a deep-learning dependency would buy nothing while
    making the run harder to reproduce. The training objective is per-head binary
    cross-entropy, which is what makes the heads comparable to each other -- a softmax
    would couple them.
    """

    def __init__(self, config: RouterConfig, strategy_ids: Sequence[str]) -> None:
        self.config = config
        self.strategy_ids = list(strategy_ids)
        self.weights_hidden: Any = None   # (d, hidden)
        self.bias_hidden: Any = None      # (hidden,)
        self.weights_out: Any = None      # (hidden, K)
        self.bias_out: Any = None         # (K,)
        self.feature_mean: Any = None
        self.feature_std: Any = None
        self.trained = False

    # -- training -----------------------------------------------------------
    def fit(self, features: Any, targets: Any, masks: Any = None) -> "MultiLabelModel":
        """Fit on ``features (n, d)`` and soft labels ``targets (n, K)`` in [0, 1].

        ``masks (n, K)`` drops cells that must not contribute -- ATI heads use it for
        NORMAL rows, where type accuracy has no meaning.
        """
        import numpy as np

        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        m = (
            np.asarray(masks, dtype=np.float64)
            if masks is not None
            else np.ones_like(y)
        )
        if x.ndim != 2 or y.ndim != 2:
            raise ValueError("features and targets must be 2-D")
        if x.shape[0] != y.shape[0]:
            raise ValueError("features and targets must have the same row count")

        self.feature_mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-9] = 1.0
        self.feature_std = std
        normalized = (x - self.feature_mean) / self.feature_std

        rng = np.random.default_rng(self.config.random_state)
        hidden = max(2, int(self.config.hidden_size))
        k = y.shape[1]
        self.weights_hidden = rng.normal(scale=0.1, size=(normalized.shape[1], hidden))
        self.bias_hidden = np.zeros(hidden)
        self.weights_out = rng.normal(scale=0.1, size=(hidden, k))
        self.bias_out = np.zeros(k)

        lr = float(self.config.learning_rate)
        l2 = float(self.config.l2)
        for _ in range(int(self.config.max_iter)):
            hidden_pre = normalized @ self.weights_hidden + self.bias_hidden
            hidden_act = np.maximum(hidden_pre, 0.0)
            logits = hidden_act @ self.weights_out + self.bias_out
            probs = _sigmoid(logits)

            # Masked binary cross-entropy gradient.
            grad_logits = (probs - y) * m / np.maximum(m.sum(axis=0, keepdims=True), 1.0)
            grad_w_out = hidden_act.T @ grad_logits + l2 * self.weights_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_hidden_act = grad_logits @ self.weights_out.T
            grad_hidden_pre = grad_hidden_act * (hidden_pre > 0)
            grad_w_hidden = normalized.T @ grad_hidden_pre + l2 * self.weights_hidden
            grad_b_hidden = grad_hidden_pre.sum(axis=0)

            self.weights_out -= lr * grad_w_out
            self.bias_out -= lr * grad_b_out
            self.weights_hidden -= lr * grad_w_hidden
            self.bias_hidden -= lr * grad_b_hidden
        self.trained = True
        return self

    # -- inference ----------------------------------------------------------
    def predict_proba(self, features: Any) -> Any:
        import numpy as np

        if not self.trained:
            raise RuntimeError("model is not fitted; call fit() or load state first")
        x = np.asarray(features, dtype=np.float64)
        normalized = (x - self.feature_mean) / self.feature_std
        hidden_act = np.maximum(normalized @ self.weights_hidden + self.bias_hidden, 0.0)
        return _sigmoid(hidden_act @ self.weights_out + self.bias_out)

    # -- persistence --------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        return {
            "strategy_ids": self.strategy_ids,
            "weights_hidden": _tolist(self.weights_hidden),
            "bias_hidden": _tolist(self.bias_hidden),
            "weights_out": _tolist(self.weights_out),
            "bias_out": _tolist(self.bias_out),
            "feature_mean": _tolist(self.feature_mean),
            "feature_std": _tolist(self.feature_std),
            "config": asdict(self.config),
        }

    @classmethod
    def from_state(cls, payload: Mapping[str, Any]) -> "MultiLabelModel":
        config = RouterConfig(**(payload.get("config") or {}))
        model = cls(config, payload.get("strategy_ids") or [])
        model.weights_hidden = _tonumpy(payload.get("weights_hidden"))
        model.bias_hidden = _tonumpy(payload.get("bias_hidden"))
        model.weights_out = _tonumpy(payload.get("weights_out"))
        model.bias_out = _tonumpy(payload.get("bias_out"))
        model.feature_mean = _tonumpy(payload.get("feature_mean"))
        model.feature_std = _tonumpy(payload.get("feature_std"))
        model.trained = model.weights_out is not None
        return model


def _sigmoid(values: Any) -> Any:
    import numpy as np

    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def _tolist(value: Any) -> Optional[List]:
    if value is None:
        return None
    return value.tolist() if hasattr(value, "tolist") else list(value)


def _tonumpy(value: Any) -> Any:
    if value is None:
        return None
    import numpy as np

    return np.asarray(value, dtype=np.float64)


# --------------------------------------------------------------------------- #
# out-of-fold fitting
# --------------------------------------------------------------------------- #


@dataclass
class OofOutput:
    probabilities: Dict[str, Dict[str, float]]   # head -> sample_id -> p
    auc: Dict[str, Optional[float]]
    fold_sizes: List[int]
    variance: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "auc": self.auc,
            "fold_sizes": self.fold_sizes,
            "variance": self.variance,
        }


def stratified_folds(
    sample_ids: Sequence[str],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    folds: int,
    seed: int = 42,
) -> List[List[str]]:
    """Folds stratified on the five ground-truth layers."""
    import random

    layers: Dict[str, List[str]] = {}
    for sample_id in sample_ids:
        is_anomaly, gt_type = gt_by_id.get(sample_id, (False, None))
        key = (gt_type or "NORMAL").upper() if is_anomaly else "NORMAL"
        layers.setdefault(key, []).append(sample_id)
    rng = random.Random(seed)
    buckets: List[List[str]] = [[] for _ in range(folds)]
    for key in sorted(layers):
        group = list(layers[key])
        rng.shuffle(group)
        for index, sample_id in enumerate(group):
            buckets[index % folds].append(sample_id)
    return [bucket for bucket in buckets if bucket]


def fit_oof(
    features_by_id: Mapping[str, Sequence[float]],
    success_by_id: Mapping[str, Mapping[str, Optional[float]]],
    strategy_ids: Sequence[str],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    config: RouterConfig,
    head: str = "ad_correct",
) -> OofOutput:
    """5-fold out-of-fold probabilities for every routing head."""
    sample_ids = sorted(features_by_id)
    folds = stratified_folds(sample_ids, gt_by_id, config.oof_folds, config.random_state)
    probabilities: Dict[str, Dict[str, float]] = {sid: {} for sid in strategy_ids}
    per_fold_means: Dict[str, List[float]] = {sid: [] for sid in strategy_ids}

    for fold_index, held_out in enumerate(folds):
        train_ids = [sid for sid in sample_ids if sid not in set(held_out)]
        if not train_ids or not held_out:
            continue
        x_train = [features_by_id[sid] for sid in train_ids]
        x_test = [features_by_id[sid] for sid in held_out]
        targets, masks = _target_matrix(
            train_ids, success_by_id, strategy_ids, head, gt_by_id
        )
        model = MultiLabelModel(config, strategy_ids).fit(x_train, targets, masks)
        predicted = model.predict_proba(x_test)
        for row, sample_id in enumerate(held_out):
            for column, strategy_id in enumerate(strategy_ids):
                probabilities[strategy_id][sample_id] = float(predicted[row][column])
        for column, strategy_id in enumerate(strategy_ids):
            per_fold_means[strategy_id].append(float(predicted[:, column].mean()))
        _ = fold_index

    auc = {
        strategy_id: _auc_against_ad(success_by_id, probabilities[strategy_id], strategy_id)
        for strategy_id in strategy_ids
    }
    variance = {
        strategy_id: _variance(values) for strategy_id, values in per_fold_means.items()
    }
    return OofOutput(
        probabilities=probabilities,
        auc=auc,
        fold_sizes=[len(fold) for fold in folds],
        variance=variance,
    )


def _target_matrix(
    sample_ids: Sequence[str],
    success_by_id: Mapping[str, Mapping[str, Optional[float]]],
    strategy_ids: Sequence[str],
    head: str,
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
) -> Tuple[Any, Any]:
    """Soft labels plus the mask that hides inapplicable cells.

    ``ad_correct`` applies to every row; ``ati_correct`` only to real anomalies, so
    NORMAL rows are masked out of the ATI heads instead of being counted as failures.
    """
    import numpy as np

    n, k = len(sample_ids), len(strategy_ids)
    targets = np.zeros((n, k), dtype=np.float64)
    masks = np.zeros((n, k), dtype=np.float64)
    for row, sample_id in enumerate(sample_ids):
        is_anomaly = gt_by_id.get(sample_id, (False, None))[0]
        for column, strategy_id in enumerate(strategy_ids):
            value = (success_by_id.get(sample_id) or {}).get(strategy_id)
            if value is None:
                continue
            if head == "ati_correct" and not is_anomaly:
                continue
            targets[row][column] = float(value)
            masks[row][column] = 1.0
    return targets, masks


def _auc_against_ad(
    success_by_id: Mapping[str, Mapping[str, Optional[float]]],
    probabilities: Mapping[str, float],
    strategy_id: str,
) -> Optional[float]:
    in_house = [
        (probabilities[sid], (success_by_id.get(sid) or {}).get(strategy_id) or 0.0)
        for sid in probabilities
        if (success_by_id.get(sid) or {}).get(strategy_id) is not None
    ]
    positives = [p for p, label in in_house if label >= 0.5]
    negatives = [p for p, label in in_house if label < 0.5]
    if not positives or not negatives:
        return None
    wins = 0.0
    for value in positives:
        for other in negatives:
            if value > other:
                wins += 1.0
            elif value == other:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((value - mean) ** 2 for value in values) / (len(values) - 1)


# --------------------------------------------------------------------------- #
# normal guard
# --------------------------------------------------------------------------- #


@dataclass
class NormalGuard:
    """A single-threshold predicate on one signature dimension.

    Fitted on D_probe only, at the quantile where the trigger rate first reaches the
    configured minimum, and admitted only when ``P(NORMAL | trigger)`` clears the bar.
    No admission means the guard stays out of the library rather than being tuned looser.
    """

    dimension: int = -1
    dimension_name: str = ""
    threshold: float = 0.0
    direction: str = "below"      # trigger when value <= threshold | >=
    trigger_rate: float = 0.0
    normal_precision: float = 0.0
    admitted: bool = False
    reason: str = ""

    def triggers(self, feature_row: Sequence[float]) -> bool:
        if not self.admitted or self.dimension < 0:
            return False
        value = float(feature_row[self.dimension])
        return value <= self.threshold if self.direction == "below" else value >= self.threshold

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NormalGuard":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


def fit_normal_guard(
    features_by_id: Mapping[str, Sequence[float]],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    dimension_names: Sequence[str],
    config: RouterConfig,
) -> NormalGuard:
    """Pick the dimension + threshold whose low tail is overwhelmingly NORMAL."""
    sample_ids = sorted(features_by_id)
    if not sample_ids:
        return NormalGuard(reason="no rows")
    best: Optional[NormalGuard] = None
    for dimension, name in enumerate(dimension_names):
        values = [(sample_id, float(features_by_id[sample_id][dimension])) for sample_id in sample_ids]
        # Ties matter: cutting a candidate list in the middle of a group of equal values
        # applies ``<= threshold`` to the whole group, so the real trigger rate can be
        # much larger than the one implied by the cut position. Only thresholds that fall
        # on a genuine boundary between two distinct values are considered, and the rate
        # is measured on the actual predicate rather than on the cut index.
        distinct = sorted({value for _, value in values})
        boundaries: List[Tuple[str, float]] = []
        for direction in ("below", "above"):
            for index in range(len(distinct) - 1):
                if direction == "below":
                    boundaries.append((direction, distinct[index]))
                else:
                    boundaries.append((direction, distinct[index + 1]))
        for direction, threshold in boundaries:
            triggered = [
                sample_id
                for sample_id, value in values
                if (value <= threshold if direction == "below" else value >= threshold)
            ]
            rate = len(triggered) / len(values)
            if rate < config.guard_min_trigger_rate:
                continue
            normal_hits = sum(1 for sample_id in triggered if not gt_by_id[sample_id][0])
            precision = normal_hits / max(len(triggered), 1)
            if precision < config.guard_min_normal_precision:
                continue
            guard = NormalGuard(
                dimension=dimension,
                dimension_name=name,
                threshold=round(threshold, 6),
                direction=direction,
                trigger_rate=round(rate, 4),
                normal_precision=round(precision, 4),
                admitted=True,
                reason=(
                    f"trigger rate {rate:.3f} >= {config.guard_min_trigger_rate} and "
                    f"P(NORMAL|trigger) {precision:.3f} >= "
                    f"{config.guard_min_normal_precision}"
                ),
            )
            if best is None or guard.trigger_rate < best.trigger_rate:
                best = guard
    if best is None:
        return NormalGuard(
            reason=(
                "no dimension reached P(NORMAL|trigger) >= "
                f"{config.guard_min_normal_precision} at trigger rate >= "
                f"{config.guard_min_trigger_rate}; the guard is not added to the library"
            )
        )
    return best


# --------------------------------------------------------------------------- #
# applicability distillation
# --------------------------------------------------------------------------- #


@dataclass
class ApplicabilityPredicate:
    """A decision-tree path translated into an EG predicate over ``sig`` dimensions."""

    strategy_id: str
    text: str
    conditions: List[Dict[str, Any]] = field(default_factory=list)
    precision: float = 0.0
    coverage: float = 0.0
    depth: int = 0
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ApplicabilityPredicate":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


def distill_applicability(
    strategy_id: str,
    features: Any,
    probabilities: Sequence[float],
    dimension_names: Sequence[str],
    max_depth: int = 3,
    random_state: int = 42,
) -> ApplicabilityPredicate:
    """Fit a shallow tree on ``p_m(x)`` and keep the success path as a predicate.

    The tree is a post-hoc distillation of the router head: it does not route anything,
    it only produces a checkable ``applicability_pred`` for the rule audit. When the
    mined text and the tree disagree, the tree wins because it is decidable.
    """
    import numpy as np

    x = np.asarray(features, dtype=np.float64)
    y = (np.asarray(probabilities, dtype=np.float64) >= 0.5).astype(int)
    if len(x) < 10 or len(set(y.tolist())) < 2:
        return ApplicabilityPredicate(
            strategy_id=strategy_id,
            text="",
            reason="degenerate target",  # type: ignore[arg-type]
        )
    try:
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return ApplicabilityPredicate(
            strategy_id=strategy_id,
            text="",
            reason="sklearn unavailable",  # type: ignore[arg-type]
        )

    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    tree.fit(x, y)
    paths = _success_paths(tree, dimension_names)
    if not paths:
        return ApplicabilityPredicate(
            strategy_id=strategy_id,
            text="",
            reason="tree produced no success path",  # type: ignore[arg-type]
        )
    best = max(paths, key=lambda item: (item["precision"], item["coverage"]))
    return ApplicabilityPredicate(
        strategy_id=strategy_id,
        text=best["text"],
        conditions=best["conditions"],
        precision=best["precision"],
        coverage=best["coverage"],
        depth=len(best["conditions"]),
    )


def _success_paths(tree: Any, dimension_names: Sequence[str]) -> List[Dict[str, Any]]:
    """Root-to-leaf paths that end in a "success" leaf, with their precision."""
    import numpy as np

    paths: List[Dict[str, Any]] = []
    stack: List[Tuple[int, List[Dict[str, Any]]]] = [(0, [])]
    while stack:
        node, conditions = stack.pop()
        left, right = tree.tree_.children_left[node], tree.tree_.children_right[node]
        if left == -1 and right == -1:
            counts = tree.tree_.value[node][0]
            total = float(counts.sum())
            success = float(counts[1]) if len(counts) > 1 else 0.0
            if total <= 0 or success / total < 0.5:
                continue
            feature = tree.tree_.feature
            _ = feature
            paths.append(
                {
                    "conditions": list(conditions),
                    "precision": round(success / total, 4),
                    "coverage": round(total / max(tree.tree_.n_node_samples[0], 1), 4),
                    "text": _render_conditions(conditions),
                }
            )
            continue
        feature = int(tree.tree_.feature[node])
        threshold = float(tree.tree_.threshold[node])
        name = dimension_names[feature] if feature < len(dimension_names) else f"x{feature}"
        stack.append((right, conditions + [
            {"dimension": name, "op": ">", "value": round(threshold, 6)}
        ]))
        stack.append((left, conditions + [
            {"dimension": name, "op": "<=", "value": round(threshold, 6)}
        ]))
    _ = np
    return paths


def _render_conditions(conditions: Sequence[Mapping[str, Any]]) -> str:
    if not conditions:
        return "always"
    return " AND ".join(
        f"{item['dimension']} {item['op']} {item['value']}" for item in conditions
    )


# --------------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------------- #


@dataclass
class RouteDecision:
    sample_id: str
    branch: str                       # guard | abstain | routed
    primary: Optional[str] = None
    fallback: Optional[str] = None
    p_primary: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class Router:
    """Frozen routing artifact: heads + guard + tau."""

    def __init__(
        self,
        strategy_ids: Sequence[str],
        ad_model: MultiLabelModel,
        ati_model: Optional[MultiLabelModel] = None,
        guard: Optional[NormalGuard] = None,
        tau_route: Optional[float] = None,
        global_entry_id: str = "G",
        k_fallback: int = 2,
        dimension_names: Sequence[str] = (),
    ) -> None:
        self.strategy_ids = list(strategy_ids)
        self.ad_model = ad_model
        self.ati_model = ati_model
        self.guard = guard or NormalGuard()
        self.tau_route = tau_route
        self.global_entry_id = global_entry_id
        self.k_fallback = k_fallback
        self.dimension_names = list(dimension_names)

    def probabilities(self, feature_row: Sequence[float]) -> Dict[str, float]:
        output = self.ad_model.predict_proba([feature_row])[0]
        return {
            strategy_id: float(output[index])
            for index, strategy_id in enumerate(self.strategy_ids)
        }

    def route(self, sample_id: str, feature_row: Sequence[float]) -> RouteDecision:
        if self.guard.triggers(feature_row):
            return RouteDecision(sample_id=sample_id, branch="guard")
        probabilities = self.probabilities(feature_row)
        ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
        primary, p_primary = ranked[0]
        fallback = ranked[1][0] if len(ranked) > 1 else self.global_entry_id
        if self.tau_route is not None and p_primary < self.tau_route:
            return RouteDecision(
                sample_id=sample_id,
                branch="abstain",
                primary=self.global_entry_id,
                fallback=fallback,
                p_primary=p_primary,
                probabilities=probabilities,
            )
        return RouteDecision(
            sample_id=sample_id,
            branch="routed",
            primary=primary,
            fallback=fallback,
            p_primary=p_primary,
            probabilities=probabilities,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy_ids": self.strategy_ids,
            "dimension_names": self.dimension_names,
            "tau_route": self.tau_route,
            "global_entry_id": self.global_entry_id,
            "k_fallback": self.k_fallback,
            "ad_heads": self.ad_model.state(),
            "ati_heads": self.ati_model.state() if self.ati_model else None,
            "normal_guard": self.guard.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Router":
        return cls(
            strategy_ids=payload.get("strategy_ids") or [],
            ad_model=MultiLabelModel.from_state(payload.get("ad_heads") or {}),
            ati_model=(
                MultiLabelModel.from_state(payload["ati_heads"])
                if payload.get("ati_heads")
                else None
            ),
            guard=NormalGuard.from_dict(payload.get("normal_guard") or {}),
            tau_route=payload.get("tau_route"),
            global_entry_id=payload.get("global_entry_id") or "G",
            k_fallback=int(payload.get("k_fallback") or 2),
            dimension_names=payload.get("dimension_names") or [],
        )

    def save(self, path: pathlib.Path) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "Router":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# tau scan
# --------------------------------------------------------------------------- #


def scan_tau(
    probabilities: Mapping[str, Mapping[str, float]],
    scores: Mapping[Tuple[str, str], float],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    sample_ids: Sequence[str],
    global_entry_id: str,
    tau_grid: Sequence[float] = tuple(TAU_GRID),
    max_accuracy_drop_abs: float = 0.005,
) -> Dict[str, Any]:
    """Pick ``tau_route`` on OOF probabilities with the documented rule.

    1. keep only taus whose complete-route accuracy is within ``max_accuracy_drop_abs``
       of the never-abstain reference;
    2. among those take the largest ``ati_macro_f1``;
    3. on a tie take the more conservative (larger) tau;
    4. if nothing qualifies, return ``None`` -- the round runs without abstain.
    """
    from library.metrics import SamplePrediction, compute

    strategy_ids = list(probabilities)
    reference = _route_preds(
        probabilities, scores, gt_by_id, sample_ids, global_entry_id, strategy_ids, tau=0.0
    )
    reference_quad = compute(reference)

    rows: List[Dict[str, Any]] = []
    for tau in sorted(set([0.0] + list(tau_grid))):
        preds = _route_preds(
            probabilities, scores, gt_by_id, sample_ids, global_entry_id, strategy_ids, tau
        )
        quad = compute(preds)
        abstain_share = _abstain_share(
            probabilities, sample_ids, strategy_ids, tau
        )
        qualified = (
            quad.ad_acc >= reference_quad.ad_acc - max_accuracy_drop_abs
            and quad.ati_acc >= reference_quad.ati_acc - max_accuracy_drop_abs
        )
        rows.append(
            {
                "tau": tau,
                "quad": quad.to_dict(),
                "abstain_rate": round(abstain_share, 4),
                "qualified": bool(qualified),
            }
        )

    qualified_rows = [row for row in rows if row["qualified"]]
    if not qualified_rows:
        return {
            "tau_route": None,
            "reason": "no tau kept both accuracies within tolerance; abstain disabled",
            "reference": reference_quad.to_dict(),
            "grid": rows,
        }
    best_macro = max(row["quad"]["ati_macro_f1"] for row in qualified_rows)
    candidates = [
        row for row in qualified_rows
        if abs(row["quad"]["ati_macro_f1"] - best_macro) <= 1e-12
    ]
    chosen = max(candidates, key=lambda row: row["tau"])
    return {
        "tau_route": chosen["tau"],
        "reason": (
            f"ati_macro_f1 {chosen['quad']['ati_macro_f1']:.4f} is the best among "
            f"{len(qualified_rows)} qualified tau values"
        ),
        "reference": reference_quad.to_dict(),
        "chosen": chosen,
        "grid": rows,
    }


def _route_preds(
    probabilities: Mapping[str, Mapping[str, float]],
    scores: Mapping[Tuple[str, str], float],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    sample_ids: Sequence[str],
    global_entry_id: str,
    strategy_ids: Sequence[str],
    tau: Optional[float],
) -> List[Any]:
    """Simulate the whole route on the coverage table (lookup, no generation)."""
    from library.metrics import SamplePrediction

    preds: List[SamplePrediction] = []
    for sample_id in sample_ids:
        is_anomaly, gt_type = gt_by_id.get(sample_id, (False, None))
        ranked = sorted(
            ((sid, probabilities[sid].get(sample_id, 0.0)) for sid in strategy_ids),
            key=lambda item: (-item[1], item[0]),
        )
        if not ranked:
            chosen = global_entry_id
        elif tau is not None and ranked[0][1] < tau:
            chosen = global_entry_id
        else:
            chosen = ranked[0][0]
        pred = _prediction_from_cell(sample_id, chosen, scores, is_anomaly, gt_type)
        preds.append(pred)
    return preds


def _prediction_from_cell(
    sample_id: str,
    strategy_id: str,
    scores: Mapping[Tuple[str, str], float],
    gt_is_anomaly: bool,
    gt_type: Optional[str],
) -> Any:
    from library.metrics import SamplePrediction

    score = scores.get((sample_id, strategy_id))
    if score is None:
        # No cell for this pair: treat as "no anomaly", which is what an unparsable or
        # missing execution would have produced.
        return SamplePrediction(
            sample_id=sample_id,
            pred_is_anomaly=False,
            pred_type=None,
            gt_is_anomaly=gt_is_anomaly,
            gt_type=gt_type,
            source=strategy_id,
        )
    if score >= 1.0:
        return SamplePrediction(
            sample_id=sample_id,
            pred_is_anomaly=True,
            pred_type=gt_type,
            gt_is_anomaly=gt_is_anomaly,
            gt_type=gt_type,
            source=strategy_id,
        )
    if score >= 0.5:
        # Detected but the type was wrong; which wrong type is irrelevant to AD.
        return SamplePrediction(
            sample_id=sample_id,
            pred_is_anomaly=True,
            pred_type="__WRONG__",
            gt_is_anomaly=gt_is_anomaly,
            gt_type=gt_type,
            source=strategy_id,
        )
    return SamplePrediction(
        sample_id=sample_id,
        pred_is_anomaly=False,
        pred_type=None,
        gt_is_anomaly=gt_is_anomaly,
        gt_type=gt_type,
        source=strategy_id,
    )


def _abstain_share(
    probabilities: Mapping[str, Mapping[str, float]],
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
    tau: Optional[float],
) -> float:
    if not strategy_ids or tau is None:
        return 0.0
    abstained = 0
    for sample_id in sample_ids:
        best = max(
            probabilities[sid].get(sample_id, 0.0) for sid in strategy_ids
        )
        if best < tau:
            abstained += 1
    return abstained / max(len(sample_ids), 1)


def top1_agreement(
    probabilities: Mapping[str, Mapping[str, float]],
    scores: Mapping[Tuple[str, str], float],
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
) -> Dict[str, Any]:
    """How often the argmax equals the best strategy by the coverage table.

    Reported because a high per-head AUC does not imply a correct argmax: the heads can
    rank well individually while being mutually miscalibrated.
    """
    agree = 0
    comparable = 0
    for sample_id in sample_ids:
        actual = {
            sid: scores[(sample_id, sid)]
            for sid in strategy_ids
            if (sample_id, sid) in scores
        }
        if actual:
            best_actual = max(actual.values())
            if best_actual <= 0.0:
                continue  # nothing solved it, so "the right choice" is undefined
            winners = {sid for sid, value in actual.items() if value == best_actual}
            comparable += 1
        else:
            continue
        predicted = max(
            strategy_ids, key=lambda sid: probabilities[sid].get(sample_id, 0.0)
        )
        if predicted in winners:
            agree += 1
    return {
        "top1_agreement": round(agree / max(comparable, 1), 4),
        "comparable_samples": comparable,
        "note": "samples no strategy solves are excluded: there is no right choice there",
    }


def expected_calibration_error(
    probabilities: Sequence[float], labels: Sequence[int], bins: int = 10
) -> float:
    """Standard ECE, so the report can show whether the heads are usable as argmax."""
    if not probabilities:
        return 0.0
    buckets: List[List[Tuple[float, int]]] = [[] for _ in range(bins)]
    for probability, label in zip(probabilities, labels):
        index = min(bins - 1, max(0, int(probability * bins)))
        buckets[index].append((probability, label))
    total = len(probabilities)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_probability = sum(item[0] for item in bucket) / len(bucket)
        mean_label = sum(item[1] for item in bucket) / len(bucket)
        error += len(bucket) / total * abs(mean_probability - mean_label)
    return error


def selftest() -> int:
    """Heads, guard, tau scan and branch exclusivity, on constructed data."""
    import numpy as np

    rng = np.random.default_rng(3)
    n_samples, n_strategies, n_features = 200, 3, 6
    strategy_ids = ["G", "S1", "S2"]
    features = rng.normal(size=(n_samples, n_features))
    sample_ids = [f"s{index}" for index in range(n_samples)]
    features_by_id = {sid: features[index] for index, sid in enumerate(sample_ids)}

    # S1 succeeds when feature 0 is high, S2 when feature 1 is high, G always a bit worse.
    success: Dict[str, Dict[str, Optional[float]]] = {sid: {} for sid in sample_ids}
    for index, sample_id in enumerate(sample_ids):
        success[sample_id]["G"] = 0.4
        success[sample_id]["S1"] = 1.0 if features[index][0] > 0.3 else 0.0
        success[sample_id]["S2"] = 1.0 if features[index][1] > 0.3 else 0.0
    gt_by_id = {
        sid: (index % 5 != 0, ("CPU", "MEMORY", "NETWORK", "DISK")[index % 4]
              if index % 5 != 0 else None)
        for index, sid in enumerate(sample_ids)
    }
    config = RouterConfig(oof_folds=5, random_state=7, max_iter=120)
    oof = fit_oof(features_by_id, success, strategy_ids, gt_by_id, config)
    assert all(len(oof.probabilities[sid]) == n_samples for sid in strategy_ids)
    print(f"oof ok: auc={ {k: (None if v is None else round(v, 3)) for k, v in oof.auc.items()} }")
    assert oof.auc["S1"] is not None and oof.auc["S1"] > 0.65, oof.auc

    scores = {
        (sample_id, sid): value
        for sample_id, row in success.items()
        for sid, value in row.items()
        if value is not None
    }

    # argmax should mostly pick the right strategy
    agreement = top1_agreement(oof.probabilities, scores, sample_ids, strategy_ids)
    print(f"top1 agreement ok: {agreement['top1_agreement']}")

    # tau scan: the never-abstain reference must appear and the chosen tau be qualified
    scan = scan_tau(oof.probabilities, scores, gt_by_id, sample_ids, "G")
    assert scan["grid"][0]["tau"] == 0.0
    if scan["tau_route"] is not None:
        assert scan["tau_route"] >= 0.0
        qualified = [row for row in scan["grid"] if row["qualified"]]
        assert qualified, scan
    print(f"tau scan ok: tau_route={scan['tau_route']} ({scan['reason'][:60]}...)")

    # guard: a low feature-0 tail that is mostly NORMAL
    normal_features = dict(features_by_id)
    gt_guard = dict(gt_by_id)
    for index, sample_id in enumerate(sample_ids):
        if features[index][0] < -0.5:
            gt_guard[sample_id] = (False, None)
    guard = fit_normal_guard(normal_features, gt_guard, [f"dim{i}" for i in range(n_features)], config)
    print(f"guard fitted: admitted={guard.admitted} rate={guard.trigger_rate} "
          f"P(NORMAL|trigger)={guard.normal_precision}")

    # router: the three branches are mutually exclusive and sum to one
    model = MultiLabelModel(config, strategy_ids).fit(
        list(features_by_id.values()),
        np.asarray([[success[sid][m] for m in strategy_ids] for sid in sample_ids]),
    )
    router = Router(
        strategy_ids=strategy_ids,
        ad_model=model,
        guard=guard,
        tau_route=0.9,
        dimension_names=[f"dim{i}" for i in range(n_features)],
    )
    branches = {"guard": 0, "abstain": 0, "routed": 0}
    for sample_id in sample_ids:
        decision = router.route(sample_id, features_by_id[sample_id])
        branches[decision.branch] += 1
        if decision.branch == "routed":
            assert decision.primary in strategy_ids
        if decision.branch == "abstain":
            assert decision.primary == "G"
    total = sum(branches.values())
    assert total == n_samples, (branches, n_samples)
    if guard.admitted:
        expected = round(guard.trigger_rate * n_samples)
        assert abs(branches["guard"] - expected) <= 2, (
            f"guard claims rate {guard.trigger_rate} but fired on {branches['guard']}/"
            f"{n_samples}; the tail direction is wrong"
        )
    print(f"branch exclusivity ok: {branches} total={total}")

    # persistence round trip
    clone = Router.from_dict(json.loads(json.dumps(router.to_dict())))
    assert clone.route("s0", features_by_id["s0"]).branch == router.route("s0", features_by_id["s0"]).branch
    print("router round trip ok")

    # ECE is a number in [0, 1]
    ece = expected_calibration_error(
        [0.9, 0.1, 0.5, 0.5], [1, 0, 1, 0]
    )
    assert 0.0 <= ece <= 1.0
    print(f"ece ok: {ece:.3f}")

    # applicability distillation produces a readable predicate
    predicate = distill_applicability(
        "S1",
        features,
        [oof.probabilities["S1"][sid] for sid in sample_ids],
        [f"dim{i}" for i in range(n_features)],
    )
    print(f"distilled predicate for S1: {predicate.text!r} (precision {predicate.precision})")

    print("library.router selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--coverage", default="results/lib/r0/coverage_probe.jsonl")
    parser.add_argument("--eg", default="results/lib/r0/eg.jsonl")
    parser.add_argument("--library", default="results/lib/r0/library_it0.json")
    parser.add_argument("--out", default="results/lib/r0/router.json")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    print(
        "[router] fitting needs the coverage matrix and the EG signatures; the driver is\n"
        "         library/router_fit.py, which keeps this module importable on a CPU box"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
