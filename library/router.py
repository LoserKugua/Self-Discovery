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
import re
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
    # Hypothesis routing (route.route_target=hypothesis): multinomial logistic over the
    # five GT layers, one hypothesis entry per layer. Strong L2 on purpose: D_tr has 800
    # NORMAL rows from one day only, so a low-degree-of-freedom model is the only one
    # that can generalise across days.
    hypothesis_l2: float = 1.0
    hypothesis_learning_rate: float = 0.5
    hypothesis_max_iter: int = 800
    # Optional regularized shallow GBDT (HistGradientBoostingClassifier) blended in
    # log-probability space (Product-of-Experts) with the linear multinomial head.
    # Weight 0.0 keeps pure linear behavior; 0.65 captures non-linear cross-modality
    # interactions while retaining linear generalization on unseen dates.
    hypothesis_hgb_weight: float = 0.0
    hypothesis_hgb_max_depth: int = 3
    hypothesis_hgb_l2: float = 5.0
    hypothesis_hgb_min_leaf: int = 20
    hypothesis_hgb_max_iter: int = 150
    hypothesis_hgb_learning_rate: float = 0.05
    hypothesis_hgb_seeds: Tuple[int, ...] = (42, 137, 2026)
    # When True, OOF calibration and guard fitting split NORMAL rows into contiguous
    # chronological blocks instead of random folds to prevent adjacent-minute leakage.
    temporal_normal_folds: bool = False
    min_oof_auc: float = 0.65
    prior_alpha: float = 0.0
    prior_max_ati_drop_abs: float = 0.02


HYPOTHESIS_CLASSES: Tuple[str, ...] = ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK")
ALL_HYPOTHESIS_CLASSES: Tuple[str, ...] = ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK", "JVM")
NEZHA_HYPOTHESIS_CLASSES: Tuple[str, ...] = ("NORMAL", "CPU", "NETWORK", "CODE_ERROR")
AIOPS2025_HYPOTHESIS_CLASSES: Tuple[str, ...] = (
    "NORMAL",
    "CPU",
    "MEMORY",
    "NETWORK",
    "DISK",
    "JVM",
    "CODE_ERROR",
    "PORT_MISCONFIG",
)


def resolve_hypothesis_classes(
    target_by_strategy: Optional[Mapping[str, Optional[str]]] = None,
    gt_by_id: Optional[Mapping[str, Tuple[bool, Optional[str]]]] = None,
) -> Tuple[str, ...]:
    """Resolve the active hypothesis class tuple (4-, 5-, 6-, or 8-class)."""
    targets = {
        str(v or "").upper()
        for v in (target_by_strategy or {}).values()
        if v
    }
    labels = {
        str(lbl or "").upper()
        for anom, lbl in (gt_by_id or {}).values()
        if anom and lbl
    }
    observed = targets | labels
    if "PORT_MISCONFIG" in observed or (
        "CODE_ERROR" in observed and bool({"MEMORY", "DISK", "JVM"} & observed)
    ):
        return AIOPS2025_HYPOTHESIS_CLASSES
    if "CODE_ERROR" in observed:
        return NEZHA_HYPOTHESIS_CLASSES
    if "JVM" in observed:
        return ALL_HYPOTHESIS_CLASSES
    return HYPOTHESIS_CLASSES


def signed_log1p(features: Any) -> Any:
    """``sign(x) * log1p(|x|)``: the transform every router model sees first.

    ``sig(x)`` is extremely heavy-tailed (``robust_z_latency`` p99 is 1630 and its maximum
    is 64,897). Fitting ``(x - mean) / std`` on the raw vector lets one outlier set the
    scale and compresses 95% of the rows to a constant; the log keeps the ordering and
    removes the scale.
    """
    import numpy as np

    values = np.asarray(features, dtype=np.float64)
    return np.sign(values) * np.log1p(np.abs(values))


def _fit_feature_scaler(log_features: Any) -> Tuple[Any, Any, Any, Any]:
    """Winsorize at the training fold's [p01, p99], then standardize.

    The percentiles are fitted per fold and serialised with the model, so a row outside
    the training range is clipped to the boundary instead of dominating the normaliser.
    """
    import numpy as np

    z = np.asarray(log_features, dtype=np.float64)
    clip_low = np.percentile(z, 1, axis=0)
    clip_high = np.percentile(z, 99, axis=0)
    clipped = np.clip(z, clip_low, clip_high)
    mean = clipped.mean(axis=0)
    std = clipped.std(axis=0)
    std[std < 1e-9] = 1.0
    return clip_low, clip_high, mean, std


def _apply_feature_scaler(
    features: Any, clip_low: Any, clip_high: Any, mean: Any, std: Any
) -> Any:
    import numpy as np

    z = signed_log1p(features)
    if clip_low is not None and clip_high is not None:
        z = np.clip(z, clip_low, clip_high)
    return (z - mean) / std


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
        self.clip_low: Any = None
        self.clip_high: Any = None
        self.hgb_models: List[Any] = []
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

        self.clip_low, self.clip_high, self.feature_mean, self.feature_std = (
            _fit_feature_scaler(signed_log1p(x))
        )
        normalized = _apply_feature_scaler(
            x, self.clip_low, self.clip_high, self.feature_mean, self.feature_std
        )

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
        normalized = _apply_feature_scaler(
            x, self.clip_low, self.clip_high, self.feature_mean, self.feature_std
        )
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
            "clip_low": _tolist(self.clip_low),
            "clip_high": _tolist(self.clip_high),
            "feature_transform": "signed_log1p_winsor_p01_p99",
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
        model.clip_low = _tonumpy(payload.get("clip_low"))
        model.clip_high = _tonumpy(payload.get("clip_high"))
        model.trained = model.weights_out is not None
        return model


class HypothesisRouterModel:
    """Multinomial logistic over the five GT layers; one head per hypothesis entry.

    Routing used to predict ``P(ad_correct | x, m)`` per entry. I4 showed the entries'
    successes are highly correlated (they differ in aggressiveness, not in what they
    check), so that target is close to noise: every head sat at OOF AUC 0.47-0.56. The
    question that is actually answerable from the evidence is "which hypothesis should
    be verified first", and on the same features it separates at AUC 0.86-0.94.

    ``strategy_ids`` are the hypothesis entries; ``target_by_strategy`` maps each to the
    GT layer it tests. A strategy without a target (``G``) gets the probability mass that
    no hypothesis claims, i.e. ``1 - max(p)``, which is what makes it the abstain entry.
    """

    def __init__(
        self,
        config: RouterConfig,
        strategy_ids: Sequence[str],
        classes: Sequence[str] = HYPOTHESIS_CLASSES,
        target_by_strategy: Optional[Mapping[str, Optional[str]]] = None,
        dimension_names: Sequence[str] = (),
        intra_predicates: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        intra_models: Optional[Mapping[str, "MultiLabelModel"]] = None,
        normal_logit_shift: float = 0.0,
        prior_alpha: float = 0.0,
    ) -> None:
        self.config = config
        self.strategy_ids = list(strategy_ids)
        self.classes = list(classes)
        self.target_by_strategy = dict(target_by_strategy or {})
        self.dimension_names = list(dimension_names)
        self.intra_predicates: Dict[str, List[Dict[str, Any]]] = {
            str(k): [dict(item) for item in v]
            for k, v in (intra_predicates or {}).items()
            if v
        }
        self.intra_models: Dict[str, MultiLabelModel] = dict(intra_models or {})
        self.normal_logit_shift: float = float(normal_logit_shift)
        self.prior_alpha: float = float(prior_alpha)
        self.weights: Any = None
        self.bias: Any = None
        self.feature_mean: Any = None
        self.feature_std: Any = None
        self.clip_low: Any = None
        self.clip_high: Any = None
        self.hgb_models: List[Any] = []
        self.trained = False

    def _class_index(self, strategy_id: str) -> Optional[int]:
        target = self.target_by_strategy.get(strategy_id)
        if not target:
            return None
        target = str(target).upper()
        return self.classes.index(target) if target in self.classes else None

    def _groups_by_target(self) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = {}
        for col, strategy_id in enumerate(self.strategy_ids):
            target = self.target_by_strategy.get(strategy_id)
            if not target:
                continue
            groups.setdefault(str(target).upper(), []).append(col)
        return groups

    def fit_intra(
        self,
        features_by_id: Mapping[str, Sequence[float]],
        ad_success: Mapping[str, Mapping[str, Optional[float]]],
        gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
        probe_ids: Sequence[str],
        applicability_preds: Optional[Mapping[str, str]] = None,
        dimension_names: Optional[Sequence[str]] = None,
    ) -> "HypothesisRouterModel":
        """Fit level-2 intra-class selectors whenever >=2 strategies share a target_type."""
        if dimension_names is not None:
            self.dimension_names = list(dimension_names)
        if applicability_preds:
            for sid, pred_text in applicability_preds.items():
                parsed = _parse_applicability_pred(pred_text)
                if parsed:
                    self.intra_predicates[sid] = parsed
        groups = self._groups_by_target()
        for target, cols in groups.items():
            if len(cols) < 2:
                continue
            sub_ids = [self.strategy_ids[c] for c in cols]
            class_samples = [
                sid
                for sid in probe_ids
                if sid in features_by_id and _layer_of(gt_by_id.get(sid)) == target
            ]
            if len(class_samples) < 6:
                continue
            targets, masks = _target_matrix(
                class_samples, ad_success, sub_ids, "ad_correct", gt_by_id
            )
            has_signal = any(
                sum(1 for r in range(len(class_samples)) if masks[r][j]) >= 4
                for j in range(len(sub_ids))
            )
            if not has_signal:
                continue
            sub_model = MultiLabelModel(self.config, sub_ids).fit(
                [features_by_id[sid] for sid in class_samples], targets, masks
            )
            self.intra_models[target] = sub_model
        return self

    def fit(self, features: Any, labels: Sequence[str]) -> "HypothesisRouterModel":
        import numpy as np

        x = np.asarray(features, dtype=np.float64)
        index = np.asarray(
            [self.classes.index(str(label).upper()) if str(label).upper() in self.classes else 0
             for label in labels],
            dtype=np.int64,
        )
        self.clip_low, self.clip_high, self.feature_mean, self.feature_std = (
            _fit_feature_scaler(signed_log1p(x))
        )
        normalized = _apply_feature_scaler(
            x, self.clip_low, self.clip_high, self.feature_mean, self.feature_std
        )
        n, d = normalized.shape
        k = len(self.classes)
        onehot = np.eye(k)[index]
        self.weights = np.zeros((d, k))
        self.bias = np.zeros(k)
        lr = float(self.config.hypothesis_learning_rate)
        l2 = float(self.config.hypothesis_l2)
        for _ in range(int(self.config.hypothesis_max_iter)):
            probabilities = _softmax(normalized @ self.weights + self.bias)
            gradient = (probabilities - onehot) / max(n, 1)
            self.weights -= lr * (normalized.T @ gradient + l2 * self.weights / max(n, 1))
            self.bias -= lr * gradient.sum(axis=0)
        self.hgb_models = []
        hgb_w = float(getattr(self.config, "hypothesis_hgb_weight", 0.0) or 0.0)
        if hgb_w > 0.0 and n >= 40 and len(set(int(v) for v in index)) == k:
            from sklearn.ensemble import HistGradientBoostingClassifier

            z_raw = signed_log1p(x)
            seeds = tuple(getattr(self.config, "hypothesis_hgb_seeds", (42, 137, 2026)) or (42,))
            for seed in seeds:
                clf = HistGradientBoostingClassifier(
                    max_depth=int(getattr(self.config, "hypothesis_hgb_max_depth", 3)),
                    learning_rate=float(getattr(self.config, "hypothesis_hgb_learning_rate", 0.05)),
                    max_iter=int(getattr(self.config, "hypothesis_hgb_max_iter", 150)),
                    l2_regularization=float(getattr(self.config, "hypothesis_hgb_l2", 5.0)),
                    min_samples_leaf=int(getattr(self.config, "hypothesis_hgb_min_leaf", 20)),
                    max_bins=64,
                    random_state=int(seed),
                )
                clf.fit(z_raw, index)
                self.hgb_models.append(clf)
        self.trained = True
        return self

    def set_prior_shift(
        self,
        normal_logit_shift: float,
        prior_alpha: float = 0.0,
    ) -> "HypothesisRouterModel":
        self.normal_logit_shift = float(normal_logit_shift)
        self.prior_alpha = float(prior_alpha)
        return self

    def predict_logits(self, features: Any) -> Any:
        import numpy as np

        if not self.trained:
            raise RuntimeError("model is not fitted; call fit() or load state first")
        x = np.asarray(features, dtype=np.float64)
        normalized = _apply_feature_scaler(
            x, self.clip_low, self.clip_high, self.feature_mean, self.feature_std
        )
        logits = normalized @ self.weights + self.bias
        hgb_w = float(getattr(self.config, "hypothesis_hgb_weight", 0.0) or 0.0)
        if hgb_w > 0.0 and self.hgb_models:
            z_raw = signed_log1p(x)
            p_hgb = np.zeros((x.shape[0], len(self.classes)), dtype=np.float64)
            for clf in self.hgb_models:
                p_hgb += clf.predict_proba(z_raw) / float(len(self.hgb_models))
            p_lr = _softmax(logits)
            logits = (
                hgb_w * np.log(np.clip(p_hgb, 1e-6, 1.0))
                + (1.0 - hgb_w) * np.log(np.clip(p_lr, 1e-12, 1.0))
            )
        if self.normal_logit_shift != 0.0 and "NORMAL" in self.classes:
            norm_idx = self.classes.index("NORMAL")
            logits = logits.copy()
            logits[:, norm_idx] += self.normal_logit_shift
        return logits

    def predict_class_proba(self, features: Any) -> Any:
        return _softmax(self.predict_logits(features))

    def predict_proba(self, features: Any) -> Any:
        """Two-level per-entry probabilities in ``strategy_ids`` order.

        Level 1 predicts the 5-class hypothesis distribution ``P(t | x)``. When a single
        strategy owns ``target_type == t``, its score equals ``P(t | x)``. When multiple
        strategies share ``target_type == t`` (e.g. after P2 SPLIT or ADD), level 2 ranks
        siblings via the intra-class ``MultiLabelModel`` or ``applicability_pred`` match
        (supporting both EG feature names and the virtual ``p_class`` posterior variable),
        scaling scores within ``[0.5, 1.0] * P(t | x)`` so the winning sibling keeps
        ``1.0 * P(t | x)`` and level-1 class dominance is preserved.
        """
        import numpy as np

        x = np.asarray(features, dtype=np.float64)
        class_probabilities = self.predict_class_proba(x)
        rows = class_probabilities.shape[0]
        output = np.zeros((rows, len(self.strategy_ids)), dtype=np.float64)
        for column, strategy_id in enumerate(self.strategy_ids):
            class_index = self._class_index(strategy_id)
            if class_index is None:
                output[:, column] = 1.0 - class_probabilities.max(axis=1)
            else:
                output[:, column] = class_probabilities[:, class_index]

        groups = self._groups_by_target()
        dim_index = {name: idx for idx, name in enumerate(self.dimension_names)}
        for target, cols in groups.items():
            if len(cols) < 2:
                continue
            sub_ids = [self.strategy_ids[c] for c in cols]
            sub_model = self.intra_models.get(target)
            c_idx = self.classes.index(target) if target in self.classes else None
            raw = np.ones((rows, len(cols)), dtype=np.float64)
            if sub_model is not None and getattr(sub_model, "trained", False):
                raw = np.asarray(sub_model.predict_proba(x), dtype=np.float64)
            elif any(sid in self.intra_predicates for sid in sub_ids):
                for row_i in range(rows):
                    row_vec = x[row_i]
                    p_cls = float(class_probabilities[row_i, c_idx]) if c_idx is not None else 0.0
                    extra = {"p_class": p_cls}
                    for j, sid in enumerate(sub_ids):
                        conds = self.intra_predicates.get(sid)
                        if not conds:
                            raw[row_i, j] = 0.65
                        elif _matches_conditions(row_vec, dim_index, conds, extra_vars=extra):
                            raw[row_i, j] = 1.0
                        else:
                            raw[row_i, j] = 0.35
            row_max = np.maximum(raw.max(axis=1, keepdims=True), 1e-12)
            scales = 0.5 + 0.5 * (raw / row_max)
            for j, col in enumerate(cols):
                output[:, col] = output[:, col] * scales[:, j]
        return output

    def state(self) -> Dict[str, Any]:
        return {
            "kind": "hypothesis_softmax",
            "classes": self.classes,
            "strategy_ids": self.strategy_ids,
            "target_by_strategy": self.target_by_strategy,
            "dimension_names": self.dimension_names,
            "intra_predicates": self.intra_predicates,
            "intra_models": {
                target: sub_model.state()
                for target, sub_model in self.intra_models.items()
            },
            "normal_logit_shift": self.normal_logit_shift,
            "prior_alpha": self.prior_alpha,
            "weights": _tolist(self.weights),
            "bias": _tolist(self.bias),
            "feature_mean": _tolist(self.feature_mean),
            "feature_std": _tolist(self.feature_std),
            "clip_low": _tolist(self.clip_low),
            "clip_high": _tolist(self.clip_high),
            "feature_transform": "signed_log1p_winsor_p01_p99",
            "config": asdict(self.config),
            **(
                {"hgb_models_b64": _encode_hgb_models(self.hgb_models)}
                if self.hgb_models
                else {}
            ),
        }

    @classmethod
    def from_state(cls, payload: Mapping[str, Any]) -> "HypothesisRouterModel":
        raw_cfg = dict(payload.get("config") or {})
        if isinstance(raw_cfg.get("hypothesis_hgb_seeds"), list):
            raw_cfg["hypothesis_hgb_seeds"] = tuple(
                int(v) for v in raw_cfg["hypothesis_hgb_seeds"]
            )
        valid_fields = {f.name for f in RouterConfig.__dataclass_fields__.values()}
        config = RouterConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        intra_models = {
            str(target): MultiLabelModel.from_state(sub_state)
            for target, sub_state in (payload.get("intra_models") or {}).items()
            if sub_state
        }
        model = cls(
            config,
            payload.get("strategy_ids") or [],
            classes=payload.get("classes") or HYPOTHESIS_CLASSES,
            target_by_strategy=payload.get("target_by_strategy") or {},
            dimension_names=payload.get("dimension_names") or (),
            intra_predicates=payload.get("intra_predicates") or {},
            intra_models=intra_models,
            normal_logit_shift=float(payload.get("normal_logit_shift") or 0.0),
            prior_alpha=float(payload.get("prior_alpha") or 0.0),
        )
        model.weights = _tonumpy(payload.get("weights"))
        model.bias = _tonumpy(payload.get("bias"))
        model.feature_mean = _tonumpy(payload.get("feature_mean"))
        model.feature_std = _tonumpy(payload.get("feature_std"))
        model.clip_low = _tonumpy(payload.get("clip_low"))
        model.clip_high = _tonumpy(payload.get("clip_high"))
        if payload.get("hgb_models_b64"):
            model.hgb_models = _decode_hgb_models(str(payload["hgb_models_b64"]))
        model.trained = model.weights is not None
        return model


_PRED_CLAUSE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(<=|>=|<|>|==)\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
)


def _parse_applicability_pred(predicate: str) -> List[Dict[str, Any]]:
    clauses: List[Dict[str, Any]] = []
    for match in _PRED_CLAUSE_RE.finditer(str(predicate or "")):
        clauses.append(
            {
                "dimension": match.group(1),
                "op": match.group(2),
                "value": float(match.group(3)),
            }
        )
    return clauses


def _matches_conditions(
    row_vec: Any,
    dim_index: Mapping[str, int],
    conditions: Sequence[Mapping[str, Any]],
    extra_vars: Optional[Mapping[str, float]] = None,
) -> bool:
    for cond in conditions:
        name = str(cond["dimension"])
        if extra_vars and name in extra_vars:
            val = float(extra_vars[name])
        else:
            idx = dim_index.get(name)
            if idx is None or idx >= len(row_vec):
                return False
            val = float(row_vec[idx])
        thr = float(cond["value"])
        op = str(cond["op"])
        if op == ">" and not (val > thr):
            return False
        if op == ">=" and not (val >= thr):
            return False
        if op == "<" and not (val < thr):
            return False
        if op == "<=" and not (val <= thr):
            return False
        if op == "==" and not (val == thr):
            return False
    return True


def _softmax(values: Any) -> Any:
    import numpy as np

    shifted = values - values.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.maximum(exponent.sum(axis=1, keepdims=True), 1e-12)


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


def _encode_hgb_models(models: Sequence[Any]) -> str:
    import base64
    import pickle
    import zlib

    raw = pickle.dumps(list(models), protocol=pickle.HIGHEST_PROTOCOL)
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def _decode_hgb_models(encoded: str) -> List[Any]:
    import base64
    import pickle
    import zlib

    raw = zlib.decompress(base64.b64decode(encoded.encode("ascii")))
    loaded = pickle.loads(raw)
    return list(loaded) if isinstance(loaded, (list, tuple)) else []


def temporal_block_folds(
    sample_ids: Sequence[str],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    folds: int = 4,
    seed: int = 42,
) -> List[List[str]]:
    """Split NORMAL rows into contiguous chronological blocks and stratify anomalies.

    Prevents adjacent 1-minute NORMAL windows from leaking across train/OOF folds when
    fitting non-linear routers, deployment-prior shifts, and multivariate guards.
    """
    import random

    k = max(2, int(folds))
    normal_ids: List[str] = []
    anom_layers: Dict[str, List[str]] = {}
    for sid in sorted(sample_ids):
        is_anomaly, gt_type = gt_by_id.get(sid, (False, None))
        if not is_anomaly:
            normal_ids.append(sid)
        else:
            key = (gt_type or "UNKNOWN").upper()
            anom_layers.setdefault(key, []).append(sid)

    buckets: List[List[str]] = [[] for _ in range(k)]
    # Contiguous blocks for NORMAL (sample_id is timestamp-prefixed in AIOps2022).
    n_norm = len(normal_ids)
    for b in range(k):
        start = (b * n_norm) // k
        end = ((b + 1) * n_norm) // k
        buckets[b].extend(normal_ids[start:end])

    rng = random.Random(seed)
    for key in sorted(anom_layers):
        group = list(anom_layers[key])
        rng.shuffle(group)
        for index, sid in enumerate(group):
            buckets[index % k].append(sid)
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
# hypothesis routing: which layer to verify first
# --------------------------------------------------------------------------- #


@dataclass
class HypothesisOof:
    """Out-of-fold class probabilities plus the per-entry AUC and the gate result."""

    probabilities: Dict[str, Dict[str, float]]   # entry -> sample_id -> p
    oof_auc: Dict[str, Optional[float]]
    class_auc: Dict[str, Optional[float]]
    fold_sizes: List[int]
    accuracy: float = 0.0
    admitted: List[str] = field(default_factory=list)
    degraded_to_r0: bool = False
    reasons: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "oof_auc": self.oof_auc,
            "class_auc": self.class_auc,
            "fold_sizes": self.fold_sizes,
            "accuracy": self.accuracy,
            "admitted": self.admitted,
            "degraded_to_r0": self.degraded_to_r0,
            "reasons": self.reasons,
        }


def hypothesis_target_for(strategy: Any) -> Optional[str]:
    """The GT layer an entry tests, or ``None`` for an entry that tests none.

    ``target_type`` is written by ``build_initial_library --init-mode hypothesis``. Older
    (mined) libraries have no such field, which is why routing falls back to
    ``coverage_ad`` unless the profile asks for hypothesis routing explicitly.
    """
    target = getattr(strategy, "target_type", None)
    if not target:
        return None
    target = str(target).upper()
    return target if target in AIOPS2025_HYPOTHESIS_CLASSES else None


def compute_normal_logit_shift(
    n_neg: int,
    n_pos: int,
    w_test: Optional[float],
    prior_alpha: float = 0.0,
) -> float:
    """Smooth Bayes log-odds shift on the NORMAL logit from train prior to D_test prior."""
    alpha = float(prior_alpha or 0.0)
    if alpha == 0.0 or w_test is None or w_test <= 0.0 or n_neg <= 0 or n_pos <= 0:
        return 0.0
    train_ratio = float(n_neg) / float(n_pos)
    ratio = float(w_test) / max(train_ratio, 1e-12)
    return alpha * math.log(max(ratio, 1e-12))


def fit_hypothesis_oof(
    features_by_id: Mapping[str, Sequence[float]],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    strategy_ids: Sequence[str],
    target_by_strategy: Mapping[str, Optional[str]],
    config: RouterConfig,
    folds: Optional[Sequence[Sequence[str]]] = None,
    normal_weight: Optional[float] = None,
    prior_alpha: Optional[float] = None,
) -> HypothesisOof:
    """Stratified OOF class probabilities, then one-vs-rest AUC per hypothesis entry.

    Every sample is predicted by a model fitted on the other folds, so the numbers
    describe generalisation and can be compared against the gate. ``folds`` is how the
    cross-fit driver holds out whole folds; by default it is the usual stratified
    5-fold split. When ``prior_alpha`` is non-zero and ``normal_weight`` (``w_test``)
    is provided, each fold applies its own strictly in-fold Bayes log-odds shift to
    class 0 (NORMAL).
    """
    alpha = float(config.prior_alpha if prior_alpha is None else prior_alpha)
    sample_ids = sorted(features_by_id)
    if folds is None:
        if getattr(config, "temporal_normal_folds", False):
            folds = temporal_block_folds(sample_ids, gt_by_id, config.oof_folds, config.random_state)
        else:
            folds = stratified_folds(sample_ids, gt_by_id, config.oof_folds, config.random_state)
    labels = {
        sample_id: _layer_of(gt_by_id.get(sample_id))
        for sample_id in sample_ids
    }
    classes = list(resolve_hypothesis_classes(target_by_strategy, gt_by_id))
    class_probabilities: Dict[str, List[float]] = {sample_id: [] for sample_id in sample_ids}
    predicted_labels: Dict[str, str] = {}
    fold_sizes: List[int] = []
    for held_out in folds:
        held_ids = list(held_out)
        fold_sizes.append(len(held_ids))
        train_ids = [sample_id for sample_id in sample_ids if sample_id not in set(held_ids)]
        if not train_ids or not held_ids:
            continue
        train_labels = [labels[sample_id] for sample_id in train_ids]
        n_neg_tr = sum(1 for lbl in train_labels if lbl == "NORMAL")
        n_pos_tr = len(train_labels) - n_neg_tr
        shift = compute_normal_logit_shift(n_neg_tr, n_pos_tr, normal_weight, alpha)
        model = HypothesisRouterModel(
            config,
            strategy_ids,
            classes=classes,
            target_by_strategy=target_by_strategy,
            normal_logit_shift=shift,
            prior_alpha=alpha,
        ).fit(
            [features_by_id[sample_id] for sample_id in train_ids],
            train_labels,
        )
        probabilities = model.predict_class_proba(
            [features_by_id[sample_id] for sample_id in held_ids]
        )
        for row, sample_id in enumerate(held_ids):
            class_probabilities[sample_id] = [float(value) for value in probabilities[row]]
            best = max(range(len(model.classes)), key=lambda i: probabilities[row][i])
            predicted_labels[sample_id] = model.classes[best]

    class_auc = {
        label: _auc_ovr(
            [class_probabilities[sid][classes.index(label)] for sid in sample_ids if class_probabilities[sid]],
            [1.0 if labels[sid] == label else 0.0 for sid in sample_ids if class_probabilities[sid]],
        )
        for label in classes
    }
    probabilities_by_entry: Dict[str, Dict[str, float]] = {sid: {} for sid in strategy_ids}
    oof_auc: Dict[str, Optional[float]] = {}
    for strategy_id in strategy_ids:
        target = target_by_strategy.get(strategy_id)
        column = classes.index(str(target).upper()) if target and str(target).upper() in classes else None
        scores: Dict[str, float] = {}
        for sample_id in sample_ids:
            values = class_probabilities.get(sample_id) or []
            if not values or column is None:
                continue
            scores[sample_id] = values[column]
        probabilities_by_entry[strategy_id] = scores
        if column is None or not scores:
            oof_auc[strategy_id] = None
            continue
        positive = [scores[sid] for sid in scores if labels[sid] == str(target).upper()]
        negative = [scores[sid] for sid in scores if labels[sid] != str(target).upper()]
        oof_auc[strategy_id] = _rank_auc(positive, negative)
    accuracy = (
        sum(1 for sid in sample_ids if predicted_labels.get(sid) == labels[sid])
        / max(len(sample_ids), 1)
    )
    return HypothesisOof(
        probabilities=probabilities_by_entry,
        oof_auc=oof_auc,
        class_auc=class_auc,
        fold_sizes=fold_sizes,
        accuracy=round(accuracy, 4),
    )


DEFAULT_PRIOR_ALPHA_GRID: Tuple[float, ...] = (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0)


def scan_prior_alpha(
    features_by_id: Mapping[str, Sequence[float]],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    strategy_ids: Sequence[str],
    target_by_strategy: Mapping[str, Optional[str]],
    config: RouterConfig,
    w_test: float,
    alpha_grid: Sequence[float] = DEFAULT_PRIOR_ALPHA_GRID,
    max_ati_drop_abs: Optional[float] = None,
    folds: Optional[Sequence[Sequence[str]]] = None,
    h_norm_split_p: float = 0.90,
    h_cpu_split_p: float = 0.80,
) -> Dict[str, Any]:
    """Scan smooth Bayes prior shift ``alpha`` strictly on D_tr OOF under primary weight.

    Computes out-of-fold logits once per fold and evaluates every candidate ``alpha``
    under the primary deployment-prior Quad. No D_val or D_test sample may enter here.
    """
    import numpy as np
    from types import SimpleNamespace
    from library.metrics import compute, effective_normal_weight

    sample_ids = sorted(features_by_id)
    if folds is None:
        if getattr(config, "temporal_normal_folds", False):
            folds = temporal_block_folds(sample_ids, gt_by_id, config.oof_folds, config.random_state)
        else:
            folds = stratified_folds(sample_ids, gt_by_id, config.oof_folds, config.random_state)
    labels = {sid: _layer_of(gt_by_id.get(sid)) for sid in sample_ids}
    classes = list(resolve_hypothesis_classes(target_by_strategy, gt_by_id))
    anom_types_tuple = tuple(c for c in classes if c != "NORMAL")
    oof_logits: Dict[str, Any] = {}
    fold_train_counts: Dict[str, Tuple[int, int]] = {}
    for held_out in folds:
        held_ids = list(held_out)
        train_ids = [sid for sid in sample_ids if sid not in set(held_ids)]
        if not train_ids or not held_ids:
            continue
        train_labels = [labels[sid] for sid in train_ids]
        n_neg_tr = sum(1 for lbl in train_labels if lbl == "NORMAL")
        n_pos_tr = len(train_labels) - n_neg_tr
        model = HypothesisRouterModel(
            config, strategy_ids, classes=classes, target_by_strategy=target_by_strategy
        ).fit(
            [features_by_id[sid] for sid in train_ids],
            train_labels,
        )
        raw_logits = model.predict_logits([features_by_id[sid] for sid in held_ids])
        for row_i, sid in enumerate(held_ids):
            oof_logits[sid] = raw_logits[row_i]
            fold_train_counts[sid] = (n_neg_tr, n_pos_tr)

    eval_ids = [sid for sid in sample_ids if sid in oof_logits]
    n_neg_all = sum(1 for sid in eval_ids if labels[sid] == "NORMAL")
    n_pos_all = len(eval_ids) - n_neg_all
    max_drop = float(
        config.prior_max_ati_drop_abs if max_ati_drop_abs is None else max_ati_drop_abs
    )
    grid_vals = sorted(set([0.0] + [float(a) for a in alpha_grid]))

    rows: List[Dict[str, Any]] = []
    probs_by_alpha: Dict[float, Dict[str, List[float]]] = {}
    for alpha in grid_vals:
        preds = []
        fp = fn = 0
        fp_by_type: Dict[str, int] = {}
        fn_by_type: Dict[str, int] = {}
        alpha_probs: Dict[str, List[float]] = {}
        for sid in eval_ids:
            n_neg_tr, n_pos_tr = fold_train_counts[sid]
            shift = compute_normal_logit_shift(n_neg_tr, n_pos_tr, w_test, alpha)
            logits = oof_logits[sid].copy()
            logits[0] += shift
            probs = _softmax(logits[None, :])[0]
            alpha_probs[sid] = [float(v) for v in probs]
            cls = classes[int(np.argmax(probs))]
            pred_anom = cls != "NORMAL"
            pred_type = None if not pred_anom else cls
            gt_anom, gt_type = gt_by_id[sid]
            if not gt_anom and pred_anom:
                fp += 1
                fp_by_type[cls] = fp_by_type.get(cls, 0) + 1
            if gt_anom and not pred_anom:
                fn += 1
                key = str(gt_type or "UNKNOWN")
                fn_by_type[key] = fn_by_type.get(key, 0) + 1
            preds.append(
                SimpleNamespace(
                    sample_id=sid,
                    pred_is_anomaly=pred_anom,
                    pred_type=pred_type,
                    gt_is_anomaly=gt_anom,
                    gt_type=gt_type,
                )
            )
        w_eff = effective_normal_weight(preds, w_test)
        quad = compute(preds, weighted=True, normal_weight=w_eff, anomaly_types=anom_types_tuple)
        unweighted = compute(preds, weighted=False, anomaly_types=anom_types_tuple)
        tp = n_pos_all - fn
        prec_w = tp / max(tp + fp * w_eff, 1e-12)
        recall = tp / max(n_pos_all, 1)
        fpr = fp / max(n_neg_all, 1)
        probs_by_alpha[alpha] = alpha_probs
        rows.append(
            {
                "alpha": alpha,
                "normal_logit_shift_full": round(
                    compute_normal_logit_shift(n_neg_all, n_pos_all, w_test, alpha), 6
                ),
                "quad": quad.to_dict(),
                "unweighted": unweighted.to_dict(),
                "precision_weighted": round(prec_w, 4),
                "recall": round(recall, 4),
                "fp": fp,
                "fn": fn,
                "fpr": round(fpr, 4),
                "fp_by_type": fp_by_type,
                "fn_by_type": fn_by_type,
            }
        )

    base = next(row for row in rows if abs(row["alpha"]) < 1e-12)
    base_ati = float(base["quad"]["ati_macro_f1"])
    base_ad = float(base["quad"]["ad_f1"])
    base_fpr = float(base["fpr"])
    for row in rows:
        row["qualified"] = bool(
            float(row["quad"]["ati_macro_f1"]) >= base_ati - max_drop - 1e-12
        )
    qualified = [row for row in rows if row["qualified"]] or [base]
    chosen = max(
        qualified,
        key=lambda r: (
            round(float(r["quad"]["ad_f1"]), 6),
            round(float(r["quad"]["ati_macro_f1"]), 6),
            -float(r["alpha"]),
        ),
    )
    chosen_alpha = float(chosen["alpha"])
    delta_ad_f1 = float(chosen["quad"]["ad_f1"]) - base_ad
    delta_ati = float(chosen["quad"]["ati_macro_f1"]) - base_ati
    fpr_reduction = (base_fpr - float(chosen["fpr"])) / max(base_fpr, 1e-12)

    # Sub-bucket diagnostics on calibrated D_tr OOF for P2 SPLIT@d+1 pre-screening.
    chosen_probs = probs_by_alpha[chosen_alpha]
    h_norm_hi = [
        sid for sid in eval_ids
        if int(np.argmax(chosen_probs[sid])) == 0 and chosen_probs[sid][0] >= h_norm_split_p
    ]
    h_norm_lo = [
        sid for sid in eval_ids
        if int(np.argmax(chosen_probs[sid])) == 0 and chosen_probs[sid][0] < h_norm_split_p
    ]
    h_cpu_hi = [
        sid for sid in eval_ids
        if int(np.argmax(chosen_probs[sid])) == 1 and chosen_probs[sid][1] >= h_cpu_split_p
    ]
    h_cpu_lo = [
        sid for sid in eval_ids
        if int(np.argmax(chosen_probs[sid])) == 1 and chosen_probs[sid][1] < h_cpu_split_p
    ]

    def _bucket_stats(sids: Sequence[str], target: str) -> Dict[str, Any]:
        total = len(sids)
        match = sum(1 for sid in sids if labels[sid] == target)
        anom = sum(1 for sid in sids if labels[sid] != "NORMAL")
        fp_n = sum(1 for sid in sids if labels[sid] == "NORMAL") if target != "NORMAL" else 0
        return {
            "total": total,
            "target_count": match,
            "target_purity": round(match / max(total, 1), 4),
            "anomaly_count": anom,
            "anomaly_rate": round(anom / max(total, 1), 4),
            "normal_fp": fp_n,
        }

    return {
        "chosen_alpha": chosen_alpha,
        "chosen_shift_full": chosen["normal_logit_shift_full"],
        "w_test": float(w_test),
        "n_samples": len(eval_ids),
        "n_neg": n_neg_all,
        "n_pos": n_pos_all,
        "max_ati_drop_abs": max_drop,
        "delta_ad_f1": round(delta_ad_f1, 4),
        "delta_ati_macro_f1": round(delta_ati, 4),
        "fpr_reduction_ratio": round(fpr_reduction, 4),
        "stop_loss_pass": bool(
            (delta_ad_f1 >= 0.01 or fpr_reduction >= 0.30)
            and delta_ati >= -max_drop - 1e-12
        ),
        "baseline": base,
        "chosen": chosen,
        "split_diagnostics": {
            "h_norm_split_p": h_norm_split_p,
            "h_norm_quiet": _bucket_stats(h_norm_hi, "NORMAL"),
            "h_norm_borderline": _bucket_stats(h_norm_lo, "NORMAL"),
            "h_cpu_split_p": h_cpu_split_p,
            "h_cpu_high": _bucket_stats(h_cpu_hi, "CPU"),
            "h_cpu_borderline": _bucket_stats(h_cpu_lo, "CPU"),
        },
        "grid": rows,
    }


def gate_hypothesis_entries(
    oof: HypothesisOof,
    min_oof_auc: float,
    min_entries: int = 2,
) -> HypothesisOof:
    """Keep only entries whose OOF AUC clears the gate; degrade to R0 otherwise.

    A noise router written into ``[Select]`` teaches the model to select by noise, which is
    worse than not selecting at all. If fewer than ``min_entries`` entries clear the bar,
    the route collapses to the single frozen R0 entry (``degraded_to_r0=True``) and the
    summary records why.
    """
    admitted: List[str] = []
    reasons: Dict[str, str] = {}
    for strategy_id, auc in oof.oof_auc.items():
        if auc is None:
            reasons[strategy_id] = "no out-of-fold scores for this entry"
            continue
        if auc >= min_oof_auc:
            admitted.append(strategy_id)
        else:
            reasons[strategy_id] = f"oof_auc {auc:.3f} < {min_oof_auc}"
    if len(admitted) < min_entries:
        oof.admitted = []
        oof.degraded_to_r0 = True
        reasons["__route__"] = (
            f"{len(admitted)} entr{'y' if len(admitted) == 1 else 'ies'} cleared "
            f"oof_auc >= {min_oof_auc}; the route degrades to R0"
        )
    else:
        oof.admitted = admitted
        oof.degraded_to_r0 = False
    oof.reasons = reasons
    return oof


def _layer_of(gt: Optional[Tuple[bool, Optional[str]]]) -> str:
    is_anomaly, gt_type = gt or (False, None)
    if not is_anomaly:
        return "NORMAL"
    return str(gt_type or "NORMAL").upper()


def _auc_ovr(scores: Sequence[float], labels: Sequence[float]) -> Optional[float]:
    positives = [score for score, label in zip(scores, labels) if label >= 0.5]
    negatives = [score for score, label in zip(scores, labels) if label < 0.5]
    return _rank_auc(positives, negatives)


def _rank_auc(positives: Sequence[float], negatives: Sequence[float]) -> Optional[float]:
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


# --------------------------------------------------------------------------- #
# normal guard
# --------------------------------------------------------------------------- #


@dataclass
class NormalGuard:
    """Normal-confirmation guard predicate.

    Supports two modes:
    - ``kind == "univariate"``: legacy single-threshold predicate on one signature dimension.
    - ``kind == "p1_multivariate"``: 47-d calibrated hypothesis router ``p_NORM >= thr``
      combined with P1 discriminative rule silence, fitted strictly on D_tr OOF under
      ``guard_min_normal_precision`` (0.95) and ``guard_min_trigger_rate`` (0.01).
    """

    dimension: int = -1
    dimension_name: str = ""
    threshold: float = 0.0
    direction: str = "below"      # trigger when value <= threshold | >=
    trigger_rate: float = 0.0
    normal_precision: float = 0.0
    admitted: bool = False
    reason: str = ""
    kind: str = "univariate"      # univariate | p1_multivariate
    p_norm_threshold: float = 0.0
    require_no_p1_disc_rule: bool = False
    prior_alpha: float = 0.0
    deploy_normal_precision: float = 0.0

    def triggers(self, feature_row: Sequence[float]) -> bool:
        if not self.admitted or self.kind != "univariate" or self.dimension < 0:
            return False
        value = float(feature_row[self.dimension])
        return value <= self.threshold if self.direction == "below" else value >= self.threshold

    def triggers_multivariate(
        self,
        p_norm: float,
        primary_is_normal: bool,
        p1_disc_fired: Optional[bool] = None,
    ) -> bool:
        if not self.admitted or self.kind != "p1_multivariate":
            return False
        if not primary_is_normal:
            return False
        if self.require_no_p1_disc_rule:
            # Fail closed when rule firing state was not supplied.
            if p1_disc_fired is None or bool(p1_disc_fired):
                return False
        return float(p_norm) >= float(self.p_norm_threshold)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NormalGuard":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


DEFAULT_MULTIVARIATE_GUARD_GRID: Tuple[float, ...] = (
    0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.85,
)


def fit_multivariate_normal_guard(
    oof_probs_by_entry: Mapping[str, Mapping[str, float]],
    target_by_strategy: Mapping[str, Optional[str]],
    p1_disc_fired_by_id: Mapping[str, bool],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    config: RouterConfig,
    w_test: Optional[float] = None,
    prior_alpha: float = 0.0,
    threshold_grid: Sequence[float] = DEFAULT_MULTIVARIATE_GUARD_GRID,
) -> NormalGuard:
    """Fit a multivariate P1+P2 normal_guard strictly on D_tr OOF predictions.

    Selects the highest-coverage threshold ``thr`` on calibrated OOF ``p_NORM``
    (combined with zero P1 discriminative rules fired) whose ``D_tr`` OOF
    ``P(NORMAL | trigger) >= config.guard_min_normal_precision`` and
    ``trigger_rate >= config.guard_min_trigger_rate``.
    """
    normal_entries = [
        sid for sid, tgt in target_by_strategy.items()
        if tgt and str(tgt).upper() == "NORMAL" and sid in oof_probs_by_entry
    ]
    if not normal_entries:
        return NormalGuard(
            kind="p1_multivariate",
            reason="no NORMAL hypothesis entry available for multivariate guard",
        )
    all_entries = [sid for sid in oof_probs_by_entry if oof_probs_by_entry[sid]]
    sample_ids = sorted(
        sid for sid in gt_by_id
        if any(sid in oof_probs_by_entry[entry] for entry in normal_entries)
    )
    if not sample_ids:
        return NormalGuard(kind="p1_multivariate", reason="no D_tr OOF rows")

    n_neg_all = sum(1 for sid in sample_ids if not gt_by_id[sid][0])
    n_pos_all = len(sample_ids) - n_neg_all
    deploy_scale = (
        float(w_test) / max(n_neg_all / max(n_pos_all, 1), 1e-12)
        if (w_test is not None and w_test > 0.0 and n_neg_all > 0 and n_pos_all > 0)
        else 1.0
    )

    # Precompute OOF primary and p_norm per sample.
    oof_primary_norm: Dict[str, Tuple[bool, float]] = {}
    for sid in sample_ids:
        scored = [
            (entry, float(oof_probs_by_entry[entry].get(sid, 0.0)))
            for entry in all_entries
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        top_entry, top_prob = scored[0]
        is_norm = top_entry in normal_entries
        oof_primary_norm[sid] = (is_norm, top_prob)

    best: Optional[NormalGuard] = None
    for thr in sorted({float(t) for t in threshold_grid}, reverse=True):
        triggered = [
            sid for sid in sample_ids
            if oof_primary_norm[sid][0]
            and oof_primary_norm[sid][1] >= thr
            and not bool(p1_disc_fired_by_id.get(sid, False))
        ]
        rate = len(triggered) / max(len(sample_ids), 1)
        if rate < config.guard_min_trigger_rate:
            continue
        normal_hits = sum(1 for sid in triggered if not gt_by_id[sid][0])
        anom_hits = len(triggered) - normal_hits
        precision = normal_hits / max(len(triggered), 1)
        if precision < config.guard_min_normal_precision:
            continue
        deploy_prec = (normal_hits * deploy_scale) / max(
            normal_hits * deploy_scale + anom_hits, 1e-12
        )
        cand = NormalGuard(
            dimension=-1,
            dimension_name="p1_multivariate(p_NORM & no_p1_disc_rule)",
            threshold=round(thr, 4),
            direction="above",
            trigger_rate=round(rate, 4),
            normal_precision=round(precision, 4),
            admitted=True,
            reason=(
                f"D_tr OOF trigger_rate={rate:.3f} >= {config.guard_min_trigger_rate} "
                f"and P(NORMAL|trig)={precision:.4f} >= {config.guard_min_normal_precision} "
                f"(deploy_P={deploy_prec:.4f})"
            ),
            kind="p1_multivariate",
            p_norm_threshold=round(thr, 4),
            require_no_p1_disc_rule=True,
            prior_alpha=round(float(prior_alpha), 4),
            deploy_normal_precision=round(deploy_prec, 4),
        )
        # Prefer largest safe coverage among thresholds clearing the pre-registered precision bar.
        if best is None or cand.trigger_rate > best.trigger_rate:
            best = cand

    if best is None:
        return NormalGuard(
            kind="p1_multivariate",
            require_no_p1_disc_rule=True,
            prior_alpha=round(float(prior_alpha), 4),
            reason=(
                f"no threshold reached D_tr OOF P(NORMAL|trigger) >= "
                f"{config.guard_min_normal_precision} at trigger_rate >= "
                f"{config.guard_min_trigger_rate}"
            ),
        )
    return best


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
    min_coverage: float = 0.05,
) -> ApplicabilityPredicate:
    """Fit a shallow tree on applicability labels and keep the success path as a predicate.

    ``probabilities`` may be a routing probability (thresholded at 0.5) or an already
    binary applicability label. The tree is a post-hoc distillation of the router head:
    it does not route anything,
    it only produces a checkable ``applicability_pred`` for the rule audit. When the
    mined text and the tree disagree, the tree wins because it is decidable.

    ``min_samples_leaf`` is 5% of the rows and a leaf must cover at least 5% of them.
    With sklearn's default ``min_samples_leaf=1`` a single-sample pure leaf has
    ``precision=1.0, coverage=1/240`` and wins the ``(precision, coverage)`` sort every
    time, so every predicate degenerated to one sample and the audit could not tell an
    applicable entry from an inapplicable one.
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

    min_samples_leaf = max(12, int(round(min_coverage * len(x))))
    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    tree.fit(x, y)
    paths = _success_paths(tree, dimension_names)
    if not paths:
        return ApplicabilityPredicate(
            strategy_id=strategy_id,
            text="",
            reason="tree produced no success path",  # type: ignore[arg-type]
        )
    eligible = [path for path in paths if path["coverage"] >= min_coverage]
    if not eligible:
        return ApplicabilityPredicate(
            strategy_id=strategy_id,
            text="",
            reason=(
                "no success path covers >= "
                f"{min_coverage:.0%} of the probe rows"
            ),  # type: ignore[arg-type]
        )

    def rank(path: Mapping[str, Any]) -> Tuple[float, float, float]:
        precision = float(path["precision"])
        coverage = float(path["coverage"])
        f1 = 2 * precision * coverage / max(precision + coverage, 1e-12)
        return (f1, coverage, precision)

    best = max(eligible, key=rank)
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
            # sklearn >= 1.3 stores ``tree_.value`` normalised (each leaf sums to 1), so
            # dividing by the root's value gives 1/n for every leaf. The row counts come
            # from ``n_node_samples``; that is what coverage means here.
            leaf_samples = float(tree.tree_.n_node_samples[node])
            paths.append(
                {
                    "conditions": list(conditions),
                    "precision": round(success / total, 4),
                    "coverage": round(
                        leaf_samples / max(float(tree.tree_.n_node_samples[0]), 1.0), 4
                    ),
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
        route_target: str = "coverage_ad",
        target_by_strategy: Optional[Mapping[str, Optional[str]]] = None,
        degraded_to_r0: bool = False,
    ) -> None:
        self.strategy_ids = list(strategy_ids)
        self.ad_model = ad_model
        self.ati_model = ati_model
        self.guard = guard or NormalGuard()
        self.tau_route = tau_route
        self.global_entry_id = global_entry_id
        self.k_fallback = k_fallback
        self.dimension_names = list(dimension_names)
        self.route_target = route_target
        self.target_by_strategy = dict(target_by_strategy or {})
        self.degraded_to_r0 = degraded_to_r0

    def probabilities(self, feature_row: Sequence[float]) -> Dict[str, float]:
        output = self.ad_model.predict_proba([feature_row])[0]
        return {
            strategy_id: float(output[index])
            for index, strategy_id in enumerate(self.strategy_ids)
        }

    def route(
        self,
        sample_id: str,
        feature_row: Sequence[float],
        p1_disc_fired: Optional[bool] = None,
    ) -> RouteDecision:
        if self.guard.kind == "univariate" and self.guard.triggers(feature_row):
            return RouteDecision(sample_id=sample_id, branch="guard")
        probabilities = self.probabilities(feature_row)
        ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
        primary, p_primary = ranked[0]
        primary_target = self.target_by_strategy.get(primary)
        fallback = ranked[1][0] if len(ranked) > 1 else self.global_entry_id
        if primary_target and len(ranked) > 1:
            for cand_id, _ in ranked[1:]:
                if self.target_by_strategy.get(cand_id) != primary_target:
                    fallback = cand_id
                    break
        if self.guard.kind == "p1_multivariate" and self.guard.triggers_multivariate(
            p_primary,
            primary_is_normal=(str(primary_target or "").upper() == "NORMAL"),
            p1_disc_fired=p1_disc_fired,
        ):
            return RouteDecision(
                sample_id=sample_id,
                branch="guard",
                primary=primary,
                fallback=fallback,
                p_primary=p_primary,
                probabilities=probabilities,
            )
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
            "route_target": self.route_target,
            "target_by_strategy": self.target_by_strategy,
            "degraded_to_r0": self.degraded_to_r0,
            "ad_heads": self.ad_model.state(),
            "ati_heads": self.ati_model.state() if self.ati_model else None,
            "normal_guard": self.guard.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Router":
        ad_heads = payload.get("ad_heads") or {}
        ad_model: Any
        if str(ad_heads.get("kind") or "") == "hypothesis_softmax":
            ad_model = HypothesisRouterModel.from_state(ad_heads)
        else:
            ad_model = MultiLabelModel.from_state(ad_heads)
        return cls(
            strategy_ids=payload.get("strategy_ids") or [],
            ad_model=ad_model,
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
            route_target=str(payload.get("route_target") or "coverage_ad"),
            target_by_strategy=payload.get("target_by_strategy") or {},
            degraded_to_r0=bool(payload.get("degraded_to_r0")),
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
    table: Any,
    sample_ids: Sequence[str],
    global_entry_id: str,
    tau_grid: Sequence[float] = tuple(TAU_GRID),
    max_accuracy_drop_abs: float = 0.005,
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Pick ``tau_route`` on OOF probabilities with the documented rule.

    1. keep only taus whose complete-route AD accuracy is within ``max_accuracy_drop_abs``
       of the never-abstain reference;
    2. among those take the largest ``ati_macro_f1``;
    3. on a tie take the more conservative (larger) tau;
    4. if nothing qualifies, return ``None`` -- the round runs without abstain.

    ``normal_weight`` is ``w_test``: the accuracy used for the tolerance is the primary
    (deployment-prior) one, because a tau that keeps unweighted accuracy while raising
    the NORMAL false-positive rate is not qualified. Both quads are recorded per tau.
    """
    from library.metrics import compute, effective_normal_weight

    strategy_ids = list(probabilities)
    weighted = normal_weight is not None
    reference = _route_preds(
        probabilities, table, sample_ids, global_entry_id, strategy_ids, tau=0.0
    )
    weight = effective_normal_weight(reference, normal_weight) if weighted else 1.0
    reference_quad = compute(reference, weighted=weighted, normal_weight=weight)

    rows: List[Dict[str, Any]] = []
    for tau in sorted(set([0.0] + list(tau_grid))):
        preds = _route_preds(
            probabilities, table, sample_ids, global_entry_id, strategy_ids, tau
        )
        quad = compute(preds, weighted=weighted, normal_weight=weight)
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
                "unweighted": compute(preds).to_dict() if weighted else quad.to_dict(),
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
            "reference_unweighted": (
                compute(reference).to_dict() if weighted else reference_quad.to_dict()
            ),
            "convention": (
                "primary (NORMAL rows scaled to the D_test class prior)"
                if weighted
                else "unweighted (no w given)"
            ),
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
        "reference_unweighted": (
            compute(reference).to_dict() if weighted else reference_quad.to_dict()
        ),
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior)"
            if weighted
            else "unweighted (no w given)"
        ),
        "chosen": chosen,
        "grid": rows,
    }


def _route_preds(
    probabilities: Mapping[str, Mapping[str, float]],
    table: Any,
    sample_ids: Sequence[str],
    global_entry_id: str,
    strategy_ids: Sequence[str],
    tau: Optional[float],
) -> List[Any]:
    """Simulate the whole route on the coverage table (lookup, no generation)."""
    preds: List[Any] = []
    for sample_id in sample_ids:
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
        preds.append(_prediction_from_cell(sample_id, chosen, table))
    return preds


def _prediction_from_cell(
    sample_id: str,
    strategy_id: str,
    table: Any,
) -> Any:
    """Read one cell's answer out of the coverage table.

    The table holds the matrix's own ``pred_is_anomaly`` / ``pred_type``, so a correct
    NORMAL window stays NORMAL. Deriving the prediction from ``composite_score`` instead
    is the defect this signature exists to prevent: score 1.0 means "answered correctly",
    which for a NORMAL window means "said NORMAL".
    """
    from library.metrics import SamplePrediction

    gt_is_anomaly, gt_type = table.gt.get(sample_id, (False, None))
    predicted, pred_type = table.prediction(sample_id, strategy_id)
    return SamplePrediction(
        sample_id=sample_id,
        pred_is_anomaly=predicted,
        pred_type=pred_type,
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
    from library.router_fit import CellTable

    predictions = {}
    for sample_id, row in success.items():
        for strategy_id, value in row.items():
            if value is None:
                continue
            predicted = value >= 0.5
            predictions[(sample_id, strategy_id)] = (
                (True, gt_by_id[sample_id][1]) if predicted else (False, None)
            )
    table = CellTable(
        scores=scores,
        ad_success={},
        gt=gt_by_id,
        predictions=predictions,
    )
    scan = scan_tau(oof.probabilities, table, sample_ids, "G", normal_weight=4.0)
    assert scan["convention"].startswith("primary")
    assert "reference_unweighted" in scan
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
