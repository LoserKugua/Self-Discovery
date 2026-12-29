"""Route 1 Open-World Gate: Unsupervised D_tr NORMAL OOD Envelope + Seen Router Triage.

Separates every telemetry window into three exclusive branches without touching any
unseen-fault training labels:

``guard_normal``      seen router assigns ``p_NORM >= tau_norm``, no P1 discriminative
                      rule fired, and the window sits inside the unsupervised
                      ``D_tr NORMAL`` feature envelope (``ood_excess < tau_ood``).
                      Short-circuited to NORMAL without calling the LLM.
``seen_confident``    non-guard window where the seen router is sharp
                      (``p_seen_top1 >= tau_seen`` and ``norm_entropy <= tau_ent``)
                      and any OOD excursion matches the predicted seen fault family.
``open_world``        all remaining non-guard windows: low router confidence, high
                      entropy, or an anomaly family exceeding the ``D_tr NORMAL``
                      envelope outside the router's top seen class. Escalated to the
                      strategy-library LLM with NO seen-router probabilities injected
                      and WITH the full pluggable strategy library (including unseen cards).

    python -m library.open_world_gate --selftest
    python -m library.open_world_gate --stage fit --run-dir results/lib/lofo_b_25_jvm_disk
    python -m library.open_world_gate --stage audit-val --run-dir results/lib/lofo_b_25_jvm_disk
    python -m library.open_world_gate --stage combine --run-dir results/lib/ow_x \\
        --preds results/lib/ow_x/withcard_ep2/preds_test_self.jsonl \\
        --seen-types CPU,MEMORY --unseen-types JVM --out-metrics out.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STRATEGY_TO_FAMILY: Dict[str, str] = {
    "H_NORM": "NORMAL",
    "H_CPU": "CPU",
    "H_MEM": "MEMORY",
    "H_NET": "NETWORK",
    "H_DISK": "DISK",
    "H_JVM": "JVM",
    "H_CODE": "CODE_ERROR",
    "H_PORT": "PORT_MISCONFIG",
}


def dimension_to_family(dim_name: str) -> str:
    """Map a ``p1_*`` feature name to its coarse fault family."""
    name = str(dim_name or "").lower()
    if name.startswith("p1_cpu_"):
        return "CPU"
    if name.startswith("p1_mem_"):
        return "MEMORY"
    if name.startswith("p1_disk_"):
        return "DISK"
    if name.startswith("p1_jvm_"):
        return "JVM"
    if (
        name.startswith("p1_net_")
        or name.startswith("p1_topo_")
        or name.startswith("p1_trace_")
    ):
        return "NETWORK"
    if name.startswith("p1_code_"):
        return "CODE_ERROR"
    if name.startswith("p1_port_"):
        return "PORT_MISCONFIG"
    return "OTHER"


# --------------------------------------------------------------------------- #
# unsupervised D_tr NORMAL envelope
# --------------------------------------------------------------------------- #


@dataclass
class NormalEnvelope:
    """Per-dimension upper envelope fitted strictly on ``D_tr NORMAL`` ``p1_features``."""

    dimensions: List[str]
    median: List[float]
    q_high: List[float]
    scale: List[float]
    quantile: float = 99.5
    n_normal_fit: int = 0
    oof_fpr_at_tau: Dict[str, float] = field(default_factory=dict)
    dropped_unstable_dims: List[str] = field(default_factory=list)

    @classmethod
    def fit(
        cls,
        normal_graphs: Sequence[Any],
        quantile: float = 99.5,
        dimensions: Optional[Sequence[str]] = None,
        max_dim_oof_fpr: float = 0.02,
        tau_prune: float = 0.50,
    ) -> "NormalEnvelope":
        """Fit strictly on ``D_tr NORMAL`` rows; refuses val/test and anomaly rows.

        Uses date-block folds (when >= 2 distinct dates exist) or contiguous
        chronological blocks to detect and prune dimensions whose cross-block
        OOF exceedance rate at ``tau_prune`` exceeds ``max_dim_oof_fpr``.
        """
        import numpy as np

        from knowledge.eg_lite import assert_no_test, assert_no_val

        assert_no_val(normal_graphs, context="open_world_gate.NormalEnvelope.fit")
        assert_no_test(normal_graphs, context="open_world_gate.NormalEnvelope.fit")
        normals = [g for g in normal_graphs if not getattr(g, "gt_is_anomaly", False)]
        if not normals:
            raise ValueError("NormalEnvelope.fit requires at least one D_tr NORMAL graph")

        if dimensions is None:
            dims = sorted(
                {
                    str(k)
                    for g in normals
                    for k in (getattr(g, "p1_features", None) or {}).keys()
                }
            )
        else:
            dims = [str(d) for d in dimensions]
        if not dims:
            raise ValueError("NormalEnvelope.fit found zero p1_features dimensions")

        mat = np.asarray(
            [
                [float((getattr(g, "p1_features", None) or {}).get(d, 0.0)) for d in dims]
                for g in normals
            ],
            dtype=np.float64,
        )
        n = mat.shape[0]
        dates = [str(getattr(g, "date", "") or "") for g in normals]
        unique_dates = sorted({d for d in dates if d})
        fold_masks: List[Any] = []
        if len(unique_dates) >= 2:
            for d_val in unique_dates:
                mask = np.asarray([d == d_val for d in dates], dtype=bool)
                if mask.any() and (~mask).any():
                    fold_masks.append(mask)
        if not fold_masks:
            folds = 5 if n >= 25 else max(2, n)
            # Blocks follow the window time, not the row order of the input file.
            starts = np.asarray([str(getattr(g, "window_start", "") or "") for g in normals])
            fold_ids = np.empty(n, dtype=int)
            fold_ids[np.argsort(starts, kind="stable")] = np.floor(
                np.arange(n) * folds / n).astype(int)
            for f in range(folds):
                mask = fold_ids == f
                if mask.any() and (~mask).any():
                    fold_masks.append(mask)

        # Cross-block OOF exceedance per dimension for drift pruning.
        oof_exc = np.zeros_like(mat)
        for val_mask in fold_masks:
            tr_mat = mat[~val_mask]
            tr_med = np.median(tr_mat, axis=0)
            tr_qhi = np.percentile(tr_mat, float(quantile), axis=0)
            tr_scl = np.maximum(tr_qhi - tr_med, 1.0)
            oof_exc[val_mask] = (mat[val_mask] - tr_qhi) / tr_scl

        dropped_dims: List[str] = []
        keep_idx = list(range(len(dims)))
        if max_dim_oof_fpr < 1.0 and fold_masks:
            dim_fpr = (oof_exc >= float(tau_prune)).mean(axis=0)
            candidate_keep = [i for i in range(len(dims)) if float(dim_fpr[i]) <= float(max_dim_oof_fpr)]
            if candidate_keep:
                dropped_dims = [dims[i] for i in range(len(dims)) if float(dim_fpr[i]) > float(max_dim_oof_fpr)]
                keep_idx = candidate_keep

        kept_dims = [dims[i] for i in keep_idx]
        kept_mat = mat[:, keep_idx]
        med = np.median(kept_mat, axis=0)
        qhi = np.percentile(kept_mat, float(quantile), axis=0)
        scl = np.maximum(qhi - med, 1.0)

        tau_grid = (0.0, 0.25, 0.5, 1.0, 2.0)
        oof_max_exc = oof_exc[:, keep_idx].max(axis=1)
        oof_fpr = {
            f"{tau:.2f}": round(float((oof_max_exc >= tau).mean()), 4)
            for tau in tau_grid
        }
        return cls(
            dimensions=kept_dims,
            median=[round(float(x), 6) for x in med],
            q_high=[round(float(x), 6) for x in qhi],
            scale=[round(float(x), 6) for x in scl],
            quantile=float(quantile),
            n_normal_fit=int(n),
            oof_fpr_at_tau=oof_fpr,
            dropped_unstable_dims=dropped_dims,
        )

    def evaluate_graph(self, graph: Any) -> Tuple[float, str, str]:
        """Return ``(max_excess, top_dim, top_family)`` against the NORMAL envelope."""
        feats = getattr(graph, "p1_features", None) or {}
        best_exc = -1e9
        best_dim = ""
        for idx, dim in enumerate(self.dimensions):
            val = float(feats.get(dim, 0.0))
            exc = (val - self.q_high[idx]) / max(self.scale[idx], 1.0)
            if exc > best_exc:
                best_exc = exc
                best_dim = dim
        return float(best_exc), best_dim, dimension_to_family(best_dim)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NormalEnvelope":
        return cls(
            dimensions=[str(x) for x in (raw.get("dimensions") or [])],
            median=[float(x) for x in (raw.get("median") or [])],
            q_high=[float(x) for x in (raw.get("q_high") or [])],
            scale=[float(x) for x in (raw.get("scale") or [])],
            quantile=float(raw.get("quantile", 99.5)),
            n_normal_fit=int(raw.get("n_normal_fit", 0)),
            oof_fpr_at_tau=dict(raw.get("oof_fpr_at_tau") or {}),
            dropped_unstable_dims=[str(x) for x in (raw.get("dropped_unstable_dims") or [])],
        )


# --------------------------------------------------------------------------- #
# three-branch open-world gate
# --------------------------------------------------------------------------- #


@dataclass
class GateDecision:
    sample_id: str
    branch: str                  # guard_normal | seen_confident | open_world
    p_norm: float
    seen_top1: str
    p_seen_top1: float
    norm_entropy: float
    ood_excess: float
    top_ood_dim: str
    top_ood_family: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OpenWorldGate:
    """Three-branch triage gate combining a seen-class router with a NORMAL envelope."""

    envelope: NormalEnvelope
    tau_norm: float = 0.85
    tau_seen: float = 0.85
    tau_ent: float = 0.35
    tau_ood: float = 0.50

    def decide(
        self,
        sample_id: str,
        graph: Any,
        router_probs: Optional[Mapping[str, float]] = None,
        p1_disc_fired: bool = False,
    ) -> GateDecision:
        ood_excess, top_dim, top_fam = self.envelope.evaluate_graph(graph)
        h_probs = {
            str(k): float(v)
            for k, v in (router_probs or {}).items()
            if str(k) != "G"
        }
        if not h_probs:
            branch = "guard_normal" if (ood_excess < self.tau_ood and not p1_disc_fired) else "open_world"
            return GateDecision(
                sample_id=sample_id,
                branch=branch,
                p_norm=0.0,
                seen_top1="",
                p_seen_top1=0.0,
                norm_entropy=1.0,
                ood_excess=round(ood_excess, 4),
                top_ood_dim=top_dim,
                top_ood_family=top_fam,
                reason="no_router_probs",
            )

        total_p = sum(max(v, 0.0) for v in h_probs.values()) or 1.0
        normed = {k: max(v, 0.0) / total_p for k, v in h_probs.items()}
        p_norm = float(normed.get("H_NORM", 0.0))
        ranked = sorted(normed.items(), key=lambda item: (-item[1], item[0]))
        seen_top1, p_seen_top1 = ranked[0]
        seen_top1_fam = STRATEGY_TO_FAMILY.get(seen_top1, "OTHER")
        k_cls = max(len(normed), 2)
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in normed.values()) / math.log(k_cls)

        if p_norm >= self.tau_norm and not p1_disc_fired and ood_excess < self.tau_ood:
            branch = "guard_normal"
            reason = f"p_norm={p_norm:.3f}>={self.tau_norm:.2f} & ood={ood_excess:.2f}<{self.tau_ood:.2f}"
        elif (
            seen_top1 != "H_NORM"
            and p_seen_top1 >= self.tau_seen
            and entropy <= self.tau_ent
            and (
                ood_excess < self.tau_ood
                or top_fam == seen_top1_fam
                or top_fam == "OTHER"
            )
        ):
            branch = "seen_confident"
            reason = f"seen={seen_top1}({p_seen_top1:.3f}) ent={entropy:.3f} ood_fam={top_fam}"
        else:
            branch = "open_world"
            if ood_excess >= self.tau_ood and top_fam != seen_top1_fam:
                reason = f"ood_mismatch({top_fam}!={seen_top1_fam}, exc={ood_excess:.2f})"
            elif entropy > self.tau_ent:
                reason = f"high_entropy({entropy:.3f}>{self.tau_ent:.2f})"
            else:
                reason = f"low_confidence({seen_top1}={p_seen_top1:.3f})"

        return GateDecision(
            sample_id=sample_id,
            branch=branch,
            p_norm=round(p_norm, 4),
            seen_top1=seen_top1,
            p_seen_top1=round(p_seen_top1, 4),
            norm_entropy=round(entropy, 4),
            ood_excess=round(ood_excess, 4),
            top_ood_dim=top_dim,
            top_ood_family=top_fam,
            reason=reason,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tau_norm": self.tau_norm,
            "tau_seen": self.tau_seen,
            "tau_ent": self.tau_ent,
            "tau_ood": self.tau_ood,
            "envelope": self.envelope.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "OpenWorldGate":
        return cls(
            envelope=NormalEnvelope.from_dict(raw["envelope"]),
            tau_norm=float(raw.get("tau_norm", 0.85)),
            tau_seen=float(raw.get("tau_seen", 0.85)),
            tau_ent=float(raw.get("tau_ent", 0.35)),
            tau_ood=float(raw.get("tau_ood", 0.50)),
        )

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: pathlib.Path) -> "OpenWorldGate":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# combination & evaluation helpers
# --------------------------------------------------------------------------- #


def discriminative_rules(path: pathlib.Path) -> List[Any]:
    """Admitted discriminative P1 rules of ``knowledge_rules.json`` ([] when absent)."""
    from library.rules import RuleSet

    if not path.exists():
        return []
    return [
        r for r in RuleSet.load(path).rules if r.role == "discriminative" and r.admitted
    ]


def any_rule_fired(rules: Sequence[Any], graph: Any) -> bool:
    from library.knowledge_rules import _rule_triggers

    return any(_rule_triggers(rule, graph) for rule in rules)


def decide_graphs(
    gate: OpenWorldGate,
    graphs: Sequence[Any],
    router: Any,
    rules: Sequence[Any] = (),
) -> List[GateDecision]:
    """Route every graph through the seen-class router and the three-branch gate."""
    from knowledge.eg_lite import graph_vector_for_dimensions

    return [
        gate.decide(
            g.sample_id,
            g,
            router.probabilities(graph_vector_for_dimensions(g, router.dimension_names)),
            p1_disc_fired=any_rule_fired(rules, g),
        )
        for g in graphs
    ]


def combine_open_world_predictions(
    decisions: Sequence[GateDecision],
    llm_preds_by_id: Mapping[str, Any],
    seen_types: Sequence[str],
    unseen_types: Sequence[str],
    allowed_types: Sequence[str],
    seen_confident_source: str = "llm",
) -> Dict[str, Any]:
    """Combine Stage-1 ``guard_normal`` with Stage-2 LLM predictions and report seen/unseen.

    ``seen_confident_source`` decides who answers the ``seen_confident`` branch: ``llm``
    keeps the LLM answer, ``router`` takes the seen router's top class without a call.
    """
    if seen_confident_source not in ("llm", "router"):
        raise ValueError(f"unknown seen_confident_source {seen_confident_source!r}")
    from library.metrics import SamplePrediction, evaluate_seen_unseen

    seen_set = {t.upper() for t in seen_types}
    unseen_set = {t.upper() for t in unseen_types}
    branch_counts: Counter[str] = Counter()
    combined: List[SamplePrediction] = []
    saved_fp = 0
    lost_tp_seen = 0
    lost_tp_unseen = 0

    for dec in decisions:
        branch_counts[dec.branch] += 1
        src = llm_preds_by_id[dec.sample_id]
        if dec.branch == "guard_normal":
            if bool(src.pred_is_anomaly) and not bool(src.gt_is_anomaly):
                saved_fp += 1
            elif bool(src.pred_is_anomaly) and bool(src.gt_is_anomaly):
                gt_t = str(src.gt_type or "").upper()
                if gt_t in unseen_set:
                    lost_tp_unseen += 1
                elif gt_t in seen_set:
                    lost_tp_seen += 1
            combined.append(
                SamplePrediction(
                    sample_id=src.sample_id,
                    gt_is_anomaly=bool(src.gt_is_anomaly),
                    gt_type=src.gt_type,
                    pred_is_anomaly=False,
                    pred_type=None,
                    date=src.date,
                    block_order=src.block_order,
                    select_mode=src.select_mode,
                    source="ow_guard_normal",
                )
            )
        elif dec.branch == "seen_confident" and seen_confident_source == "router":
            combined.append(
                SamplePrediction(
                    sample_id=src.sample_id,
                    gt_is_anomaly=bool(src.gt_is_anomaly),
                    gt_type=src.gt_type,
                    pred_is_anomaly=True,
                    pred_type=STRATEGY_TO_FAMILY[dec.seen_top1],
                    date=src.date,
                    block_order=src.block_order,
                    select_mode=src.select_mode,
                    source="ow_seen_router",
                )
            )
        else:
            combined.append(src)

    metrics = evaluate_seen_unseen(combined, seen_types, unseen_types, allowed_types)
    metrics["branch_counts"] = dict(branch_counts)
    skipped = branch_counts["guard_normal"]
    if seen_confident_source == "router":
        skipped += branch_counts["seen_confident"]
    metrics["seen_confident_source"] = seen_confident_source
    metrics["llm_calls_saved_rate"] = round(skipped / max(len(decisions), 1), 4)
    metrics["guard_impact"] = {
        "saved_fp": saved_fp,
        "lost_tp_seen": lost_tp_seen,
        "lost_tp_unseen": lost_tp_unseen,
    }
    return metrics


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _audit_envelope_split(
    gate: OpenWorldGate,
    graphs: Sequence[Any],
    unseen_types: Sequence[str],
    split_name: str,
) -> Dict[str, Any]:
    unseen_set = {t.upper() for t in unseen_types}
    buckets: Dict[str, List[Tuple[float, str]]] = {
        "NORMAL": [],
        "SEEN_ANOM": [],
        "UNSEEN_ANOM": [],
    }
    per_unseen: Dict[str, List[Tuple[float, str]]] = {t.upper(): [] for t in unseen_types}
    for g in graphs:
        exc, _, fam = gate.envelope.evaluate_graph(g)
        if not g.gt_is_anomaly:
            buckets["NORMAL"].append((exc, fam))
        elif str(g.gt_type or "").upper() in unseen_set:
            gt_t = str(g.gt_type).upper()
            buckets["UNSEEN_ANOM"].append((exc, fam))
            per_unseen.setdefault(gt_t, []).append((exc, fam))
        else:
            buckets["SEEN_ANOM"].append((exc, fam))

    summary: Dict[str, Any] = {
        "split": split_name,
        "tau_ood": gate.tau_ood,
        "buckets": {},
        "per_unseen": {},
    }
    for name, items in buckets.items():
        if not items:
            continue
        flagged = sum(1 for exc, _ in items if exc >= gate.tau_ood)
        fams = dict(Counter(fam for exc, fam in items if exc >= gate.tau_ood).most_common(4))
        summary["buckets"][name] = {
            "n": len(items),
            "ood_rate": round(flagged / len(items), 4),
            "top_ood_families": fams,
        }
    for name, items in per_unseen.items():
        if not items:
            continue
        flagged = sum(1 for exc, _ in items if exc >= gate.tau_ood)
        fams = dict(Counter(fam for exc, fam in items if exc >= gate.tau_ood).most_common(3))
        summary["per_unseen"][name] = {
            "n": len(items),
            "ood_rate": round(flagged / len(items), 4),
            "top_ood_families": fams,
        }
    return summary


def branch_summary(
    decisions: Sequence[GateDecision], graphs: Sequence[Any], unseen_types: Sequence[str]
) -> Dict[str, Any]:
    """Branch counts for NORMAL / SEEN_ANOM / UNSEEN_ANOM rows (labels read for reporting)."""
    unseen = {t.upper() for t in unseen_types}
    by_id = {g.sample_id: g for g in graphs}
    table: Dict[str, Counter] = {}
    for dec in decisions:
        g = by_id[dec.sample_id]
        if not g.gt_is_anomaly:
            name = "NORMAL"
        else:
            name = "UNSEEN_ANOM" if str(g.gt_type or "").upper() in unseen else "SEEN_ANOM"
        table.setdefault(name, Counter())[dec.branch] += 1
    return {k: dict(v) for k, v in sorted(table.items())}


def selftest() -> int:
    from types import SimpleNamespace

    def _mk(sid: str, split: str, anom: bool, gt_type: Optional[str], cpu: float, disk: float):
        return SimpleNamespace(
            sample_id=sid,
            split=split,
            gt_is_anomaly=anom,
            gt_type=gt_type,
            p1_features={"p1_cpu_pos_fz": cpu, "p1_disk_pos_fz": disk},
        )

    tr_norm = [_mk(f"n{i}", "train", False, None, 1.0 + (i % 3) * 0.1, 0.5) for i in range(40)]
    env = NormalEnvelope.fit(tr_norm, quantile=99.0)
    # A drift over time is pruned whatever the row order of the input file is.
    drift = [_mk(f"d{i}", "train", False, None, float(i), 0.5) for i in range(40)]
    for i, graph in enumerate(drift):
        graph.window_start = f"{i:03d}"
    ordered = NormalEnvelope.fit(drift).to_dict()
    assert ordered["dropped_unstable_dims"] == ["p1_cpu_pos_fz"], ordered
    assert NormalEnvelope.fit(drift[::3] + drift[1::3] + drift[2::3]).to_dict() == ordered
    gate = OpenWorldGate(envelope=env, tau_norm=0.85, tau_seen=0.85, tau_ent=0.35, tau_ood=0.50)

    # Roundtrip check
    gate2 = OpenWorldGate.from_dict(json.loads(json.dumps(gate.to_dict())))
    assert gate2.envelope.dimensions == env.dimensions

    # Guard normal: inside envelope + high p_NORM
    d_norm = gate2.decide("v1", _mk("v1", "val", False, None, 1.1, 0.5), {"H_NORM": 0.96, "H_CPU": 0.04})
    assert d_norm.branch == "guard_normal", d_norm

    # Seen confident: CPU spike + sharp CPU router
    d_cpu = gate2.decide("v2", _mk("v2", "val", True, "CPU", 15.0, 0.5), {"H_NORM": 0.05, "H_CPU": 0.93, "H_MEM": 0.02})
    assert d_cpu.branch == "seen_confident", d_cpu

    # Open world: unseen DISK spikes even when seen router says H_NORM=0.95!
    d_disk = gate2.decide("v3", _mk("v3", "val", True, "DISK", 1.0, 40.0), {"H_NORM": 0.95, "H_CPU": 0.05})
    assert d_disk.branch == "open_world" and d_disk.top_ood_family == "DISK", d_disk

    # A fired P1 rule keeps a window away from guard_normal.
    d_rule = gate2.decide("v4", _mk("v4", "val", False, None, 1.1, 0.5),
                          {"H_NORM": 0.96, "H_CPU": 0.04}, p1_disc_fired=True)
    assert d_rule.branch == "open_world", d_rule

    # Combination: guard forces NORMAL; the router source replaces the LLM on seen_confident.
    from library.metrics import SamplePrediction

    preds = {
        "v1": SamplePrediction("v1", True, "CPU", False, None),
        "v2": SamplePrediction("v2", True, "MEMORY", True, "CPU"),
        "v3": SamplePrediction("v3", True, "DISK", True, "DISK"),
    }
    for source, ati, saved in (("llm", 0.5, 1 / 3), ("router", 1.0, 2 / 3)):
        m = combine_open_world_predictions(
            [d_norm, d_cpu, d_disk], preds, ["CPU", "MEMORY"], ["DISK"],
            ["CPU", "MEMORY", "DISK"], seen_confident_source=source,
        )
        assert (m["tp"], m["fp"], m["ati_acc"]) == (2, 0, ati), m
        assert abs(m["llm_calls_saved_rate"] - saved) < 1e-3, m

    # Unstable cross-date dimension pruning check
    def _mk_dated(sid: str, date: str, cpu: float, drift: float):
        return SimpleNamespace(
            sample_id=sid,
            split="train",
            date=date,
            gt_is_anomaly=False,
            gt_type=None,
            p1_features={"p1_cpu_pos_fz": cpu, "p1_net_timeout_fz": drift},
        )

    dated_norm = (
        [_mk_dated(f"d1_{i}", "2025-06-01", 1.0 + (i % 3) * 0.1, 0.0) for i in range(25)]
        + [_mk_dated(f"d2_{i}", "2025-06-02", 1.0 + (i % 3) * 0.1, 20.0) for i in range(25)]
    )
    pruned_env = NormalEnvelope.fit(dated_norm, quantile=99.0, max_dim_oof_fpr=0.05, tau_prune=0.50)
    assert "p1_net_timeout_fz" in pruned_env.dropped_unstable_dims, pruned_env.dropped_unstable_dims
    assert "p1_cpu_pos_fz" in pruned_env.dimensions, pruned_env.dimensions

    # Split guard checks
    for bad_split in ("val", "test"):
        try:
            NormalEnvelope.fit([_mk("bad", bad_split, False, None, 1.0, 0.5)])
        except AssertionError:
            pass
        else:
            raise AssertionError(f"NormalEnvelope.fit failed to reject split={bad_split}")

    print("library.open_world_gate selftest: ok")
    return 0


def _run_combine(
    args: argparse.Namespace, run_dir: pathlib.Path, gate_path: pathlib.Path,
    unseen: Sequence[str],
) -> int:
    from knowledge.eg_lite import EvidenceGraph
    from library.metrics import load_preds
    from library.router import Router

    seen = [t.strip().upper() for t in args.seen_types.split(",") if t.strip()]
    test_path = pathlib.Path(args.eg_test) if args.eg_test else run_dir / "eg_test.jsonl"
    if not (args.preds and args.out_metrics and seen):
        raise SystemExit("[ow-gate] combine needs --preds, --seen-types and --out-metrics")
    with test_path.open(encoding="utf-8") as handle:
        graphs = [EvidenceGraph.from_dict(json.loads(line)) for line in handle if line.strip()]
    gate = OpenWorldGate.load(gate_path)
    if args.no_envelope:
        gate.tau_ood = math.inf
    rules = discriminative_rules(run_dir / "knowledge_rules.json")
    decisions = decide_graphs(gate, graphs, Router.load(run_dir / "router.json"), rules)
    preds = {p.sample_id: p for p in load_preds(pathlib.Path(args.preds))}
    if set(preds) != {d.sample_id for d in decisions}:
        raise SystemExit("[ow-gate] --preds and --eg-test cover different windows")
    metrics = combine_open_world_predictions(
        decisions, preds, seen, unseen, [*seen, *unseen], args.seen_confident_source
    )
    metrics["branches"] = branch_summary(decisions, graphs, unseen)
    metrics["envelope"] = not args.no_envelope
    metrics["preds"] = str(args.preds)
    out = pathlib.Path(args.out_metrics)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ow-gate] wrote {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--stage", default="fit", choices=("fit", "audit-val", "combine"))
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--eg", default=None, help="optional override path to eg.jsonl")
    parser.add_argument("--manifest", default=None, help="optional override path to split_manifest.json")
    parser.add_argument("--out", default=None, help="output gate JSON (default: <run-dir>/open_world_gate.json)")
    parser.add_argument("--quantile", type=float, default=99.5)
    parser.add_argument("--tau-norm", type=float, default=0.85)
    parser.add_argument("--tau-seen", type=float, default=0.85)
    parser.add_argument("--tau-ent", type=float, default=0.35)
    parser.add_argument("--tau-ood", type=float, default=0.50)
    parser.add_argument("--max-dim-oof-fpr", type=float, default=0.02,
                        help="drop dimensions whose cross-block D_tr NORMAL OOF exceedance exceeds this rate")
    parser.add_argument("--unseen-types", default="", help="comma-separated unseen types (reporting only)")
    parser.add_argument("--seen-types", default="", help="comma-separated seen types for combine")
    parser.add_argument("--eg-test", default=None, help="combine: test graphs (default: <run-dir>/eg_test.jsonl)")
    parser.add_argument("--preds", default=None, help="combine: LLM preds_test_self.jsonl")
    parser.add_argument("--seen-confident-source", choices=("llm", "router"), default="llm")
    parser.add_argument("--no-envelope", action="store_true",
                        help="ablation: ignore the NORMAL envelope (seen router and rules only)")
    parser.add_argument("--out-metrics", default=None, help="combine: metrics JSON to write")
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    from knowledge.eg_lite import load_eg_split
    from library.split import SplitManifest

    run_dir = pathlib.Path(args.run_dir)
    eg_path = pathlib.Path(args.eg) if args.eg else (run_dir / "eg.jsonl")
    man_path = pathlib.Path(args.manifest) if args.manifest else (run_dir / "split_manifest.json")
    out_path = pathlib.Path(args.out) if args.out else (run_dir / "open_world_gate.json")
    if not eg_path.exists() or not man_path.exists():
        raise SystemExit(
            f"[ow-gate] missing input(s): eg={eg_path} ({eg_path.exists()}), "
            f"manifest={man_path} ({man_path.exists()})"
        )

    unseen = [t.strip().upper() for t in args.unseen_types.split(",") if t.strip()]
    if args.stage == "combine":
        return _run_combine(args, run_dir, out_path, unseen)

    manifest = SplitManifest.load(man_path)
    graphs = load_eg_split(eg_path, manifest)

    if args.stage == "fit":
        tr_norm = [g for g in graphs if g.split == "train" and not g.gt_is_anomaly]
        env = NormalEnvelope.fit(
            tr_norm,
            quantile=args.quantile,
            max_dim_oof_fpr=args.max_dim_oof_fpr,
            tau_prune=args.tau_ood,
        )
        gate = OpenWorldGate(
            envelope=env,
            tau_norm=args.tau_norm,
            tau_seen=args.tau_seen,
            tau_ent=args.tau_ent,
            tau_ood=args.tau_ood,
        )
        gate.save(out_path)
        print(
            f"[ow-gate] fitted envelope on {env.n_normal_fit} D_tr NORMAL rows "
            f"({len(env.dimensions)} kept, {len(env.dropped_unstable_dims)} dropped={env.dropped_unstable_dims}, "
            f"q={env.quantile}), OOF FPR={env.oof_fpr_at_tau}"
        )
        print(f"[ow-gate] wrote {out_path}")
        return 0

    # audit-val (D_val ONLY; never reads D_test)
    if not out_path.exists():
        raise SystemExit(
            f"[ow-gate] missing {out_path}\n"
            f"fix: python -m library.open_world_gate --stage fit --run-dir {run_dir}"
        )
    gate = OpenWorldGate.load(out_path)
    val_graphs = [g for g in graphs if g.split == "val"]
    summary = _audit_envelope_split(gate, val_graphs, unseen, "val")
    router_path = run_dir / "router.json"
    if router_path.exists():
        from library.router import Router

        rules = discriminative_rules(run_dir / "knowledge_rules.json")
        decisions = decide_graphs(gate, val_graphs, Router.load(router_path), rules)
        summary["n_rules"] = len(rules)
        summary["branches"] = branch_summary(decisions, val_graphs, unseen)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
