"""P2 evolution scaffolding (CPU only): layer control and SPLIT/MUTATE/RESCOPE/CARD.

P2 is not part of lite. This module implements the parts that need no GPU and no new
training run:

* **Layer control (D4)**: given the quadruple of each layer and the P0 baseline ``B0``,
  decide stop / deepen / rollback. No scalar objective is used.
* **SPLIT@d+1**: split one strategy into two at a step boundary, each with
  ``layer = parent.layer + 1``.
* **MUTATE**: replace at most two steps, each carrying the P1 rule id that justifies it.
* **RESCOPE**: rewrite applicability from EG predicate terms.
* **CARD**: render the P1 necessary/discriminative rules for one anomaly type.

The real P2 gate still needs the P0/P1 final library and D_val; these constructors are
ready and tested with synthetic vectors.

    python -m library.evolve_p2 --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


def _config(profile: Any) -> Dict[str, float]:
    values = {
        "stop_abs": 0.05,
        "deepen_min_gain_abs": 0.01,
        "layer_max_other_drop_abs": 0.005,
        "d_max": 3,
        "t_max": 2,
    }
    section = profile.section("p2") if profile is not None else {}
    for key in values:
        if key in section and section[key] is not None:
            values[key] = section[key]
    for key in ("d_max", "t_max"):
        values[key] = int(values[key])
    return values


@dataclass
class LayerDecision:
    decision: str                  # stop | deepen | rollback
    best_layer: int
    last_layer: int
    reason: str
    deltas: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "best_layer": self.best_layer,
            "last_layer": self.last_layer,
            "reason": self.reason,
            "deltas": self.deltas,
        }


def _delta(new: Any, old: Any) -> Dict[str, float]:
    return {key: getattr(new, key) - getattr(old, key) for key in QUAD_KEYS}


def layer_decision(
    layer_quads: Mapping[int, Any],
    b0: Any,
    profile: Any,
) -> LayerDecision:
    """D4 layer control: stop / deepen / rollback, never a scalar comparison."""
    config = _config(profile)
    ordered = sorted(layer_quads)
    if not ordered:
        raise ValueError("layer_quads is empty")
    last_layer = ordered[-1]
    last = layer_quads[last_layer]
    stop = (
        last.ad_f1 >= b0.ad_f1 + float(config["stop_abs"])
        and last.ati_macro_f1 >= b0.ati_macro_f1 + float(config["stop_abs"])
        and last.ad_acc >= b0.ad_acc - float(config["layer_max_other_drop_abs"])
        and last.ati_acc >= b0.ati_acc - float(config["layer_max_other_drop_abs"])
    )
    best_layer = max(
        ordered,
        key=lambda index: (
            layer_quads[index].ati_macro_f1,
            layer_quads[index].ad_f1,
            index,
        ),
    )
    if stop:
        return LayerDecision(
            "stop", best_layer, last_layer,
            f"layer {last_layer} reaches B0 + {config['stop_abs']} on both F1s",
            _delta(last, b0),
        )
    if last_layer >= int(config["d_max"]):
        return LayerDecision(
            "rollback", best_layer, last_layer,
            f"d_max={config['d_max']} reached without the stop rule",
            _delta(last, b0),
        )
    if len(ordered) >= 2:
        previous = layer_quads[ordered[-2]]
        gain = _delta(last, previous)
        deepen = (
            gain["ad_f1"] >= float(config["deepen_min_gain_abs"])
            and gain["ati_macro_f1"] >= -float(config["layer_max_other_drop_abs"])
        ) or (
            gain["ati_macro_f1"] >= float(config["deepen_min_gain_abs"])
            and gain["ad_f1"] >= -float(config["layer_max_other_drop_abs"])
        )
        if deepen:
            return LayerDecision(
                "deepen", best_layer, last_layer,
                f"layer {last_layer} improves one F1 by at least "
                f"{config['deepen_min_gain_abs']} without the other dropping",
                gain,
            )
    return LayerDecision(
        "rollback", best_layer, last_layer,
        "no deepen condition holds; roll back to the best layer",
        _delta(last, b0),
    )


def split_strategy(
    parent: Any,
    split_at: int,
    first_applicability: str,
    second_applicability: str,
    first_name: str = "",
    second_name: str = "",
    first_pred: str = "",
    second_pred: str = "",
    first_steps: Optional[Sequence[Tuple[str, str]]] = None,
    second_steps: Optional[Sequence[Tuple[str, str]]] = None,
) -> Tuple[Any, Any]:
    """SPLIT@d+1: two children, each one layer deeper than the parent."""
    from library.strategy import Step, Strategy

    steps = list(parent.steps)
    if first_steps is None or second_steps is None:
        if not (0 < split_at < len(steps)):
            raise ValueError(
                f"split_at must be in 1..{len(steps) - 1}, got {split_at}"
            )
    if not first_applicability.strip() or not second_applicability.strip():
        raise ValueError("both children need an applicability text")

    def _build_steps(custom: Optional[Sequence[Tuple[str, str]]], fallback: Sequence[Any]) -> List[Any]:
        if custom is not None:
            return [
                Step(index=idx, text=str(text), modality=str(mod))
                for idx, (text, mod) in enumerate(custom)
            ]
        return [
            Step(
                index=index,
                text=step.text,
                modality=step.modality,
                check_type=step.check_type,
                scope=step.scope,
            )
            for index, step in enumerate(fallback)
        ]

    children = []
    specs = (
        (first_name or f"{parent.name} (a)", _build_steps(first_steps, steps[:split_at]), first_applicability, first_pred),
        (second_name or f"{parent.name} (b)", _build_steps(second_steps, steps[split_at:]), second_applicability, second_pred),
    )
    for name, built_steps, applicability, pred in specs:
        children.append(
            Strategy(
                strategy_id=f"{parent.strategy_id}.{len(children) + 1}",
                name=name,
                applicability=applicability,
                applicability_pred=str(pred or ""),
                steps=built_steps,
                signature_d1=parent.signature_d1,
                source_operator="split",
                parent_ids=[parent.strategy_id],
                group_key=parent.group_key,
                layer=parent.layer + 1,
                round_index=parent.round_index,
                target_type=getattr(parent, "target_type", None),
            )
        )
    return children[0], children[1]


def mutate_strategy(
    parent: Any,
    replacements: Sequence[Tuple[int, str, str]],
    rule_ids: Sequence[str],
) -> Any:
    """MUTATE: replace at most two steps; every replacement cites one P1 rule id."""
    from library.strategy import Step, Strategy

    if not replacements or len(replacements) > 2:
        raise ValueError("MUTATE changes one or two steps")
    if len(rule_ids) != len(replacements):
        raise ValueError("each replacement needs exactly one rule id")
    indexes = [item[0] for item in replacements]
    if len(set(indexes)) != len(indexes):
        raise ValueError("MUTATE cannot replace the same step twice")
    steps = [Step(**step.to_dict()) for step in parent.steps]
    for (index, text, modality), rule_id in zip(replacements, rule_ids):
        if not (0 <= index < len(steps)):
            raise ValueError(f"step index {index} out of range")
        if not text.strip():
            raise ValueError("MUTATE step text is empty")
        steps[index].text = text
        steps[index].modality = modality
    return Strategy(
        strategy_id=parent.strategy_id,
        name=parent.name,
        applicability=parent.applicability,
        applicability_pred=parent.applicability_pred,
        steps=steps,
        signature_d1=parent.signature_d1,
        source_operator="mutate",
        parent_ids=[parent.strategy_id],
        group_key=parent.group_key,
        layer=parent.layer,
        mutation_rules=list(rule_ids),
        round_index=parent.round_index,
        target_type=getattr(parent, "target_type", None),
    )


def rescope_strategy(
    parent: Any,
    applicability: str,
    conditions: Sequence[Mapping[str, Any]],
) -> Any:
    """RESCOPE: rewrite applicability from EG predicate terms only."""
    from library.strategy import Step, Strategy

    if not applicability.strip() or not conditions:
        raise ValueError("RESCOPE needs a non-empty text and at least one condition")
    predicate = " AND ".join(
        f"{item['dimension']} {item['op']} {item['value']}" for item in conditions
    )
    return Strategy(
        strategy_id=parent.strategy_id,
        name=parent.name,
        applicability=applicability,
        applicability_pred=predicate,
        steps=[Step(**step.to_dict()) for step in parent.steps],
        signature_d1=parent.signature_d1,
        source_operator="rescope",
        parent_ids=[parent.strategy_id],
        group_key=parent.group_key,
        layer=parent.layer,
        round_index=parent.round_index,
        target_type=getattr(parent, "target_type", None),
    )


def card_for_type(rules: Sequence[Any], anomaly_type: str) -> Dict[str, Any]:
    """CARD: render the P1 rules for one type as an execution card."""
    label = anomaly_type.upper()
    necessary = [
        rule for rule in rules if rule.role == "necessary" and rule.anomaly_type == label
    ]
    discriminative = [
        rule for rule in rules if rule.role == "discriminative" and rule.anomaly_type == label
    ]
    lines = [f"### Execution card: {label}"]
    if necessary:
        lines.append("Required evidence families:")
        lines.extend(f"- {', '.join(rule.required_signals)}" for rule in necessary)
    if discriminative:
        lines.append("Discriminative checks:")
        lines.extend(f"- {rule.text}" for rule in discriminative)
    return {
        "anomaly_type": label,
        "necessary": [rule.rule_id for rule in necessary],
        "discriminative": [rule.rule_id for rule in discriminative],
        "text": "\n".join(lines),
    }


def _replace_strategies(library: Any, remove_ids: Sequence[str], additions: Sequence[Any], round_index: int) -> Any:
    """Return a cloned Library replacing ``remove_ids`` with ``additions`` in place."""
    from library.strategy import Library, Strategy

    remove_set = set(remove_ids)
    new_strategies: List[Any] = []
    inserted = False
    for strat in library.strategies:
        if strat.strategy_id in remove_set:
            if not inserted:
                for add in additions:
                    cloned = Strategy.from_dict(add.to_dict())
                    cloned.round_index = round_index
                    new_strategies.append(cloned)
                inserted = True
            continue
        new_strategies.append(Strategy.from_dict(strat.to_dict()))
    if not inserted:
        for add in additions:
            cloned = Strategy.from_dict(add.to_dict())
            cloned.round_index = round_index
            new_strategies.append(cloned)
    return Library(
        strategies=new_strategies,
        version=library.version + 1,
        round_index=round_index,
        digest_version=library.digest_version,
        max_strategies=library.max_strategies,
        max_steps=library.max_steps,
        max_words=library.max_words,
        prompt_token_budget=library.prompt_token_budget,
    )


def _find_by_target(library: Any, target_type: str) -> List[Any]:
    tgt = str(target_type).upper()
    return [
        s for s in library.strategies
        if str(getattr(s, "target_type", "") or "").upper() == tgt
    ]


def propose_p2_edits(
    run_dir: pathlib.Path,
    profile: Any,
    library: Any,
    round_index: int,
    max_candidates: Optional[int] = None,
    operators: Optional[Sequence[str]] = None,
    prior_calibration: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Propose and CPU-prescreen P2 edits strictly on D_tr OOF + P1 static rules.

    Never reads D_val or D_test labels. Produces schema-valid ``CandidateEdit`` objects
    capped to ``max_candidates`` (default 2) so GPU evaluation keeps multiple-comparison
    thresholds tight and stays within 2-GPU budget.
    """
    from knowledge.eg_lite import assert_no_test, assert_no_val, load_eg_split
    from library.evolve import CandidateEdit
    from library.knowledge_rules import static_edit_check, type_share
    from library.metrics import resolve_normal_weight
    from library.router import (
        DEFAULT_PRIOR_ALPHA_GRID,
        RouterConfig,
        fit_hypothesis_oof,
        gate_hypothesis_entries,
        hypothesis_target_for,
        scan_prior_alpha,
    )
    from library.router_fit import load_signatures
    from library.rules import RuleSet
    from library.split import SplitManifest

    p2_cfg = profile.section("p2") if profile is not None else {}
    active_ops = tuple(
        str(op).lower()
        for op in (operators or p2_cfg.get("operators") or ("split", "mutate", "rescope", "card"))
    )
    cap = int(
        max_candidates
        if max_candidates is not None
        else (p2_cfg.get("max_candidates_per_round") or 2)
    )
    cap = max(1, cap)
    h_norm_split_p = float(p2_cfg.get("h_norm_split_p") or 0.90)
    h_cpu_split_p = float(p2_cfg.get("h_cpu_split_p") or 0.80)

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    train_entries = list(manifest.by_split("train"))
    w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    use_p1 = bool(
        str(getattr(library, "digest_version", "") or "") == "digest-p1"
        or (profile is not None and profile.get("eg.digest_version") == "digest-p1")
    )
    signatures, dim_names = load_signatures(run_dir / "eg.jsonl", include_p1=use_p1)
    train_ids = [e.sample_id for e in train_entries if e.sample_id in signatures]
    gt_by_id = {
        e.sample_id: (e.label_has_anomaly, e.anomaly_type)
        for e in train_entries
        if e.sample_id in signatures
    }
    train_graphs = [
        g for g in load_eg_split(run_dir / "eg.jsonl", manifest) if g.split == "train"
    ]
    assert_no_val(train_graphs, context="evolve_p2.propose_p2_edits")
    assert_no_test(train_graphs, context="evolve_p2.propose_p2_edits")

    rules_path = run_dir / "knowledge_rules.json"
    p1_rules = RuleSet.load(rules_path).rules if rules_path.exists() else []
    shares = type_share(train_graphs) if train_graphs else {}

    config = RouterConfig(
        oof_folds=int(profile.get("route.oof_folds") or 5) if profile is not None else 5,
        hypothesis_l2=float(profile.get("route.hypothesis_l2") or 1.0) if profile is not None else 1.0,
        hypothesis_learning_rate=float(profile.get("route.hypothesis_learning_rate") or 0.5) if profile is not None else 0.5,
        hypothesis_max_iter=int(profile.get("route.hypothesis_max_iter") or 800) if profile is not None else 800,
        min_oof_auc=float(profile.get("route.min_oof_auc") or 0.65) if profile is not None else 0.65,
        prior_max_ati_drop_abs=float(profile.get("route.prior_max_ati_drop_abs") or 0.02) if profile is not None else 0.02,
    )
    alpha_grid = tuple(
        float(v)
        for v in (
            (profile.get("route.prior_alpha_grid") if profile is not None else None)
            or DEFAULT_PRIOR_ALPHA_GRID
        )
    )
    base_targets = {s.strategy_id: hypothesis_target_for(s) for s in library.strategies}
    base_hyp_ids = [sid for sid, tgt in base_targets.items() if tgt]
    features_tr = {sid: signatures[sid] for sid in train_ids}

    prior_report = scan_prior_alpha(
        features_tr,
        gt_by_id,
        base_hyp_ids,
        base_targets,
        config,
        w_test=w_test,
        alpha_grid=alpha_grid if prior_calibration else (0.0,),
        h_norm_split_p=h_norm_split_p,
        h_cpu_split_p=h_cpu_split_p,
    )
    chosen_alpha = float(prior_report["chosen_alpha"]) if prior_calibration else 0.0
    split_diag = prior_report["split_diagnostics"]

    raw_candidates: List[Tuple[int, CandidateEdit]] = []
    op_notes: Dict[str, Any] = {}
    d_max = int(p2_cfg.get("d_max") or 3)

    # 1) SPLIT@d+1 on H_NORM: isolate quiet normal (FP lockdown) vs borderline review (FN recovery).
    h_norm_list = _find_by_target(library, "NORMAL")
    if (
        "split" in active_ops
        and len(h_norm_list) == 1
        and h_norm_list[0].layer < d_max
        and len(library.strategies) < library.max_strategies
    ):
        parent = h_norm_list[0]
        quiet_stats = split_diag["h_norm_quiet"]
        border_stats = split_diag["h_norm_borderline"]
        if border_stats["total"] >= 20 and border_stats["anomaly_rate"] >= 0.20:
            c1, c2 = split_strategy(
                parent,
                split_at=3,
                first_name="confirm quiet normal without speculative flipping",
                second_name="review borderline normal for hidden anomalies",
                first_applicability=(
                    f"high normal posterior (p_class >= {h_norm_split_p:.2f}) and "
                    "no P1 discriminative rule triggered"
                ),
                second_applicability=(
                    f"borderline normal posterior (p_class < {h_norm_split_p:.2f}) "
                    "with weak or competing anomaly signals"
                ),
                first_pred=f"p_class >= {h_norm_split_p:.2f}",
                second_pred=f"p_class < {h_norm_split_p:.2f}",
                first_steps=[
                    ("Verify CPU, memory, and disk stay quiet", "M"),
                    ("Check baseline ratios for isolated transient noise", "M"),
                    ("Confirm trace latency shows no callee bottleneck", "T"),
                    ("Confirm error spans and ERROR logs quiet", "L"),
                    ("Verify no P1 discriminative rule triggered", "LTM"),
                    ("Keep NORMAL unless cross-modal entity evidence aligns", "LTM"),
                ],
                second_steps=[
                    ("Inspect runner-up anomaly family from verification card", "M"),
                    ("Check subtle CPU, memory, disk entity rises", "M"),
                    ("Inspect trace root duration and callee gap", "T"),
                    ("Check error spans and WARN/ERROR logs", "L"),
                    ("Test runner-up entity against P1 rule card", "LTM"),
                    ("Report anomaly if corroborated, else conclude NORMAL", "LTM"),
                ],
            )
            cand_lib = _replace_strategies(library, [parent.strategy_id], [c1, c2], round_index)
            edit = CandidateEdit(
                candidate_id=f"split_{parent.strategy_id}",
                operator="split",
                reason=(
                    f"SPLIT@d+1 {parent.strategy_id} into {c1.strategy_id} (p>={h_norm_split_p:.2f}, "
                    f"purity={quiet_stats['target_purity']:.3f}) and {c2.strategy_id} "
                    f"(p<{h_norm_split_p:.2f}, anom_rate={border_stats['anomaly_rate']:.3f})"
                ),
                library=cand_lib,
                source={
                    "parent_id": parent.strategy_id,
                    "children": [c1.strategy_id, c2.strategy_id],
                    "layer": parent.layer + 1,
                    "split_p": h_norm_split_p,
                    "d_tr_oof_quiet": quiet_stats,
                    "d_tr_oof_borderline": border_stats,
                },
            )
            raw_candidates.append((1, edit))
            op_notes["split_h_norm"] = "proposed"
        else:
            op_notes["split_h_norm"] = (
                f"skipped: borderline bucket too small/pure ({border_stats})"
            )

    # 2) MUTATE + CARD on H_NORM, H_CPU, and H_DISK citing admitted P1 discriminative rules.
    if "mutate" in active_ops:
        cpu_rules = [
            r for r in p1_rules
            if r.role == "discriminative" and r.anomaly_type == "CPU" and r.admitted
        ]
        disk_rules = [
            r for r in p1_rules
            if r.role == "discriminative" and r.anomaly_type == "DISK" and r.admitted
        ]
        h_cpu_list = _find_by_target(library, "CPU")
        h_disk_list = _find_by_target(library, "DISK")
        mutated_additions: List[Any] = []
        removed_ids: List[str] = []
        cited_cards: Dict[str, Any] = {}
        if len(h_norm_list) == 1 and (cpu_rules or disk_rules):
            parent_norm = h_norm_list[0]
            norm_rids: List[str] = []
            if cpu_rules:
                norm_rids.append(cpu_rules[0].rule_id)
            if disk_rules:
                norm_rids.append(disk_rules[0].rule_id)
            norm_repls: List[Tuple[int, str, str]] = []
            if len(parent_norm.steps) >= 6 and norm_rids:
                norm_repls.append(
                    (4, "Verify whether any P1 discriminative rule fired", "LTM")
                )
                if len(norm_rids) >= 2:
                    norm_repls.append(
                        (5, f"Keep NORMAL when p_NORM>={h_norm_split_p:.2f} and rules quiet", "LTM")
                    )
            if norm_repls:
                m_norm = mutate_strategy(parent_norm, norm_repls, norm_rids[:len(norm_repls)])
                removed_ids.append(parent_norm.strategy_id)
                mutated_additions.append(m_norm)
        if len(h_cpu_list) == 1 and cpu_rules:
            parent_cpu = h_cpu_list[0]
            r_ids = [r.rule_id for r in cpu_rules[:2]]
            repls: List[Tuple[int, str, str]] = [
                (1, "Verify CPU over disk and memory dominance", "M")
            ]
            if len(r_ids) == 2 and len(parent_cpu.steps) >= 5:
                repls.append((4, "Reject isolated CPU burst without rule support", "LTM"))
            m_cpu = mutate_strategy(parent_cpu, repls, r_ids[:len(repls)])
            removed_ids.append(parent_cpu.strategy_id)
            mutated_additions.append(m_cpu)
            if "card" in active_ops:
                cited_cards["CPU"] = card_for_type(p1_rules, "CPU")
        if len(h_disk_list) == 1 and disk_rules:
            parent_disk = h_disk_list[0]
            r_ids = [r.rule_id for r in disk_rules[:2]]
            repls = [(0, "Check primary and secondary disk IO hits", "M")]
            if len(r_ids) == 2 and len(parent_disk.steps) >= 5:
                repls.append((4, "Confirm disk rule thresholds before dismissing NORMAL", "LTM"))
            m_disk = mutate_strategy(parent_disk, repls, r_ids[:len(repls)])
            removed_ids.append(parent_disk.strategy_id)
            mutated_additions.append(m_disk)
            if "card" in active_ops:
                cited_cards["DISK"] = card_for_type(p1_rules, "DISK")
        if mutated_additions:
            cand_lib = _replace_strategies(library, removed_ids, mutated_additions, round_index)
            cand_name = "mutate_" + "_".join(removed_ids)
            edit = CandidateEdit(
                candidate_id=cand_name,
                operator="mutate",
                reason=(
                    f"MUTATE+CARD on {','.join(removed_ids)} citing P1 discriminative rules "
                    f"({[r for s in mutated_additions for r in s.mutation_rules]})"
                ),
                library=cand_lib,
                source={
                    "targets": removed_ids,
                    "mutation_rules": {s.strategy_id: s.mutation_rules for s in mutated_additions},
                    "cards": cited_cards,
                },
            )
            raw_candidates.append((2, edit))
            op_notes["mutate_norm_cpu_disk"] = "proposed"
        else:
            op_notes["mutate_norm_cpu_disk"] = "skipped: missing targets or admitted P1 rules"

    # 3) SPLIT@d+1 on H_CPU: separate high-confidence entity saturation vs borderline CPU guard.
    h_cpu_list = _find_by_target(library, "CPU")
    if (
        "split" in active_ops
        and len(h_cpu_list) == 1
        and h_cpu_list[0].layer < d_max
        and len(library.strategies) < library.max_strategies
    ):
        parent_cpu = h_cpu_list[0]
        hi_stats = split_diag["h_cpu_high"]
        lo_stats = split_diag["h_cpu_borderline"]
        if lo_stats["total"] >= 15 and hi_stats["target_purity"] > lo_stats["target_purity"]:
            c1, c2 = split_strategy(
                parent_cpu,
                split_at=3,
                first_name="verify high-confidence CPU entity saturation",
                second_name="falsify borderline CPU spike against normal baseline",
                first_applicability=(
                    f"high CPU posterior (p_class >= {h_cpu_split_p:.2f}) with "
                    "sustained pod or node CPU dominance"
                ),
                second_applicability=(
                    f"borderline CPU posterior (p_class < {h_cpu_split_p:.2f}) "
                    "requiring strict false-positive falsification"
                ),
                first_pred=f"p_class >= {h_cpu_split_p:.2f}",
                second_pred=f"p_class < {h_cpu_split_p:.2f}",
                first_steps=[
                    ("Read pod and node CPU utilization rises", "M"),
                    ("Confirm CPU rise dominates memory and disk", "M"),
                    ("Check whether CPU entity sits on_lat_path", "TM"),
                    ("Scan logs and spans for resource contention", "L"),
                    ("Reconcile entity evidence with P1 CPU card", "LTM"),
                    ("Conclude CPU if entity evidence aligns", "LTM"),
                ],
                second_steps=[
                    ("Check CPU burst magnitude against baseline level", "M"),
                    ("Compare CPU against memory and disk rises", "M"),
                    ("Verify trace latency shows real callee impact", "T"),
                    ("Check logs for contention or error spikes", "L"),
                    ("Require P1 CPU rule or cross-modal corroboration", "LTM"),
                    ("Conclude NORMAL if isolated CPU noise only", "LTM"),
                ],
            )
            cand_lib = _replace_strategies(library, [parent_cpu.strategy_id], [c1, c2], round_index)
            edit = CandidateEdit(
                candidate_id=f"split_{parent_cpu.strategy_id}",
                operator="split",
                reason=(
                    f"SPLIT@d+1 {parent_cpu.strategy_id} into {c1.strategy_id} (p>={h_cpu_split_p:.2f}, "
                    f"purity={hi_stats['target_purity']:.3f}) and {c2.strategy_id} "
                    f"(p<{h_cpu_split_p:.2f}, purity={lo_stats['target_purity']:.3f})"
                ),
                library=cand_lib,
                source={
                    "parent_id": parent_cpu.strategy_id,
                    "children": [c1.strategy_id, c2.strategy_id],
                    "layer": parent_cpu.layer + 1,
                    "split_p": h_cpu_split_p,
                    "d_tr_oof_high": hi_stats,
                    "d_tr_oof_borderline": lo_stats,
                },
            )
            raw_candidates.append((3, edit))
            op_notes["split_h_cpu"] = "proposed"

    # 4) RESCOPE on H_NORM (EG-only predicate tightening, no extra strategy slot).
    if "rescope" in active_ops and len(h_norm_list) == 1:
        parent = h_norm_list[0]
        dim_idx = {d: i for i, d in enumerate(dim_names)}
        norm_vecs = [signatures[sid] for sid in train_ids if not gt_by_id[sid][0]]
        conds: List[Dict[str, Any]] = []
        for dim_name in ("p1_cpu_pos_fz", "p1_disk_pos_rel", "p1_mem_pure_fz"):
            if dim_name in dim_idx and norm_vecs:
                vals = sorted(float(v[dim_idx[dim_name]]) for v in norm_vecs)
                q90 = vals[min(int(0.90 * len(vals)), len(vals) - 1)]
                conds.append({"dimension": dim_name, "op": "<=", "value": round(q90, 4)})
        if conds:
            rescoped = rescope_strategy(
                parent,
                "all primary P1 resource deviations stay within D_tr normal p90 envelope",
                conds,
            )
            cand_lib = _replace_strategies(library, [parent.strategy_id], [rescoped], round_index)
            edit = CandidateEdit(
                candidate_id=f"rescope_{parent.strategy_id}",
                operator="rescope",
                reason=f"RESCOPE {parent.strategy_id} to D_tr normal p90 EG envelope",
                library=cand_lib,
                source={"parent_id": parent.strategy_id, "conditions": conds},
            )
            raw_candidates.append((4, edit))
            op_notes["rescope_h_norm"] = "proposed"

    # --- P1 static knowledge check + D_tr OOF two-level router prescreening ---
    static_pruned: List[Dict[str, Any]] = []
    router_pruned: List[Dict[str, Any]] = []
    surviving: List[Tuple[int, CandidateEdit]] = []
    prescreen_records: Dict[str, Any] = {}
    min_share = float(profile.get("p1.type_share_min_abs") or 0.10) if profile is not None else 0.10

    for priority, edit in sorted(raw_candidates, key=lambda item: (item[0], item[1].candidate_id)):
        cand_lib = edit.library
        if p1_rules and train_graphs:
            chk = static_edit_check(
                cand_lib,
                p1_rules,
                train_graphs,
                {"type_share_min_abs": min_share},
            )
            failed_strats = [
                {"strategy_id": row["strategy_id"], "missing": row["missing_types"]}
                for row in chk["rows"]
                if not row["pass"] and row["strategy_id"] != "G"
            ]
            if failed_strats:
                static_pruned.append({"candidate_id": edit.candidate_id, "failures": failed_strats})
                continue

        # D_tr OOF two-level router admission check (zero D_val/D_test).
        cand_targets = {s.strategy_id: hypothesis_target_for(s) for s in cand_lib.strategies}
        cand_hyp_ids = [sid for sid, tgt in cand_targets.items() if tgt]
        oof = fit_hypothesis_oof(
            features_tr,
            gt_by_id,
            cand_hyp_ids,
            cand_targets,
            config,
            normal_weight=w_test if chosen_alpha != 0.0 else None,
            prior_alpha=chosen_alpha,
        )
        gate_hypothesis_entries(oof, config.min_oof_auc)
        all_admitted = (not oof.degraded_to_r0) and (set(oof.admitted) == set(cand_hyp_ids))
        prescreen_records[edit.candidate_id] = {
            "operator": edit.operator,
            "n_strategies": len(cand_lib.strategies),
            "library_hash": cand_lib.hash(),
            "all_admitted": all_admitted,
            "admitted_count": len(oof.admitted),
            "expected_count": len(cand_hyp_ids),
            "min_oof_auc": round(
                min(v for v in oof.oof_auc.values() if v is not None), 4
            ) if any(v is not None for v in oof.oof_auc.values()) else None,
            "oof_auc": {
                k: None if v is None else round(v, 4) for k, v in oof.oof_auc.items()
            },
            "static_check": "pass",
        }
        if not all_admitted:
            router_pruned.append(
                {"candidate_id": edit.candidate_id, "admitted": oof.admitted, "expected": cand_hyp_ids}
            )
            continue
        surviving.append((priority, edit))

    selected = [edit for _, edit in surviving[:cap]]
    dropped = [edit.candidate_id for _, edit in surviving[cap:]]
    report = {
        "round": round_index,
        "mode": "p2",
        "operators_enabled": list(active_ops),
        "capped_by": cap,
        "prior_calibration": prior_report,
        "operator_notes": op_notes,
        "static_pruned": static_pruned,
        "router_pruned": router_pruned,
        "prescreen": prescreen_records,
        "proposed": [e.candidate_id for e in selected],
        "dropped_by_cap": dropped,
        "outcome": "proposed" if selected else "no_candidate",
    }
    return selected, report


def selftest() -> int:
    from library.metrics import Quad
    from library.rules import Rule
    from library.strategy import Step, Strategy

    parent = Strategy(
        strategy_id="S1",
        name="resource first",
        applicability="resource deviation",
        steps=[
            Step(0, "scan cpu", "M"),
            Step(1, "read spans", "T"),
            Step(2, "conclude", "X"),
        ],
        signature_d1="M",
        layer=1,
        target_type="CPU",
    )
    first, second = split_strategy(
        parent, 2, "cpu deviates", "spans show errors"
    )
    assert first.layer == 2 and second.layer == 2
    assert first.target_type == "CPU" and second.target_type == "CPU"
    assert len(first.steps) == 2 and len(second.steps) == 1
    mutated = mutate_strategy(
        first,
        [(0, "scan mem", "M"), (1, "read trace status", "T")],
        ["NEC_CPU_node_M_mem", "DIS_NETWORK_1"],
    )
    assert mutated.source_operator == "mutate"
    assert mutated.target_type == "CPU"
    assert mutated.mutation_rules == ["NEC_CPU_node_M_mem", "DIS_NETWORK_1"]
    rescoped = rescope_strategy(
        second,
        "spans show errors on the same path",
        [{"dimension": "err_span_ratio", "op": ">", "value": 0.04}],
    )
    assert rescoped.target_type == "CPU"
    assert rescoped.applicability_pred.startswith("err_span_ratio >")
    rules = [
        Rule(
            "NEC_CPU_node_M_cpu",
            "necessary",
            "cpu present",
            anomaly_type="CPU",
            required_signals=["node.M.cpu"],
            coverage=1.0,
            admitted=True,
        ),
        Rule(
            "DIS_NETWORK_1",
            "discriminative",
            "err spans",
            conditions=[{"dimension": "err_span_ratio", "op": ">", "value": 0.04}],
            anomaly_type="NETWORK",
            precision=0.9,
            support=20,
            admitted=True,
        ),
    ]
    card = card_for_type(rules, "CPU")
    assert "Required evidence families" in card["text"]
    assert card_for_type(rules, "NETWORK")["discriminative"] == ["DIS_NETWORK_1"]

    class _Profile:
        def section(self, name: str) -> Mapping[str, Any]:
            return {"stop_abs": 0.05, "deepen_min_gain_abs": 0.01,
                    "layer_max_other_drop_abs": 0.005, "d_max": 3, "t_max": 2}

    b0 = Quad(0.40, 0.60, 0.30, 0.35)
    stop = layer_decision(
        {1: Quad(0.42, 0.61, 0.32, 0.36), 2: Quad(0.46, 0.63, 0.36, 0.41)},
        b0, _Profile(),
    )
    assert stop.decision == "stop", stop
    deepen = layer_decision(
        {1: Quad(0.42, 0.61, 0.32, 0.36), 2: Quad(0.44, 0.61, 0.33, 0.37)},
        b0, _Profile(),
    )
    assert deepen.decision == "deepen", deepen
    rollback = layer_decision(
        {1: Quad(0.42, 0.61, 0.32, 0.36), 2: Quad(0.41, 0.60, 0.31, 0.35)},
        b0, _Profile(),
    )
    assert rollback.decision == "rollback", rollback
    print("library.evolve_p2 selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
