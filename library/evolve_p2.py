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
) -> Tuple[Any, Any]:
    """SPLIT@d+1: two children, each one layer deeper than the parent."""
    from library.strategy import Step, Strategy

    steps = list(parent.steps)
    if not (0 < split_at < len(steps)):
        raise ValueError(
            f"split_at must be in 1..{len(steps) - 1}, got {split_at}"
        )
    if not first_applicability.strip() or not second_applicability.strip():
        raise ValueError("both children need an applicability text")
    children = []
    for name, subset, applicability in (
        (first_name or f"{parent.name} (a)", steps[:split_at], first_applicability),
        (second_name or f"{parent.name} (b)", steps[split_at:], second_applicability),
    ):
        children.append(
            Strategy(
                strategy_id=f"{parent.strategy_id}.{len(children) + 1}",
                name=name,
                applicability=applicability,
                steps=[
                    Step(
                        index=index,
                        text=step.text,
                        modality=step.modality,
                        check_type=step.check_type,
                        scope=step.scope,
                    )
                    for index, step in enumerate(subset)
                ],
                signature_d1=parent.signature_d1,
                source_operator="split",
                parent_ids=[parent.strategy_id],
                group_key=parent.group_key,
                layer=parent.layer + 1,
                round_index=parent.round_index,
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
    )
    first, second = split_strategy(
        parent, 2, "cpu deviates", "spans show errors"
    )
    assert first.layer == 2 and second.layer == 2
    assert len(first.steps) == 2 and len(second.steps) == 1
    mutated = mutate_strategy(
        first,
        [(0, "scan mem", "M"), (1, "read trace status", "T")],
        ["NEC_CPU_node_M_mem", "DIS_NETWORK_1"],
    )
    assert mutated.source_operator == "mutate"
    assert mutated.mutation_rules == ["NEC_CPU_node_M_mem", "DIS_NETWORK_1"]
    rescoped = rescope_strategy(
        second,
        "spans show errors on the same path",
        [{"dimension": "err_span_ratio", "op": ">", "value": 0.04}],
    )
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
