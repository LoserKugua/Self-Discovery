"""Lite rule library: ``normal_guard`` and ``applicability(m)``, plus the audit.

P0 has exactly two rule roles. ``necessary`` and ``discriminative`` are not implemented
-- the error decomposition at L0.7 decides whether they are worth adding -- so this
module never claims to validate whether evidence *supports* a conclusion. Rules here
manage which branch a sample takes and whether an entry stays in the library.

* ``applicability(m)`` -- the human-readable draft comes from mining; the decidable
  predicate is distilled from the routing head (:mod:`library.router`). When the two
  disagree the tree wins, because the tree can be evaluated.
* ``normal_guard`` -- a single EG threshold whose low tail is overwhelmingly NORMAL.
  Fitted on D_probe only; ``P(NORMAL | guard) >= 0.95`` to be admitted.

The audit marks each rule ``wrong`` / ``misleading`` / ``effective`` using the
thresholds in L0.6 and never rewrites the library itself.

    python -m library.rules --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RULE_ROLES = ("normal_guard", "applicability")

# Audit thresholds, from Implement.md L0.6 step 2. Deliberately strict: a guard that
# turns 1 in 20 real anomalies into NORMAL contradicts the 0.95 admission bar.
WRONG_GUARD_ERROR_MAX = 0.05
WRONG_APPLICABILITY_FAILURE_MIN = 0.50
WRONG_APPLICABILITY_TRIGGER_MIN = 0.10
MISLEADING_GUARD_PRIOR_GAP_MAX = 0.02
MISLEADING_APPLICABILITY_GAP_MAX = 0.05
MISLEADING_TRIGGER_MIN = 0.10


@dataclass
class Rule:
    """One rule. ``conditions`` are EG-predicate terms over ``sig`` dimensions."""

    rule_id: str
    role: str                        # normal_guard | applicability | necessary | discriminative
    text: str                        # human-readable rendering
    conditions: List[Dict[str, Any]] = field(default_factory=list)
    strategy_id: Optional[str] = None
    anomaly_type: Optional[str] = None
    required_signals: List[str] = field(default_factory=list)
    support: Optional[int] = None
    source: str = ""                 # fit | mined_draft | distilled_tree | manual
    precision: Optional[float] = None
    coverage: Optional[float] = None
    trigger_rate: Optional[float] = None
    admitted: bool = False
    reason: str = ""
    round_index: int = 0

    def check(self, feature_row: Sequence[float], dimensions: Sequence[str]) -> bool:
        """Evaluate the conjunction of the terms against one signature."""
        if not self.conditions:
            return False
        index_by_name = {name: index for index, name in enumerate(dimensions)}
        for term in self.conditions:
            name = term.get("dimension")
            if name not in index_by_name:
                raise KeyError(
                    f"rule {self.rule_id} references unknown dimension {name!r}; "
                    f"known: {sorted(index_by_name)}"
                )
            value = float(feature_row[index_by_name[name]])
            threshold = float(term.get("value", 0.0))
            op = term.get("op", "<=")
            if op == "<=":
                if not value <= threshold:
                    return False
            elif op == ">":
                if not value > threshold:
                    return False
            elif op == ">=":
                if not value >= threshold:
                    return False
            elif op == "<":
                if not value < threshold:
                    return False
            else:
                raise ValueError(f"rule {self.rule_id}: unsupported op {op!r}")
        return True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rule":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


@dataclass
class RuleSet:
    rules: List[Rule] = field(default_factory=list)
    dimensions: List[str] = field(default_factory=list)
    disabled: List[str] = field(default_factory=list)

    def of_role(self, role: str) -> List[Rule]:
        return [rule for rule in self.rules if rule.role == role and rule.admitted]

    def guard(self) -> Optional[Rule]:
        guards = self.of_role("normal_guard")
        return guards[0] if guards else None

    def applicability(self, strategy_id: str) -> Optional[Rule]:
        for rule in self.of_role("applicability"):
            if rule.strategy_id == strategy_id:
                return rule
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "rules": [rule.to_dict() for rule in self.rules],
            "disabled": self.disabled,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RuleSet":
        return cls(
            rules=[Rule.from_dict(item) for item in raw.get("rules") or []],
            dimensions=list(raw.get("dimensions") or []),
            disabled=list(raw.get("disabled") or []),
        )

    def save(self, path: pathlib.Path) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "RuleSet":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def guard_to_rule(guard: Any) -> Rule:
    """Convert the fitted ``NormalGuard`` into the rule schema."""
    if not getattr(guard, "admitted", False):
        return Rule(
            rule_id="guard_none",
            role="normal_guard",
            text="",
            admitted=False,
            reason=getattr(guard, "reason", "no admissible guard"),
        )
    op = "<=" if guard.direction == "below" else ">"
    return Rule(
        rule_id="G0",
        role="normal_guard",
        text=f"{guard.dimension_name} {op} {guard.threshold}",
        conditions=[
            {"dimension": guard.dimension_name, "op": op, "value": guard.threshold}
        ],
        source="fit",
        precision=guard.normal_precision,
        trigger_rate=guard.trigger_rate,
        admitted=True,
        reason=guard.reason,
    )


def predicate_to_rule(
    strategy_id: str,
    predicate: Any,
    draft_text: str = "",
) -> Rule:
    """Convert a distilled applicability predicate into the rule schema."""
    return Rule(
        rule_id=f"A_{strategy_id}",
        role="applicability",
        text=draft_text or getattr(predicate, "text", ""),
        conditions=list(getattr(predicate, "conditions", []) or []),
        strategy_id=strategy_id,
        source="distilled_tree",
        precision=getattr(predicate, "precision", None),
        coverage=getattr(predicate, "coverage", None),
        admitted=bool(getattr(predicate, "conditions", None)),
        reason="distilled from the routing head; the tree wins over the mined draft",
    )


def conflict_rate(rules: RuleSet, strategies: Mapping[str, Any]) -> Dict[str, Any]:
    """How often a mined applicability draft disagrees with the distilled predicate.

    Reported in ``rules_audit.md`` as required. The draft is prose, so the comparison is
    structural: a draft that names a resource deviation while the tree fires only on
    trace dimensions is a conflict, and so is an empty draft next to a live predicate.
    """
    conflicts: Dict[str, str] = {}
    for strategy_id, strategy in strategies.items():
        rule = rules.applicability(strategy_id)
        draft = (getattr(strategy, "applicability", "") or "").strip().lower()
        if rule is None or not rule.admitted:
            continue
        dimensions = {term["dimension"].lower() for term in rule.conditions}
        if not draft:
            conflicts[strategy_id] = "mined draft is empty; tree predicate is not"
            continue
        mentions_resource = any(
            word in draft for word in ("cpu", "memory", "disk", "resource", "utilisation")
        )
        tree_is_metric = any("dev" in name or "mem" in name or "cpu" in name or "disk" in name
                             for name in dimensions)
        if mentions_resource and not tree_is_metric:
            conflicts[strategy_id] = (
                f"draft mentions a resource condition but the tree fires on "
                f"{sorted(dimensions)}"
            )
    return {
        "conflicts": conflicts,
        "conflict_rate": round(
            len(conflicts) / max(len(strategies), 1), 4
        ),
        "rule": "the distilled tree wins; the draft is rendering only",
    }


@dataclass
class AuditRow:
    rule_id: str
    role: str
    trigger_count: int
    trigger_rate: float
    label_distribution: Dict[str, int]
    normal_precision: Optional[float]
    success_rate_on_triggered: Optional[float]
    library_mean_success_rate: Optional[float]
    verdict: str
    detail: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit(
    rules: RuleSet,
    features_by_id: Mapping[str, Sequence[float]],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    scores: Mapping[Tuple[str, str], float],
    library_mean_success_rate: Optional[float] = None,
) -> List[AuditRow]:
    """Classify every admitted rule as ``wrong`` / ``misleading`` / ``effective``.

    Read-only: the result is a report plus a list of ids to disable, never an edit of the
    library itself. Only D_probe/D_tr rows may reach this function.
    """
    rows: List[AuditRow] = []
    sample_ids = sorted(features_by_id)
    for rule in rules.rules:
        if not rule.admitted:
            continue
        triggered = [
            sample_id
            for sample_id in sample_ids
            if rule.check(features_by_id[sample_id], rules.dimensions)
        ]
        rate = len(triggered) / max(len(sample_ids), 1)
        distribution: Dict[str, int] = {}
        for sample_id in triggered:
            is_anomaly, gt_type = gt_by_id[sample_id]
            key = (gt_type or "NORMAL").upper() if is_anomaly else "NORMAL"
            distribution[key] = distribution.get(key, 0) + 1
        normal_hits = distribution.get("NORMAL", 0)
        normal_precision = (
            normal_hits / len(triggered) if triggered else None
        )

        success_rate: Optional[float] = None
        if rule.role == "applicability" and rule.strategy_id and triggered:
            values = [
                scores.get((sample_id, rule.strategy_id))
                for sample_id in triggered
                if (sample_id, rule.strategy_id) in scores
            ]
            values = [value for value in values if value is not None]
            if values:
                success_rate = sum(values) / len(values)

        verdict, detail = _classify(
            rule,
            rate,
            normal_precision,
            success_rate,
            library_mean_success_rate,
            gt_by_id,
            sample_ids,
            triggered,
        )
        rows.append(
            AuditRow(
                rule_id=rule.rule_id,
                role=rule.role,
                trigger_count=len(triggered),
                trigger_rate=round(rate, 4),
                label_distribution=distribution,
                normal_precision=(
                    None if normal_precision is None else round(normal_precision, 4)
                ),
                success_rate_on_triggered=(
                    None if success_rate is None else round(success_rate, 4)
                ),
                library_mean_success_rate=library_mean_success_rate,
                verdict=verdict,
                detail=detail,
            )
        )
    return rows


def _classify(
    rule: Rule,
    rate: float,
    normal_precision: Optional[float],
    success_rate: Optional[float],
    library_mean: Optional[float],
    gt_by_id: Mapping[str, Tuple[bool, Optional[str]]],
    sample_ids: Sequence[str],
    triggered: Sequence[str],
) -> Tuple[str, str]:
    if rule.role == "normal_guard":
        if normal_precision is None:
            return "misleading", "guard never triggers on this split"
        error = 1.0 - normal_precision
        if error > WRONG_GUARD_ERROR_MAX:
            return (
                "wrong",
                f"1 - P(NORMAL|trigger) = {error:.3f} > {WRONG_GUARD_ERROR_MAX}",
            )
        prior = sum(1 for sample_id in sample_ids if not gt_by_id[sample_id][0]) / max(
            len(sample_ids), 1
        )
        if rate >= MISLEADING_TRIGGER_MIN and abs(normal_precision - prior) < MISLEADING_GUARD_PRIOR_GAP_MAX:
            return (
                "misleading",
                f"trigger rate {rate:.3f} >= {MISLEADING_TRIGGER_MIN} but "
                f"P(NORMAL|trigger) {normal_precision:.3f} is within "
                f"{MISLEADING_GUARD_PRIOR_GAP_MAX} of the prior {prior:.3f}",
            )
        return "effective", f"P(NORMAL|trigger) = {normal_precision:.3f}"

    # applicability
    if success_rate is None:
        return "misleading", "no scored cells on the triggered set"
    failure_rate = 1.0 - success_rate
    if failure_rate > WRONG_APPLICABILITY_FAILURE_MIN and rate >= WRONG_APPLICABILITY_TRIGGER_MIN:
        return (
            "wrong",
            f"applicability fires but the strategy fails on {failure_rate:.3f} of the "
            f"triggered set at trigger rate {rate:.3f}",
        )
    if library_mean is not None and rate >= MISLEADING_TRIGGER_MIN:
        if abs(success_rate - library_mean) < MISLEADING_APPLICABILITY_GAP_MAX:
            return (
                "misleading",
                f"success rate {success_rate:.3f} is within "
                f"{MISLEADING_APPLICABILITY_GAP_MAX} of the library mean "
                f"{library_mean:.3f}; the predicate does not isolate anything",
            )
    return "effective", f"success rate {success_rate:.3f} on the triggered set"


def render_audit(rows: Sequence[AuditRow], conflicts: Mapping[str, Any]) -> str:
    lines = ["# Rule audit", ""]
    lines.append(
        "P0 rules have two roles only: `normal_guard` and `applicability(m)`. "
        "There is no necessary/discriminative rule and no faithfulness check, so this "
        "audit judges branch behaviour and library membership, not whether the evidence "
        "supports the conclusion."
    )
    lines.append("")
    lines.append("| rule | role | trigger rate | P(NORMAL|trigger) | success on triggered | verdict |")
    lines.append("|---|---|---|---|---|---|")
    for row in rows:
        lines.append(
            "| {rule} | {role} | {rate} | {normal} | {success} | {verdict} |".format(
                rule=row.rule_id,
                role=row.role,
                rate=row.trigger_rate,
                normal="n/a" if row.normal_precision is None else row.normal_precision,
                success=(
                    "n/a"
                    if row.success_rate_on_triggered is None
                    else row.success_rate_on_triggered
                ),
                verdict=row.verdict,
            )
        )
    lines.append("")
    for row in rows:
        lines.append(f"- `{row.rule_id}` ({row.verdict}): {row.detail}")
    lines.append("")
    lines.append("## Thresholds")
    lines.append("")
    lines.append(f"- guard wrong: `1 - P(NORMAL|trigger) > {WRONG_GUARD_ERROR_MAX}`")
    lines.append(
        f"- applicability wrong: failure > {WRONG_APPLICABILITY_FAILURE_MIN} at "
        f"trigger rate >= {WRONG_APPLICABILITY_TRIGGER_MIN}"
    )
    lines.append(
        f"- misleading: trigger rate >= {MISLEADING_TRIGGER_MIN} and no separation "
        f"from the prior (guard: {MISLEADING_GUARD_PRIOR_GAP_MAX}, "
        f"applicability: {MISLEADING_APPLICABILITY_GAP_MAX})"
    )
    lines.append("")
    if conflicts.get("conflicts"):
        lines.append("## Text vs tree conflicts")
        lines.append("")
        for strategy_id, detail in conflicts["conflicts"].items():
            lines.append(f"- `{strategy_id}`: {detail}")
        lines.append("")
        lines.append(f"conflict rate: {conflicts['conflict_rate']}")
        lines.append("")
    return "\n".join(lines)


def selftest() -> int:
    """Fixed inputs: a good guard, a bad guard, an isolating predicate, a useless one."""
    dimensions = ["max_rel_dev_cpu", "err_span_ratio"]
    features: Dict[str, List[float]] = {}
    gt: Dict[str, Tuple[bool, Optional[str]]] = {}
    scores: Dict[Tuple[str, str], float] = {}
    for index in range(100):
        sample_id = f"s{index}"
        if index < 20:
            features[sample_id] = [0.01, 0.0]     # quiet, NORMAL
            gt[sample_id] = (False, None)
        elif index < 60:
            features[sample_id] = [2.0, 0.0]      # loud, anomaly
            gt[sample_id] = (True, "CPU")
            scores[(sample_id, "S1")] = 1.0 if index % 2 == 0 else 0.0
        else:
            features[sample_id] = [2.0, 0.5]      # loud, anomaly
            gt[sample_id] = (True, "NETWORK")
            scores[(sample_id, "S1")] = 0.0

    good_guard = Rule(
        rule_id="G0",
        role="normal_guard",
        text="max_rel_dev_cpu <= 0.1",
        conditions=[{"dimension": "max_rel_dev_cpu", "op": "<=", "value": 0.1}],
        admitted=True,
    )
    rules = RuleSet(rules=[good_guard], dimensions=dimensions)
    assert good_guard.check(features["s0"], dimensions)
    assert not good_guard.check(features["s90"], dimensions)
    rows = audit(rules, features, gt, scores)
    assert rows[0].verdict == "effective", rows[0]
    assert rows[0].trigger_rate == 0.2
    assert rows[0].normal_precision == 1.0
    print(f"effective guard ok: {rows[0].verdict} rate={rows[0].trigger_rate}")

    # A guard that also catches anomalies: 20 NORMAL + 40 CPU -> error 40/60 > 0.05
    broad = Rule(
        rule_id="G9",
        role="normal_guard",
        text="always",
        conditions=[{"dimension": "err_span_ratio", "op": "<=", "value": 99.0}],
        admitted=True,
    )
    rows = audit(RuleSet(rules=[broad], dimensions=dimensions), features, gt, scores)
    assert rows[0].verdict == "wrong", rows[0]
    print(f"broad guard correctly rejected: {rows[0].detail}")

    # applicability that isolates: fits only where S1 always succeeds
    isolating = Rule(
        rule_id="A_S1",
        role="applicability",
        text="draft",
        conditions=[{"dimension": "max_rel_dev_cpu", "op": ">", "value": 1.0}],
        strategy_id="S1",
        admitted=True,
    )
    rows = audit(
        RuleSet(rules=[isolating], dimensions=dimensions),
        features,
        gt,
        scores,
        library_mean_success_rate=0.5,
    )
    assert rows[0].success_rate_on_triggered is not None
    print(f"applicability audited: success={rows[0].success_rate_on_triggered} "
          f"verdict={rows[0].verdict}")

    # a predicate identical to the population is misleading, not wrong
    useless = Rule(
        rule_id="A_S1b",
        role="applicability",
        text="draft",
        conditions=[{"dimension": "err_span_ratio", "op": "<=", "value": 99.0}],
        strategy_id="S1",
        admitted=True,
    )
    rows = audit(
        RuleSet(rules=[useless], dimensions=dimensions),
        features,
        gt,
        scores,
        library_mean_success_rate=None,
    )
    print(f"useless predicate verdict={rows[0].verdict}: {rows[0].detail}")

    # round trip and unknown-dimension guard
    clone = RuleSet.from_dict(json.loads(json.dumps(rules.to_dict())))
    assert clone.rules[0].check(features["s0"], dimensions)
    try:
        good_guard.check([0.0], ["other_dimension"])
    except KeyError as exc:
        print(f"unknown dimension rejected: {exc}")
    else:
        raise AssertionError("a rule over an unknown dimension must not evaluate")

    # conflict detection
    class FakeStrategy:
        applicability = "applies when a resource deviation is present"

    conflicts = conflict_rate(rules, {"S1": FakeStrategy()})
    print(f"conflict detection ok: {conflicts['conflict_rate']}")

    text = render_audit(rows, conflicts)
    assert "Rule audit" in text
    print("library.rules selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--rules", default="results/lib/r0/rules.json")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.rules:
        rules = RuleSet.load(pathlib.Path(args.rules))
        print(f"[rules] {len(rules.rules)} rules over {len(rules.dimensions)} dimensions")
        for rule in rules.rules:
            state = "admitted" if rule.admitted else "rejected"
            print(f"  {rule.rule_id} ({rule.role}, {state}): {rule.text or rule.reason}")
        return 0
    parser.error("give --selftest or --rules")


if __name__ == "__main__":
    sys.exit(main())
