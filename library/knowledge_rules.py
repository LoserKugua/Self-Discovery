"""P1 knowledge layer (CPU only): necessary / discriminative rules and static checks.

This module implements the parts of P1 that do not need a model call:

``necessary(t)``
    A signal family that is present in at least ``necessary_coverage_min_abs`` of the
    ground-truth type-t windows. It is a static precondition, not a classifier.

``discriminative(t vs rest)``
    A one-dimensional EG predicate fitted on D_tr that separates type t from the other
    anomaly types with precision >= ``discriminative_precision_min_abs`` and at least
    ``support_min`` positive windows. It is the part that has to carry entity
    attribution; the current fit reports honestly when no dimension reaches the bar.

``edit check``
    An edit passes only if, for every anomaly type above ``type_share_min_abs``, its
    applicability predicate names at least one family that covers a necessary(t) rule.
    The check is static; it never calls the executor.

The rules are fitted on D_tr and audited on D_val. D_val is read for judgement only.

    python -m library.knowledge_rules --stage fit
    python -m library.knowledge_rules --stage audit
    python -m library.knowledge_rules --stage check-library
    python -m library.knowledge_rules --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
FAMILY_KEYS: Dict[str, Tuple[str, ...]] = {
    "node.M.cpu": ("cpu",),
    "node.M.mem": ("mem",),
    "node.M.disk_io": ("disk",),
    "node.M.latency": ("latency",),
    "node.T.err_span": ("err_span", "err_span_ratio", "err_span_count"),
    "node.T.self_time": ("self_time",),
    "node.L.severity": ("severity", "kw_hits", "err_log"),
    "edge.latency": ("edge_lat", "edge"),
}
EVIDENCE_TOKEN = re.compile(r"\b([MLT]\d+)\b")
PREDICATE_DIMENSION = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<=|>=|<|>|==|=)"
)


def _default_config() -> Dict[str, float]:
    return {
        "necessary_coverage_min_abs": 0.95,
        "discriminative_precision_min_abs": 0.80,
        "support_min": 10,
        "type_share_min_abs": 0.10,
        "max_discriminative_per_type": 2,
        "threshold_grid": 9,
    }


def _config(profile: Any) -> Dict[str, float]:
    values = _default_config()
    section = profile.section("p1") if profile is not None else {}
    for key in values:
        if key in section and section[key] is not None:
            values[key] = section[key]
    values["support_min"] = int(values["support_min"])
    values["max_discriminative_per_type"] = int(values["max_discriminative_per_type"])
    values["threshold_grid"] = int(values["threshold_grid"])
    return values


def load_graphs(run_dir: pathlib.Path) -> List[Any]:
    from knowledge.eg_lite import load_eg_split
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    return load_eg_split(run_dir / "eg.jsonl", manifest)


def type_share(graphs: Sequence[Any]) -> Dict[str, float]:
    counts = Counter(
        graph.gt_type for graph in graphs if graph.gt_is_anomaly and graph.gt_type
    )
    total = sum(counts.values())
    return {
        label: round(counts.get(label, 0) / max(total, 1), 6)
        for label in ANOMALY_TYPES
    }


def _members(graphs: Sequence[Any], split: str, label: Optional[str] = None) -> List[Any]:
    rows = [graph for graph in graphs if graph.split == split and graph.gt_is_anomaly]
    if label is not None:
        rows = [graph for graph in rows if graph.gt_type == label]
    return rows


def _family_present(graph: Any, family: str) -> bool:
    signal = (graph.signals or {}).get(family) or {}
    return bool(signal.get("present")) and bool(signal.get("evidence_ids"))


def fit_necessary(
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> List[Any]:
    """One rule per family present in >= coverage of a type's D_tr windows."""
    from library.rules import Rule

    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    min_coverage = float(config["necessary_coverage_min_abs"])
    families = sorted(
        {family for graph in graphs for family in (graph.signals or {})}
    )
    rules: List[Any] = []
    for label in ANOMALY_TYPES:
        if share.get(label, 0.0) < min_share:
            continue
        members = _members(graphs, "train", label)
        if not members:
            continue
        for family in families:
            coverage = sum(1 for graph in members if _family_present(graph, family)) / len(members)
            if coverage < min_coverage:
                continue
            rules.append(
                Rule(
                    rule_id=f"NEC_{label}_{re.sub(r'[^A-Za-z0-9]+', '_', family)}",
                    role="necessary",
                    text=(
                        f"{label}: {family} is present in {coverage:.3f} of D_tr "
                        f"windows (>= {min_coverage})"
                    ),
                    anomaly_type=label,
                    required_signals=[family],
                    coverage=round(coverage, 4),
                    support=len(members),
                    source="fit_necessary",
                    admitted=True,
                )
            )
    return rules


def _thresholds(values: Sequence[float], grid: int) -> List[float]:
    ordered = sorted(set(float(value) for value in values))
    if len(ordered) < 2:
        return []
    picks = []
    for step in range(1, grid + 1):
        index = int(step * (len(ordered) - 1) / (grid + 1))
        picks.append(ordered[index])
    return sorted(set(round(value, 8) for value in picks))


def fit_discriminative(
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> List[Any]:
    """One-dimensional EG predicates for type t vs the other anomaly types."""
    from library.rules import Rule

    train = [graph for graph in graphs if graph.split == "train"]
    share = type_share(train)
    min_share = float(config["type_share_min_abs"])
    min_precision = float(config["discriminative_precision_min_abs"])
    support_min = int(config["support_min"])
    grid = int(config["threshold_grid"])
    max_per_type = int(config["max_discriminative_per_type"])
    if not train:
        return []
    dimensions = list(train[0].dimension_names or [])
    rules: List[Any] = []
    for label in ANOMALY_TYPES:
        if share.get(label, 0.0) < min_share:
            continue
        positives = [graph for graph in train if graph.gt_type == label]
        negatives = [
            graph
            for graph in train
            if graph.gt_is_anomaly and graph.gt_type and graph.gt_type != label
        ]
        if len(positives) < support_min or not negatives:
            continue
        best: List[Tuple[float, int, str, str, float, int]] = []
        for index, name in enumerate(dimensions):
            values = [float(graph.signature[index]) for graph in train]
            for threshold in _thresholds(values, grid):
                for op in (">", "<="):
                    tp = sum(
                        1
                        for graph in positives
                        if _satisfies(float(graph.signature[index]), op, threshold)
                    )
                    fp = sum(
                        1
                        for graph in negatives
                        if _satisfies(float(graph.signature[index]), op, threshold)
                    )
                    if tp < support_min:
                        continue
                    precision = tp / max(tp + fp, 1)
                    if precision < min_precision:
                        continue
                    if tp == len(positives) and fp == len(negatives):
                        continue
                    best.append((precision, tp, name, op, threshold, fp))
        best.sort(key=lambda item: (-item[0], -item[1], item[2], item[3], item[4]))
        chosen: List[Tuple[float, int, str, str, float, int]] = []
        for item in best:
            if any(
                existing[2] == item[2] and existing[3] == item[3]
                for existing in chosen
            ):
                continue
            chosen.append(item)
            if len(chosen) >= max_per_type:
                break
        for rank, (precision, tp, name, op, threshold, fp) in enumerate(chosen, start=1):
            rules.append(
                Rule(
                    rule_id=f"DIS_{label}_{rank}",
                    role="discriminative",
                    text=(
                        f"{label} vs other anomalies: {name} {op} {threshold:.6f} "
                        f"(precision {precision:.3f}, support {tp}, FP {fp})"
                    ),
                    conditions=[{"dimension": name, "op": op, "value": threshold}],
                    anomaly_type=label,
                    precision=round(precision, 4),
                    support=tp,
                    coverage=round(tp / max(len(positives), 1), 4),
                    source="fit_discriminative",
                    admitted=True,
                )
            )
    return rules


def _satisfies(value: float, op: str, threshold: float) -> bool:
    if op == ">":
        return value > threshold
    if op == "<=":
        return value <= threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    raise ValueError(f"unsupported op {op!r}")


def audit_rules(
    rules: Sequence[Any],
    graphs: Sequence[Any],
    split: str,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate necessary coverage and discriminative precision on one split."""
    rows = [graph for graph in graphs if graph.split == split]
    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    min_coverage = float(config["necessary_coverage_min_abs"])
    min_precision = float(config["discriminative_precision_min_abs"])
    support_min = int(config["support_min"])
    out = []
    for rule in rules:
        if rule.role == "necessary" and rule.anomaly_type:
            if share.get(rule.anomaly_type, 0.0) < min_share:
                continue
            members = [
                graph
                for graph in rows
                if graph.gt_is_anomaly and graph.gt_type == rule.anomaly_type
            ]
            coverage = (
                sum(
                    1
                    for graph in members
                    if any(_family_present(graph, family) for family in rule.required_signals)
                )
                / max(len(members), 1)
            )
            passed = coverage >= min_coverage
            out.append(
                {
                    "rule_id": rule.rule_id,
                    "role": rule.role,
                    "anomaly_type": rule.anomaly_type,
                    "required_signals": rule.required_signals,
                    "support": len(members),
                    "coverage": round(coverage, 4),
                    "pass": passed,
                }
            )
        elif rule.role == "discriminative" and rule.anomaly_type:
            triggered = [graph for graph in rows if _rule_triggers(rule, graph)]
            tp = sum(
                1 for graph in triggered if graph.gt_is_anomaly and graph.gt_type == rule.anomaly_type
            )
            precision = tp / max(len(triggered), 1)
            passed = precision >= min_precision and tp >= support_min
            out.append(
                {
                    "rule_id": rule.rule_id,
                    "role": rule.role,
                    "anomaly_type": rule.anomaly_type,
                    "conditions": rule.conditions,
                    "triggered": len(triggered),
                    "support": tp,
                    "precision": round(precision, 4),
                    "coverage": round(
                        tp
                        / max(
                            sum(
                                1
                                for graph in rows
                                if graph.gt_is_anomaly
                                and graph.gt_type == rule.anomaly_type
                            ),
                            1,
                        ),
                        4,
                    ),
                    "pass": passed,
                }
            )
    return {
        "split": split,
        "n_rows": len(rows),
        "rows": out,
        "n_pass": sum(1 for row in out if row["pass"]),
        "n_rules": len(out),
    }


def _rule_triggers(rule: Any, graph: Any) -> bool:
    if not rule.conditions:
        return False
    try:
        return bool(rule.check(graph.signature, graph.dimension_names))
    except (KeyError, ValueError):
        return False


def dimension_family(name: str) -> Optional[str]:
    lowered = name.lower()
    for family, keys in FAMILY_KEYS.items():
        if any(key in lowered for key in keys):
            return family
    return None


def strategy_families(strategy: Any) -> set:
    """Families named by the applicability predicate (dimensions first, text second)."""
    families = set()
    predicate = str(getattr(strategy, "applicability_pred", "") or "")
    for dimension in PREDICATE_DIMENSION.findall(predicate):
        family = dimension_family(dimension)
        if family:
            families.add(family)
    if not families:
        text = str(getattr(strategy, "applicability", "") or "").lower()
        for family, keys in FAMILY_KEYS.items():
            if any(key in text for key in keys):
                families.add(family)
    return families


def static_edit_check(
    library: Any,
    rules: Sequence[Any],
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Every strategy must name a family covering necessary(t) for every major type."""
    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    necessary = [rule for rule in rules if rule.role == "necessary"]
    rows = []
    for strategy in library.strategies:
        families = strategy_families(strategy)
        missing = []
        for label in ANOMALY_TYPES:
            if share.get(label, 0.0) < min_share:
                continue
            type_rules = [rule for rule in necessary if rule.anomaly_type == label]
            if not type_rules:
                continue
            covered = any(set(rule.required_signals) & families for rule in type_rules)
            if not covered:
                missing.append(label)
        rows.append(
            {
                "strategy_id": strategy.strategy_id,
                "families": sorted(families),
                "missing_types": missing,
                "pass": not missing,
            }
        )
    return {"rows": rows, "n_pass": sum(1 for row in rows if row["pass"]), "n": len(rows)}


def static_target_check(
    output: str,
    graph: Any,
    rules: Sequence[Any],
) -> List[str]:
    """B-class static subset: a type claim must cite the necessary family's evidence."""
    type_match = re.search(r"(?is)<type>\s*([^<>\n]+?)\s*</type>", output or "")
    if not type_match:
        return ["no <type> tag"]
    claimed = type_match.group(1).strip().upper()
    if claimed not in ANOMALY_TYPES:
        return []
    cited = set(EVIDENCE_TOKEN.findall(output or ""))
    cited_families = set()
    for family, signal in (graph.signals or {}).items():
        if cited & set(signal.get("evidence_ids") or []):
            cited_families.add(family)
    type_rules = [
        rule
        for rule in rules
        if rule.role == "necessary" and rule.anomaly_type == claimed
    ]
    if type_rules and not any(
        set(rule.required_signals) & cited_families for rule in type_rules
    ):
        return [
            f"{claimed} target does not cite any necessary family "
            f"({sorted({family for rule in type_rules for family in rule.required_signals})})"
        ]
    return []


def render(rules: Sequence[Any], audit: Optional[Mapping[str, Any]] = None) -> str:
    lines = ["# P1 knowledge rules", ""]
    lines.append(f"- rules: {len(rules)}")
    lines.append("")
    lines.append("| rule | role | type | condition | coverage | precision | support |")
    lines.append("|---|---|---|---|---|---|---|")
    for rule in rules:
        condition = rule.text if rule.role == "necessary" else json.dumps(
            rule.conditions, ensure_ascii=False
        )
        lines.append(
            f"| {rule.rule_id} | {rule.role} | {rule.anomaly_type} | {condition} | "
            f"{rule.coverage} | {rule.precision} | {rule.support} |"
        )
    lines.append("")
    if audit:
        lines.append(f"## Audit on {audit['split']}")
        lines.append("")
        lines.append(f"- pass: {audit['n_pass']}/{audit['n_rules']}")
        lines.append("")
        lines.append("| rule | type | coverage | precision | support | pass |")
        lines.append("|---|---|---|---|---|---|")
        for row in audit["rows"]:
            lines.append(
                f"| {row['rule_id']} | {row['anomaly_type']} | {row.get('coverage')} | "
                f"{row.get('precision')} | {row.get('support')} | {row['pass']} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_fit(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet

    graphs = load_graphs(run_dir)
    config = _config(profile)
    rules = fit_necessary(graphs, config) + fit_discriminative(graphs, config)
    ruleset = RuleSet(
        rules=rules,
        dimensions=list(graphs[0].dimension_names) if graphs else [],
    )
    ruleset.save(run_dir / "knowledge_rules.json")
    (run_dir / "knowledge_rules.md").write_text(
        render(rules, None) + "\n", encoding="utf-8"
    )
    print(
        f"[p1] fitted {len(rules)} rules "
        f"(necessary={sum(1 for r in rules if r.role == 'necessary')}, "
        f"discriminative={sum(1 for r in rules if r.role == 'discriminative')})"
    )
    print(f"[p1] wrote {run_dir / 'knowledge_rules.json'}")
    return {"n": len(rules), "rules": [r.rule_id for r in rules]}


def run_audit(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet

    path = run_dir / "knowledge_rules.json"
    if not path.exists():
        raise SystemExit(
            f"[p1] missing {path}\n"
            f"fix: python -m library.knowledge_rules --stage fit --run-dir {run_dir}"
        )
    rules = RuleSet.load(path).rules
    graphs = load_graphs(run_dir)
    config = _config(profile)
    audit = audit_rules(rules, graphs, "val", config)
    audit["type_share_train"] = type_share([g for g in graphs if g.split == "train"])
    (run_dir / "knowledge_rules_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "knowledge_rules_audit.md").write_text(
        render(rules, audit) + "\n", encoding="utf-8"
    )
    print(f"[p1] audit on D_val: {audit['n_pass']}/{audit['n_rules']} pass")
    print(f"[p1] wrote {run_dir / 'knowledge_rules_audit.md'}")
    return audit


def run_check_library(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet
    from library.strategy import Library

    rules_path = run_dir / "knowledge_rules.json"
    if not rules_path.exists():
        raise SystemExit(
            f"[p1] missing {rules_path}\n"
            f"fix: python -m library.knowledge_rules --stage fit --run-dir {run_dir}"
        )
    rules = RuleSet.load(rules_path).rules
    graphs = load_graphs(run_dir)
    library = Library.load(_latest_library(run_dir))
    payload = static_edit_check(library, rules, graphs, _config(profile))
    payload["library_hash"] = library.hash()
    (run_dir / "knowledge_rules_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[p1] edit check: {payload['n_pass']}/{payload['n']} strategies pass")
    return payload


def _latest_library(run_dir: pathlib.Path) -> pathlib.Path:
    from library.build_sft_targets import latest_library

    return latest_library(run_dir)


def selftest() -> int:
    """Synthetic graphs: one necessary family, one discriminative dimension."""
    from types import SimpleNamespace

    from library.rules import RuleSet

    def graph(sample_id: str, split: str, label: Optional[str], value: float):
        return SimpleNamespace(
            sample_id=sample_id,
            split=split,
            gt_is_anomaly=label is not None,
            gt_type=label,
            dimension_names=["dim_a", "dim_b"],
            signature=[value, 0.0],
            signals={
                "node.M.cpu": {
                    "present": label == "CPU",
                    "evidence_ids": ["M00"] if label == "CPU" else [],
                },
                "node.M.mem": {
                    "present": label == "MEMORY",
                    "evidence_ids": ["M01"] if label == "MEMORY" else [],
                },
            },
        )

    graphs = []
    for index in range(20):
        graphs.append(graph(f"c{index}", "train", "CPU", 2.0))
        graphs.append(graph(f"m{index}", "train", "MEMORY", 0.0))
    for index in range(5):
        graphs.append(graph(f"cv{index}", "val", "CPU", 2.0))
        graphs.append(graph(f"mv{index}", "val", "MEMORY", 0.0))
    config = _config(None)
    necessary = fit_necessary(graphs, config)
    assert any(rule.required_signals == ["node.M.cpu"] for rule in necessary), necessary
    discriminative = fit_discriminative(graphs, config)
    assert discriminative, "a perfectly separable dimension must fit"
    audit = audit_rules(necessary + discriminative, graphs, "val", config)
    assert audit["n_rules"] >= 2
    rules = RuleSet(rules=necessary + discriminative, dimensions=["dim_a", "dim_b"])
    clone = RuleSet.from_dict(json.loads(json.dumps(rules.to_dict())))
    assert clone.rules[0].anomaly_type in ANOMALY_TYPES
    assert dimension_family("robust_z_mem") == "node.M.mem"
    print("library.knowledge_rules selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--stage", default="fit", choices=("fit", "audit", "check-library"))
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_dir = pathlib.Path(args.run_dir)
    if args.stage == "fit":
        run_fit(run_dir, profile)
    elif args.stage == "audit":
        run_audit(run_dir, profile)
    else:
        run_check_library(run_dir, profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
