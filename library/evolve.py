"""Outer loop C: ADD / MERGE / PRUNE, the rule audit and the acceptance decision.

This module is the orchestration layer, not the executor. It reads the artifacts the
previous stages wrote (coverage matrix, router, rule set, rollouts), proposes library
edits, evaluates the acceptance predicate on D_val predictions produced by the round
procedure, and writes one decision per round.

The four rules that are easy to get wrong and are therefore implemented here, once:

* **Gap clusters for ADD.** A gap is *low coverage with successful trajectories*, not
  "no strategy solved it". The strict reading is self-contradictory: if every entry
  failed there would be no successful trajectory to mine. Clusters are formed on
  ``sig`` with a fixed k and seed, kept only when ``coverage_share`` and
  ``oracle_success_rate`` are below the profile thresholds, and a kept cluster must
  carry at least ``gap_min_success_trajectories`` correct rollouts.
* **MERGE** only joins entries whose D_probe coverage sets have Jaccard >= the profile
  threshold and whose first step modality is identical.
* **PRUNE** uses the same order as L0.4: exclusive type coverage protects an entry;
  otherwise both F1 drops from leave-one-out must be below the profile tolerance.
  AUC, domination and "too few routed samples" are diagnostics and never decide alone.
* **Acceptance** is the quadruple predicate plus the candidate-count correction on
  ``P(delta > 0)``. Candidates that clear it are reduced by four-dimensional Pareto,
  then by the fixed secondary order. No weighted sum is computed anywhere.

D_val is read exactly once per round, for the final accept/reject. Diagnostics,
clustering and candidate search only read D_probe.

    python -m library.evolve --stage audit   --run-dir results/lib/r0
    python -m library.evolve --stage propose --run-dir results/lib/r0
    python -m library.evolve --stage select  --run-dir results/lib/r0
    python -m library.evolve --stage run     --run-dir results/lib/r0 --eval-command '...'
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OPERATORS = ("add", "merge", "prune", "split", "mutate", "rescope", "card")
QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
OPERATOR_COST = {
    "prune": 0,
    "merge": 1,
    "rescope": 1,
    "card": 1,
    "add": 2,
    "mutate": 2,
    "split": 3,
}
ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
GLOBAL_ENTRY_ID = "G"
S0_ID = "S0"


# --------------------------------------------------------------------------- #
# small schema
# --------------------------------------------------------------------------- #


@dataclass
class Rollout:
    """One library-mode generation from the current policy."""

    sample_id: str
    strategy_id: str
    output: str
    ad_correct: bool
    ati_correct: Optional[bool] = None
    composite: float = 0.0
    selected_strategy: Optional[str] = None
    seed: int = 0
    branch: str = ""
    gt_is_anomaly: bool = False
    gt_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Rollout":
        return cls(
            sample_id=str(raw.get("sample_id") or ""),
            strategy_id=str(raw.get("strategy_id") or ""),
            output=str(raw.get("output") or ""),
            ad_correct=bool(raw.get("ad_correct")),
            ati_correct=raw.get("ati_correct"),
            composite=float(raw.get("composite") or 0.0),
            selected_strategy=raw.get("selected_strategy"),
            seed=int(raw.get("seed") or 0),
            branch=str(raw.get("branch") or ""),
            gt_is_anomaly=bool(raw.get("gt_is_anomaly")),
            gt_type=raw.get("gt_type"),
        )


@dataclass
class GapCluster:
    """A low-coverage cluster that still contains correct trajectories."""

    cluster_id: int
    sample_ids: List[str] = field(default_factory=list)
    coverage_share: float = 0.0
    oracle_success_rate: float = 0.0
    dominant_type: str = ""
    type_counts: Dict[str, int] = field(default_factory=dict)
    success_rollouts: List[Rollout] = field(default_factory=list)
    kept: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "size": len(self.sample_ids),
            "coverage_share": round(self.coverage_share, 4),
            "oracle_success_rate": round(self.oracle_success_rate, 4),
            "dominant_type": self.dominant_type,
            "type_counts": self.type_counts,
            "success_rollouts": len(self.success_rollouts),
            "kept": self.kept,
            "reason": self.reason,
        }


@dataclass
class CandidateEdit:
    """One proposed library edit, before it has been evaluated on D_val."""

    candidate_id: str
    operator: str
    library: Any
    reason: str = ""
    source: Dict[str, Any] = field(default_factory=dict)
    edit_cost: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "operator": self.operator,
            "library_hash": self.library.hash(),
            "reason": self.reason,
            "source": self.source,
            "edit_cost": self.edit_cost,
            "strategies": self.library.ids(),
        }


@dataclass
class CandidateEvaluation:
    """The D_val evidence for one candidate."""

    candidate_id: str
    quad: Dict[str, float]
    preds: List[Any]
    route_auc: Optional[float] = None
    basis: str = "real"
    checkpoint: str = ""
    prompt_tokens_mean: float = 0.0
    prompt_tokens_p99: float = 0.0
    sft_stats: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# coverage helpers
# --------------------------------------------------------------------------- #


def load_probe_scores(run_dir: pathlib.Path) -> Tuple[
    Dict[Tuple[str, str], float], Dict[str, Tuple[bool, Optional[str]]]
]:
    """Score table and labels from D_probe, refusing any D_val row."""
    from library.router_fit import load_scores

    scores, _, gt = load_scores(run_dir / "coverage_probe.jsonl", for_fitting=True)
    return scores, gt


def coverage_sets(
    records: Iterable[Any],
    strategy_ids: Sequence[str],
    sample_ids: Sequence[str],
) -> Dict[str, set]:
    """``ad_correct=True`` sample sets per entry, on the probe rows only.

    This is the MERGE criterion's input. Building it from D_val would put the
    validation split into an edit decision, which the discipline forbids.
    """
    allowed = set(sample_ids)
    sets: Dict[str, set] = {sid: set() for sid in strategy_ids}
    for record in records:
        if record.sample_id not in allowed:
            continue
        if record.ad_correct and record.strategy_id in sets:
            sets[record.strategy_id].add(record.sample_id)
    return sets


def load_probe_coverage(run_dir: pathlib.Path) -> List[Any]:
    from library.coverage import load_coverage

    return load_coverage(run_dir / "coverage_probe.jsonl", allow_val=False)


def library_success_rate(
    scores: Mapping[Tuple[str, str], float],
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
) -> float:
    values = [
        scores[(sample_id, sid)]
        for sample_id in sample_ids
        for sid in strategy_ids
        if (sample_id, sid) in scores
    ]
    return sum(values) / max(len(values), 1)


# --------------------------------------------------------------------------- #
# rule audit
# --------------------------------------------------------------------------- #


def write_rule_audit(
    run_dir: pathlib.Path,
    library: Any,
    round_index: int,
    output_dir: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Classify every admitted rule and persist the disabled list.

    Read-only with respect to the rule set: the audit writes
    ``rules_disabled.json`` but never edits ``rules.json`` or the library.
    """
    from knowledge.eg_lite import load_eg_split
    from library.rules import RuleSet, audit, conflict_rate, render_audit
    from library.split import SplitManifest

    output_dir = output_dir or run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rules_path = run_dir / "rules.json"
    if not rules_path.exists():
        raise SystemExit(
            f"[evolve] missing {rules_path}\n"
            f"fix: python -m library.router_fit --run-dir {run_dir}"
        )
    rules = RuleSet.load(rules_path)
    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    graphs = {
        graph.sample_id: graph
        for graph in load_eg_split(run_dir / "eg.jsonl", manifest)
    }
    probe_ids = [entry.sample_id for entry in manifest.probe_entries() if entry.sample_id in graphs]
    features = {sample_id: graphs[sample_id].signature for sample_id in probe_ids}

    scores, gt = load_probe_scores(run_dir)
    sample_ids = [sid for sid in probe_ids if any((sid, m) in scores for m in library.ids())]
    gt = {sid: gt[sid] for sid in sample_ids if sid in gt}
    features = {sid: features[sid] for sid in sample_ids}
    mean = library_success_rate(scores, sample_ids, library.ids())
    rows = audit(rules, features, gt, scores, library_mean_success_rate=mean)
    conflicts = conflict_rate(rules, {s.strategy_id: s for s in library.strategies})
    text = render_audit(rows, conflicts)

    disabled = []
    for row in rows:
        if row.verdict == "effective":
            continue
        disabled.append(
            {
                "rule_id": row.rule_id,
                "role": row.role,
                "verdict": row.verdict,
                "detail": row.detail,
                "action": "disable" if row.verdict == "wrong" else "disable_or_hint",
                "round": round_index,
            }
        )
    payload = {
        "round": round_index,
        "library_hash": library.hash(),
        "probe_samples": len(sample_ids),
        "library_mean_success_rate": round(mean, 4),
        "rows": [row.to_dict() for row in rows],
        "conflicts": conflicts,
        "disabled": disabled,
        "split_policy": "D_probe only; D_val and D_test never enter the audit",
    }
    stem = f"rules_audit_r{round_index}" if round_index > 0 else "rules_audit"
    (output_dir / f"{stem}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"{stem}.md").write_text(text + "\n", encoding="utf-8")
    (run_dir / "rules_disabled.json").write_text(
        json.dumps(
            {"round": round_index, "disabled": disabled},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[evolve] rule audit: {len(rows)} rules, "
        f"{sum(1 for row in rows if row.verdict == 'wrong')} wrong, "
        f"{sum(1 for row in rows if row.verdict == 'misleading')} misleading"
    )
    return payload


# --------------------------------------------------------------------------- #
# ADD
# --------------------------------------------------------------------------- #


def cluster_gap_candidates(
    signatures: Mapping[str, Sequence[float]],
    sample_ids: Sequence[str],
    scores: Mapping[Tuple[str, str], float],
    gt: Mapping[str, Tuple[bool, Optional[str]]],
    rollouts: Sequence[Rollout],
    strategy_ids: Sequence[str],
    k: int = 8,
    share_max: float = 0.10,
    oracle_max: float = 0.40,
    min_successes: int = 5,
    random_state: int = 42,
) -> List[GapCluster]:
    """Cluster D_probe on ``sig`` and keep low-coverage clusters with successes.

    ``coverage_share`` is the fraction of the cluster that at least one entry gets the
    detection right (composite >= 0.5); ``oracle_success_rate`` is the fraction some
    entry solves completely (composite >= 1.0). Both are cluster-internal coverage, not
    the cluster's population share.
    """
    import numpy as np

    usable = [sid for sid in sample_ids if sid in signatures]
    if len(usable) < 2:
        return []
    matrix = np.asarray([signatures[sid] for sid in usable], dtype=np.float64)
    effective_k = min(k, len(usable))
    if effective_k < 2:
        assignments = [0] * len(usable)
    else:
        from sklearn.cluster import KMeans

        assignments = KMeans(
            n_clusters=effective_k, n_init=10, random_state=random_state
        ).fit_predict(matrix).tolist()

    members_by_cluster: Dict[int, List[str]] = {}
    for sample_id, cluster_id in zip(usable, assignments):
        members_by_cluster.setdefault(int(cluster_id), []).append(sample_id)

    success_by_sample: Dict[str, List[Rollout]] = {}
    for rollout in rollouts:
        if rollout.ad_correct:
            success_by_sample.setdefault(rollout.sample_id, []).append(rollout)

    clusters: List[GapCluster] = []
    for cluster_id, members in sorted(members_by_cluster.items()):
        covered = 0
        solved = 0
        type_counts: Dict[str, int] = {}
        for sample_id in members:
            is_anomaly, gt_type = gt.get(sample_id, (False, None))
            key = (gt_type or "NORMAL").upper() if is_anomaly else "NORMAL"
            type_counts[key] = type_counts.get(key, 0) + 1
            if any((scores.get((sample_id, sid)) or 0.0) >= 0.5 for sid in strategy_ids):
                covered += 1
            if any((scores.get((sample_id, sid)) or 0.0) >= 1.0 for sid in strategy_ids):
                solved += 1
        share = covered / max(len(members), 1)
        oracle_rate = solved / max(len(members), 1)
        successes = [
            rollout
            for sample_id in members
            for rollout in success_by_sample.get(sample_id, [])
        ]
        reasons: List[str] = []
        if share >= share_max:
            reasons.append(f"coverage_share {share:.3f} >= {share_max}")
        if oracle_rate >= oracle_max:
            reasons.append(f"oracle_success_rate {oracle_rate:.3f} >= {oracle_max}")
        if len(successes) < min_successes:
            reasons.append(
                f"correct trajectories {len(successes)} < {min_successes}"
            )
        clusters.append(
            GapCluster(
                cluster_id=cluster_id,
                sample_ids=members,
                coverage_share=share,
                oracle_success_rate=oracle_rate,
                dominant_type=max(type_counts, key=type_counts.get) if type_counts else "",
                type_counts=type_counts,
                success_rollouts=list(successes),
                kept=not reasons,
                reason="; ".join(reasons) or "gap cluster",
            )
        )
    return clusters


def add_edit_from_cluster(
    cluster: GapCluster,
    strategy_id: str,
    steps: Sequence[Tuple[str, str]],
    applicability: str,
    parent_ids: Sequence[str] = (),
    group_success_rate: Optional[float] = None,
) -> CandidateEdit:
    """Build the ADD candidate from mined steps. ``steps`` is ``(text, modality)``."""
    from library.strategy import Library, Step, Strategy

    if len(cluster.success_rollouts) < 1:
        raise ValueError("an ADD cluster needs at least one correct trajectory")
    dominant = str(cluster.dominant_type or "").upper()
    total_counts = sum(cluster.type_counts.values()) if cluster.type_counts else 0
    dominant_share = (
        cluster.type_counts.get(dominant, 0) / total_counts if total_counts > 0 else 0.0
    )
    inferred_target = (
        dominant
        if dominant in ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK") and dominant_share >= 0.6
        else None
    )
    strategy = Strategy(
        strategy_id=strategy_id,
        name=f"gap cluster {cluster.cluster_id} ({cluster.dominant_type})",
        applicability=applicability,
        steps=[
            Step(index=index, text=text, modality=modality)
            for index, (text, modality) in enumerate(steps)
        ],
        signature_d1=f"gapC{cluster.cluster_id}",
        source_operator="add",
        parent_ids=list(parent_ids),
        group_key=f"gapC{cluster.cluster_id}",
        group_success_rate=group_success_rate,
        round_index=0,
        target_type=inferred_target,
    )
    return CandidateEdit(
        candidate_id=f"add_{strategy_id}",
        operator="add",
        library=Library(strategies=[]),
        reason=f"ADD from gap cluster {cluster.cluster_id}",
        source={
            "cluster": cluster.to_dict(),
            "strategy": strategy.to_dict(),
            "trajectories": len(cluster.success_rollouts),
        },
        edit_cost=OPERATOR_COST["add"],
    )


def mine_add_edit(
    cluster: GapCluster,
    profile: Any,
    client: Any,
    embedder: Any,
    strategy_id: str,
    applicability: str = "",
) -> CandidateEdit:
    """Mine one strategy with the existing GVM selector.

    The trajectories are de-duplicated per sample: several rollouts of one window
    usually repeat each other, and counting them separately would inflate the material.
    """
    from library.gvm import ClusterSelectionConfig, mine_group

    by_sample: Dict[str, str] = {}
    for rollout in sorted(cluster.success_rollouts, key=lambda item: item.sample_id):
        by_sample.setdefault(rollout.sample_id, rollout.output)
    minima = int(profile.get("evolve.gap_min_success_trajectories") or 5)
    if len(by_sample) < minima:
        raise ValueError(
            f"cluster {cluster.cluster_id} has {len(by_sample)} distinct correct "
            f"trajectories, below {minima}"
        )
    mined = mine_group(
        group_key=f"gapC{cluster.cluster_id}",
        trajectories=list(by_sample.values()),
        scores=[1.0] * len(by_sample),
        llm_client=client,
        config=ClusterSelectionConfig(),
        embedder=embedder,
        max_steps=int(profile.get("library.max_steps") or 8),
        max_words=int(profile.get("library.max_words_per_step") or 8),
    )
    steps = [(text, "X") for text in mined.optimized_steps]
    edit = add_edit_from_cluster(
        cluster,
        strategy_id=strategy_id,
        steps=steps,
        applicability=applicability or mined.applicability_draft,
        group_success_rate=mined.group_success_rate,
    )
    edit.reason = (
        f"ADD from gap cluster {cluster.cluster_id}: {len(by_sample)} distinct "
        f"correct trajectories mined by GVM"
    )
    return edit


def with_added(library: Any, edit: CandidateEdit) -> Any:
    from library.strategy import Library, Strategy

    strategy = Strategy.from_dict(edit.source["strategy"])
    strategy.round_index = library.round_index + 1
    strategies = list(library.strategies) + [strategy]
    return Library(
        strategies=strategies,
        max_strategies=library.max_strategies,
        max_steps=library.max_steps,
        max_words=library.max_words,
        prompt_token_budget=library.prompt_token_budget,
        version=library.version + 1,
        round_index=library.round_index + 1,
        digest_version=library.digest_version,
    )


# --------------------------------------------------------------------------- #
# MERGE
# --------------------------------------------------------------------------- #


def merge_pairs(
    library: Any,
    coverage: Mapping[str, set],
    threshold: float = 0.8,
) -> List[Tuple[str, str]]:
    """Pairs whose D_probe coverage sets have Jaccard >= threshold.

    The first-step modality must match as well: two paths that start on different
    evidence are not the same reasoning path with different wording.
    """
    entries = {s.strategy_id: s for s in library.strategies}
    pairs: List[Tuple[str, str]] = []
    keys = sorted(
        key for key in coverage if key not in (GLOBAL_ENTRY_ID, S0_ID)
    )
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1:]:
            if left not in entries or right not in entries:
                continue
            first, second = coverage[left], coverage[right]
            union = first | second
            if not union:
                continue
            jaccard = len(first & second) / len(union)
            if jaccard < threshold:
                continue
            left_modality = entries[left].steps[0].modality if entries[left].steps else "X"
            right_modality = entries[right].steps[0].modality if entries[right].steps else "X"
            if left_modality != right_modality:
                continue
            left_target = getattr(entries[left], "target_type", None)
            right_target = getattr(entries[right], "target_type", None)
            if left_target != right_target:
                continue
            pairs.append((left, right))
    return pairs


def merge_deterministic(
    left: Any,
    right: Any,
    merged_id: str,
    max_steps: int = 8,
    max_words: int = 8,
) -> CandidateEdit:
    """Offline MERGE for tests and dry runs: union the steps, keep the first modality.

    The real operator asks the LLM. This fallback exists so the operator's bookkeeping
    and acceptance path can be tested without a model; a real round must not use it.
    """
    from library.strategy import Library, Step, Strategy

    seen = set()
    steps: List[Step] = []
    for strategy in (left, right):
        for step in strategy.steps:
            key = (step.modality, step.text)
            if key in seen:
                continue
            seen.add(key)
            steps.append(Step(index=len(steps), text=step.text, modality=step.modality))
    if not steps or len(steps) > max_steps:
        raise ValueError(
            f"deterministic merge has {len(steps)} steps, cap is {max_steps}"
        )
    if any(len(step.text.split()) > max_words for step in steps):
        raise ValueError(f"deterministic merge exceeds {max_words} words per step")
    inherited_target = (
        getattr(left, "target_type", None)
        if getattr(left, "target_type", None) == getattr(right, "target_type", None)
        else None
    )
    merged = Strategy(
        strategy_id=merged_id,
        name=f"{left.name} + {right.name}",
        applicability=f"({left.applicability}) OR ({right.applicability})",
        steps=steps,
        signature_d1=left.signature_d1,
        source_operator="merge",
        parent_ids=[left.strategy_id, right.strategy_id],
        group_key=f"{left.group_key}+{right.group_key}",
        target_type=inherited_target,
    )
    return CandidateEdit(
        candidate_id=f"merge_{left.strategy_id}_{right.strategy_id}",
        operator="merge",
        library=Library(strategies=[]),
        reason=f"MERGE {left.strategy_id} + {right.strategy_id}",
        source={"strategy": merged.to_dict(), "parents": [left.strategy_id, right.strategy_id]},
        edit_cost=OPERATOR_COST["merge"],
    )


MERGE_PROMPT = """Merge two analysis strategies into one.

Strategy A:
{left}

Strategy B:
{right}

Both cover the same probe samples and start on the same modality. Write one strategy
that preserves every check that either parent performs and removes only repetitions.

Reply with JSON and nothing else:
{{"name": "<short name>", "applicability": "<one clause>",
  "steps": [{{"text": "<at most 8 words>", "modality": "L|T|M|LT|LM|TM|LTM|X"}}]}}
"""


def parse_merge_reply(text: str, max_steps: int, max_words: int) -> Tuple[str, str, List[Tuple[str, str]]]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("merge reply contains no JSON object")
    payload = json.loads(match.group(0))
    steps = []
    for item in payload.get("steps") or []:
        step_text = str(item.get("text") or "").strip()
        modality = str(item.get("modality") or "X").strip().upper()
        if not step_text:
            raise ValueError("merge reply has an empty step")
        if len(step_text.split()) > max_words:
            raise ValueError(f"merge step exceeds {max_words} words: {step_text!r}")
        if modality not in ("L", "T", "M", "LT", "LM", "TM", "LTM", "X"):
            raise ValueError(f"merge step has unsupported modality {modality!r}")
        steps.append((step_text, modality))
    if not steps or len(steps) > max_steps:
        raise ValueError(f"merge reply has {len(steps)} steps, cap is {max_steps}")
    return (
        str(payload.get("name") or "merged strategy"),
        str(payload.get("applicability") or "").strip(),
        steps,
    )


def merge_with_llm(
    left: Any,
    right: Any,
    merged_id: str,
    executor: Any,
    max_steps: int,
    max_words: int,
) -> CandidateEdit:
    from library.strategy import Library, Step, Strategy

    prompt = MERGE_PROMPT.format(left=left.render(), right=right.render())
    output = executor.generate([prompt])[0]
    name, applicability, steps = parse_merge_reply(output, max_steps, max_words)
    if not applicability:
        raise ValueError("merge reply has an empty applicability")
    inherited_target = (
        getattr(left, "target_type", None)
        if getattr(left, "target_type", None) == getattr(right, "target_type", None)
        else None
    )
    strategy = Strategy(
        strategy_id=merged_id,
        name=name,
        applicability=applicability,
        steps=[
            Step(index=index, text=text, modality=modality)
            for index, (text, modality) in enumerate(steps)
        ],
        signature_d1=left.signature_d1,
        source_operator="merge",
        parent_ids=[left.strategy_id, right.strategy_id],
        group_key=f"{left.group_key}+{right.group_key}",
        target_type=inherited_target,
    )
    return CandidateEdit(
        candidate_id=f"merge_{left.strategy_id}_{right.strategy_id}",
        operator="merge",
        library=Library(strategies=[]),
        reason=f"MERGE {left.strategy_id} + {right.strategy_id}",
        source={"strategy": strategy.to_dict(), "parents": [left.strategy_id, right.strategy_id]},
        edit_cost=OPERATOR_COST["merge"],
    )


def with_merged(library: Any, edit: CandidateEdit) -> Any:
    from library.strategy import Library, Strategy

    parents = set(edit.source["parents"])
    strategies = [s for s in library.strategies if s.strategy_id not in parents]
    strategies.append(Strategy.from_dict(edit.source["strategy"]))
    return Library(
        strategies=strategies,
        max_strategies=library.max_strategies,
        max_steps=library.max_steps,
        max_words=library.max_words,
        prompt_token_budget=library.prompt_token_budget,
        version=library.version + 1,
        round_index=library.round_index + 1,
        digest_version=library.digest_version,
    )


# --------------------------------------------------------------------------- #
# PRUNE
# --------------------------------------------------------------------------- #


def prune_stats(
    library: Any,
    records: Sequence[Any],
    sample_ids: Sequence[str],
    scores: Mapping[Tuple[str, str], float],
    gt: Mapping[str, Tuple[bool, Optional[str]]],
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Coverage fields and leave-one-out deltas on D_probe, no generation."""
    from library.router_fit import cell_table_from_records

    # The frozen heads are the policy; scores alone are only the outcome. Without a
    # router the argmax over the table is used, and the caller can tell from mean_auc.
    probabilities: Dict[str, Dict[str, float]] = {
        sid: {sample_id: 0.0 for sample_id in sample_ids} for sid in library.ids()
    }
    router_path = None
    table = cell_table_from_records(records)
    return _prune_stats_with_probabilities(
        library, table, sample_ids, probabilities, normal_weight
    )


def _prune_stats_with_probabilities(
    library: Any,
    table: Any,
    sample_ids: Sequence[str],
    probabilities: Mapping[str, Mapping[str, float]],
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    from library.diagnostics import compute_coverage_stats

    return compute_coverage_stats(
        library, table, probabilities, sample_ids, normal_weight=normal_weight
    )


def prune_candidates(
    library: Any,
    stats: Mapping[str, Any],
    f1_drop_max: float = 0.005,
) -> List[CandidateEdit]:
    """Entries that may be removed, in the documented order.

    ``exclusive_type_coverage > 0`` protects; otherwise both F1 drops from
    leave-one-out must be below ``f1_drop_max``. ``G`` and ``S0`` are permanent.
    """
    entries = stats.get("entries") or stats.get("coverage", {}).get("entries") or {}
    from library.strategy import Library

    edits: List[CandidateEdit] = []
    for strategy in library.strategies:
        sid = strategy.strategy_id
        if sid in (GLOBAL_ENTRY_ID, S0_ID):
            continue
        row = entries.get(sid) or {}
        if int(row.get("exclusive_type_coverage") or 0) > 0:
            continue
        loo = row.get("loo_quad") or {}
        # loo is (without - baseline); a positive drop means removing the entry helps.
        drop_ad = -float(loo.get("ad_f1") or 0.0)
        drop_ati = -float(loo.get("ati_macro_f1") or 0.0)
        if drop_ad >= f1_drop_max or drop_ati >= f1_drop_max:
            continue
        trimmed = Library(
            strategies=[s for s in library.strategies if s.strategy_id != sid],
            max_strategies=library.max_strategies,
            max_steps=library.max_steps,
            max_words=library.max_words,
            prompt_token_budget=library.prompt_token_budget,
            version=library.version + 1,
            round_index=library.round_index + 1,
            digest_version=library.digest_version,
        )
        edits.append(
            CandidateEdit(
                candidate_id=f"prune_{sid}",
                operator="prune",
                library=trimmed,
                reason=(
                    f"PRUNE {sid}: exclusive=0, loo f1 drops "
                    f"ad={drop_ad:.4f} ati={drop_ati:.4f} < {f1_drop_max}"
                ),
                source={"strategy_id": sid, "loo_drop": {"ad_f1": drop_ad, "ati_macro_f1": drop_ati}},
                edit_cost=OPERATOR_COST["prune"],
            )
        )
    edits.sort(key=lambda edit: (edit.source["loo_drop"]["ad_f1"], edit.candidate_id))
    return edits


# --------------------------------------------------------------------------- #
# candidate proposal
# --------------------------------------------------------------------------- #


def next_strategy_id(library: Any) -> str:
    used = set(library.ids())
    index = 1
    while f"A{index}" in used:
        index += 1
    return f"A{index}"


def propose_edits(
    run_dir: pathlib.Path,
    profile: Any,
    library: Any,
    round_index: int,
    rollouts: Sequence[Rollout] = (),
    executor: Any = None,
    client: Any = None,
    embedder: Any = None,
    allow_merge_llm: bool = False,
    max_candidates: Optional[int] = None,
    enable_p2: bool = False,
    prior_calibration: bool = True,
) -> Tuple[List[CandidateEdit], Dict[str, Any]]:
    """Gather ADD / MERGE / PRUNE (or P2 SPLIT / MUTATE / RESCOPE / CARD) edits.

    Returns ``(edits, report)``. The report records why an operator produced nothing;
    ``no_candidate`` is a valid outcome and is never replaced by a manufactured edit.
    """
    if enable_p2:
        from library.evolve_p2 import propose_p2_edits

        return propose_p2_edits(
            run_dir,
            profile,
            library,
            round_index,
            max_candidates=max_candidates,
            prior_calibration=prior_calibration,
        )
    from library.coverage import load_coverage
    from library.router import Router
    from library.router_fit import load_scores
    from library.strategy import Library
    from library.split import SplitManifest
    from knowledge.eg_lite import load_eg_split

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    graphs = {g.sample_id: g for g in load_eg_split(run_dir / "eg.jsonl", manifest)}
    probe_ids = [e.sample_id for e in manifest.probe_entries() if e.sample_id in graphs]
    scores, _, gt = load_scores(run_dir / "coverage_probe.jsonl", for_fitting=True)
    sample_ids = [sid for sid in probe_ids if any((sid, m) in scores for m in library.ids())]
    records = load_coverage(run_dir / "coverage_probe.jsonl", allow_val=False)
    signatures = {sid: graphs[sid].signature for sid in sample_ids}

    report: Dict[str, Any] = {
        "round": round_index,
        "probe_samples": len(sample_ids),
        "operators": {},
        "capped_by": int(profile.get("evolve.max_candidates_per_round") or 4),
    }
    edits: List[CandidateEdit] = []

    # --- ADD -------------------------------------------------------------
    add_report: Dict[str, Any] = {"candidates": 0, "clusters": [], "reason": ""}
    if not rollouts:
        add_report["reason"] = (
            "no library-mode rollouts on disk; run library.build_sft_targets "
            "--stage blind before proposing ADD"
        )
    else:
        clusters = cluster_gap_candidates(
            signatures,
            sample_ids,
            scores,
            gt,
            rollouts,
            library.ids(),
            k=int(profile.get("evolve.gap_kmeans_k") or 8),
            share_max=float(profile.get("evolve.gap_share_max") or 0.10),
            oracle_max=float(profile.get("evolve.gap_oracle_max") or 0.40),
            min_successes=int(profile.get("evolve.gap_min_success_trajectories") or 5),
        )
        add_report["clusters"] = [cluster.to_dict() for cluster in clusters]
        kept = [cluster for cluster in clusters if cluster.kept]
        if not kept:
            add_report["reason"] = (
                "no cluster satisfies coverage_share < "
                f"{profile.get('evolve.gap_share_max')}, oracle_success_rate < "
                f"{profile.get('evolve.gap_oracle_max')} and >= "
                f"{profile.get('evolve.gap_min_success_trajectories')} correct trajectories"
            )
        elif client is None or embedder is None:
            add_report["reason"] = (
                "gap clusters are ready but GVM mining needs the executor and embedder"
            )
        else:
            for cluster in kept:
                try:
                    edit = mine_add_edit(
                        cluster,
                        profile,
                        client,
                        embedder,
                        strategy_id=next_strategy_id(library),
                    )
                except Exception as exc:  # mining failure is a no_candidate, not a crash
                    add_report.setdefault("failures", []).append(
                        {"cluster": cluster.cluster_id, "error": str(exc)}
                    )
                    continue
                edit.library = with_added(library, edit)
                edits.append(edit)
                add_report["candidates"] += 1
    report["operators"]["add"] = add_report

    # --- MERGE -----------------------------------------------------------
    merge_report: Dict[str, Any] = {"candidates": 0, "pairs": []}
    sets = coverage_sets(records, library.ids(), sample_ids)
    pairs = merge_pairs(
        library, sets, threshold=float(profile.get("evolve.merge_jaccard") or 0.8)
    )
    merge_report["pairs"] = pairs
    for left_id, right_id in pairs:
        left, right = library.get(left_id), library.get(right_id)
        if left is None or right is None:
            continue
        merged_id = f"M{len(edits) + 1}"
        try:
            if allow_merge_llm and executor is not None:
                edit = merge_with_llm(
                    left,
                    right,
                    merged_id,
                    executor,
                    int(profile.get("library.max_steps") or 8),
                    int(profile.get("library.max_words_per_step") or 8),
                )
            else:
                edit = merge_deterministic(
                    left,
                    right,
                    merged_id,
                    int(profile.get("library.max_steps") or 8),
                    int(profile.get("library.max_words_per_step") or 8),
                )
        except Exception as exc:
            merge_report.setdefault("failures", []).append(
                {"pair": [left_id, right_id], "error": str(exc)}
            )
            continue
        edit.library = with_merged(library, edit)
        edits.append(edit)
        merge_report["candidates"] += 1
    if not pairs:
        merge_report["reason"] = (
            f"no pair reaches Jaccard {profile.get('evolve.merge_jaccard')} "
            "with the same first-step modality on D_probe"
        )
    report["operators"]["merge"] = merge_report

    # --- PRUNE -----------------------------------------------------------
    prune_report: Dict[str, Any] = {"candidates": 0}
    router_path = run_dir / "router.json"
    stats: Optional[Dict[str, Any]] = None
    if router_path.exists():
        router = Router.load(router_path)
        probabilities: Dict[str, Dict[str, float]] = {
            sid: {sid2: 0.0 for sid2 in sample_ids} for sid in library.ids()
        }
        for sample_id in sample_ids:
            probs = router.probabilities(signatures[sample_id])
            for sid in library.ids():
                probabilities[sid][sample_id] = probs.get(sid, 0.0)
        from library.metrics import resolve_normal_weight
        from library.router_fit import cell_table_from_records

        stats = _prune_stats_with_probabilities(
            library,
            cell_table_from_records(records),
            sample_ids,
            probabilities,
            resolve_normal_weight(run_dir / "split_manifest.json"),
        )
    if stats is not None:
        candidates = prune_candidates(
            library,
            stats,
            f1_drop_max=float(profile.get("evolve.max_other_drop_abs") or 0.005),
        )
        prune_report["candidates"] = len(candidates)
        prune_report["eligible"] = [edit.source["strategy_id"] for edit in candidates]
        edits.extend(candidates)
    else:
        prune_report["reason"] = "router.json is missing; PRUNE needs the frozen heads"
    if not prune_report.get("eligible"):
        prune_report.setdefault(
            "reason",
            "every entry is protected by exclusive_type_coverage or its leave-one-out "
            "F1 drop is at least the profile tolerance",
        )
    report["operators"]["prune"] = prune_report

    # --- cap -------------------------------------------------------------
    cap = int(
        max_candidates
        if max_candidates is not None
        else (profile.get("evolve.max_candidates_per_round") or 4)
    )
    cap = max(1, cap)
    edits.sort(key=lambda edit: (OPERATOR_COST.get(edit.operator, 3), edit.candidate_id))
    dropped = [edit.candidate_id for edit in edits[cap:]]
    report["dropped_by_cap"] = dropped
    report["proposed"] = [edit.candidate_id for edit in edits[:cap]]
    if not edits:
        report["outcome"] = "no_candidate"
        report["reason"] = (
            "ADD/MERGE/PRUNE each produced nothing on D_probe; recorded as "
            "no_candidate instead of manufacturing an edit"
        )
    return edits[:cap], report


# --------------------------------------------------------------------------- #
# acceptance
# --------------------------------------------------------------------------- #


def accept_evaluations(
    baseline_preds: Sequence[Any],
    evaluations: Sequence[CandidateEvaluation],
    profile: Any,
    min_prob_gain: Optional[float] = None,
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply the corrected predicate, then Pareto-select; never average.

    ``n_candidates`` is the number of candidates actually evaluated on D_val, and the
    corrected threshold is ``1 - (1 - min_prob_gain) / n``. A candidate without paired
    predictions is rejected: a missing probability is not a pass.

    ``normal_weight`` is ``w_test``: the candidate quad, the baseline quad and the paired
    bootstrap all use the primary (deployment-prior) convention. An edit accepted on an
    unweighted D_val is accepted at the wrong false-positive price.
    """
    from library.bootstrap import acceptance_with_correction, paired_bootstrap
    from library.metrics import Candidate, Quad, select_pareto

    if not evaluations:
        return {
            "outcome": "no_candidate",
            "n_candidates": 0,
            "reason": "no candidate was evaluated on D_val",
        }
    n_candidates = len(evaluations)
    base_prob = float(
        min_prob_gain
        if min_prob_gain is not None
        else (profile.get("evolve.min_prob_gain") or 0.8)
    )
    draws = int(profile.get("evolve.bootstrap_samples") or 1000)
    min_f1_gain = float(profile.get("evolve.min_f1_gain_abs") or 0.005)
    max_drop = float(profile.get("evolve.max_other_drop_abs") or 0.005)

    baseline_quad = _quad_of(baseline_preds, normal_weight)
    details: Dict[str, Any] = {}
    accepted: List[Candidate] = []
    for evaluation in evaluations:
        quad = (
            evaluation.quad
            if isinstance(evaluation.quad, Quad)
            else Quad(**evaluation.quad)
        )
        detail: Dict[str, Any] = {
            "candidate_id": evaluation.candidate_id,
            "quad": quad.to_dict()
            if hasattr(quad, "to_dict")
            else dict(quad),
            "basis": evaluation.basis,
        }
        if evaluation.basis != "real":
            detail.update(
                {
                    "accept": False,
                    "reason": "simulated D_val rows cannot accept an edit",
                }
            )
            details[evaluation.candidate_id] = detail
            continue
        try:
            result = paired_bootstrap(
                baseline_preds, evaluation.preds, draws=draws,
                target_neg_pos_ratio=normal_weight,
            )
        except ValueError as exc:
            detail.update({"accept": False, "reason": f"bootstrap failed: {exc}"})
            details[evaluation.candidate_id] = detail
            continue
        # The quad in eval.json must be the quad of the predictions it points to.
        observed = _quad_of(evaluation.preds, normal_weight)
        mismatch = [
            key for key in QUAD_KEYS
            if abs(getattr(observed, key) - getattr(quad, key)) > 1e-6
        ]
        if mismatch:
            detail.update(
                {
                    "accept": False,
                    "reason": (
                        "eval.json quad does not match its predictions on "
                        + ", ".join(mismatch)
                    ),
                }
            )
            details[evaluation.candidate_id] = detail
            continue
        verdict = acceptance_with_correction(
            quad,
            baseline_quad,
            result,
            min_f1_gain,
            max_drop,
            base_prob,
            n_candidates,
        )
        detail.update(verdict)
        detail["bootstrap"] = result.to_dict()
        details[evaluation.candidate_id] = detail
        if verdict.get("accept"):
            accepted.append(
                Candidate(
                    candidate_id=evaluation.candidate_id,
                    quad=quad,
                    route_auc=evaluation.route_auc,
                    edit_cost=OPERATOR_COST.get(
                        evaluation.candidate_id.split("_", 1)[0], 3
                    ),
                    operator=evaluation.candidate_id.split("_", 1)[0],
                )
            )

    threshold = 1.0 - (1.0 - base_prob) / max(n_candidates, 1)
    if not accepted:
        return {
            "outcome": "rejected",
            "n_candidates": n_candidates,
            "corrected_min_prob_gain": round(threshold, 4),
            "reason": "no candidate cleared the acceptance predicate",
            "candidates": details,
        }
    chosen, pareto = select_pareto(accepted)
    if chosen is None:
        return {
            "outcome": "rejected",
            "n_candidates": n_candidates,
            "corrected_min_prob_gain": round(threshold, 4),
            "reason": f"Pareto selection refused: {pareto.get('reason')}",
            "pareto": pareto,
            "candidates": details,
        }
    return {
        "outcome": "accepted",
        "n_candidates": n_candidates,
        "corrected_min_prob_gain": round(threshold, 4),
        "chosen": chosen.candidate_id,
        "pareto": pareto,
        "candidates": details,
    }


def _quad_of(preds: Sequence[Any], normal_weight: Optional[float] = None) -> Any:
    from library.metrics import compute, effective_normal_weight

    if normal_weight is None:
        return compute(preds)
    return compute(
        preds,
        weighted=True,
        normal_weight=effective_normal_weight(preds, normal_weight),
    )


# --------------------------------------------------------------------------- #
# round state and driver
# --------------------------------------------------------------------------- #


@dataclass
class RoundState:
    round_index: int = 0
    current_library: str = ""
    current_checkpoint: str = ""
    accepted_rounds: List[int] = field(default_factory=list)
    rejected_round_indexes: List[int] = field(default_factory=list)
    no_accept_streak: int = 0
    no_candidate_streak: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)
    s4_trend: List[Dict[str, Any]] = field(default_factory=list)
    b0_quad: Optional[Dict[str, float]] = None
    layer_quads: Dict[str, Dict[str, float]] = field(default_factory=dict)
    stopped: bool = False
    stop_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RoundState":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


def state_path(run_dir: pathlib.Path) -> pathlib.Path:
    return run_dir / "rounds" / "state.json"


def load_state(run_dir: pathlib.Path) -> RoundState:
    path = state_path(run_dir)
    if path.exists():
        return RoundState.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return RoundState()


def save_state(run_dir: pathlib.Path, state: RoundState) -> None:
    path = state_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(state.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def stop_reason(
    state: RoundState,
    profile: Any,
    has_candidates: bool,
    accepted: bool,
) -> Optional[str]:
    """The three stop conditions, mutually exclusive in the order they are checked."""
    max_rounds = int(profile.get("outer.max_rounds") or 2)
    patience = int(profile.get("outer.no_accept_patience") or 2)
    if state.round_index >= max_rounds:
        return f"max_rounds={max_rounds}"
    if not has_candidates:
        if state.no_candidate_streak >= 2:
            return "no_candidate for two consecutive rounds: the library is saturated"
        return None
    if not accepted and state.no_accept_streak >= patience:
        return f"no candidate passed the predicate for {patience} consecutive rounds"
    if len(state.s4_trend) >= 2:
        last, previous = state.s4_trend[-1], state.s4_trend[-2]
        blind_better = last.get("blind_pass_rate_at_1", 0.0) > previous.get(
            "blind_pass_rate_at_1", 0.0
        )
        fallback_better = last.get("gt_fallback_rate", 1.0) < previous.get(
            "gt_fallback_rate", 1.0
        )
        if not blind_better and not fallback_better:
            return (
                "S4 trend did not improve for two consecutive rounds "
                "(blind_pass_rate@1 flat or falling and gt_fallback_rate not falling)"
            )
    return None


def _read_json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _append_evolve_log(run_dir: pathlib.Path, entry: Mapping[str, Any]) -> None:
    path = run_dir / "evolve_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _latest_library(run_dir: pathlib.Path) -> pathlib.Path:
    candidates = sorted(
        run_dir.glob("library_it*.json"),
        key=lambda path: int(re.sub(r"\D", "", path.stem) or 0),
    )
    if not candidates:
        candidates = sorted(run_dir.glob("library*.json"))
    if not candidates:
        raise SystemExit(
            f"[evolve] no library artifact under {run_dir}\n"
            f"fix: python -m library.build_initial_library --run-dir {run_dir}"
        )
    return candidates[-1]


def gate_a_passed(run_dir: pathlib.Path) -> bool:
    from library.gate_cascade import gate_ok

    if gate_ok(run_dir):
        return True
    p1_verdict = _read_json(run_dir / "p1_gate_verdict.json", {}) or {}
    return bool(p1_verdict.get("p1_gate_pass"))


def require_gate_a(run_dir: pathlib.Path, allow: bool = False) -> None:
    if allow or gate_a_passed(run_dir):
        return
    raise SystemExit(
        "[evolve] neither Gate A nor Gate A-cascade passed; the outer loop is not "
        "allowed to start.\n"
        "[evolve] fix: finish the Gate A branch first, or re-run\n"
        "[evolve]   python -m library.gate_a --run-dir "
        f"{run_dir}\n"
        "[evolve] This module refuses to manufacture a training round behind a failed gate."
    )


def write_candidates(
    run_dir: pathlib.Path,
    round_index: int,
    library: Any,
    edits: Sequence[CandidateEdit],
    report: Mapping[str, Any],
) -> pathlib.Path:
    round_dir = run_dir / "rounds" / f"r{round_index}"
    candidates_dir = round_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for edit in edits:
        target = candidates_dir / edit.candidate_id
        target.mkdir(parents=True, exist_ok=True)
        edit.library.save(target / "library.json")
        rows.append(edit.to_dict())
    payload = dict(report)
    payload["candidates"] = rows
    (round_dir / "candidates.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[evolve] round {round_index}: {len(edits)} candidates "
        f"({', '.join(edit.candidate_id for edit in edits) or 'none'})"
    )
    return round_dir


def load_evaluation(
    candidate_dir: pathlib.Path,
    baseline_path: pathlib.Path,
) -> Optional[CandidateEvaluation]:
    """Read one candidate's D_val evaluation written by the round procedure.

    The file must contain ``quad`` and either ``preds`` (a path) or ``preds_file``.
    A missing file means the candidate was not evaluated and cannot be accepted.
    """
    from library.metrics import load_preds

    payload = _read_json(candidate_dir / "eval.json")
    if not payload:
        return None
    quad = payload.get("quad")
    if not quad or set(quad) != {"ad_f1", "ad_acc", "ati_acc", "ati_macro_f1"}:
        raise SystemExit(
            f"[evolve] {candidate_dir / 'eval.json'} needs the four metric keys, "
            f"got {sorted(quad or {})}"
        )
    preds_path = payload.get("preds") or payload.get("preds_file")
    if not preds_path:
        raise SystemExit(
            f"[evolve] {candidate_dir / 'eval.json'} needs `preds` (a preds.jsonl path)"
        )
    path = pathlib.Path(preds_path)
    if not path.is_absolute():
        path = candidate_dir / path
    if not path.exists():
        raise SystemExit(f"[evolve] missing predictions {path}")
    preds = load_preds(path)
    baseline = load_preds(baseline_path) if baseline_path.exists() else []
    if baseline and {p.sample_id for p in preds} != {p.sample_id for p in baseline}:
        raise SystemExit(
            "[evolve] candidate and baseline predictions cover different sample sets; "
            "the acceptance comparison must be paired"
        )
    sft_stats = _read_json(candidate_dir / "sft_stats.json", {}) or {}
    return CandidateEvaluation(
        candidate_id=candidate_dir.name,
        quad={key: float(value) for key, value in quad.items()},
        preds=preds,
        route_auc=payload.get("route_auc"),
        basis=str(payload.get("basis") or "real"),
        checkpoint=str(payload.get("checkpoint") or ""),
        prompt_tokens_mean=float(payload.get("prompt_tokens_mean") or 0.0),
        prompt_tokens_p99=float(payload.get("prompt_tokens_p99") or 0.0),
        sft_stats=sft_stats,
    )


def select_round(
    run_dir: pathlib.Path,
    profile: Any,
    state: RoundState,
    baseline_path: pathlib.Path,
) -> Dict[str, Any]:
    """Read every candidate evaluation, decide, and update the state/log."""
    round_index = state.round_index + 1
    round_dir = run_dir / "rounds" / f"r{round_index}"
    existing = _read_json(round_dir / "decision.json")
    if existing and state.round_index >= round_index:
        print(f"[evolve] round {round_index} already decided; skipping")
        return existing
    candidates_payload = _read_json(round_dir / "candidates.json", {}) or {}
    candidate_rows = candidates_payload.get("candidates") or []
    evaluations = []
    for row in candidate_rows:
        candidate_dir = round_dir / "candidates" / row["candidate_id"]
        evaluation = load_evaluation(candidate_dir, baseline_path)
        if evaluation is not None:
            evaluations.append(evaluation)

    if not evaluations:
        outcome = {
            "outcome": "rejected" if candidate_rows else "no_candidate",
            "n_candidates": 0,
            "reason": (
                "candidates were proposed but no eval.json was written; "
                "a missing evaluation is a rejection, not a pass"
                if candidate_rows
                else candidates_payload.get("reason")
                or "no candidate was proposed for this round"
            ),
            "candidates": {},
        }
    elif not baseline_path.exists():
        outcome = {
            "outcome": "rejected",
            "n_candidates": len(evaluations),
            "reason": (
                f"baseline D_val predictions are missing at {baseline_path}; "
                "a paired acceptance comparison is impossible"
            ),
            "candidates": {},
        }
    else:
        from library.metrics import load_preds, resolve_normal_weight

        outcome = accept_evaluations(
            load_preds(baseline_path),
            evaluations,
            profile,
            normal_weight=resolve_normal_weight(run_dir / "split_manifest.json"),
        )
    outcome["round"] = round_index
    outcome["baseline_preds"] = str(baseline_path)

    accepted = outcome.get("outcome") == "accepted"
    chosen_id = outcome.get("chosen")
    if accepted and chosen_id:
        chosen_dir = round_dir / "candidates" / chosen_id
        chosen_library = chosen_dir / f"library_it{round_index}.json"
        if not chosen_library.exists():
            chosen_library = chosen_dir / "library.json"
        from library.strategy import Library

        library = Library.load(chosen_library)
        target = run_dir / f"library_it{state.round_index + 1}.json"
        library.save(target)
        outcome["accepted_library"] = str(target)
        outcome["library_hash"] = library.hash()
        # The accepted library has its own frozen router and coverage table. Keep the
        # final artifacts separate from the Gate A snapshot, so the report can show both.
        for source_name, target_name in (
            ("router.json", "final_router.json"),
            ("router_summary.json", "final_router_summary.json"),
            ("coverage_probe_summary.json", "final_coverage_probe_summary.json"),
            ("coverage_val_summary.json", "final_coverage_val_summary.json"),
        ):
            source = chosen_dir / source_name
            if source.exists():
                shutil.copyfile(source, run_dir / target_name)
        evaluation = next(e for e in evaluations if e.candidate_id == chosen_id)
        outcome["checkpoint"] = evaluation.checkpoint
        state.current_library = str(target)
        state.current_checkpoint = evaluation.checkpoint
        state.accepted_rounds.append(round_index)
        state.no_accept_streak = 0
        # Track D4 layer quads whenever an accepted library advances depth or P2 is active.
        if baseline_path.exists() and not state.b0_quad:
            from library.metrics import load_preds, resolve_normal_weight

            b0_q = _quad_of(
                load_preds(baseline_path),
                normal_weight=resolve_normal_weight(run_dir / "split_manifest.json"),
            )
            state.b0_quad = b0_q.to_dict()
            state.layer_quads.setdefault("1", b0_q.to_dict())
        max_layer = max((int(getattr(s, "layer", 1) or 1) for s in library.strategies), default=1)
        eval_quad = evaluation.quad.to_dict() if hasattr(evaluation.quad, "to_dict") else dict(evaluation.quad)
        state.layer_quads[str(max_layer)] = eval_quad
        if state.b0_quad and len(state.layer_quads) >= 2:
            from library.evolve_p2 import layer_decision
            from library.metrics import Quad

            d4 = layer_decision(
                {int(k): Quad(**v) for k, v in state.layer_quads.items()},
                Quad(**state.b0_quad),
                profile,
            )
            outcome["d4_layer_decision"] = d4.to_dict()
            if d4.decision in ("stop", "rollback"):
                state.stopped = True
                state.stop_reason = f"D4 layer control: {d4.decision} ({d4.reason})"
        meta_path = run_dir / "run_meta.json"
        meta = _read_json(meta_path, {}) or {}
        meta.update(
            {
                "final_checkpoint": evaluation.checkpoint,
                "library_hash": library.hash(),
                "accepted_round": round_index,
                "accepted_library": str(target),
            }
        )
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        state.rejected_round_indexes.append(round_index)
        state.no_accept_streak += 1
        outcome["rollback_to"] = state.current_library
    # The S4 trend is a property of the round's targets, accepted or not. Use the chosen
    # candidate when there is one, otherwise the first evaluated candidate (deterministic).
    trend_source = None
    if evaluations:
        trend_source = evaluations[0].sft_stats
        if accepted and chosen_id:
            trend_source = next(
                (e.sft_stats for e in evaluations if e.candidate_id == chosen_id),
                trend_source,
            )
    if trend_source:
        blind = trend_source.get("blind_pass_rate_at_1")
        fallback = trend_source.get("gt_fallback_rate")
        state.s4_trend.append(
            {
                "round": round_index,
                "blind_pass_rate_at_1": 0.0 if blind is None else blind,
                "gt_fallback_rate": 1.0 if fallback is None else fallback,
            }
        )
    if outcome.get("outcome") == "no_candidate":
        state.no_candidate_streak += 1
    else:
        state.no_candidate_streak = 0

    # The round directory is what the report reads; promote the evaluated candidate's
    # D_val metrics and S4 stats there (accepted or not, the round's evidence is kept).
    evidence_dir = None
    if chosen_id:
        evidence_dir = round_dir / "candidates" / chosen_id
    elif evaluations:
        evidence_dir = round_dir / "candidates" / evaluations[0].candidate_id
    if evidence_dir is not None:
        for name in (
            "metrics_val_self.json",
            "metrics_val_forced.json",
            "preds_val_self.jsonl",
            "preds_val_forced.jsonl",
            "sft_stats.json",
            "sft_train.jsonl",
            "sft_decisions.jsonl",
        ):
            source = evidence_dir / name
            if source.exists():
                shutil.copyfile(source, round_dir / name)

    state.round_index = round_index
    (round_dir / "decision.json").write_text(
        json.dumps(outcome, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log_entry = {
        "round": round_index,
        "outcome": outcome.get("outcome"),
        "operator": (chosen_id or "").split("_", 1)[0],
        "candidate": chosen_id,
        "n_candidates": outcome.get("n_candidates"),
        "corrected_min_prob_gain": outcome.get("corrected_min_prob_gain"),
        "reason": outcome.get("reason") or outcome.get("pareto", {}).get("reason", ""),
        "library_hash": outcome.get("library_hash") or _current_hash(run_dir, state),
        "checkpoint": state.current_checkpoint,
    }
    _append_evolve_log(run_dir, log_entry)
    state.history.append(log_entry)
    reason = stop_reason(
        state,
        profile,
        has_candidates=bool(candidate_rows),
        accepted=accepted,
    )
    if reason:
        state.stopped = True
        state.stop_reason = reason
        _append_evolve_log(
            run_dir,
            {"round": round_index, "outcome": "stopped", "reason": reason},
        )
        print(f"[evolve] stop: {reason}")
    save_state(run_dir, state)
    print(f"[evolve] round {round_index}: {outcome.get('outcome')} "
          f"({outcome.get('reason') or outcome.get('chosen') or ''})")
    return outcome


def _current_hash(run_dir: pathlib.Path, state: RoundState) -> str:
    path = pathlib.Path(state.current_library) if state.current_library else None
    if path is None or not path.exists():
        return ""
    from library.strategy import Library

    return Library.load(path).hash()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def run(args: argparse.Namespace) -> int:
    from library.profile import load_profile
    from library.strategy import Library

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    require_gate_a(run_dir, allow=args.allow_failed_gate)
    library = Library.load(pathlib.Path(args.library) if args.library else _latest_library(run_dir))
    state = load_state(run_dir)
    if not state.current_library:
        state.current_library = str(
            pathlib.Path(args.library) if args.library else _latest_library(run_dir)
        )

    if args.stage == "audit":
        write_rule_audit(run_dir, library, state.round_index)
        return 0

    if args.stage == "evaluate":
        return run_evaluate(args)

    round_dir = run_dir / "rounds" / f"r{state.round_index + 1}"
    if args.stage in ("propose", "run"):
        rollouts = [
            Rollout.from_dict(row)
            for row in _read_jsonl(pathlib.Path(args.rollouts))
        ] if args.rollouts else []
        executor = None
        client = None
        embedder = None
        if args.allow_merge_llm or (args.stage == "run" and not profile.is_cpu):
            from library.cli import make_executor

            executor = make_executor(profile, temperature=0.7, max_tokens=4096)
            client = executor.client
            if rollouts:
                from library.gvm import RationaleEmbedder

                embedder = RationaleEmbedder("LLMs/Qwen3-Embedding-8B")
        try:
            edits, report = propose_edits(
                run_dir,
                profile,
                library,
                state.round_index + 1,
                rollouts=rollouts,
                executor=executor,
                client=client,
                embedder=embedder,
                allow_merge_llm=args.allow_merge_llm,
                max_candidates=getattr(args, "max_candidates", None),
                enable_p2=bool(getattr(args, "p2", False)),
                prior_calibration=not bool(getattr(args, "no_prior_calibration", False)),
            )
        finally:
            if embedder is not None:
                embedder.close()
            if executor is not None:
                executor.close()
        write_candidates(run_dir, state.round_index + 1, library, edits, report)
        if args.stage == "propose":
            return 0
        if not edits:
            state.round_index += 1
            state.no_candidate_streak += 1
            _append_evolve_log(
                run_dir,
                {
                    "round": state.round_index,
                    "outcome": "no_candidate",
                    "reason": report.get("reason", ""),
                },
            )
            reason = stop_reason(
                state, profile, has_candidates=False, accepted=False
            )
            if reason:
                state.stopped = True
                state.stop_reason = reason
                _append_evolve_log(
                    run_dir,
                    {"round": state.round_index, "outcome": "stopped", "reason": reason},
                )
                print(f"[evolve] stop: {reason}")
            save_state(run_dir, state)
            return 0
        if args.stage == "run" and args.model_path:
            if not any(
                (round_dir / "candidates" / row["candidate_id"] / "eval.json").exists()
                for row in _read_json(round_dir / "candidates.json", {}).get("candidates", [])
            ):
                run_evaluate(args)

    if args.stage in ("select", "run"):
        round_index = state.round_index + 1
        round_dir = run_dir / "rounds" / f"r{round_index}"
        if args.eval_command:
            _run_eval_command(args.eval_command, run_dir, round_dir, profile)
        baseline = pathlib.Path(
            args.baseline_preds
            or (run_dir / "preds_val_self.jsonl")
        )
        select_round(run_dir, profile, state, baseline)
        return 0

    raise SystemExit(f"[evolve] unknown stage {args.stage!r}")


def _run_eval_command(
    template: str,
    run_dir: pathlib.Path,
    round_dir: pathlib.Path,
    profile: Any,
) -> None:
    """Run the documented round procedure once per candidate.

    The command is a shell template with ``{run_dir}``, ``{round_dir}``,
    ``{candidate_dir}`` and ``{library}`` substituted. It must write
    ``{candidate_dir}/eval.json`` and the predictions it points to. Keeping this
    external is deliberate: the procedure includes S4/S5 training and a D_val
    evaluation, which are separate entry points with their own skip switches.
    """
    payload = _read_json(round_dir / "candidates.json", {}) or {}
    for row in payload.get("candidates") or []:
        candidate_dir = round_dir / "candidates" / row["candidate_id"]
        library = candidate_dir / "library.json"
        command = (
            template.replace("{run_dir}", str(run_dir))
            .replace("{round_dir}", str(round_dir))
            .replace("{candidate_dir}", str(candidate_dir))
            .replace("{library}", str(library))
            .replace("{profile}", profile.name)
        )
        print(f"[evolve] eval {row['candidate_id']}: {command}")
        completed = subprocess.run(command, shell=True)
        if completed.returncode != 0:
            raise SystemExit(
                f"[evolve] round procedure failed for {row['candidate_id']} "
                f"(exit {completed.returncode})"
            )
        if not (candidate_dir / "eval.json").exists():
            raise SystemExit(
                f"[evolve] round procedure wrote no {candidate_dir / 'eval.json'}\n"
                "[evolve] expected keys: quad, preds, checkpoint, route_auc, basis"
            )


# --------------------------------------------------------------------------- #
# the real round procedure (coverage -> router -> S4 -> S5 -> D_val)
# --------------------------------------------------------------------------- #


SHARED_INPUTS = (
    "split_manifest.json",
    "eg.jsonl",
    "typed_rollouts.jsonl",
    "optimized_pattern.json",
    "knowledge_rules.json",
    "metric_norm_stats.json",
)


def _link_shared(run_dir: pathlib.Path, target_dir: pathlib.Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in SHARED_INPUTS:
        source = run_dir / name
        target = target_dir / name
        if source.exists() and not target.exists():
            os.symlink(source.resolve(), target)


def _run(command: List[str], env: Optional[Mapping[str, str]] = None) -> None:
    print("[evolve] " + " ".join(command))
    completed = subprocess.run(command, env=dict(env) if env else None)
    if completed.returncode != 0:
        raise SystemExit(
            f"[evolve] command exited {completed.returncode}: {' '.join(command)}"
        )


def _swift_shell(command: str, profile: Any) -> List[str]:
    conda_sh = os.environ.get("CONDA_SH", "/root/miniconda3/etc/profile.d/conda.sh")
    swift_env = os.environ.get("SWIFT_ENV", "/root/autodl-tmp/conda/swift")
    return [
        "bash",
        "-lc",
        f"source '{conda_sh}' && conda activate '{swift_env}' && "
        f"cd '{REPO_ROOT}' && {command}",
    ]


def _latest_checkpoint(root: pathlib.Path) -> Optional[pathlib.Path]:
    candidates = sorted(
        root.glob("checkpoint-*"),
        key=lambda path: int(re.sub(r"\D", "", path.name) or 0),
    )
    candidates = [path for path in candidates if path.is_dir() and not path.name.endswith("-merged")]
    return candidates[-1] if candidates else None


def prepare_candidate(
    run_dir: pathlib.Path,
    round_dir: pathlib.Path,
    candidate_id: str,
    round_index: int,
) -> pathlib.Path:
    """Give one candidate its own run directory with the shared inputs linked in."""
    candidate_dir = round_dir / "candidates" / candidate_id
    _link_shared(run_dir, candidate_dir)
    source_library = candidate_dir / "library.json"
    if not source_library.exists():
        raise SystemExit(f"[evolve] missing {source_library}")
    target_library = candidate_dir / f"library_it{round_index}.json"
    # A resumed evaluation must keep the diagnostics fields written into the target on
    # the previous attempt; only a newer candidate library replaces it.
    if (
        not target_library.exists()
        or source_library.stat().st_mtime > target_library.stat().st_mtime
    ):
        shutil.copyfile(source_library, target_library)
    return candidate_dir


def evaluate_candidate(
    run_dir: pathlib.Path,
    round_dir: pathlib.Path,
    candidate_id: str,
    round_index: int,
    profile: Any,
    model_path: str,
    exp_prefix: str,
    skip_coverage: bool = False,
    skip_sft: bool = False,
    limit: int = 0,
    prior_calibration: bool = False,
    offline_cache: bool = False,
) -> Dict[str, Any]:
    """Run the documented round procedure for one candidate and write ``eval.json``.

    Coverage and the router are re-fitted on D_probe with the *current* executor
    (``model_path``); S4 then uses that executor; S5 trains from the base model; the
    acceptance comparison is on D_val only.
    """
    candidate_dir = prepare_candidate(run_dir, round_dir, candidate_id, round_index)
    library = candidate_dir / f"library_it{round_index}.json"
    python = sys.executable

    if not skip_coverage or not (candidate_dir / "coverage_probe.jsonl").exists():
        _run(
            [
                python, "-m", "library.coverage_runner",
                "--stage", "cover", "--split", "probe",
                "--run-dir", str(candidate_dir),
                "--library", str(library),
                "--model-path", model_path,
            ]
            + (["--limit", str(limit)] if limit else [])
        )
        _run(
            [
                python, "-m", "library.coverage_runner",
                "--stage", "cover", "--split", "val",
                "--run-dir", str(candidate_dir),
                "--library", str(library),
                "--model-path", model_path,
            ]
            + (["--limit", str(limit)] if limit else [])
        )
    if not (candidate_dir / "router.json").exists():
        route_target = str(profile.get("route.route_target") or "hypothesis")
        router_cmd = [
            python, "-m", "library.router_fit",
            "--run-dir", str(candidate_dir),
            "--library", str(library),
            "--route-target", route_target,
        ]
        if route_target == "hypothesis":
            router_cmd.append("--crossfit")
        if str(profile.get("eg.digest_version") or "") == "digest-p1" or (
            candidate_dir / "knowledge_rules.json"
        ).exists():
            router_cmd.extend(["--include-p1", "--no-guard"])
        if prior_calibration or bool(profile.get("route.prior_calibration")):
            router_cmd.append("--prior-calibration")
        _run(router_cmd)
    # Fill coverage_share / per_type / exclusive / loo_quad on the candidate library,
    # so an accepted edit keeps the schema fields the next PRUNE needs.
    if (
        (candidate_dir / "coverage_probe.jsonl").exists()
        and not (candidate_dir / "library_diagnostics_probe.json").exists()
    ):
        _run(
            [
                python, "-m", "library.diagnostics",
                "--run-dir", str(candidate_dir),
                "--library", str(library),
                "--split", "probe",
            ]
        )

    if not skip_sft:
        if offline_cache:
            for cache_name in ("blind_rollouts.jsonl", "gt_rollouts.jsonl"):
                src = run_dir / cache_name
                dst = candidate_dir / cache_name
                if src.exists() and not dst.exists():
                    shutil.copyfile(src, dst)
        else:
            _run(
                [
                    python, "-m", "library.build_sft_targets",
                    "--stage", "rollouts",
                    "--run-dir", str(candidate_dir),
                    "--library", str(library),
                    "--model-path", model_path,
                ]
                + (["--limit", str(limit)] if limit else [])
            )
            _run(
                [
                    python, "-m", "library.build_sft_targets",
                    "--stage", "blind",
                    "--run-dir", str(candidate_dir),
                    "--library", str(library),
                    "--model-path", model_path,
                ]
                + (["--limit", str(limit)] if limit else [])
            )
        _run(
            [
                python, "-m", "library.build_sft_targets",
                "--stage", "targets",
                "--run-dir", str(candidate_dir),
                "--library", str(library),
                "--model-path", model_path,
            ]
            + (["--offline-cache"] if offline_cache else [])
            + (["--limit", str(limit)] if limit else [])
        )
        sft_name = f"aiops2022_ad_ati_lib_{profile.name}_r{round_index}_{candidate_id}"
        environment = dict(os.environ)
        environment.update(
            {
                "MODE": "lib",
                "TRAIN_DATA": str(candidate_dir / "sft_train.jsonl"),
                "TEXT_DATA": str(candidate_dir / "sft_train_messages_text.jsonl"),
                "SFT_NAME": sft_name,
                "NUM_TRAIN_EPOCHS": str(profile.get("sft.epochs") or 3),
                "PER_DEVICE_BS": str(profile.get("sft.per_device_bs") or 1),
                "GRAD_ACCUM": str(profile.get("sft.grad_accum") or 8),
                "MAX_LENGTH": str(profile.get("sft.max_length") or 32768),
                "NPROC_PER_NODE": str(profile.gpu_count or 1),
            }
        )
        if os.environ.get("DRY_RUN") == "1":
            environment["MAX_STEPS"] = "5"
            environment["SAVE_STEPS"] = "5"
        _run(
            _swift_shell(
                f"bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh pos1_neg6 '{sft_name}'",
                profile,
            ),
            env=environment,
        )
        adapter_root = pathlib.Path("checkpoints") / "Qwen3.5-9B-swift" / sft_name
        checkpoint = _latest_checkpoint(adapter_root)
        if checkpoint is None:
            raise SystemExit(
                f"[evolve] no checkpoint under {adapter_root}\n"
                f"[evolve] fix: run the SFT stage and check its log"
            )
        merged = checkpoint.parent / f"{checkpoint.name}-merged"
        if not merged.exists():
            _run(
                _swift_shell(
                    "swift export --use-hf true --adapters "
                    f"'{checkpoint}' --merge_lora true",
                    profile,
                )
            )
        if not merged.exists():
            raise SystemExit(
                f"[evolve] merge produced no {merged}\n"
                "[evolve] fix: rebuild it with swift export --merge_lora true"
            )
    else:
        adapter_root = pathlib.Path("checkpoints") / "Qwen3.5-9B-swift" / (
            f"aiops2022_ad_ati_lib_{profile.name}_r{round_index}_{candidate_id}"
        )
        checkpoint = _latest_checkpoint(adapter_root)
        if checkpoint is None:
            raise SystemExit("[evolve] --skip-sft but no checkpoint exists")
        merged = checkpoint.parent / f"{checkpoint.name}-merged"

    _run(
        [
            python, "-m", "library.eval_final",
            "--split", "val", "--mode", "both",
            "--run-dir", str(candidate_dir),
            "--model", str(merged),
            "--exp-prefix", f"{exp_prefix}_{candidate_id}",
        ]
        + (["--limit", str(limit)] if limit else [])
    )
    metrics = _read_json(candidate_dir / "metrics_val_self.json", {}) or {}
    if not metrics.get("primary"):
        raise SystemExit(f"[evolve] {candidate_dir / 'metrics_val_self.json'} is missing")
    router_summary = _read_json(candidate_dir / "router_summary.json", {}) or {}
    # Hypothesis routing reports one OOF AUC per entry and None for an entry without a
    # head; the mean is over the entries that have one.
    aucs = [value for value in (router_summary.get("oof_auc") or {}).values() if value is not None]
    sft_stats = _read_json(candidate_dir / "sft_stats.json", {}) or {}
    payload = {
        "candidate_id": candidate_id,
        "quad": metrics["primary"],
        "preds": "preds_val_self.jsonl",
        "checkpoint": str(merged),
        "route_auc": sum(aucs) / len(aucs) if aucs else None,
        "basis": "real",
        "prompt_tokens_mean": metrics.get("prompt_tokens_mean_estimate"),
        "prompt_tokens_p99": metrics.get("prompt_tokens_p99_estimate"),
        "sft_stats": {
            "blind_pass_rate_at_1": sft_stats.get("blind_pass_rate_at_1"),
            "gt_fallback_rate": sft_stats.get("gt_fallback_rate"),
        },
    }
    (candidate_dir / "eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[evolve] {candidate_id}: " + " ".join(
        f"{key}={metrics['primary'][key] * 100:.2f}pp" for key in metrics["primary"]
    ))
    return payload


def run_evaluate(args: argparse.Namespace) -> int:
    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    require_gate_a(run_dir)
    state = load_state(run_dir)
    round_index = state.round_index + 1
    round_dir = run_dir / "rounds" / f"r{round_index}"
    payload = _read_json(round_dir / "candidates.json", {}) or {}
    rows = payload.get("candidates") or []
    if not rows:
        print("[evolve] no candidates to evaluate; recorded as no_candidate")
        return 0
    model_path = args.model_path or _current_model(run_dir, profile)
    exp_prefix = args.exp_prefix or f"lib_{profile.name}_r{round_index}"
    for row in rows:
        evaluate_candidate(
            run_dir,
            round_dir,
            row["candidate_id"],
            round_index,
            profile,
            model_path,
            exp_prefix,
            skip_coverage=args.skip_coverage,
            skip_sft=args.skip_sft,
            limit=getattr(args, "limit", 0),
            prior_calibration=bool(getattr(args, "prior_calibration", False)),
            offline_cache=bool(getattr(args, "offline_cache", False)),
        )
    return 0


def _current_model(run_dir: pathlib.Path, profile: Any) -> str:
    meta = _read_json(run_dir / "run_meta.json", {}) or {}
    for key in ("final_checkpoint", "accepted_checkpoint", "checkpoint"):
        if meta.get(key):
            return str(meta[key])
    return str(profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B")


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #


def selftest() -> int:
    """Operators, audit classification, corrected acceptance and tie refusal."""
    # --- MERGE criterion: Jaccard 0.9 with the same first modality ---
    from library.strategy import Library, Step, Strategy, make_global_entry

    left = Strategy(
        "S1", "left", "a", [Step(0, "read metrics", "M")], signature_d1="M"
    )
    right = Strategy(
        "S2", "right", "b", [Step(0, "read metrics", "M"), Step(1, "read logs", "L")],
        signature_d1="M",
    )
    other = Strategy("S3", "other", "c", [Step(0, "read traces", "T")], signature_d1="T")
    library = Library(strategies=[make_global_entry(["a", "b"]), left, right, other])
    sets = {
        "G": {"x"},
        "S1": {"a", "b", "c", "d", "e", "f", "g", "h", "i"},
        "S2": {"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"},
        "S3": {"z"},
    }
    pairs = merge_pairs(library, sets, 0.8)
    assert pairs == [("S1", "S2")], pairs
    merged = merge_deterministic(left, right, "M1")
    assert len(merged.source["strategy"]["steps"]) == 2

    # --- PRUNE: exclusive coverage protects, otherwise loo decides ---
    stats = {
        "entries": {
            "G": {"exclusive_type_coverage": 1, "loo_quad": {"ad_f1": -0.1, "ati_macro_f1": -0.1}},
            "S1": {"exclusive_type_coverage": 0, "loo_quad": {"ad_f1": -0.001, "ati_macro_f1": -0.001}},
            "S2": {"exclusive_type_coverage": 0, "loo_quad": {"ad_f1": -0.05, "ati_macro_f1": -0.05}},
            "S3": {"exclusive_type_coverage": 0, "loo_quad": {"ad_f1": 0.01, "ati_macro_f1": 0.01}},
        }
    }
    prunes = prune_candidates(library, stats, 0.005)
    assert [edit.source["strategy_id"] for edit in prunes] == ["S3", "S1"], prunes

    # --- gap clustering: low coverage plus successes is kept ---
    signatures = {
        f"s{index}": [float(index % 2), float(index // 10)] for index in range(40)
    }
    sample_ids = sorted(signatures)
    scores = {}
    gt = {}
    for index, sample_id in enumerate(sample_ids):
        gt[sample_id] = (index < 20, "CPU" if index < 20 else None)
        for strategy_id in ("G", "S1"):
            # The coverage table is low everywhere; the successes come from rollouts,
            # which is exactly the redefined gap (otherwise ADD is self-contradictory).
            scores[(sample_id, strategy_id)] = 0.0
    rollouts = [
        Rollout(
            sample_id=sample_id,
            strategy_id="S1",
            output="plan",
            ad_correct=True,
            composite=1.0,
        )
        for sample_id in sample_ids[:6]
    ]
    clusters = cluster_gap_candidates(
        signatures,
        sample_ids,
        scores,
        gt,
        rollouts,
        ["G", "S1"],
        k=2,
        share_max=0.10,
        oracle_max=0.40,
        min_successes=5,
    )
    assert any(cluster.kept for cluster in clusters), [c.to_dict() for c in clusters]

    # --- acceptance: correction tightens with candidate count and a tie is refused ---
    from library.metrics import SamplePrediction

    baseline = [
        SamplePrediction(
            f"s{index}",
            False,
            None,
            index % 6 == 0,
            "CPU" if index % 6 == 0 else None,
        )
        for index in range(120)
    ]
    improved = [
        SamplePrediction(
            pred.sample_id,
            pred.gt_is_anomaly,
            pred.gt_type,
            pred.gt_is_anomaly,
            pred.gt_type,
        )
        for pred in baseline
    ]
    from library.metrics import compute as compute_quad

    improved_quad = compute_quad(improved)

    class _Profile:
        def get(self, dotted: str, default: Any = None) -> Any:
            values = {
                "evolve.min_f1_gain_abs": 0.005,
                "evolve.max_other_drop_abs": 0.005,
                "evolve.min_prob_gain": 0.8,
                "evolve.bootstrap_samples": 200,
            }
            return values.get(dotted, default)

    evaluations = [
        CandidateEvaluation("add_A1", improved_quad, improved),
        CandidateEvaluation(
            "prune_S1",
            improved_quad,
            improved,
            route_auc=0.9,
        ),
    ]
    decision = accept_evaluations(baseline, evaluations, _Profile())
    assert decision["outcome"] == "accepted", decision
    assert decision["chosen"] == "prune_S1", decision
    assert decision["corrected_min_prob_gain"] == 0.9, decision
    simulated = accept_evaluations(
        baseline,
        [CandidateEvaluation("add_A2", improved_quad, improved, basis="sim")],
        _Profile(),
    )
    assert simulated["outcome"] == "rejected", simulated

    # --- stop conditions ---
    class _Profile2:
        def get(self, dotted: str, default: Any = None) -> Any:
            return {"outer.max_rounds": 2, "outer.no_accept_patience": 2}.get(
                dotted, default
            )

    state = RoundState(round_index=1, no_accept_streak=1)
    assert stop_reason(state, _Profile2(), True, False) is None
    state.no_accept_streak = 2
    assert "consecutive" in str(stop_reason(state, _Profile2(), True, False))

    # --- the audit renderer accepts an empty rule set ---
    from library.rules import render_audit

    assert "Rule audit" in render_audit([], {"conflicts": {}})
    print("library.evolve selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--library", default=None)
    parser.add_argument("--rollouts", default=None,
                        help="library-mode rollouts jsonl for ADD (blind_rollouts.jsonl)")
    parser.add_argument("--stage", default="run",
                        choices=("audit", "propose", "evaluate", "select", "run"))
    parser.add_argument("--model-path", default=None,
                        help="current executor pi_r for coverage and S4")
    parser.add_argument("--exp-prefix", default=None,
                        help="evaluator exp prefix for the round")
    parser.add_argument("--skip-coverage", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=None,
                        help="cap evaluated candidates for this run")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--eval-command", default=None,
                        help="shell template run once per candidate; must write eval.json")
    parser.add_argument("--baseline-preds", default=None)
    parser.add_argument("--allow-merge-llm", action="store_true",
                        help="use the LLM MERGE operator instead of the offline union")
    parser.add_argument("--allow-failed-gate", action="store_true",
                        help="CPU selftest only; never use it for a real round")
    parser.add_argument("--p2", action="store_true",
                        help="use P2 operators (SPLIT/MUTATE/RESCOPE/CARD) with P1 static check and D_tr OOF prescreening")
    parser.add_argument("--prior-calibration", action="store_true",
                        help="enable D_tr OOF deployment-prior router calibration during candidate evaluation")
    parser.add_argument("--no-prior-calibration", action="store_true",
                        help="disable prior calibration during P2 propose")
    parser.add_argument("--offline-cache", action="store_true",
                        help="reuse run_dir blind/gt rollout caches during S4 target assembly")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
