"""L0.3: build the initial library from the typed training targets.

Grouping is by the depth-1 modality signature (fixed at ``d = 1`` for P0). Every group
with at least ``mining_min_correct`` correctly-scored trajectories is mined once with the
shared GVM core, and ``G`` -- the incumbent single global meta-cot -- is always included
as its own entry.

L0.3 does **no truncation**. Going over the entry cap or the token budget only writes a
warning, because truncation needs ``loo_quad`` and that needs the coverage matrix from
L0.4. Falling back to "sort by mean AUC" here would systematically cut a niche strategy
that is the only solver of one hard type.

    python -m library.build_initial_library --profile 2gpu
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GROUP_NICKNAME = {
    "L": "log first",
    "T": "trace first",
    "M": "resource first",
    "LT": "log then trace",
    "LM": "log then resource",
    "TM": "trace then resource",
    "LTM": "all modalities",
    "X": "untyped",
}


# Distinct, hypothesis-organised plans. Each one is a short typed path that verifies one
# anomaly hypothesis and can falsify it, plus the exclusion plan that confirms NORMAL.
# They are written against the eight EG signals and the four-class type guidance, not
# mined from the rollouts: mining the shipped self-discovery chains produced five
# reorderings of one generic checklist, so the oracle gain could not be separated from
# prompt perturbation (docs/improvements.md IMP-011).
#
# Constraints: <= library.max_steps steps, <= library.max_words_per_step words each,
# last step is the explicit verdict, applicability names decidable EG signals.
HYPOTHESIS_PLANS: Tuple[Dict[str, Any], ...] = (
    {
        "strategy_id": "H_NORM",
        "name": "confirm normal by exclusion",
        # The layer this entry tests. "NORMAL" is a real routing target: the entry is the
        # exclusion hypothesis, and hypothesis routing predicts P(NORMAL | x).
        "target_type": "NORMAL",
        "applicability": (
            "node.T.err_span, node.L.severity and node.M.* deviations all at baseline"
        ),
        "steps": (
            ("LTM", "Rule out error spans, error logs, metric deviation"),
            ("M", "Compare deviating metrics with their absolute baseline levels"),
            ("TM", "Check whether one entity carries cross-service impact"),
            ("LTM", "Conclude NORMAL when no type evidence survives"),
        ),
    },
    {
        "strategy_id": "H_CPU",
        "name": "verify and falsify CPU",
        "target_type": "CPU",
        "applicability": "node.M.cpu elevated on one entity",
        "steps": (
            ("M", "Read node cpu utilization and system load"),
            ("M", "Compare with previous minutes and adjacent entities"),
            ("TM", "Check impact spans align with cpu deviation"),
            ("LTM", "Conclude CPU, else falsify against memory and disk"),
        ),
    },
    {
        "strategy_id": "H_MEM",
        "name": "verify and falsify MEMORY",
        "target_type": "MEMORY",
        "applicability": "node.M.mem rising with shrinking headroom",
        "steps": (
            ("M", "Read node memory usage and shrinking headroom"),
            ("LM", "Check oom, allocation-failure and gc pressure logs"),
            ("TM", "Check impact spans of the same entity"),
            ("LTM", "Conclude MEMORY, else falsify against cpu and disk"),
        ),
    },
    {
        "strategy_id": "H_NET",
        "name": "verify and falsify NETWORK",
        "target_type": "NETWORK",
        "applicability": "edge.latency elevated or node.T.err_span elevated",
        "steps": (
            ("TM", "Read edge request latency and error span ratio"),
            ("M", "Compare path latency with called service resources"),
            ("L", "Check timeout, refused and retransmission logs"),
            ("LTM", "Conclude NETWORK, else falsify against resource saturation"),
        ),
    },
    {
        "strategy_id": "H_DISK",
        "name": "verify and falsify DISK",
        "target_type": "DISK",
        "applicability": "node.M.disk_io elevated with queue backlog",
        "steps": (
            ("M", "Read disk utilization, await and queue depth"),
            ("L", "Check io error and slow flush logs"),
            ("TM", "Check impact spans align with io deviation"),
            ("LTM", "Conclude DISK, else falsify against cpu and memory"),
        ),
    },
)

P1_HYPOTHESIS_PLANS: Tuple[Dict[str, Any], ...] = (
    {
        "strategy_id": "H_NORM",
        "name": "confirm normal with cross-family P1 verification",
        "target_type": "NORMAL",
        "applicability": (
            "no P1 discriminative rule fired and all four resource families at baseline"
        ),
        "steps": (
            ("M", "Check CPU, memory, and disk positive rises"),
            ("M", "Compare deviating metrics against baseline levels"),
            ("T", "Inspect critical path duration and callee gap"),
            ("L", "Check error spans and WARN/ERROR logs"),
            ("LTM", "Verify whether any P1 rule fired"),
            ("LTM", "Conclude NORMAL only if all families stay quiet"),
        ),
    },
    {
        "strategy_id": "H_CPU",
        "name": "verify CPU entity and falsify competing types",
        "target_type": "CPU",
        "applicability": "node.M.cpu elevated on pod or node entity",
        "steps": (
            ("M", "Read pod and node CPU utilization rises"),
            ("M", "Compare CPU rise against memory and disk"),
            ("TM", "Check whether CPU entity sits on_lat_path"),
            ("L", "Scan logs and spans for resource contention"),
            ("LTM", "Reconcile entity evidence with P1 rule card"),
            ("LTM", "Conclude CPU, else switch to stronger family"),
        ),
    },
    {
        "strategy_id": "H_MEM",
        "name": "verify MEMORY entity and falsify competing types",
        "target_type": "MEMORY",
        "applicability": "node.M.mem working_set or system.mem rising on entity",
        "steps": (
            ("M", "Read pod working_set and node memory rises"),
            ("M", "Exclude page-cache disk spikes and CPU saturation"),
            ("TM", "Check trace latency on the memory entity"),
            ("L", "Scan logs for oom, allocation, gc pressure"),
            ("LTM", "Reconcile entity evidence with P1 rule card"),
            ("LTM", "Conclude MEMORY, else switch to stronger family"),
        ),
    },
    {
        "strategy_id": "H_NET",
        "name": "verify NETWORK topology gap and falsify resources",
        "target_type": "NETWORK",
        "applicability": "callee_of transit gap or edge.latency elevated",
        "steps": (
            ("T", "Read callee_of transit gap and root latency"),
            ("M", "Check Istio edge latency and error rates"),
            ("M", "Verify callee CPU, memory, disk stay normal"),
            ("L", "Check timeout, refused, and retransmission logs"),
            ("LTM", "Reconcile topology gap with P1 rule card"),
            ("LTM", "Conclude NETWORK, else switch to resource fault"),
        ),
    },
    {
        "strategy_id": "H_DISK",
        "name": "verify DISK I/O surge and falsify competing types",
        "target_type": "DISK",
        "applicability": "node.M.disk_io await, util, queue rising together",
        "steps": (
            ("M", "Read disk await, util, iowait, queue depth"),
            ("M", "Check multiple disk metrics rising together"),
            ("M", "Rule out primary CPU or memory spikes"),
            ("LT", "Scan logs and traces for slow I/O"),
            ("LTM", "Reconcile disk metrics with P1 rule card"),
            ("LTM", "Conclude DISK, else switch to stronger family"),
        ),
    },
)

P1_HYPOTHESIS_PLANS_AIOPS2021: Tuple[Dict[str, Any], ...] = P1_HYPOTHESIS_PLANS + (
    {
        "strategy_id": "H_JVM",
        "name": "verify JVM heap/GC/CPU pressure and falsify OS faults",
        "target_type": "JVM",
        "applicability": "JVM heap usage, JVM CPU load, or gc log burst",
        "steps": (
            ("M", "Read JVM heap usage and JVM CPU load"),
            ("L", "Scan gc logs for pause or OOM spikes"),
            ("M", "Exclude OS-level CPU, memory, and disk faults"),
            ("T", "Check trace latency on affected JVM service"),
            ("LTM", "Reconcile JVM entity evidence with P1 card"),
            ("LTM", "Conclude JVM, else switch to stronger family"),
        ),
    },
)

P1_HYPOTHESIS_PLANS_AIOPS2025: Tuple[Dict[str, Any], ...] = P1_HYPOTHESIS_PLANS_AIOPS2021 + (
    {
        "strategy_id": "H_CODE",
        "name": "verify application code error and falsify port/network",
        "target_type": "CODE_ERROR",
        "applicability": "error_log/request error, HTTP 500 or gRPC status=1",
        "steps": (
            ("LT", "Scan error_log, network_log, and error spans for failures"),
            ("T", "Check spans for HTTP 500 or status=1"),
            ("M", "Check service error ratio and pod process count"),
            ("LT", "Rule out port refusal, DNS, and JVM logs"),
            ("LTM", "Reconcile application error evidence with P1 card"),
            ("LTM", "Conclude CODE_ERROR, else switch to stronger family"),
        ),
    },
    {
        "strategy_id": "H_PORT",
        "name": "verify target port misconfig and falsify network/code",
        "target_type": "PORT_MISCONFIG",
        "applicability": "gRPC status=14/13 unavailable or port refusal logs",
        "steps": (
            ("T", "Check spans for gRPC status=14 or status=13"),
            ("L", "Scan network_log for failed retrieval or refusal"),
            ("M", "Check target service error and traffic metrics"),
            ("LT", "Rule out DNS failure, packet loss, code error"),
            ("LTM", "Reconcile port-refusal evidence with P1 card"),
            ("LTM", "Conclude PORT_MISCONFIG, else switch to stronger family"),
        ),
    },
)

P1_HYPOTHESIS_PLANS_NEZHA: Tuple[Dict[str, Any], ...] = (
    {
        "strategy_id": "H_NORM",
        "name": "falsify all anomaly classes on pod metrics and logs",
        "target_type": "NORMAL",
        "applicability": "CPU, EdgeLatency gap, SuccessRate, and logs stay normal",
        "steps": (
            ("M", "Check CpuUsageRate peak and window jump stay low"),
            ("MT", "Check EdgeLatency source-destination gap stays near zero"),
            ("ML", "Check SuccessRate stays 100% without error logs"),
            ("T", "Verify span durations stay within normal baseline"),
            ("LTM", "Reconcile quiet signals against P1 rule card"),
            ("LTM", "Conclude NORMAL when no fault family triggers"),
        ),
    },
    {
        "strategy_id": "H_CPU",
        "name": "verify pod CPU surge and falsify network/code",
        "target_type": "CPU",
        "applicability": "pod CpuUsageRate peak or within-window jump elevated",
        "steps": (
            ("M", "Read pod CpuUsageRate peak and window jump"),
            ("MT", "Confirm EdgeLatency source-destination gap stays small"),
            ("TM", "Check trace latency aligns with CPU pod"),
            ("ML", "Verify SuccessRate stays 100% without code errors"),
            ("LTM", "Reconcile CPU entity evidence with P1 card"),
            ("LTM", "Conclude CPU, else switch to stronger family"),
        ),
    },
    {
        "strategy_id": "H_NET",
        "name": "verify NETWORK edge delay and falsify CPU/code",
        "target_type": "NETWORK",
        "applicability": "EdgeLatency source-destination gap or callee gap elevated",
        "steps": (
            ("MT", "Read EdgeLatency source_50 minus destination_50 gap"),
            ("T", "Check span duration and cross-pod callee gap"),
            ("M", "Verify pod CpuUsageRate stays near normal baseline"),
            ("ML", "Rule out SuccessRate drop and error logs"),
            ("LTM", "Reconcile edge delay evidence with P1 card"),
            ("LTM", "Conclude NETWORK, else switch to stronger family"),
        ),
    },
    {
        "strategy_id": "H_CODE",
        "name": "verify application CODE_ERROR and falsify CPU/network",
        "target_type": "CODE_ERROR",
        "applicability": "SuccessRate drop, error/warn logs, or abnormal return",
        "steps": (
            ("LM", "Scan logs and SuccessRate for application failures"),
            ("MT", "Check frontend SuccessRate drop inside window"),
            ("T", "Check short-circuited or failed spans in traces"),
            ("M", "Rule out pod CPU surge and EdgeLatency gap"),
            ("LTM", "Reconcile code error evidence with P1 card"),
            ("LTM", "Conclude CODE_ERROR, else switch to stronger family"),
        ),
    },
)

INIT_MODES = ("hypothesis", "p1_hypothesis", "mined")


# Generic cards are used without the P1 rule card, so they must not point at it.
NO_CARD_WORDING = (
    (" with cross-family P1 verification", " with cross-family checks"),
    ("no P1 discriminative rule fired and all four resource families",
     "no signal stands out and all resource families"),
    ("Verify whether any P1 rule fired", "Verify whether any signal stands out"),
    (" with P1 rule card", " with signal summary"),
    (" with P1 card", " with signal summary"),
)


def _without_card_wording(text: str) -> str:
    for old, new in NO_CARD_WORDING:
        text = text.replace(old, new)
    return text


def generic_plans_for(types: Sequence[str]) -> Tuple[Dict[str, Any], ...]:
    """Dataset-neutral cards for ``types`` plus the NORMAL exclusion card.

    Cross-dataset and held-out runs use one card wording keyed by ``target_type``
    (the AIOps2025 superset), so a card added at test time reads like the trained ones.
    """
    wanted = {str(item).strip().upper() for item in types}
    known = {str(plan["target_type"]) for plan in P1_HYPOTHESIS_PLANS_AIOPS2025}
    if wanted - known:
        raise SystemExit(f"[lib] no generic strategy card for {sorted(wanted - known)}")
    wanted.add("NORMAL")
    return tuple(
        dict(
            plan,
            name=_without_card_wording(plan["name"]),
            applicability=_without_card_wording(plan["applicability"]),
            steps=tuple((m, _without_card_wording(t)) for m, t in plan["steps"]),
        )
        for plan in P1_HYPOTHESIS_PLANS_AIOPS2025
        if plan["target_type"] in wanted
    )


def build_hypothesis_library(
    max_steps: int,
    max_words: int,
    plans: Sequence[Mapping[str, Any]] = HYPOTHESIS_PLANS,
) -> List[Any]:
    """The hypothesis-organised entries, without ``G``.

    One plan per anomaly type plus the exclusion plan, each ending on an explicit verdict
    step. The plans are fixed text: nothing here reads labels, rollouts or gradients, so
    the library cannot be accused of borrowing the coverage table it is judged on.
    """
    from library.strategy import Step, Strategy

    strategies: List[Strategy] = []
    for plan in plans:
        steps = [
            Step(index=index, text=text, modality=modality)
            for index, (modality, text) in enumerate(plan["steps"])
        ]
        strategy = Strategy(
            strategy_id=str(plan["strategy_id"]),
            name=str(plan["name"]),
            applicability=str(plan["applicability"]),
            steps=steps,
            signature_d1=str(plan["steps"][0][0]),
            source_operator="init",
            group_key=str(plan["strategy_id"]),
            target_type=str(plan["target_type"]) if plan.get("target_type") else None,
        )
        problems = strategy.validate(max_steps, max_words)
        if problems:
            raise SystemExit(
                f"[lib] hypothesis plan {strategy.strategy_id} violates the schema: "
                f"{problems}\nfix: shorten the step text to <= {max_words} words or "
                f"raise library.max_words_per_step"
            )
        strategies.append(strategy)
    return strategies


@dataclass
class GroupSummary:
    key: str
    n_trajectories: int
    n_correct: int
    success_rate: float
    mined: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "n_trajectories": self.n_trajectories,
            "n_correct": self.n_correct,
            "success_rate": round(self.success_rate, 4),
            "mined": self.mined,
            "reason": self.reason,
        }


def load_global_entry(path: pathlib.Path) -> List[str]:
    """The incumbent ``optimized_steps`` the classic pipeline already mined."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    steps = payload.get("optimized_steps") or []
    if not steps and payload.get("optimized_path"):
        steps = [part.strip() for part in str(payload["optimized_path"]).split("->")]
    return [str(step).strip() for step in steps if str(step).strip()]


def collect_groups(
    typed_path: pathlib.Path,
    min_correct: int,
    max_per_group: int = 40,
) -> Tuple[Dict[str, List[str]], Dict[str, List[float]], List[GroupSummary]]:
    """CoT-path strings and their scores, per depth-1 signature.

    Only correctly-scored targets reach the miner: a group's material is what the model
    already gets right, which is the whole point of mining it.
    """
    groups: Dict[str, List[str]] = defaultdict(list)
    scores: Dict[str, List[float]] = defaultdict(list)
    counts: Dict[str, Tuple[int, int]] = {}
    with typed_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("source", "").startswith("without_gt"):
                continue  # free-form candidates are a reference distribution only
            key = str(row.get("signature_d1") or "X")
            total, correct = counts.get(key, (0, 0))
            score = float(row.get("score") or 0.0)
            counts[key] = (total + 1, correct + (1 if score >= 1.0 else 0))
            if score < 1.0:
                continue
            path_text = " -> ".join(
                str(step.get("text") or "").strip()
                for step in row.get("steps") or []
                if str(step.get("text") or "").strip()
            )
            if not path_text:
                continue
            groups[key].append(path_text)
            scores[key].append(score)

    summaries: List[GroupSummary] = []
    for key, (total, correct) in sorted(counts.items(), key=lambda item: -item[1][0]):
        material = groups.get(key, [])
        rate = correct / total if total else 0.0
        if correct < min_correct:
            summaries.append(
                GroupSummary(
                    key=key,
                    n_trajectories=total,
                    n_correct=correct,
                    success_rate=rate,
                    mined=False,
                    reason=f"only {correct} correct trajectories, need {min_correct}",
                )
            )
            continue
        # Cap the material so one dominant group does not dominate the token budget of
        # the mining call; the selector samples the cap uniformly by score tier.
        if len(material) > max_per_group:
            keep = _evenly_spaced(len(material), max_per_group)
            groups[key] = [material[index] for index in keep]
            scores[key] = [scores[key][index] for index in keep]
        summaries.append(
            GroupSummary(
                key=key,
                n_trajectories=total,
                n_correct=correct,
                success_rate=rate,
                mined=True,
            )
        )
    return dict(groups), dict(scores), summaries


# Deterministic modality of a mined step, from the words it uses. A mined step carries no
# evidence IDs, so typing-lite would call it X; keyword families at least keep the step
# tags from contradicting the text. Step 1 keeps the group key, which is the signature
# the group was built from.
MODALITY_KEYWORDS = {
    "L": ("log", "logs", "exception", "error message", "severity"),
    "T": ("span", "spans", "trace", "traces", "duration", "latency of the call"),
    "M": ("metric", "metrics", "cpu", "memory", "disk", "i/o", "io ", "utilisation",
          "utilization", "load", "baseline", "threshold", "deviation", "spike", "trend"),
}


def step_modality(text: str, group_key: str, index: int) -> str:
    """Modality tag for one mined step.

    ``index == 0`` returns the group key: that is the signature the group was formed on.
    Later steps are typed from the vocabulary they use, so a path whose second step talks
    about spans is tagged ``T`` rather than inheriting the group's tag by accident.
    """
    if index == 0:
        return group_key
    lowered = text.lower()
    letters = [
        letter
        for letter, words in MODALITY_KEYWORDS.items()
        if any(word in lowered for word in words)
    ]
    return "".join(sorted(letters)) or "X"


def fit_global_steps(steps: Sequence[str], max_steps: int) -> Tuple[List[str], bool]:
    """Bring the incumbent path inside the step cap without losing a step.

    ``G`` is the existing single global meta-cot and has to stay comparable with the
    historical baseline, so it is not truncated: when it is one step over, the two
    neighbouring "verify"/"check" style steps are merged into one. If that is still not
    enough, the last step ("evaluate evidence against classification rules") is folded
    into the preceding one, because it is a summary rather than a separate probe.
    """
    steps = [step for step in steps if step]
    if len(steps) <= max_steps:
        return steps, False
    merged: List[str] = []
    index = 0
    while index < len(steps):
        if (
            len(merged) + (len(steps) - index) > max_steps
            and index + 1 < len(steps)
        ):
            merged.append(f"{steps[index]}; {steps[index + 1].lower()}")
            index += 2
            continue
        merged.append(steps[index])
        index += 1
    return merged[:max_steps], True


def _evenly_spaced(total: int, wanted: int) -> List[int]:
    if wanted >= total:
        return list(range(total))
    step = total / wanted
    return [min(total - 1, int(index * step)) for index in range(wanted)]


def build(
    run_dir: pathlib.Path,
    profile: Any,
    dry_run: bool = False,
    limit_groups: int = 0,
    init_mode: str = "hypothesis",
    dataset: str = "aiops2022",
    include_types: Optional[Sequence[str]] = None,
    global_only: bool = False,
    out_name: str = "library_it0.json",
) -> Dict[str, Any]:
    """Write ``library_it0.json`` from either the hypothesis plans or mined groups.

    ``hypothesis`` (default) uses the fixed orthogonal plans above, so the library's
    structure is declared before any matrix is measured. ``mined`` keeps the L0.3 GVM
    path over ``typed_rollouts.jsonl`` for comparison; it needs a GPU and the executor.
    ``G`` is added in both modes.
    """
    from library.gvm import (
        ClusterSelectionConfig,
        RationaleEmbedder,
        closed_think_template,
        mine_group,
    )
    from library.strategy import (
        Library,
        Step,
        Strategy,
        make_global_entry,
        truncate_by_rule,
    )

    if init_mode not in INIT_MODES:
        raise SystemExit(
            f"[lib] --init-mode must be one of {INIT_MODES}, got {init_mode!r}"
        )
    typed_path = run_dir / "typed_rollouts.jsonl"
    pattern_path = run_dir / "optimized_pattern.json"
    if init_mode == "mined" and not typed_path.exists():
        raise SystemExit(
            f"[lib] missing {typed_path}\n"
            f"fix: python -m library.typing_lite --out {typed_path}"
        )

    min_correct = int(profile.get("library.mining_min_correct") or 30)
    max_steps = int(profile.get("library.max_steps") or 8)
    max_words = int(profile.get("library.max_words_per_step") or 8)
    max_strategies = int(profile.get("library.max_strategies") or 8)
    budget = int(profile.get("library.prompt_token_budget") or 1500)

    if init_mode in ("hypothesis", "p1_hypothesis"):
        summaries: List[GroupSummary] = []
        eligible: List[GroupSummary] = []
        groups: Dict[str, List[str]] = {}
        scores: Dict[str, List[float]] = {}
        if init_mode == "p1_hypothesis":
            if dataset == "aiops2025":
                active_plans = P1_HYPOTHESIS_PLANS_AIOPS2025
            elif dataset == "aiops2021":
                active_plans = P1_HYPOTHESIS_PLANS_AIOPS2021
            elif dataset == "nezha":
                active_plans = P1_HYPOTHESIS_PLANS_NEZHA
            else:
                active_plans = P1_HYPOTHESIS_PLANS
        else:
            active_plans = HYPOTHESIS_PLANS
        print(
            f"[lib] init-mode={init_mode}: {len(active_plans)} declared plans "
            f"({', '.join(str(plan['strategy_id']) for plan in active_plans)}), "
            "no mining"
        )
    else:
        groups, scores, summaries = collect_groups(typed_path, min_correct)
        eligible = [summary for summary in summaries if summary.mined]
        if limit_groups:
            eligible = eligible[:limit_groups]
        print(f"[lib] groups: {len(summaries)} total, {len(eligible)} eligible for mining")
        for summary in summaries:
            state = "mine" if summary.mined else "skip"
            print(
                f"[lib]   {summary.key:4s} n={summary.n_trajectories:5d} "
                f"correct={summary.n_correct:5d} rate={summary.success_rate:.3f} -> {state}"
                + ("" if summary.mined else f" ({summary.reason})")
            )

    raw_global = (
        load_global_entry(pattern_path)
        if pattern_path.exists()
        else ["Check traces", "Check logs", "Check metrics", "Conclude"]
    )
    global_steps, global_collapsed = fit_global_steps(raw_global, max_steps)
    if global_collapsed:
        print(
            f"[lib] G: the incumbent path has {len(raw_global)} steps, above the "
            f"{max_steps}-step cap; folded the adjacent verification steps instead of "
            f"dropping content"
        )
    strategies: List[Strategy] = [make_global_entry(global_steps)]
    mining_records: List[Dict[str, Any]] = []

    if init_mode in ("hypothesis", "p1_hypothesis"):
        if init_mode == "p1_hypothesis":
            if dataset == "aiops2025":
                plans = P1_HYPOTHESIS_PLANS_AIOPS2025
            elif dataset == "aiops2021":
                plans = P1_HYPOTHESIS_PLANS_AIOPS2021
            elif dataset == "nezha":
                plans = P1_HYPOTHESIS_PLANS_NEZHA
            else:
                plans = P1_HYPOTHESIS_PLANS
        else:
            plans = HYPOTHESIS_PLANS
        if include_types is not None:
            plans = generic_plans_for(include_types)
        if global_only:
            plans = ()
        for strategy in build_hypothesis_library(max_steps, max_words, plans=plans):
            strategies.append(strategy)
            mining_records.append(
                {
                    "group": strategy.group_key,
                    "mined": False,
                    "strategy_id": strategy.strategy_id,
                    "source": init_mode,
                    "steps": [step.text for step in strategy.steps],
                    "applicability": strategy.applicability,
                    "target_type": strategy.target_type,
                }
            )
        max_strategies = max(max_strategies, len(strategies))
        print(f"[lib] added {len(strategies) - 1} {init_mode} entries")
    elif dry_run:
        print("[lib] dry run: no mining call issued")
    else:
        from utils.llm_utils import LLMClient

        config = ClusterSelectionConfig()
        client: Optional[Any] = None
        embedder: Optional[Any] = None
        model_path = str(profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B")
        try:
            if eligible:
                # Claim the embedding working set before vLLM reserves 92% of each
                # card. The 8B embedder needs ~15 GiB; when it loaded after the vLLM
                # engine had sized its KV cache it OOM'd on 96 GiB cards.
                embedder = RationaleEmbedder(
                    "LLMs/Qwen3-Embedding-8B", device="cpu"
                )
            for index, summary in enumerate(eligible, start=1):
                material = groups.get(summary.key, [])
                if len(material) < 2:
                    mining_records.append(
                        {"group": summary.key, "mined": False, "reason": "fewer than 2 paths"}
                    )
                    continue
                print(f"[lib] mining {summary.key} "
                      f"({len(material)} paths, {summary.n_correct} correct)")
                if client is None:
                    # Mining is a format-following task: pre-fill the closed thinking
                    # block so the budget goes to the answer instead of to reasoning.
                    # Mining runs the 9B LLM and the 8B embedder in the same process
                    # group. vLLM's default 0.92 of total GPU memory leaves no room
                    # for the embedder's activations on 96 GiB cards, so this client
                    # gets a smaller KV budget (0.75). Every other stage keeps the
                    # config value.
                    client = LLMClient(
                        model_path=model_path,
                        engine="vllm",
                        chat_template=closed_think_template(model_path) or None,
                        gpu_memory_utilization=0.75,
                    )
                if embedder is None:
                    embedder = RationaleEmbedder("LLMs/Qwen3-Embedding-8B")
                mined = mine_group(
                    group_key=summary.key,
                    trajectories=material,
                    scores=scores[summary.key],
                    llm_client=client,
                    config=config,
                    embedder=embedder,
                    max_steps=max_steps,
                    max_words=max_words,
                )
                strategy = Strategy(
                    strategy_id=f"S{index}",
                    name=GROUP_NICKNAME.get(summary.key, summary.key.lower()),
                    applicability=mined.applicability_draft,
                    steps=[
                        Step(
                            index=position,
                            text=text,
                            modality=step_modality(text, summary.key, position),
                        )
                        for position, text in enumerate(mined.optimized_steps)
                    ],
                    signature_d1=summary.key,
                    source_operator="init",
                    group_key=summary.key,
                    group_success_rate=mined.group_success_rate,
                )
                strategies.append(strategy)
                mining_records.append(
                    {
                        "group": summary.key,
                        "mined": True,
                        "strategy_id": strategy.strategy_id,
                        "steps": list(mined.optimized_steps),
                        "applicability_draft": mined.applicability_draft,
                        "cluster_summary": mined.cluster_summary,
                        "representative_paths": list(mined.representative_paths),
                    }
                )
        finally:
            if embedder is not None:
                embedder.close()
            if client is not None and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass

    library = Library(
        strategies=strategies,
        max_strategies=max_strategies,
        max_steps=max_steps,
        max_words=max_words,
        prompt_token_budget=budget,
        version=0,
        round_index=0,
        # The digest content is rendered from eg.digest_version; the library must carry
        # the same label, otherwise metrics report a version the prompts never used.
        digest_version=str(profile.get("eg.digest_version") or "digest-lite-4"),
    )

    warnings: List[str] = []
    problems = library.problems()
    if problems:
        warnings.append(f"schema problems: {problems}")
    if len(library.strategies) > max_strategies:
        warnings.append(
            f"{len(library.strategies)} entries exceed the cap of {max_strategies}; "
            "L0.3 does not truncate (truncation needs loo_quad from L0.4)"
        )
        capped, dropped = truncate_by_rule(library)
        if dropped:
            warnings.append(f"an L0.4 truncation would drop {dropped}")
        _ = capped
    text, budget_report = library.render_budgeted(budget=budget)
    if budget_report.get("dropped"):
        warnings.append(
            f"rendering exceeds {budget} tokens; L0.4 truncation would drop "
            f"{budget_report['dropped']}"
        )
    for warning in warnings:
        print(f"[lib] WARNING {warning}")

    out = run_dir / out_name
    stem = pathlib.Path(out_name).stem
    stats_name = "library_stats.json" if stem == "library_it0" else f"{stem}_stats.json"
    if not dry_run:
        library.save(out)
    stats = {
        "library_hash": library.hash(),
        "short_hash": library.short_hash(),
        "init_mode": init_mode,
        "strategies": library.ids(),
        "groups": [summary.to_dict() for summary in summaries],
        "mining": mining_records,
        "warnings": warnings,
        "budget": budget_report,
        "rendered_tokens": budget_report.get("tokens"),
        "global_entry_steps": global_steps,
        "deviation_note": (
            "L0.3 never truncates: the caps are reported, and L0.4 applies the "
            "exclusive-coverage / loo_quad order once the matrix exists"
        ),
    }
    if not dry_run:
        (run_dir / stats_name).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        rendered = run_dir / f"{stem}_rendered.txt"
        rendered.write_text(text + "\n", encoding="utf-8")
    else:
        # A dry run must not leave a library behind: an existing library_it0.json makes
        # the pipeline skip the real stage-2 build.
        print("[lib] dry run: nothing written")

    if dry_run:
        print(
            f"[lib] would write {out} hash={library.short_hash()} "
            f"entries={library.ids()}"
        )
    else:
        print(f"[lib] wrote {out} hash={library.short_hash()} entries={library.ids()}")
    print(f"[lib] rendered {budget_report.get('tokens')} tokens (budget {budget})")
    for strategy in library.strategies:
        print(f"[lib]   {strategy.strategy_id} [{strategy.signature_d1}] {strategy.name}")
    return stats


def selftest() -> int:
    """The hypothesis plans satisfy the schema and cover the four types plus NORMAL."""
    from library.strategy import Library, make_global_entry

    strategies = build_hypothesis_library(8, 8)
    ids = [strategy.strategy_id for strategy in strategies]
    assert len(ids) == len(set(ids)), ids
    assert ids == ["H_NORM", "H_CPU", "H_MEM", "H_NET", "H_DISK"], ids
    assert "G" not in ids, "G is added by build(), never by the plan table"
    for strategy in strategies:
        assert strategy.steps, strategy.strategy_id
        assert len(strategy.steps) == 4, strategy.strategy_id
        assert strategy.applicability.strip(), strategy.strategy_id
        # the last step is the explicit verdict; a mined-style trailing summary step is
        # exactly what the A-class check kept rejecting in S4
        assert any(
            word in strategy.steps[-1].text.upper()
            for word in ("CONCLUDE", "FALSIFY")
        ), strategy.steps[-1].text
        modalities = "".join(sorted({m for m in (s.modality for s in strategy.steps)}))
        assert modalities.strip(), strategy.strategy_id
        _ = modalities
    targets = {plan["strategy_id"]: plan["target_type"] for plan in HYPOTHESIS_PLANS}
    # Every entry names the GT layer it tests; "NORMAL" is the exclusion hypothesis, not
    # "no target", because hypothesis routing predicts P(NORMAL | x) as one class.
    assert targets["H_NORM"] == "NORMAL"
    assert set(targets.values()) == {"NORMAL", "CPU", "MEMORY", "NETWORK", "DISK"}
    # the four type plans must each name their own signal in the applicability text
    signal_of = {
        "H_CPU": "node.M.cpu",
        "H_MEM": "node.M.mem",
        "H_NET": "edge.latency",
        "H_DISK": "node.M.disk_io",
    }
    for strategy in strategies:
        signal = signal_of.get(strategy.strategy_id)
        if signal:
            assert signal in strategy.applicability, (
                strategy.strategy_id,
                strategy.applicability,
            )
    library = Library(strategies=[make_global_entry(["trace", "logs", "metrics", "conclude"])]
                      + strategies, max_strategies=8, max_steps=8, max_words=8)
    assert not library.problems(), library.problems()
    rendered = library.render()
    assert all(strategy_id in rendered for strategy_id in ids)
    print("library.build_initial_library selftest: ok")
    print(f"  plans: {ids} (4 steps each, last step is the verdict)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-groups", type=int, default=0)
    parser.add_argument(
        "--init-mode",
        default="hypothesis",
        choices=INIT_MODES,
        help="hypothesis (default): declared orthogonal plans; mined: GVM over typed rollouts",
    )
    parser.add_argument(
        "--dataset",
        default="aiops2022",
        help="dataset tag (aiops2022 4-class; aiops2021 5-class; aiops2025 7-class; nezha 3-class)",
    )
    parser.add_argument(
        "--include-types",
        default=None,
        help="comma-separated anomaly types: build generic cards for these plus NORMAL",
    )
    parser.add_argument(
        "--exclude-types",
        default=None,
        help="comma-separated anomaly types held out from the dataset's own type set",
    )
    parser.add_argument(
        "--global-only",
        action="store_true",
        help="keep only the global entry G (single-path baseline)",
    )
    parser.add_argument("--out", default="library_it0.json", help="file name in run dir")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    include_types = None
    if args.include_types is not None or args.exclude_types is not None:
        from library.prompts import ALLOWED_ANOMALY_TYPES_BY_DATASET

        def split_csv(value: Optional[str]) -> List[str]:
            return [item.strip().upper() for item in (value or "").split(",") if item.strip()]

        include_types = split_csv(args.include_types) or list(
            ALLOWED_ANOMALY_TYPES_BY_DATASET[args.dataset]
        )
        excluded = set(split_csv(args.exclude_types))
        include_types = [item for item in include_types if item not in excluded]

    from library.profile import load_profile

    profile = load_profile(args.profile)
    # Only the mined mode generates text. The hypothesis plans are fixed strings, so a
    # CPU box can build and inspect the library the gate will judge.
    if not args.dry_run and args.init_mode == "mined":
        profile.require_gpu("lib")
    build(pathlib.Path(args.run_dir), profile, dry_run=args.dry_run,
          limit_groups=args.limit_groups, init_mode=args.init_mode,
          dataset=args.dataset, include_types=include_types,
          global_only=args.global_only, out_name=args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
