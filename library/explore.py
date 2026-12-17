"""S0 free exploration and the ADD operator.

This is the HTML design for ADD: the library is not improved by abstracting targets the
model already gets right (that produced five near-identical paths), but by letting the
model **write its own plan on the samples no strategy solves** and keeping the plans that
turn out correct. Successful self-authored plans are the ADD material.

The HTML calls that entry S0 (custom plan): "when no strategy fits, the model devises its
own analysis plan", capped at ~10% of the SFT data. Implement.md removed S0 from the lite
scope and, in the same breath, said restoring it must come back as a group -- the entry,
its share, and its ADD channel -- never half of it. This module restores all three:

* ``S0`` is a permanent library entry, so the router can learn when nothing fits and the
  SFT mix can hold its <=10% share.
* exploration generates the plans: free-form, no candidate strategy constraints,
  ``temperature=1.0``, ``n`` rollouts per gap sample, exactly the HTML's r=0 setting.
* successful plans feed ``mine_group`` through ADD, gated by the Implement.md gap-cluster
  definition so a single lucky rollout cannot invent a strategy.

    python -m library.explore --run-dir results/lib/r0 --profile 2gpu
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

S0_ID = "S0"
S0_APPLICABILITY = (
    "no candidate strategy fits: the window has no strategy whose applicability holds, "
    "so plan the analysis yourself"
)
S0_STEPS = (
    "Devise an analysis plan for this window",
    "Execute the plan step by step, citing evidence",
    "State the decisive evidence and the type",
)
# HTML: "它在 SFT 数据中占比不超过 10%".
S0_MAX_SFT_SHARE = 0.10


def s0_entry(applicability: str = S0_APPLICABILITY) -> Any:
    from library.strategy import Step, Strategy

    return Strategy(
        strategy_id=S0_ID,
        name="custom plan (self-authored)",
        applicability=applicability,
        steps=[
            Step(index=index, text=text, modality="X")
            for index, text in enumerate(S0_STEPS)
        ],
        signature_d1="S0",
        source_operator="init",
        group_key="S0",
    )


@dataclass
class GapCluster:
    cluster_id: int
    sample_ids: List[str] = field(default_factory=list)
    share: float = 0.0
    oracle_success_rate: float = 0.0
    dominant_type: str = ""
    type_counts: Dict[str, int] = field(default_factory=dict)
    kept: bool = False
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "size": len(self.sample_ids),
            "coverage_share": round(self.share, 4),
            "oracle_success_rate": round(self.oracle_success_rate, 4),
            "dominant_type": self.dominant_type,
            "type_counts": self.type_counts,
            "kept": self.kept,
            "reason": self.reason,
        }


def find_gaps(
    scores: Mapping[Tuple[str, str], float],
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
    gt: Mapping[str, Tuple[bool, Optional[str]]],
) -> List[str]:
    """Samples no strategy solves.

    "Solves" means the composite score stays below 0.5 for every entry: the model does not
    even get detection right. The HTML's gap is "没有任何 strategy 能解" and this is the
    strict reading of it -- a sample some entry half-solves is not a coverage hole, it is a
    typing problem.
    """
    gaps = [
        sample_id
        for sample_id in sample_ids
        if all((scores.get((sample_id, sid)) or 0.0) < 0.5 for sid in strategy_ids)
    ]
    return gaps


def cluster_gaps(
    gap_ids: Sequence[str],
    signatures: Mapping[str, Sequence[float]],
    scores: Mapping[Tuple[str, str], float],
    strategy_ids: Sequence[str],
    gt: Mapping[str, Tuple[bool, Optional[str]]],
    probe_size: int,
    k: int = 8,
    share_max: float = 0.10,
    oracle_max: float = 0.40,
    random_state: int = 42,
) -> List[GapCluster]:
    """KMeans on ``sig`` with the Implement.md gap criteria.

    ``share`` is ``coverage_share`` in the strategy schema's sense: the fraction of the
    cluster that existing entries already *cover* (composite >= 0.5, i.e. detection at
    least right). ``oracle_success_rate`` is the fraction they fully solve (>= 1.0). Both
    are per-cluster coverage measures, not the cluster's population share -- reading them
    as population share would discard precisely the large systematic hole that most needs
    a new strategy.
    """
    import numpy as np

    usable = [sample_id for sample_id in gap_ids if sample_id in signatures]
    if len(usable) < 2:
        return []
    matrix = np.asarray([signatures[sid] for sid in usable], dtype=np.float64)
    effective_k = min(k, len(usable))
    assignments: List[int]
    if effective_k < 2:
        assignments = [0] * len(usable)
    else:
        from sklearn.cluster import KMeans

        model = KMeans(n_clusters=effective_k, n_init=10, random_state=random_state)
        assignments = model.fit_predict(matrix).tolist()

    clusters: Dict[int, List[str]] = {}
    for sample_id, cluster_id in zip(usable, assignments):
        clusters.setdefault(int(cluster_id), []).append(sample_id)

    results: List[GapCluster] = []
    for cluster_id, members in sorted(clusters.items()):
        type_counts: Dict[str, int] = {}
        covered = 0
        solved = 0
        for sample_id in members:
            is_anomaly, gt_type = gt[sample_id]
            key = (gt_type or "NORMAL").upper() if is_anomaly else "NORMAL"
            type_counts[key] = type_counts.get(key, 0) + 1
            if any((scores.get((sample_id, sid)) or 0.0) >= 0.5 for sid in strategy_ids):
                covered += 1
            if any((scores.get((sample_id, sid)) or 0.0) >= 1.0 for sid in strategy_ids):
                solved += 1
        share = covered / max(len(members), 1)
        oracle_rate = solved / max(len(members), 1)
        dominant = max(type_counts, key=type_counts.get) if type_counts else ""
        reasons: List[str] = []
        if share >= share_max:
            reasons.append(f"coverage_share {share:.3f} >= {share_max}")
        if oracle_rate >= oracle_max:
            reasons.append(f"oracle success {oracle_rate:.3f} >= {oracle_max}")
        results.append(
            GapCluster(
                cluster_id=cluster_id,
                sample_ids=members,
                share=share,
                oracle_success_rate=oracle_rate,
                dominant_type=dominant,
                type_counts=type_counts,
                kept=not reasons,
                reason="; ".join(reasons) or "gap cluster",
            )
        )
    return results


# --------------------------------------------------------------------------- #
# S0 exploration
# --------------------------------------------------------------------------- #


@dataclass
class ExplorationRecord:
    sample_id: str
    seed: int
    output: str
    score: float
    gt_is_anomaly: bool
    gt_type: Optional[str]
    cluster_id: int = -1
    cot_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "seed": self.seed,
            "score": self.score,
            "gt_is_anomaly": self.gt_is_anomaly,
            "gt_type": self.gt_type,
            "cluster_id": self.cluster_id,
            "cot_path": self.cot_path,
            "output": self.output,
        }


def render_exploration_prompt(
    record: Mapping[str, Any],
    guidance: str,
    allowed_types: Sequence[str],
    situation: str,
    digest_block: str,
) -> str:
    """Free-form prompt: task + guidance + digest + S0 instruction + evidence.

    Same skeleton and the same evidence block as the library prompts, but the strategy
    list is replaced by the S0 instruction. That is what makes the resulting plan
    self-authored rather than a re-instantiation of an existing entry.
    """
    from helper.prompt import LIB_OUTPUT_FORMAT
    from library.prompts import EVIDENCE_MARKER, render_evidence_block, _fill_slots

    header = (
        f"You are an AIOps anomaly judge for a {situation} system. The input contains a "
        "time window and candidate evidence from traces, metrics and logs. Your job is to "
        "determine whether the current window contains a directly supported anomaly and, "
        f"if so, identify its anomaly type from the allowed categories "
        f"{'/'.join(allowed_types)}.\n\n"
        "### Anomaly Type Guidance\n"
        f"{guidance}\n\n"
    )
    plan_block = (
        "### Your Task\n"
        "No predefined analysis strategy applies to this window, so plan the analysis "
        "yourself. Produce these sections in this order and nothing before the first one:\n\n"
        "**Analysis Plan**\n"
        "A numbered list of 3 to 8 concrete inspection steps. Each step names the evidence "
        "modality it reads (L = logs, T = traces, M = metrics) and stays under 10 words. "
        "Write the steps as reusable operations, not as this window's numbers.\n"
    )
    digest = _fill_slots(digest_block, "", "", "") if digest_block else ""
    head = header + (digest.strip() + "\n\n" if digest.strip() else "") + plan_block
    head += LIB_OUTPUT_FORMAT.replace(
        "{allowed_anomaly_types}", "/".join(allowed_types)
    )
    evidence = _fill_slots(f"{EVIDENCE_MARKER}\n{render_evidence_block(record)}", "", "", "")
    return f"{head}\n\n{evidence}"


def extract_plan_path(output: str) -> str:
    """The self-authored plan as a ``->`` path, for the miner.

    Reads the explicit ``Analysis Plan`` section. Falls back to any numbered list in the
    output, because the model sometimes drops the heading while keeping the numbering.
    Using the plan rather than the execution is what makes the mined entry a reusable path
    instead of a restatement of one window's numbers.
    """
    import re

    def clean(step: str) -> str:
        text = re.sub(r"^\s*(?:[-*]\s*)?(?:\d+[.)]\s*)?(?:Step\s*\d+\s*[:.)]\s*)?", "", step)
        return re.sub(r"\s+", " ", text).strip(" -*`")

    section = re.search(
        r"\*\*Analysis Plan\*\*\s*\n(.*?)(?=\n\s*(?:\*\*|###|\d\.\s*Explanation)|\Z)",
        output,
        re.IGNORECASE | re.DOTALL,
    )
    block = section.group(1) if section else ""
    candidates = [
        clean(line)
        for line in block.split("\n")
        if line.strip() and re.match(r"^\s*(?:[-*]\s*)?\d+[.)]", line)
    ]
    if len(candidates) < 2:
        numbered = re.findall(
            r"^\s*(?:\d+[.)]|Step\s*\d+\s*[:.)])\s*(.+)$", output, re.MULTILINE
        )
        candidates = [clean(step) for step in numbered if clean(step)]
    steps = [step for step in candidates if 0 < len(step.split()) <= 14]
    return " -> ".join(steps[:8])


def explore(
    gap_ids: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    signatures: Mapping[str, Sequence[float]],
    gt: Mapping[str, Tuple[bool, Optional[str]]],
    clusters: Sequence[GapCluster],
    guidance: str,
    allowed_types: Sequence[str],
    situation: str,
    digests: Mapping[str, str],
    n_rollouts: int,
    temperature: float,
    executor: Any,
    score_fn: Any,
) -> List[ExplorationRecord]:
    """Generate ``n_rollouts`` self-authored plans per gap sample and score them."""
    cluster_of = {
        sample_id: cluster.cluster_id
        for cluster in clusters
        for sample_id in cluster.sample_ids
    }
    samples = [sample_id for sample_id in gap_ids if sample_id in records]
    prompts: List[str] = []
    plan: List[Tuple[str, int]] = []
    for seed in range(n_rollouts):
        for sample_id in samples:
            prompts.append(
                render_exploration_prompt(
                    records[sample_id], guidance, allowed_types, situation,
                    digests.get(sample_id, ""),
                )
            )
            plan.append((sample_id, seed))
    print(
        f"[explore] gap samples={len(samples)} rollouts/sample={n_rollouts} "
        f"prompts={len(prompts)} temperature={temperature}"
    )
    outputs = executor.generate(prompts)
    results: List[ExplorationRecord] = []
    for (sample_id, seed), output in zip(plan, outputs):
        is_anomaly, gt_type = gt[sample_id]
        score = score_fn(output, is_anomaly, gt_type)
        results.append(
            ExplorationRecord(
                sample_id=sample_id,
                seed=seed,
                output=output,
                score=score,
                gt_is_anomaly=is_anomaly,
                gt_type=gt_type,
                cluster_id=cluster_of.get(sample_id, -1),
                cot_path=extract_plan_path(output),
            )
        )
    passed = sum(1 for record in results if record.score >= 1.0)
    print(
        f"[explore] {passed}/{len(results)} rollouts correct "
        f"({passed / max(len(results), 1):.3f}); "
        f"{sum(1 for r in results if r.cot_path)} carry a parseable plan"
    )
    return results


def score_output(output: str, gt_is_anomaly: bool, gt_type: Optional[str]) -> float:
    """1 / 0.5 / 0, the same grading the miner uses."""
    from library.typing_lite import score_trajectory

    label = {
        "has_anomaly": gt_is_anomaly,
        "anomaly_type": gt_type,
    }
    return score_trajectory(output, label)


# --------------------------------------------------------------------------- #
# ADD
# --------------------------------------------------------------------------- #


def add_candidates(
    clusters: Sequence[GapCluster],
    exploration: Sequence[ExplorationRecord],
    min_successes: int,
    max_candidates: int,
) -> List[Dict[str, Any]]:
    """ADD material, aggregated by the cluster's dominant type.

    A cluster of one sample can never reach the success floor on its own (one sample, four
    rollouts, deduplicated to one plan), yet small clusters of the same type are the same
    phenomenon. So the floor is applied to the pool of successful plans **per dominant
    type** across the kept clusters, and the mined entry is a path for that type.

    The floor itself is not negotiable: without it a single lucky rollout becomes a
    strategy, which is the failure mode the gap criteria exist to prevent.
    """
    kept_ids = {cluster.cluster_id: cluster for cluster in clusters if cluster.kept}
    successes = [
        record for record in exploration
        if record.score >= 1.0 and record.cot_path and record.cluster_id in kept_ids
    ]
    by_type: Dict[str, List[ExplorationRecord]] = {}
    for record in successes:
        key = kept_ids[record.cluster_id].dominant_type or "NORMAL"
        by_type.setdefault(key, []).append(record)

    candidates: List[Dict[str, Any]] = []
    for dominant_type, records in sorted(by_type.items(), key=lambda item: -len(item[1])):
        if len(records) < min_successes:
            continue
        # One plan per sample: four rollouts of one sample usually repeat each other, and
        # counting them separately would inflate the material and bias the miner towards
        # whichever sample the sampler happened to favour.
        seen: Dict[str, str] = {}
        for record in sorted(records, key=lambda r: r.sample_id):
            seen.setdefault(record.sample_id, record.cot_path)
        if len(seen) < 2:
            continue
        member_clusters = sorted({record.cluster_id for record in records})
        reference = kept_ids[member_clusters[0]]
        candidates.append(
            {
                "cluster": GapCluster(
                    cluster_id=reference.cluster_id,
                    sample_ids=sorted({sid for c in member_clusters
                                       for sid in kept_ids[c].sample_ids}),
                    share=sum(kept_ids[c].share for c in member_clusters),
                    oracle_success_rate=reference.oracle_success_rate,
                    dominant_type=dominant_type,
                    type_counts=reference.type_counts,
                    kept=True,
                    reason=f"aggregated over clusters {member_clusters} of type {dominant_type}",
                ),
                "paths": list(seen.values()),
                "scores": [1.0] * len(seen),
                "n_successes": len(records),
                "samples": sorted(seen),
                "member_clusters": member_clusters,
            }
        )
    candidates.sort(key=lambda item: -item["n_successes"])
    return candidates[:max_candidates]


def applicability_for_cluster(
    cluster: GapCluster,
    signatures: Mapping[str, Sequence[float]],
    probe_ids: Sequence[str],
    dimension_names: Sequence[str],
    top: int = 2,
) -> str:
    """Applicability draft from the cluster's ``sig`` mean difference.

    The HTML says the mined entry's applicability must be satisfiable on the cluster. The
    most defensible draft at that point is a statement of what distinguishes the cluster's
    samples from the rest of the probe set, so that is what gets rendered.
    """
    import statistics

    members = [sid for sid in cluster.sample_ids if sid in signatures]
    others = [sid for sid in probe_ids if sid in signatures and sid not in set(cluster.sample_ids)]
    if not members or not others:
        return ""
    deltas: List[Tuple[float, str, float, float]] = []
    for index, name in enumerate(dimension_names):
        member_values = [float(signatures[sid][index]) for sid in members]
        other_values = [float(signatures[sid][index]) for sid in others]
        member_mean = statistics.mean(member_values)
        other_mean = statistics.mean(other_values)
        spread = statistics.pstdev(other_values) or 1e-9
        deltas.append(
            (abs(member_mean - other_mean) / spread, name, member_mean, other_mean)
        )
    deltas.sort(reverse=True)
    picked = [item for item in deltas[:top] if item[0] >= 0.3]
    if not picked:
        return f"applies to the {cluster.dominant_type} gap cluster (no single dominant dimension)"
    phrases = [
        f"{name} {'higher' if member > other else 'lower'} than typical"
        f" ({member:.3f} vs {other:.3f})"
        for _, name, member, other in picked
    ]
    return f"applies to the {cluster.dominant_type} gap cluster where " + " and ".join(phrases)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def run(
    run_dir: pathlib.Path,
    profile: Any,
    dry_run: bool = False,
    max_new_entries: int = 1,
    stage: str = "all",
) -> Dict[str, Any]:
    from knowledge.eg_lite import EvidenceGraph, eg_config_from_profile, render_digest
    from library.cli import make_executor
    from library.prompts import ALLOWED_ANOMALY_TYPES, SITUATION, assemble_guidance
    from library.router_fit import load_scores, load_signatures
    from library.strategy import Library, Step, Strategy, truncate_by_rule

    library = Library.load(run_dir / "library_it0.json")
    strategy_ids = library.ids()
    scores, _, gt = load_scores(run_dir / "coverage_probe.jsonl", for_fitting=True)
    sample_ids = sorted({sample_id for (sample_id, _) in scores})
    signatures, names = load_signatures(run_dir / "eg.jsonl")
    sample_ids = [sid for sid in sample_ids if sid in signatures]

    print(f"[explore] probe samples={len(sample_ids)} library={strategy_ids}")
    gaps = find_gaps(scores, sample_ids, strategy_ids, gt)
    print(f"[explore] unsolved by every entry: {len(gaps)} ({len(gaps)/len(sample_ids):.3f})")

    clusters = cluster_gaps(
        gaps, signatures, scores, strategy_ids, gt,
        probe_size=len(sample_ids),
        k=int(profile.get("evolve.gap_kmeans_k") or 8),
        share_max=float(profile.get("evolve.gap_share_max") or 0.10),
        oracle_max=float(profile.get("evolve.gap_oracle_max") or 0.40),
    )
    kept = [cluster for cluster in clusters if cluster.kept]
    print(f"[explore] gap clusters={len(clusters)} kept={len(kept)}")
    for cluster in clusters:
        print(
            f"[explore]   C{cluster.cluster_id}: n={len(cluster.sample_ids)} "
            f"share={cluster.share:.3f} oracle={cluster.oracle_success_rate:.3f} "
            f"type={cluster.dominant_type} -> "
            f"{'keep' if cluster.kept else 'skip'}"
            + ("" if cluster.kept else f" ({cluster.reason})")
        )

    if dry_run:
        return {"gaps": len(gaps), "clusters": [c.to_dict() for c in clusters], "dry_run": True}

    # digests and raw records for the gap samples only: exploration needs the same
    # evidence block the library prompts use.
    from library.coverage_runner import build_sample_index

    index = build_sample_index(run_dir)
    eg_config = eg_config_from_profile(profile, run_dir)
    digests: Dict[str, str] = {}
    graphs: Dict[str, Any] = {}
    with (run_dir / "eg.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            if graph.sample_id in set(gaps):
                graphs[graph.sample_id] = graph
                digests[graph.sample_id] = render_digest(graph, eg_config)

    n_rollouts = int(profile.get("outer.rollout_n") or 4)
    from library.profile import read_float

    temperature = read_float(profile, "outer.rollout_temperature", 1.0)
    exploration: List[ExplorationRecord]
    if stage == "add":
        path = run_dir / "exploration.jsonl"
        if not path.exists():
            raise SystemExit(
                f"[explore] missing {path}\nfix: python -m library.explore --stage explore"
            )
        exploration = [
            ExplorationRecord(
                sample_id=row["sample_id"], seed=row["seed"], output=row["output"],
                score=row["score"], gt_is_anomaly=row["gt_is_anomaly"],
                gt_type=row["gt_type"], cluster_id=row.get("cluster_id", -1),
                cot_path=row.get("cot_path", ""),
            )
            for row in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        ]
        print(f"[explore] reusing {len(exploration)} rollouts from {path}")
        executor = None
    else:
        executor = make_executor(profile, temperature=temperature, max_tokens=8192)
        exploration = explore(
            gaps, index, signatures, gt, clusters,
            assemble_guidance(), ALLOWED_ANOMALY_TYPES, SITUATION, digests,
            n_rollouts=n_rollouts, temperature=temperature,
            executor=executor, score_fn=score_output,
        )
        (run_dir / "exploration.jsonl").write_text(
            "".join(
                json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
                for record in exploration
            ),
            encoding="utf-8",
        )

    per_cluster_success: Dict[int, Tuple[int, int]] = {}
    for record in exploration:
        correct, total = per_cluster_success.get(record.cluster_id, (0, 0))
        per_cluster_success[record.cluster_id] = (
            correct + (1 if record.score >= 1.0 else 0), total + 1
        )
    print("[explore] self-authored plan success per gap cluster:")
    for cluster in clusters:
        correct, total = per_cluster_success.get(cluster.cluster_id, (0, 0))
        print(
            f"[explore]   C{cluster.cluster_id} type={cluster.dominant_type} "
            f"n={len(cluster.sample_ids)} plans_correct={correct}/{total} "
            f"({'kept' if cluster.kept else 'skipped-by-share'})"
        )

    if stage == "explore":
        print("[explore] stage=explore: stopping before ADD "
              "(run --stage add in a fresh process)")
        return {"gap_samples": len(gaps), "exploration_total": len(exploration)}

    candidates = add_candidates(
        clusters, exploration,
        min_successes=int(profile.get("evolve.gap_min_success_trajectories") or 5),
        max_candidates=max_new_entries,
    )
    print(f"[explore] ADD candidates={len(candidates)}")

    added: List[Dict[str, Any]] = []
    if candidates:
        from library.gvm import ClusterSelectionConfig, RationaleEmbedder, mine_group

        # Mining runs in its own process: a second LLMClient inside the process that
        # already tore one down cannot re-create the multiprocessing manager.
        if executor is None:
            executor = make_executor(profile, temperature=0.7, max_tokens=4096)
        client = executor.client
        embedder = RationaleEmbedder("LLMs/Qwen3-Embedding-8B")
        try:
            for position, candidate in enumerate(candidates, start=1):
                cluster = candidate["cluster"]
                draft = applicability_for_cluster(
                    cluster, signatures, sample_ids, names
                )
                print(
                    f"[explore] ADD from C{cluster.cluster_id}: "
                    f"{len(candidate['paths'])} self-authored plans, draft={draft[:70]!r}"
                )
                mined = mine_group(
                    group_key=f"S0-cluster-{cluster.cluster_id}",
                    trajectories=candidate["paths"],
                    scores=candidate["scores"],
                    llm_client=client,
                    config=ClusterSelectionConfig(),
                    embedder=embedder,
                    max_steps=int(profile.get("library.max_steps") or 8),
                    max_words=int(profile.get("library.max_words_per_step") or 8),
                )
                strategy = Strategy(
                    strategy_id=f"A{position}",
                    name=f"self-authored plan (gap C{cluster.cluster_id})",
                    applicability=draft or mined.applicability_draft,
                    steps=[
                        Step(index=index, text=text, modality="X")
                        for index, text in enumerate(mined.optimized_steps)
                    ],
                    signature_d1=f"S0C{cluster.cluster_id}",
                    source_operator="add",
                    parent_ids=[S0_ID],
                    group_key=f"S0C{cluster.cluster_id}",
                    group_success_rate=mined.group_success_rate,
                )
                library.strategies.append(strategy)
                added.append(
                    {
                        "strategy_id": strategy.strategy_id,
                        "cluster_id": cluster.cluster_id,
                        "cluster_size": len(cluster.sample_ids),
                        "n_plans": len(candidate["paths"]),
                        "steps": list(mined.optimized_steps),
                        "applicability": strategy.applicability,
                        "applicability_draft_from_miner": mined.applicability_draft,
                    }
                )
        finally:
            embedder.close()
            executor.close()
    else:
        added_reason = (
            "no gap cluster produced enough correct self-authored plans; "
            "recorded as no_candidate instead of manufacturing an edit"
        )
        print(f"[explore] {added_reason}")
        added_reason = added_reason

    # S0 is a permanent entry, exactly as the HTML has it.
    if S0_ID not in library.ids():
        library.strategies.append(s0_entry())
        print(f"[explore] added {S0_ID} as a permanent entry")

    capped, dropped = truncate_by_rule(library)
    if dropped:
        print(f"[explore] entry cap forced dropping {dropped}")

    out = run_dir / "library_it1.json"
    capped.version = 1
    capped.round_index = 1
    capped.save(out)
    rendered = run_dir / "library_it1_rendered.txt"
    text, budget_report = capped.render_budgeted(budget=int(profile.get("library.prompt_token_budget") or 1500))
    rendered.write_text(text + "\n", encoding="utf-8")

    payload = {
        "round": 1,
        "probe_samples": len(sample_ids),
        "gap_samples": len(gaps),
        "gap_share": round(len(gaps) / max(len(sample_ids), 1), 4),
        "clusters": [cluster.to_dict() for cluster in clusters],
        "clusters_kept": len(kept),
        "rollouts_per_sample": n_rollouts,
        "rollout_temperature": temperature,
        "exploration_correct": sum(1 for r in exploration if r.score >= 1.0),
        "exploration_total": len(exploration),
        "add_candidates": len(candidates),
        "added": added,
        "per_cluster_exploration": {
            str(cluster.cluster_id): {
                "type": cluster.dominant_type,
                "kept": cluster.kept,
                "plans": per_cluster_success.get(cluster.cluster_id, (0, 0))[1],
                "correct": per_cluster_success.get(cluster.cluster_id, (0, 0))[0],
            }
            for cluster in clusters
        },
        "s0_entry": S0_ID in capped.ids(),
        "s0_max_sft_share": S0_MAX_SFT_SHARE,
        "library_hash": capped.hash(),
        "strategies": capped.ids(),
        "dropped": dropped,
        "rendered_tokens": budget_report.get("tokens"),
        "note": (
            "ADD material is successful self-authored plans on gap samples, not an "
            "abstraction of targets the model already gets right"
        ),
    }
    (run_dir / "exploration_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[explore] wrote {out} hash={capped.short_hash()} entries={capped.ids()}")
    print(f"[explore] rendered {budget_report.get('tokens')} tokens")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-new-entries", type=int, default=1)
    parser.add_argument(
        "--stage", default="all", choices=("all", "explore", "add"),
        help="explore writes exploration.jsonl; add mines from it in a fresh process",
    )
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    if not args.dry_run:
        profile.require_gpu("outer")
    run(
        pathlib.Path(args.run_dir), profile,
        dry_run=args.dry_run, max_new_entries=args.max_new_entries,
        stage=args.stage,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
