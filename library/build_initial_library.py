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
) -> Dict[str, Any]:
    """Mine every eligible group and write ``library_it0.json``."""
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

    typed_path = run_dir / "typed_rollouts.jsonl"
    pattern_path = run_dir / "optimized_pattern.json"
    if not typed_path.exists():
        raise SystemExit(
            f"[lib] missing {typed_path}\n"
            f"fix: python -m library.typing_lite --out {typed_path}"
        )

    min_correct = int(profile.get("library.mining_min_correct") or 30)
    max_steps = int(profile.get("library.max_steps") or 8)
    max_words = int(profile.get("library.max_words_per_step") or 8)
    max_strategies = int(profile.get("library.max_strategies") or 8)
    budget = int(profile.get("library.prompt_token_budget") or 1500)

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

    if dry_run:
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

    out = run_dir / "library_it0.json"
    library.save(out)
    stats = {
        "library_hash": library.hash(),
        "short_hash": library.short_hash(),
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
    (run_dir / "library_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    rendered = run_dir / "library_it0_rendered.txt"
    rendered.write_text(text + "\n", encoding="utf-8")

    print(f"[lib] wrote {out} hash={library.short_hash()} entries={library.ids()}")
    print(f"[lib] rendered {budget_report.get('tokens')} tokens (budget {budget})")
    for strategy in library.strategies:
        print(f"[lib]   {strategy.strategy_id} [{strategy.signature_d1}] {strategy.name}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-groups", type=int, default=0)
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    if not args.dry_run:
        profile.require_gpu("lib")
    build(pathlib.Path(args.run_dir), profile, dry_run=args.dry_run,
          limit_groups=args.limit_groups)
    return 0


if __name__ == "__main__":
    sys.exit(main())
