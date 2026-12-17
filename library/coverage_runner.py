"""Driver for the coverage matrix and the five-group ablation.

The matrix code in :mod:`library.coverage` is GPU-free on purpose. This module is the
part that renders prompts, runs the executor and writes the artifacts, so the scoring
rules stay testable without a model.

Two prompt shapes, never interchangeable:

``cover``  evidence first, library last. Forced selection, ``samples_per_cell`` seeds.
           Used only for the coverage matrix.
``eval``   task + K1 + digest + library + evidence. Used for the ablation, the blind
           solve, the SFT targets and every evaluation.

The cache key includes ``block_order`` and ``select_mode``, so a cell measured under one
shape is never reused for the other.

    python -m library.coverage_runner --stage cover --profile 2gpu
    python -m library.coverage_runner --stage null-cover --split val --profile 2gpu
    python -m library.coverage_runner --stage ablation --profile 2gpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.prompts import (  # noqa: E402
    ABLATION_GROUPS,
    ALLOWED_ANOMALY_TYPES,
    SITUATION,
    PromptSpec,
    assemble_guidance,
    build_group_prompt,
    build_prompt,
    prompt_cache_key,
    template_hash,
)
from library.strategy import Library, GLOBAL_ENTRY_ID  # noqa: E402


@dataclass
class PromptBuilder:
    """Renders one coverage cell. Exposes ``spec_for`` so the key and prompt agree."""

    block_order: str
    select_mode: str
    template_hash: str
    library_hash: str
    library_version: int
    digest_version: str
    guidance: str
    allowed_types: Sequence[str]
    situation: str
    records: Dict[str, Mapping[str, Any]]
    digests: Dict[str, str]

    def spec_for(self, strategy: Any, seed: int, sample_id: str = "") -> PromptSpec:
        # A cover cell renders one strategy and nothing else, so the cell depends on that
        # strategy's own hash. Including the whole-library hash would invalidate 1440
        # identical cells every time an unrelated entry is added.
        digest = self.digests.get(sample_id, "") if sample_id else ""
        return PromptSpec(
            block_order=self.block_order,
            select_mode=self.select_mode,
            strategy_id=strategy.strategy_id,
            fallback_id=GLOBAL_ENTRY_ID,
            template_hash=self.template_hash,
            library_hash="",
            library_version=self.library_version if self.block_order == "eval" else 0,
            digest_version=self.digest_version,
            digest_hash=hashlib.sha1(digest.encode("utf-8")).hexdigest()[:12],
        )

    def build(self, sample: Mapping[str, Any], strategy: Any, seed: int) -> str:
        """One forced-strategy prompt under the cover shape.

        Per Implement.md, the cover shape puts the evidence first and the library after it,
        so every strategy of one sample shares a prefix and the vLLM prefix cache works.
        The digest is included: without it the cover shape would measure a different prompt
        from the one group D uses, and the matrix would not describe the deployed system.
        """
        sample_id = str(sample.get("sample_id") or "")
        record = self.records[sample_id]
        single = (
            "### Candidate Analysis Strategies\n"
            f"- {strategy.strategy_id} ({strategy.name})\n"
            f"  applies when: {strategy.applicability}\n"
            + "\n".join(
                f"  {step.index + 1}. {step.render()}" for step in strategy.steps
            )
            + f"\n\nYou are being evaluated on strategy {strategy.strategy_id}. "
            f"Instantiate exactly these steps in this order before concluding, and cite "
            f"the evidence IDs each step reads."
        )
        return build_prompt(
            record,
            self.guidance,
            self.allowed_types,
            self.situation,
            self.spec_for(strategy, seed, sample_id=sample_id),
            library_block=single,
            digest_block=self.digests.get(sample_id, ""),
        )


def _dataset_for_run(run_dir: pathlib.Path) -> str:
    mpath = run_dir / "split_manifest.json"
    if mpath.exists():
        try:
            raw = json.loads(mpath.read_text(encoding="utf-8"))
            if raw.get("dataset"):
                return str(raw["dataset"])
        except Exception:
            pass
    return "aiops2022"


def load_inputs(
    run_dir: pathlib.Path,
    library_path: Optional[pathlib.Path] = None,
) -> Tuple[Library, Dict[str, Mapping[str, Any]], Dict[str, str], Dict[str, str]]:
    """Library, raw evidence records, rendered digests and signatures, all by sample_id."""
    from knowledge.eg_lite import EvidenceGraph, _default_evidence_path, load_records, render_digest

    dataset = _dataset_for_run(run_dir)
    library = Library.load(library_path or (run_dir / "library_it0.json"))
    records = {
        str(record.get("window_start")): record
        for record in load_records(_default_evidence_path(dataset, "train"), "train")
    }
    by_start: Dict[str, Mapping[str, Any]] = {}
    digests: Dict[str, str] = {}
    signatures: Dict[str, Sequence[float]] = {}
    with (run_dir / "eg.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            by_start[graph.sample_id] = graph
    return library, by_start, digests, signatures


def stratify_entries(entries: Any, budget: int, seed: int) -> List[Any]:
    """Deterministic stratified draw of ``budget`` entries from a pool.

    Proportional largest-remainder allocation over the five ground-truth layers, then a
    seeded ordering inside each layer. Same pool + same seed -> same draw, so a re-run
    reuses the cache instead of reshuffling the probe set.
    """
    import hashlib
    from collections import Counter

    entries = list(entries)
    if budget <= 0 or budget >= len(entries):
        return entries
    pooled = Counter(entry.stratum for entry in entries)
    total = sum(pooled.values())
    exact = {name: budget * count / total for name, count in pooled.items()}
    allocation = {name: int(value) for name, value in exact.items()}
    remainder = budget - sum(allocation.values())
    order = sorted(
        exact,
        key=lambda name: (-(exact[name] - allocation[name]), name),
    )
    for name in order[:remainder]:
        allocation[name] += 1

    chosen: List[Any] = []
    for name, quota in allocation.items():
        layer = [entry for entry in entries if entry.stratum == name]
        layer.sort(
            key=lambda entry: hashlib.sha1(
                f"{seed}:probe:{entry.sample_id}".encode("utf-8")
            ).hexdigest()
        )
        chosen.extend(layer[:quota])
    chosen.sort(key=lambda entry: entry.sample_id)
    return chosen


def build_sample_index(run_dir: pathlib.Path) -> Dict[str, Mapping[str, Any]]:
    """``sample_id -> context-evidence record`` for every row of the training pool."""
    from knowledge.eg_lite import (
        _default_evidence_path,
        load_records,
        sample_id_for,
    )

    dataset = _dataset_for_run(run_dir)
    index: Dict[str, Mapping[str, Any]] = {}
    for record in load_records(_default_evidence_path(dataset, "train"), "train"):
        index[sample_id_for(record)] = record
    return index


def run_cover(
    run_dir: pathlib.Path,
    profile: Any,
    split: str = "probe",
    limit: int = 0,
    dry_run: bool = False,
    executor_config: Any = None,
    library_path: Optional[pathlib.Path] = None,
    library_override: Optional[Any] = None,
    out_suffix: str = "",
    stage_label: str = "cover",
) -> Dict[str, Any]:
    """Fill the coverage matrix for one split.

    ``library_override`` and ``out_suffix`` are how the permutation null control reuses
    this loop: same samples, same digests, same prompt shape, a different set of entries
    and a different cache file. Two shapes would make the oracle comparison measure the
    prompt instead of the library.
    """
    from knowledge.eg_lite import EvidenceGraph, eg_config_from_profile, render_digest
    from library.coverage import summarize, write_coverage
    from library.split import SplitManifest

    library, graphs, _, _ = load_inputs(run_dir, library_path)
    if library_override is not None:
        library = library_override
    eg_config = eg_config_from_profile(profile, run_dir)
    index = build_sample_index(run_dir)
    manifest = SplitManifest.load(run_dir / "split_manifest.json")

    if split == "probe":
        # The manifest holds the full D_probe pool (480). A profile draws a budget from it,
        # and the draw must be stratified: taking the first N in file order gave a set that
        # was 13% anomalous instead of 44%, which changes every per-entry F1 on D_probe and
        # therefore which entry R0 freezes to.
        entries = stratify_entries(
            manifest.probe_entries(),
            int(profile.get("coverage.probe_size") or 0),
            manifest.seed,
        )
    elif split == "val":
        entries = manifest.by_split("val")
    else:
        entries = manifest.by_split("test")
    if limit:
        entries = entries[:limit]

    samples = []
    digests: Dict[str, str] = {}
    for entry in entries:
        record = index.get(entry.sample_id)
        if record is None:
            continue
        samples.append(
            {
                "sample_id": entry.sample_id,
                "gt_is_anomaly": entry.label_has_anomaly,
                "gt_type": entry.anomaly_type,
                "split": split,
            }
        )
        digests[entry.sample_id] = render_digest(
            EvidenceGraph.from_dict(graphs[entry.sample_id].to_dict()), eg_config
        )

    seeds = range(int(profile.get("coverage.samples_per_cell") or 1))
    builder = PromptBuilder(
        block_order="cover",
        select_mode="forced",
        template_hash=template_hash(),
        library_hash=library.hash(),
        library_version=library.version,
        digest_version=library.digest_version,
        guidance=assemble_guidance(),
        allowed_types=ALLOWED_ANOMALY_TYPES,
        situation=SITUATION,
        records=index,
        digests=digests,
    )
    cells = len(samples) * len(library.strategies) * len(seeds)
    print(
        f"[{stage_label}] split={split} samples={len(samples)} "
        f"strategies={len(library.strategies)} seeds={list(seeds)} cells={cells}"
    )
    out = run_dir / f"coverage_{split}{out_suffix}.jsonl"
    if dry_run:
        sample_prompt = builder.build(samples[0], library.strategies[0], 0)
        print(f"[{stage_label}] dry run: first prompt is {len(sample_prompt)} chars")
        return {"cells": cells, "dry_run": True}

    from library.coverage import evaluate
    from library.prompts import PromptSpec

    executor = _make_executor(profile, executor_config)
    started = time.time()
    try:
        run = evaluate(
            samples=samples,
            library=library,
            split=split,
            prompt_builder=builder,
            executor=executor,
            cfg={"dataset_split_hash": manifest.seed},
            seeds=tuple(seeds),
            cache_path=out,
        )
    finally:
        executor.close()
    write_coverage(out, run.records)
    summary = summarize(run, library)
    summary["elapsed_seconds"] = round(time.time() - started, 1)
    summary["split"] = split
    summary["digest_version"] = eg_config.digest_version
    summary["executor_model"] = str(
        profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B"
    )
    (run_dir / f"coverage_{split}{out_suffix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[{stage_label}] wrote {out} "
        f"({len(run.records)} rows, {summary['elapsed_seconds']}s)"
    )
    print(
        f"[cover] reused={run.reuse_count} generated={run.generated_count} "
        f"parse_failures={run.parse_failures} prefill_miss={summary['prefill_miss_rate']}"
    )
    for strategy_id, info in summary["strategies"].items():
        if not info.get("n"):
            print(f"[cover]   {strategy_id}: no cells")
            continue
        print(
            f"[cover]   {strategy_id}: ad_success={info['ad_success_rate']} "
            f"composite={info['mean_composite_score']} n={info['n']}"
        )
    return summary


def run_ablation(
    run_dir: pathlib.Path,
    profile: Any,
    limit: int = 0,
    dry_run: bool = False,
    executor_config: Any = None,
    library_path: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Run groups A-E for real on D_val and score each one."""
    from helper.prompt import LIB_EMPTY_LIBRARY
    from knowledge.eg_lite import eg_config_from_profile, render_digest, EvidenceGraph
    from library.coverage import parse_output
    from library.metrics import SamplePrediction, evaluate as evaluate_metrics
    from library.profile import read_float, read_int
    from library.split import SplitManifest

    library, graphs, _, _ = load_inputs(run_dir, library_path)
    index = build_sample_index(run_dir)
    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    eg_config = eg_config_from_profile(profile, run_dir)
    r0_path = run_dir / "r0_choice.json"
    r0_id = (
        json.loads(r0_path.read_text(encoding="utf-8")).get("r0")
        if r0_path.exists()
        else GLOBAL_ENTRY_ID
    )
    r0 = library.get(r0_id) or library.get(GLOBAL_ENTRY_ID)
    router = None
    router_path = run_dir / "router.json"
    if router_path.exists():
        from library.router import Router

        router = Router.load(router_path)
    print(
        f"[ablation] R0={r0.strategy_id} groups={list(ABLATION_GROUPS)} "
        f"router={'loaded' if router is not None else 'none (C/D fall back to R0)'}"
    )

    # A limited ablation must still be representative: slicing the manifest in file order
    # gave a 120-row subset that was overwhelmingly NORMAL, which moved group E's ad_f1
    # from 28pp to 67pp between two runs and made the first read meaningless.
    entries = stratify_entries(manifest.by_split("val"), limit or 0, manifest.seed)
    guidance = assemble_guidance()
    library_text = library.render()
    r0_text = Library(strategies=[r0]).render()
    base_spec = PromptSpec(
        block_order="eval",
        select_mode="forced",
        strategy_id=r0.strategy_id,
        fallback_id=GLOBAL_ENTRY_ID,
        template_hash=template_hash(),
        library_hash=library.hash(),
        library_version=library.version,
        digest_version=eg_config.digest_version,
    )

    from knowledge.eg_lite import graph_vector_for_dimensions, render_digest_with_p1
    from library.rules import RuleSet

    p1_rules = (
        list(RuleSet.load(run_dir / "knowledge_rules.json").rules)
        if eg_config.digest_version == "digest-p1" and (run_dir / "knowledge_rules.json").exists()
        else []
    )
    prompts: Dict[str, List[str]] = {group: [] for group in ABLATION_GROUPS}
    sample_order: List[str] = []
    digests: Dict[str, str] = {}
    for entry in entries:
        record = index.get(entry.sample_id)
        if record is None:
            continue
        graph = graphs[entry.sample_id]
        routed_spec = base_spec
        router_probs = None
        if router is not None:
            vec = graph_vector_for_dimensions(graph, getattr(router, "dimension_names", None))
            decision = router.route(entry.sample_id, vec)
            router_probs = decision.probabilities
        digest = render_digest_with_p1(
            EvidenceGraph.from_dict(graph.to_dict()),
            eg_config,
            p1_rules,
            router_probs=router_probs,
        )
        digests[entry.sample_id] = digest
        sample_order.append(entry.sample_id)
        if router is not None:
            if decision.branch == "guard":
                routed_spec = PromptSpec(
                    block_order="eval",
                    select_mode="self",
                    strategy_id="",
                    fallback_id="",
                    template_hash=base_spec.template_hash,
                    library_hash=base_spec.library_hash,
                    library_version=base_spec.library_version,
                    digest_version=base_spec.digest_version,
                )
            else:
                routed_spec = PromptSpec(
                    block_order="eval",
                    select_mode="forced",
                    strategy_id=decision.primary or r0.strategy_id,
                    fallback_id=decision.fallback or GLOBAL_ENTRY_ID,
                    template_hash=base_spec.template_hash,
                    library_hash=base_spec.library_hash,
                    library_version=base_spec.library_version,
                    digest_version=base_spec.digest_version,
                )
        for group in ABLATION_GROUPS:
            group_spec = routed_spec if group in ("C", "D") else base_spec
            prompts[group].append(
                build_group_prompt(
                    group, record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION,
                    group_spec, library_text, r0_text, digest,
                )
            )

    from library.ablation import assert_controlled
    control = assert_controlled(
        {group: prompts[group][0] for group in ABLATION_GROUPS} if sample_order else {},
        library_text, digests.get(sample_order[0], "") if sample_order else "",
        r0_text, LIB_EMPTY_LIBRARY,
    )
    print(f"[ablation] controlled blocks: {control['identical_after_stripping']}")
    total = sum(len(value) for value in prompts.values())
    print(f"[ablation] {len(sample_order)} samples x {len(ABLATION_GROUPS)} groups = {total} prompts")
    if dry_run:
        return {"prompts": total, "dry_run": True, "control": control}

    executor = _make_executor(profile, executor_config)
    results: Dict[str, Any] = {}
    try:
        for group in ABLATION_GROUPS:
            started = time.time()
            outputs = executor.generate(prompts[group])
            preds: List[SamplePrediction] = []
            for sample_id, output in zip(sample_order, outputs):
                entry = next(item for item in entries if item.sample_id == sample_id)
                predicted, pred_type, _, _ = parse_output(output)
                preds.append(
                    SamplePrediction(
                        sample_id=sample_id,
                        pred_is_anomaly=predicted,
                        pred_type=pred_type,
                        gt_is_anomaly=entry.label_has_anomaly,
                        gt_type=entry.anomaly_type,
                        date=entry.date,
                        block_order="eval",
                        select_mode="forced",
                        source=f"group_{group}",
                    )
                )
            report = evaluate_metrics(preds, normal_weight=manifest.normal_weight)
            from library.metrics import save_preds

            save_preds(run_dir / f"preds_group_{group}.jsonl", preds)
            results[group] = {
                "quad": report.primary.to_dict(),
                "unweighted": report.unweighted.to_dict(),
                "effective_normal_weight": round(report.effective_normal_weight, 6),
                "normal_fpr": round(report.normal_fpr, 6),
                "per_type": report.per_type,
                "n": report.n,
                "precision": report.precision,
                "recall": report.recall,
                "normal_false_positives": report.normal_false_positives,
                "class_a_type_none": report.class_a_type_none,
                "source": "real",
                "elapsed_seconds": round(time.time() - started, 1),
                "profile": profile.name,
            }
            print(
                f"[ablation] {group}: " + report.primary.show()
                + f" a_none={report.class_a_type_none.get('count', 0)}"
            )
    finally:
        executor.close()

    payload = {
        "profile": profile.name,
        "n_val_rows": len(sample_order),
        "r0": r0.strategy_id,
        "routed_groups": ["C", "D"] if router is not None else [],
        "library_hash": library.hash(),
        "digest_version": eg_config.digest_version,
        "executor_model": str(
            profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B"
        ),
        "decoding": {
            "temperature": read_float(profile, "coverage.temperature", 0.0),
            "top_p": read_float(profile, "eval.top_p", 1.0),
            "max_tokens": read_int(profile, "eval.max_tokens", 4096),
            "samples_per_cell": read_int(profile, "coverage.samples_per_cell", 1),
        },
        "groups": results,
        "control": control,
        "group_definition": {
            "A": "R0 only, no digest",
            "B": "R0 only, digest",
            "C": "library + routing, no digest",
            "D": "library + routing, digest",
            "E": "no library, digest",
        },
    }
    (run_dir / "ablation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        meta["ablation_used_digest_version"] = eg_config.digest_version
        meta["ablation_library_hash"] = library.hash()
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"[ablation] wrote {run_dir / 'ablation.json'} "
        f"(digest={eg_config.digest_version})"
    )
    return payload


def run_digest_ab(
    run_dir: pathlib.Path,
    profile: Any,
    version: str,
    limit: int = 0,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Group E only: task + guidance + digest + evidence, no strategy block.

    This isolates the digest. Same samples, same executor, same decoding, and the only
    difference between two runs is ``eg.digest_version``, which is also part of the
    coverage cache key, so a v1 cell can never be reused for a v2 run.
    """
    from knowledge.eg_lite import EvidenceGraph, eg_config_from_profile, render_digest
    from library.coverage import ExecutorConfig, parse_output
    from library.metrics import SamplePrediction, evaluate as evaluate_metrics, save_preds
    from library.prompts import build_group_prompt
    from library.split import SplitManifest

    # The digest version is a property of this run, not of the profile file: the A/B
    # deliberately varies it while everything else stays fixed.
    eg_config = eg_config_from_profile(profile, run_dir)
    eg_config.digest_version = version

    from library.coverage_runner import build_sample_index

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    index = build_sample_index(run_dir)
    entries = stratify_entries(manifest.by_split("val"), limit or 0, manifest.seed)

    digests: Dict[str, str] = {}
    graphs: Dict[str, Any] = {}
    with (run_dir / "eg.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            graphs[graph.sample_id] = graph
    # eg.jsonl does not carry the raw record, so rebuild the graph from the evidence to
    # render a v2 digest (which re-reads series at the lookahead minute).
    from knowledge import signals as S
    from knowledge.eg_lite import build_eg
    from knowledge.eg_lite import _default_evidence_path, load_records, sample_id_for

    by_id = {sample_id_for(record): record for record in load_records(
        _default_evidence_path("aiops2022", "train"), "train")}
    for entry in entries:
        record = by_id.get(entry.sample_id)
        if record is None:
            continue
        digests[entry.sample_id] = render_digest(build_eg(record, eg_config), eg_config)
    _ = S

    guidance = assemble_guidance()
    from library.prompts import PromptSpec
    spec = PromptSpec(
        block_order="eval", select_mode="self", template_hash=template_hash(),
        digest_version=version,
    )
    prompts: List[str] = []
    sample_order: List[str] = []
    for entry in entries:
        record = index.get(entry.sample_id)
        if record is None:
            continue
        sample_order.append(entry.sample_id)
        prompts.append(
            build_group_prompt(
                "E", record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION, spec,
                library_text="", r0_text="", digest_text=digests[entry.sample_id],
            )
        )
    print(f"[digest-ab] version={version} samples={len(prompts)}")
    if dry_run:
        return {"version": version, "samples": len(prompts), "dry_run": True}

    executor = _make_executor(profile)
    try:
        outputs = executor.generate(prompts)
    finally:
        executor.close()

    entry_by_id = {entry.sample_id: entry for entry in entries}
    preds: List[SamplePrediction] = []
    for sample_id, output in zip(sample_order, outputs):
        entry = entry_by_id[sample_id]
        predicted, pred_type, _, _ = parse_output(output)
        preds.append(
            SamplePrediction(
                sample_id=sample_id,
                pred_is_anomaly=predicted,
                pred_type=pred_type,
                gt_is_anomaly=entry.label_has_anomaly,
                gt_type=entry.anomaly_type,
                date=entry.date,
                block_order="eval",
                select_mode="self",
                source=f"digest_{version}",
            )
        )
    report = evaluate_metrics(preds, normal_weight=manifest.normal_weight)
    save_preds(run_dir / f"preds_digest_{version}.jsonl", preds)
    payload = {
        "digest_version": version,
        "profile": profile.name,
        "n": report.n,
        "quad": report.primary.to_dict(),
        "unweighted": report.unweighted.to_dict(),
        "effective_normal_weight": round(report.effective_normal_weight, 6),
        "normal_fpr": round(report.normal_fpr, 6),
        "per_type": report.per_type,
        "precision": report.precision,
        "recall": report.recall,
        "normal_false_positives": report.normal_false_positives,
        "illegal_types": report.illegal_types,
        "class_a_type_none": report.class_a_type_none,
        "digest_lines_mean": round(
            sum(len(d.split(chr(10))) for d in digests.values()) / max(len(digests), 1), 2
        ),
    }
    (run_dir / f"digest_ab_{version}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[digest-ab] {version}: " + report.primary.show())
    print(
        f"[digest-ab] precision={report.precision:.3f} recall={report.recall:.3f} "
        f"FP={report.normal_false_positives} "
        f"a_none={report.class_a_type_none.get('count', 0)}"
    )
    return payload


def run_null_cover(
    run_dir: pathlib.Path,
    profile: Any,
    split: str = "val",
    limit: int = 0,
    dry_run: bool = False,
    executor_config: Any = None,
    library_path: Optional[pathlib.Path] = None,
    n_variants: int = 5,
    seed: int = 20261207,
) -> Dict[str, Any]:
    """The permutation null control: R0's steps in five different orders.

    A library whose oracle does not beat this null has no evidence that the *path*
    carries information -- any ordering of the same probes scores as well, so the
    oracle gain over the real entries would be prompt perturbation. The null keeps the
    same samples, digests and prompt shape as the real matrix; only the entries differ.
    """
    from library.strategy import Library, permute_strategy_steps

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    r0_path = run_dir / "r0_choice.json"
    if not r0_path.exists():
        raise SystemExit(
            f"[cover-null] missing {r0_path}\n"
            f"fix: python -m library.router_fit --run-dir {run_dir}"
        )
    r0_id = json.loads(r0_path.read_text(encoding="utf-8")).get("r0")
    base = library.get(str(r0_id)) if r0_id else None
    if base is None:
        raise SystemExit(
            f"[cover-null] R0 {r0_id!r} is not in {library_path or 'library_it0.json'}\n"
            f"fix: rerun library.router_fit on the current library"
        )
    variants = permute_strategy_steps(base, n_variants=n_variants, seed=seed)
    if not variants:
        raise SystemExit(
            f"[cover-null] {base.strategy_id} has {len(base.steps)} step(s); "
            "a permutation null needs at least two"
        )
    null_library = Library(
        strategies=variants,
        max_strategies=max(len(variants), library.max_strategies),
        max_steps=library.max_steps,
        max_words=library.max_words,
        prompt_token_budget=library.prompt_token_budget,
        version=library.version,
        round_index=library.round_index,
        digest_version=library.digest_version,
    )
    print(
        f"[cover-null] R0={base.strategy_id} steps={len(base.steps)} "
        f"variants={[strategy.strategy_id for strategy in variants]} seed={seed}"
    )
    result = run_cover(
        run_dir,
        profile,
        split,
        limit,
        dry_run,
        executor_config=executor_config,
        library_path=library_path,
        library_override=null_library,
        out_suffix="_null",
        stage_label="cover-null",
    )
    if not dry_run:
        summary_path = run_dir / f"coverage_{split}_null_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["null_control"] = {
            "source_strategy": base.strategy_id,
            "permutation_ids": [strategy.strategy_id for strategy in variants],
            "n_variants": len(variants),
            "seed": seed,
            "policy": (
                "same steps, same modalities, permuted order; same samples, digests and "
                "prompt shape as coverage_{split}.jsonl"
            ).format(split=split),
        }
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return result


def _make_executor(profile: Any, executor_config: Any = None) -> Any:
    from library.coverage import Executor, ExecutorConfig
    from library.profile import read_float, read_int

    config = executor_config or ExecutorConfig(
        model_path=str(profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B"),
        temperature=read_float(profile, "coverage.temperature", 0.0),
        top_p=read_float(profile, "eval.top_p", 1.0),
        max_tokens=read_int(profile, "eval.max_tokens", 4096),
        gpus_per_model=max(1, int(profile.get("sft.per_device_bs") and 1 or 1)) * 1,
        batch_size=read_int(profile, "eval.batch_size", 64),
    )
    # One model instance spanning every visible card.
    config.gpus_per_model = profile.gpu_count or 1
    return Executor(config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", required=True, choices=("cover", "null-cover", "ablation", "digest-ab")
    )
    parser.add_argument(
        "--null-variants", type=int, default=5,
        help="permutations of R0 for --stage null-cover",
    )
    parser.add_argument("--variant", default=None, help="digest version for digest-ab")
    parser.add_argument(
        "--split", default=None, choices=("probe", "val"),
        help="default probe; null-cover defaults to val, the split H1 is judged on",
    )
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--library", default=None,
                        help="library json; default results/lib/r0/library_it0.json")
    parser.add_argument("--model-path", default=None,
                        help="executor override for outer rounds (pi_r)")
    args = parser.parse_args()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    if args.model_path:
        profile.params["dataset_llm_path"] = args.model_path
    if not args.dry_run:
        profile.require_gpu(args.stage)
    run_dir = pathlib.Path(args.run_dir)
    split = args.split or ("val" if args.stage == "null-cover" else "probe")
    library_path = pathlib.Path(args.library) if args.library else None
    if args.stage == "digest-ab":
        if not args.variant:
            parser.error("--variant digest-lite-1|digest-lite-2 is required for digest-ab")
        run_digest_ab(run_dir, profile, args.variant, args.limit, args.dry_run)
        return 0
    if args.stage == "null-cover":
        run_null_cover(
            run_dir,
            profile,
            split,
            args.limit,
            args.dry_run,
            library_path=library_path,
            n_variants=args.null_variants,
        )
    elif args.stage == "cover":
        run_cover(run_dir, profile, split, args.limit, args.dry_run,
                  library_path=library_path)
    else:
        run_ablation(run_dir, profile, args.limit, args.dry_run,
                     library_path=library_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
