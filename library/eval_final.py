"""Stage 6 / stage 9: D_val evaluation and the single final test evaluation.

Two entry points, deliberately different:

``eval_val``   may be called as often as a round needs. It builds the library-shaped
               prompt for D_val, runs the existing evaluator twice (``forced`` and
               ``self``), and writes predictions plus metrics for the round.
``eval_test``  requires ``FINAL_TEST=1``, counts itself in ``run_meta.json`` and refuses
               a second call. It is the only place the test split is read.

Both use the deployment prompt shape: ``task + K1 + digest + library + evidence``,
``block_order=eval``. ``forced`` prefills ``[Select] primary <frozen route>``; ``self``
does not, and is the shape Gate B judges.

    python -m library.eval_final --split val  --mode both
    python -m library.eval_final --build-only --split val --mode both
    FINAL_TEST=1 python -m library.eval_final --split test --mode self
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SETTING_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


@dataclass
class EvalRow:
    sample_id: str
    date: str
    split: str
    mode: str
    branch: str
    prompt: str
    label: Dict[str, Any]
    route_primary: Optional[str]
    route_fallback: Optional[str]
    library_hash: str
    digest_version: str
    system: str = ""
    timeseries: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        # ``timeseries`` stays empty: the prompt is already filled, and the evaluator's
        # strict filler requires placeholder count == timeseries length.
        payload = {
            "sample_id": self.sample_id,
            "date": self.date,
            "split": self.split,
            "input": self.prompt,
            "output": "",
            "label": self.label,
            "timeseries": [],
            "mode": self.mode,
            "branch": self.branch,
            "route_primary": self.route_primary,
            "route_fallback": self.route_fallback,
            "library_hash": self.library_hash,
            "digest_version": self.digest_version,
        }
        if self.system.strip():
            payload["system"] = self.system
        return payload


# --------------------------------------------------------------------------- #
# dataset construction
# --------------------------------------------------------------------------- #


def _records_for_split(split: str) -> List[Mapping[str, Any]]:
    from knowledge.eg_lite import _default_evidence_path, load_records

    return load_records(_default_evidence_path("aiops2022", split), split)


def _graphs_for_split(
    run_dir: pathlib.Path,
    split: str,
    manifest: Any,
    profile: Any,
) -> Dict[str, Any]:
    from knowledge.eg_lite import (
        EvidenceGraph,
        build_eg,
        eg_config_from_profile,
        load_eg_split,
        sample_id_for,
    )

    if split in ("probe", "val"):
        # Both are subsets of the training evidence file; the manifest decides which.
        return {
            graph.sample_id: graph
            for graph in load_eg_split(run_dir / "eg.jsonl", manifest)
        }

    cache = run_dir / "eg_test.jsonl"
    if cache.exists():
        graphs = {}
        for line in cache.read_text(encoding="utf-8").splitlines():
            if line.strip():
                graph = EvidenceGraph.from_dict(json.loads(line))
                graphs[graph.sample_id] = graph
        return graphs
    config = eg_config_from_profile(profile)
    graphs: Dict[str, Any] = {}
    rows = []
    for record in _records_for_split("test"):
        graph = build_eg(record, config, split="test")
        graphs[graph.sample_id] = graph
        rows.append(json.dumps(graph.to_dict(), ensure_ascii=False))
    cache.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"[eval] built {cache} ({len(rows)} test graphs)")
    return graphs


def _probe_entries(manifest: Any, profile: Any) -> List[Any]:
    """The same stratified D_probe draw the coverage matrix and router use."""
    from library.coverage_runner import stratify_entries

    return stratify_entries(
        manifest.probe_entries(),
        int(profile.get("coverage.probe_size") or 0),
        manifest.seed,
    )


def _top_k_ids(route: Any, top_k: int) -> List[str]:
    """Top-k entry ids by the frozen router probabilities (labels never read)."""
    probabilities = dict(getattr(route, "probabilities", None) or {})
    if not probabilities:
        return []
    ranked = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))
    return [strategy_id for strategy_id, _ in ranked[:top_k]]


def build_rows(
    run_dir: pathlib.Path,
    profile: Any,
    split: str,
    mode: str,
    library_path: Optional[pathlib.Path] = None,
    limit: int = 0,
    variant: str = "baseline",
    selections: Optional[Mapping[str, Tuple[str, Optional[str]]]] = None,
) -> Tuple[List[EvalRow], Dict[str, Any]]:
    """Render the deployment prompt for every row of ``split``.

    ``variant`` is the T2 prompt ablation:

    ``baseline``  library block in the user message (the deployed shape)
    ``system``    library block moved to the system message
    ``top2``/``top4``  only the router's top-k entries are rendered

    ``selections`` overrides the router's primary/fallback per sample_id; the two-call
    evaluator uses it to execute the model's own choice without reading labels.
    """
    from knowledge.eg_lite import eg_config_from_profile, render_digest
    from library.prompts import (
        ALLOWED_ANOMALY_TYPES,
        LIBRARY_POSITIONS,
        SITUATION,
        PromptSpec,
        assemble_guidance,
        build_chat_prompt,
        template_hash,
    )
    from library.router import Router
    from library.split import SplitManifest
    from library.strategy import Library

    top_k = {"top2": 2, "top4": 4}.get(variant, 0)
    if variant not in ("baseline", "system", "top2", "top4"):
        raise ValueError(
            f"prompt variant must be baseline|system|top2|top4, got {variant!r}"
        )
    library_position = "system" if variant == "system" else "user"
    assert library_position in LIBRARY_POSITIONS

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    library = Library.load(library_path or _latest_library(run_dir))
    router_path = run_dir / "final_router.json"
    if not router_path.exists():
        router_path = run_dir / "router.json"
    router = Router.load(router_path)
    graphs = _graphs_for_split(run_dir, split, manifest, profile)
    if split in ("probe", "val"):
        # D_probe and D_val live in the training evidence file; the file's own split
        # field says "train". The manifest is the authority.
        from library.coverage_runner import build_sample_index

        records = dict(build_sample_index(run_dir))
    else:
        records = {
            sample_id_for_record(record): record for record in _records_for_split(split)
        }
    eg_config = eg_config_from_profile(profile)
    guidance = assemble_guidance()
    if split == "probe":
        entries = _probe_entries(manifest, profile)
    else:
        entries = manifest.by_split(split)
    if limit:
        entries = entries[:limit]

    rows: List[EvalRow] = []
    branch_counts: Dict[str, int] = {"guard": 0, "abstain": 0, "routed": 0}
    truncated = {"top_k_applied": 0, "top_k_fallback_full": 0}
    selection_counts = {"override": 0, "router": 0}
    for entry in entries:
        record = records.get(entry.sample_id)
        graph = graphs.get(entry.sample_id)
        if record is None or graph is None:
            continue
        route = router.route(entry.sample_id, graph.signature)
        branch_counts[route.branch] = branch_counts.get(route.branch, 0) + 1
        primary = route.primary
        fallback = route.fallback
        if selections and entry.sample_id in selections:
            primary, fallback = selections[entry.sample_id]
            selection_counts["override"] += 1
        else:
            selection_counts["router"] += 1
        if mode == "forced" and route.branch != "guard" and primary:
            spec = PromptSpec(
                block_order="eval",
                select_mode="forced",
                strategy_id=primary,
                fallback_id=fallback or primary,
                template_hash=template_hash(),
                library_hash=library.hash(),
                library_version=library.version,
                digest_version=library.digest_version,
                library_position=library_position,
                library_top_k=top_k,
            )
        else:
            spec = PromptSpec(
                block_order="eval",
                select_mode="self",
                template_hash=template_hash(),
                library_hash=library.hash(),
                library_version=library.version,
                digest_version=library.digest_version,
                library_position=library_position,
                library_top_k=top_k,
            )
        library_block, _ = library.render_budgeted()
        if top_k:
            ids = _top_k_ids(route, top_k)
            if ids:
                library_block = library.render(only=ids)
                truncated["top_k_applied"] += 1
            else:
                truncated["top_k_fallback_full"] += 1
        system, prompt = build_chat_prompt(
            record,
            guidance,
            ALLOWED_ANOMALY_TYPES,
            SITUATION,
            spec,
            library_block=library_block,
            digest_block=render_digest(graph, eg_config),
            has_strategy_block=True,
        )
        rows.append(
            EvalRow(
                sample_id=entry.sample_id,
                date=entry.date,
                split=split,
                mode=mode,
                branch=route.branch,
                prompt=prompt,
                label=dict(record.get("label") or {}),
                route_primary=primary,
                route_fallback=fallback,
                library_hash=library.hash(),
                digest_version=library.digest_version,
                system=system,
            )
        )
    prompt_lengths = [len(row.prompt) + len(row.system) for row in rows]
    stats = {
        "split": split,
        "mode": mode,
        "n": len(rows),
        "branch_counts": branch_counts,
        "library_hash": library.hash(),
        "library_version": library.version,
        "digest_version": library.digest_version,
        "block_order": "eval",
        "select_mode": mode,
        "prompt_variant": variant,
        "library_position": library_position,
        "library_top_k": top_k,
        "top_k_counts": truncated,
        "selection_source": selection_counts,
        "prompt_tokens_mean_estimate": round(
            sum(length // 4 for length in prompt_lengths) / max(len(rows), 1), 1
        ),
        "prompt_tokens_p99_estimate": round(
            sorted(length // 4 for length in prompt_lengths)[
                min(len(rows) - 1, int(0.99 * max(len(rows) - 1, 0)))
            ]
            if rows
            else 0,
            1,
        ),
    }
    return rows, stats


def sample_id_for_record(record: Mapping[str, Any]) -> str:
    from knowledge.eg_lite import sample_id_for

    return sample_id_for(record)


def _latest_library(run_dir: pathlib.Path) -> pathlib.Path:
    from library.build_sft_targets import latest_library

    return latest_library(run_dir)


def write_rows(
    run_dir: pathlib.Path,
    rows: Sequence[EvalRow],
    stats: Mapping[str, Any],
) -> pathlib.Path:
    from library.strategy import Library

    out_dir = run_dir / "eval_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    hash8 = str(stats.get("library_hash") or "")[:8] or "nolib"
    variant = str(stats.get("prompt_variant") or "baseline")
    suffix = "" if variant == "baseline" else f"_{variant}"
    stem = f"aiops2022_lib_{stats['split']}_{stats['mode']}{suffix}_{hash8}"
    path = out_dir / f"{stem}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
    meta = dict(stats)
    meta["path"] = str(path)
    (out_dir / f"{stem}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[eval] wrote {path} ({len(rows)} rows)")
    return path


# --------------------------------------------------------------------------- #
# evaluator invocation and preds collection
# --------------------------------------------------------------------------- #


def evaluator_command(
    dataset: pathlib.Path,
    model: str,
    exp: str,
    profile: Any,
    class_prob: bool = False,
) -> List[str]:
    command = [
        sys.executable,
        "-m",
        "evaluation.evaluate_qwen_models",
        "--dataset",
        str(dataset),
        "--model",
        model,
        "--thinking-mode",
        "on",
        "--exp",
        exp,
        "--temperature",
        str(profile.get("eval.temperature") or 1.0),
        "--top-p",
        str(profile.get("eval.top_p") or 0.95),
        "--max-tokens",
        str(profile.get("eval.max_tokens") or 16000),
        "--max-model-len",
        str(profile.get("eval.max_model_len") or 65536),
        "--batch-size",
        str(profile.get("eval.batch_size") or 64),
    ]
    if class_prob:
        command.append("--class-prob")
    return command


def run_evaluator(
    dataset: pathlib.Path,
    model: str,
    exp: str,
    profile: Any,
    dry_run: bool = False,
    class_prob: bool = False,
) -> pathlib.Path:
    command = evaluator_command(dataset, model, exp, profile, class_prob=class_prob)
    print("[eval] " + " ".join(command))
    if dry_run:
        return pathlib.Path("results") / "zero-shot" / exp
    completed = subprocess.run(command, cwd=str(REPO_ROOT))
    if completed.returncode != 0:
        raise SystemExit(
            f"[eval] evaluator exited {completed.returncode}; see "
            f"results/zero-shot/{exp}/run_*.log"
        )
    return pathlib.Path("results") / "zero-shot" / exp


def _generated_row(generated: Any, index: int) -> Mapping[str, Any]:
    """The evaluator writes a list; older fixtures may use an index-keyed dict."""
    if isinstance(generated, list):
        return generated[index] if 0 <= index < len(generated) else {}
    if isinstance(generated, Mapping):
        return generated.get(str(index)) or generated.get(index) or {}
    return {}


def collect_generated(
    dataset_rows: Sequence[Mapping[str, Any]],
    generated: Any,
    split: str,
    mode: str,
    source: str,
) -> List[Any]:
    """Turn ``generated_answer.json`` into one prediction row per sample."""
    from library.coverage import parse_output
    from library.metrics import SamplePrediction, normalize_type

    preds: List[SamplePrediction] = []
    for index, row in enumerate(dataset_rows):
        generated_row = _generated_row(generated, index)
        text = str(generated_row.get("raw_response") or generated_row.get("response") or "")
        predicted, pred_type, selected, _ = parse_output(text)
        probability = generated_row.get("class_prob")
        if isinstance(probability, str):
            try:
                probability = float(probability)
            except ValueError:
                probability = None
        if not isinstance(probability, (int, float)):
            probability = None
        label = row.get("label") or {}
        gt_is_anomaly = bool(label.get("has_anomaly"))
        gt_type = label.get("anomaly_type") if gt_is_anomaly else None
        preds.append(
            SamplePrediction(
                sample_id=str(row.get("sample_id") or index),
                pred_is_anomaly=predicted,
                pred_type=normalize_type(pred_type),
                gt_is_anomaly=gt_is_anomaly,
                gt_type=normalize_type(gt_type),
                date=str(row.get("date") or "unknown"),
                block_order="eval",
                select_mode=mode,
                source=source,
                class_prob=float(probability) if probability is not None else None,
            )
        )
    return preds


def select_agreement(
    dataset_rows: Sequence[Mapping[str, Any]],
    preds: Sequence[Any],
    generated: Any,
) -> Dict[str, Any]:
    """Fraction of non-guard rows whose ``[Select]`` matches the frozen route."""
    from library.coverage import parse_output

    total = 0
    agree = 0
    missing = 0
    for index, row in enumerate(dataset_rows):
        branch = str(row.get("branch") or "")
        primary = row.get("route_primary")
        if branch == "guard" or not primary:
            continue
        total += 1
        generated_row = _generated_row(generated, index)
        text = str(generated_row.get("raw_response") or generated_row.get("response") or "")
        _, _, selected, _ = parse_output(text)
        if selected is None:
            missing += 1
            continue
        if selected == primary:
            agree += 1
    return {
        "n": total,
        "agree": agree,
        "rate": round(agree / total, 4) if total else None,
        "missing_select": missing,
        "note": "forced rows that continue from the prefill have no [Select] line; "
        "their agreement is measured on self rows only",
    }


def write_metrics(
    run_dir: pathlib.Path,
    split: str,
    mode: str,
    preds: Sequence[Any],
    manifest: Any,
    evaluator_result: Optional[Mapping[str, Any]] = None,
    agreement: Optional[Mapping[str, Any]] = None,
    model: str = "",
    variant: str = "baseline",
    artifact_suffix: Optional[str] = None,
) -> Dict[str, Any]:
    from library.metrics import evaluate, save_preds

    report = evaluate(preds, normal_weight=manifest.normal_weight)
    suffix = (
        artifact_suffix
        if artifact_suffix is not None
        else ("" if variant == "baseline" else f"_{variant}")
    )
    payload = {
        "split": split,
        "mode": mode,
        "prompt_variant": variant,
        "model": model,
        "library_hash": "",
        "n": report.n,
        "primary": report.primary.to_dict(),
        "weighted": report.weighted.to_dict(),
        "support": report.support,
        "per_type": report.per_type,
        "per_date": report.per_date,
        "precision": report.precision,
        "recall": report.recall,
        "normal_false_positives": report.normal_false_positives,
        "normal_count": report.normal_count,
        "select_agreement": dict(agreement or {}),
        "evaluator_result": dict(evaluator_result or {}),
        "class_prob": {
            "recorded": sum(1 for pred in preds if getattr(pred, "class_prob", None) is not None),
            "n": len(preds),
        },
    }
    save_preds(run_dir / f"preds_{split}_{mode}{suffix}.jsonl", preds)
    path = run_dir / f"metrics_{split}_{mode}{suffix}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[eval] {split}/{mode}{suffix}: " + report.primary.show()
        + f" precision={report.precision:.3f} fp={report.normal_false_positives}"
    )
    return payload


def _load_json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _evaluator_output_dir(exp: str) -> pathlib.Path:
    return pathlib.Path("results") / "zero-shot" / exp


def run_split(
    run_dir: pathlib.Path,
    profile: Any,
    split: str,
    mode: str,
    model: str,
    exp_prefix: str,
    build_only: bool = False,
    dry_run: bool = False,
    limit: int = 0,
    variant: str = "baseline",
    class_prob: bool = False,
    selections: Optional[Mapping[str, Tuple[str, Optional[str]]]] = None,
    artifact_suffix: Optional[str] = None,
) -> Dict[str, Any]:
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    rows, stats = build_rows(
        run_dir,
        profile,
        split,
        mode,
        limit=limit,
        variant=variant,
        selections=selections,
    )
    dataset = write_rows(run_dir, rows, stats)
    if build_only or dry_run:
        return {"dataset": str(dataset), "stats": stats}
    suffix = (
        artifact_suffix
        if artifact_suffix is not None
        else ("" if variant == "baseline" else f"_{variant}")
    )
    output = run_evaluator(
        dataset,
        model,
        f"{exp_prefix}_{split}_{mode}{suffix}",
        profile,
        dry_run=dry_run,
        class_prob=class_prob,
    )
    result = _load_json(output / "result.json", {}) or {}
    generated = _load_json(output / "generated_answer.json", {}) or {}
    dataset_rows = _read_jsonl(dataset)
    preds = collect_generated(
        dataset_rows, generated, split, mode, source=f"eval_{mode}{suffix}"
    )
    agreement = select_agreement(dataset_rows, preds, generated)
    payload = write_metrics(
        run_dir,
        split,
        mode,
        preds,
        manifest,
        result,
        agreement,
        model=model,
        variant=variant,
        artifact_suffix=suffix,
    )
    payload["dataset"] = str(dataset)
    payload["exp"] = f"{exp_prefix}_{split}_{mode}{suffix}"
    payload["library_hash"] = stats.get("library_hash")
    payload["prompt_tokens_mean_estimate"] = stats.get("prompt_tokens_mean_estimate")
    payload["prompt_tokens_p99_estimate"] = stats.get("prompt_tokens_p99_estimate")
    payload["top_k_counts"] = stats.get("top_k_counts")
    payload["selection_source"] = stats.get("selection_source")
    (run_dir / f"metrics_{split}_{mode}{suffix}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #


def eval_val(
    run_dir: pathlib.Path,
    profile: Any,
    modes: Sequence[str] = ("forced", "self"),
    model: Optional[str] = None,
    build_only: bool = False,
    dry_run: bool = False,
    limit: int = 0,
    exp_prefix: str = "lib_val",
    split: str = "val",
    variant: str = "baseline",
    class_prob: bool = False,
) -> Dict[str, Any]:
    from library.strategy import Library

    library = Library.load(_latest_library(run_dir))
    checkpoint = model or _latest_checkpoint(run_dir)
    if not build_only and not dry_run and not checkpoint:
        raise SystemExit(
            "[eval] no merged checkpoint; record it in run_meta.json (`final_checkpoint`) "
            "or pass --model"
        )
    results = {}
    for mode in modes:
        results[mode] = run_split(
            run_dir,
            profile,
            split,
            mode,
            checkpoint or "",
            exp_prefix,
            build_only=build_only,
            dry_run=dry_run,
            limit=limit,
            variant=variant,
            class_prob=class_prob,
        )
    if split == "val" and variant == "baseline":
        _update_run_meta(
            run_dir,
            {
                "val_evals": {
                    mode: {
                        "primary": payload.get("primary"),
                        "checkpoint": payload.get("model"),
                    }
                    for mode, payload in results.items()
                    if isinstance(payload, dict) and payload.get("primary")
                },
                "library_hash": library.hash(),
            },
        )
    return results


def eval_test(
    run_dir: pathlib.Path,
    profile: Any,
    model: Optional[str] = None,
    dry_run: bool = False,
    limit: int = 0,
    exp_prefix: str = "lib_test",
    class_prob: bool = False,
) -> Dict[str, Any]:
    """The single final test evaluation. Refuses without FINAL_TEST=1."""
    from library.enforce import MAX_TEST_EVAL_CALLS, TestEvalGuard, final_test_flag
    from library.gate_cascade import gate_ok
    from library.strategy import Library

    if not gate_ok(run_dir):
        raise SystemExit(
            "[eval] neither Gate A nor Gate A-cascade passed; stage 9 must not run.\n"
            "[eval] fix: complete the Gate A branch first "
            "(docs/analysis/lib_p0_lite_gate_a.md)"
        )
    meta = _load_json(run_dir / "run_meta.json", {}) or {}
    calls = int((meta.get("run") or {}).get("test_eval_calls") or 0)
    if not final_test_flag():
        raise PermissionError(
            "test-set evaluation requires FINAL_TEST=1; the outer loop evaluates "
            "D_val only (docs/library.md, test-set discipline)"
        )
    if calls >= MAX_TEST_EVAL_CALLS:
        raise RuntimeError(
            f"test_eval_calls is already {calls}, above the allowance of "
            f"{MAX_TEST_EVAL_CALLS}"
        )
    library = Library.load(_latest_library(run_dir))
    checkpoint = model or _latest_checkpoint(run_dir)
    if not checkpoint:
        raise SystemExit(
            "[eval] no accepted checkpoint. Record it in run_meta.json "
            "(`final_checkpoint`) or pass --model"
        )
    payload = run_split(
        run_dir,
        profile,
        "test",
        "self",
        checkpoint,
        exp_prefix,
        dry_run=dry_run,
        limit=limit,
        class_prob=class_prob,
    )
    if isinstance(payload, dict) and payload.get("primary"):
        # Count only a completed test evaluation. A killed/partial run is recorded
        # separately and does not consume the one allowed test read.
        guard = TestEvalGuard(
            final_test=True, meta_path=run_dir / "run_meta.json"
        )
        guard.calls = calls
        guard.require("final test evaluation for the accepted checkpoint")
        payload["library_hash"] = library.hash()
        payload["checkpoint"] = checkpoint
        (run_dir / "test_metrics.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        baseline = run_dir / "baseline_1440" / "preds_test.jsonl"
        if baseline.exists():
            from library.bootstrap import paired_bootstrap
            from library.metrics import load_preds

            test_preds = load_preds(run_dir / "preds_test_self.jsonl")
            base_preds = load_preds(baseline)
            result = paired_bootstrap(base_preds, test_preds, draws=1000)
            (run_dir / "bootstrap_test.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            payload["baseline_1440_bootstrap"] = result.to_dict()
        _update_run_meta(
            run_dir,
            {
                "final_checkpoint": checkpoint,
                "library_hash": library.hash(),
                "test_metrics": "test_metrics.json",
            },
        )
    return payload


def _latest_checkpoint(run_dir: pathlib.Path) -> str:
    meta = _load_json(run_dir / "run_meta.json", {}) or {}
    for key in ("final_checkpoint", "accepted_checkpoint", "checkpoint"):
        if meta.get(key):
            return str(meta[key])
    return ""


def _update_run_meta(run_dir: pathlib.Path, values: Mapping[str, Any]) -> None:
    path = run_dir / "run_meta.json"
    payload = _load_json(path, {}) or {}
    payload.update(values)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #


def selftest() -> int:
    """Generated-answer collection, select agreement and the evaluator guard."""
    dataset = [
        {
            "sample_id": "s1",
            "date": "2022-05-01",
            "branch": "routed",
            "route_primary": "S1",
            "label": {"has_anomaly": True, "anomaly_type": "CPU"},
        },
        {
            "sample_id": "s2",
            "date": "2022-05-01",
            "branch": "guard",
            "route_primary": None,
            "label": {"has_anomaly": False, "anomaly_type": None},
        },
    ]
    answer = (
        "[Select] primary S1 (why: cpu); fallback G\n"
        "**1. Explanation:**\ncpu rose\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>A. The window contains a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    generated = {
        "0": {"raw_response": answer},
        "1": {
            "raw_response": (
                "**1. Explanation:**\nquiet\n\n"
                "**2. Anomaly Detection:**\n"
                "<class>B. The window does not contain a supported anomaly.</class>\n\n"
                "**3. Anomaly Type Identification:**\n<type>None</type>"
            )
        },
    }
    preds = collect_generated(dataset, generated, "val", "self", "selftest")
    assert len(preds) == 2
    # The evaluator writes a list, not an index-keyed dict; the list path must work too.
    list_generated = [generated["0"], generated["1"]]
    list_preds = collect_generated(dataset, list_generated, "val", "self", "selftest")
    assert [p.pred_is_anomaly for p in list_preds] == [True, False]
    assert preds[0].pred_is_anomaly is True and preds[0].pred_type == "CPU"
    assert preds[1].pred_is_anomaly is False
    agreement = select_agreement(dataset, preds, generated)
    assert agreement["n"] == 1 and agreement["rate"] == 1.0, agreement

    from library.metrics import compute

    quad = compute(preds)
    assert quad.ad_f1 == 1.0 and quad.ati_macro_f1 > 0.0

    # A guard row without a select line is fine; a routed row without one is not.
    missing = dict(generated)
    missing["0"] = {"raw_response": answer.split("\n", 1)[1]}
    assert select_agreement(dataset, preds, missing)["missing_select"] == 1

    # The evaluator command carries every decoding parameter from the profile.
    class _Profile:
        def get(self, dotted: str, default: Any = None) -> Any:
            return {
                "eval.temperature": 1.0,
                "eval.top_p": 0.95,
                "eval.max_tokens": 16000,
                "eval.max_model_len": 65536,
                "eval.batch_size": 64,
            }.get(dotted, default)

    command = evaluator_command(pathlib.Path("d.jsonl"), "model", "exp", _Profile())
    assert "--dataset" in command and "--max-model-len" in command
    assert command[command.index("--temperature") + 1] == "1.0"
    print("library.eval_final selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--split", default="val", choices=("probe", "val", "test"))
    parser.add_argument("--mode", default="both", choices=("forced", "self", "both"))
    parser.add_argument("--model", default=None, help="merged checkpoint directory")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--exp-prefix", default=None)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument(
        "--prompt-variant",
        default="baseline",
        choices=("baseline", "system", "top2", "top4"),
        help="T2 library-block ablation: user block, system block, or top-k entries",
    )
    parser.add_argument(
        "--class-prob",
        action="store_true",
        help="record P(class A|A or B) for library.calibrate (T1)",
    )
    args = parser.parse_args()
    if args.selftest:
        return selftest()

    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if args.batch_size:
        profile.params.setdefault("eval", {})["batch_size"] = args.batch_size
    prefix = args.exp_prefix or f"lib_{run_dir.name}"
    if args.build_only:
        modes = ("forced", "self") if args.mode == "both" else (args.mode,)
        for mode in modes:
            rows, stats = build_rows(
                run_dir,
                profile,
                args.split,
                mode,
                limit=args.limit,
                variant=args.prompt_variant,
            )
            write_rows(run_dir, rows, stats)
        return 0
    if args.split == "test":
        payload = eval_test(
            run_dir,
            profile,
            model=args.model,
            dry_run=args.dry_run,
            limit=args.limit,
            exp_prefix=prefix,
            class_prob=args.class_prob,
        )
    else:
        modes = ("forced", "self") if args.mode == "both" else (args.mode,)
        payload = eval_val(
            run_dir,
            profile,
            modes=modes,
            model=args.model,
            build_only=args.build_only,
            dry_run=args.dry_run,
            limit=args.limit,
            exp_prefix=prefix,
            split=args.split,
            variant=args.prompt_variant,
            class_prob=args.class_prob,
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
