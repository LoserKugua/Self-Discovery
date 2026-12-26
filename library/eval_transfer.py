"""D_test evaluation of one system on one target: cross-dataset transfer and LOFO.

The prompt is rendered by the same ``render_deploy_prompt`` the SFT rows use, without a
router and (with ``LIB_NO_P1_CARD=1``) without the supervised P1 card. The type space
and the strategy library are arguments, so a run can offer types the model never saw:

    LIB_P1_MODE=1 LIB_NO_P1_CARD=1 LIB_STRIP_DATES=1 python -m library.eval_transfer \\
        --dataset nezha --manifest <target>/split_manifest.json \\
        --library <dir>/library_it0.json --allowed-types CPU,NETWORK,CODE_ERROR \\
        --seen-types CPU,NETWORK --unseen-types CODE_ERROR \\
        --model LLMs/Qwen3.5-9B --system b2 --out-dir results/lib/xfer_x_to_nezha/b2

Metrics are unweighted (w=1). Each call writes into its own ``--out-dir``.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def split_csv(value: Optional[str]) -> Tuple[str, ...]:
    return tuple(t.strip().upper() for t in (value or "").split(",") if t.strip())


def build_rows(args: argparse.Namespace, profile: Any) -> Tuple[List[Any], Any, Dict[str, Any]]:
    from knowledge.eg_lite import (
        build_eg,
        eg_config_from_profile,
        no_p1_card,
        render_digest_with_p1,
        sample_id_for,
    )
    from knowledge.signals import load_metric_norm_stats
    from library.eval_final import EvalRow, _records_for_split
    from library.prompts import render_deploy_prompt
    from library.split import SplitManifest
    from library.strategy import Library

    if not no_p1_card():
        raise SystemExit(
            "[xfer] the P1 rule card is fitted on source labels; set LIB_NO_P1_CARD=1"
        )
    manifest = SplitManifest.load(pathlib.Path(args.manifest))
    if manifest.dataset != args.dataset:
        raise SystemExit(
            f"[xfer] manifest dataset {manifest.dataset!r} != --dataset {args.dataset!r}"
        )
    library = Library.load(pathlib.Path(args.library))
    config = eg_config_from_profile(profile, None, dataset=args.dataset)
    if args.norm_stats:
        config = dataclasses.replace(
            config, norm_stats=load_metric_norm_stats(pathlib.Path(args.norm_stats))
        )
    loaded = _records_for_split("test", dataset=args.dataset)
    records = {sample_id_for(record): record for record in loaded}
    if len(records) != len(loaded):
        raise SystemExit(f"[xfer] {len(loaded) - len(records)} duplicate test sample ids")
    entries = sorted(manifest.by_split("test"), key=lambda entry: entry.sample_id)
    if args.limit > 0:
        entries = entries[: args.limit]
    allowed = split_csv(args.allowed_types)
    rows: List[Any] = []
    for entry in entries:
        record = records[entry.sample_id]
        label = record.get("label") or {}
        if bool(label.get("has_anomaly")) != entry.label_has_anomaly or (
            entry.label_has_anomaly
            and str(label.get("anomaly_type")).upper() != str(entry.anomaly_type).upper()
        ):
            raise SystemExit(f"[xfer] label differs from the manifest: {entry.sample_id}")
        graph = build_eg(record, config, split="test")
        system, prompt = render_deploy_prompt(
            record,
            library,
            render_digest_with_p1(graph, config, None),
            select_mode="self",
            dataset=args.dataset,
            allowed_types=allowed,
        )
        rows.append(
            EvalRow(
                sample_id=entry.sample_id,
                date=entry.date,
                split="test",
                mode="self",
                branch="routed",
                prompt=prompt,
                label=dict(record.get("label") or {}),
                route_primary=None,
                route_fallback=None,
                library_hash=library.hash(),
                digest_version=config.digest_version,
                system=system,
            )
        )
    check_prompts(rows, library, allowed)
    meta = {
        "target_dataset": args.dataset,
        "src_model": args.src_model,
        "system": args.system,
        "model": args.model,
        "library": str(args.library),
        "library_ids": library.ids(),
        "library_hash": library.hash(),
        "allowed_types": list(allowed),
        "seen_types": list(split_csv(args.seen_types)),
        "unseen_types": list(split_csv(args.unseen_types)),
        "digest_version": config.digest_version,
        "norm_stats": str(args.norm_stats or ""),
        "no_router": True,
        "no_p1_card": True,
        "n": len(rows),
    }
    return rows, manifest, meta


def check_prompts(rows: List[Any], library: Any, allowed: Tuple[str, ...]) -> None:
    """Fail before any GPU work when a prompt carries forbidden or mismatched content."""
    import re

    from library.prompts import (
        P1_CARD_REFERENCE_PATTERN,
        P1_RULE_ID_PATTERN,
        default_strip_dates,
    )

    date_pattern = re.compile(r"\b20\d\d-\d\d-\d\d")
    listed_line = f"allowed categories {'/'.join(allowed)}."
    for row in rows:
        text = f"{row.system}\n{row.prompt}"
        problems = []
        if "p1-router" in text:
            problems.append("p1-router")
        if P1_RULE_ID_PATTERN.search(text):
            problems.append("DIS_ rule")
        if P1_CARD_REFERENCE_PATTERN.search(text):
            problems.append("card text refers to the removed P1 card")
        if "<ts>" in text:
            problems.append("unfilled time-series placeholder")
        if default_strip_dates() and date_pattern.search(text):
            problems.append("calendar date")
        if listed_line not in text:
            problems.append("allowed list mismatch")
        guidance = re.findall(r"^- ([A-Z_]+): ", text.split("### Signal Summary")[0], re.M)
        if tuple(guidance) != allowed:
            problems.append(f"K1 entries {guidance}")
        cards = re.findall(r"^- (G|H_[A-Z]+) \(", text, re.M)
        if cards != library.ids():
            problems.append(f"strategy cards {cards}")
        if problems:
            raise SystemExit(f"[xfer] prompt check failed for {row.sample_id}: {problems}")


def collect_predictions(
    rows: List[Any], generated: List[Dict[str, Any]], system: str
) -> Tuple[List[Any], "collections.Counter"]:
    """Predictions from the answer after ``</think>``, using the evaluator's parser.

    A thinking model may quote the ``<class>`` / ``<type>`` options while reasoning, so
    only the final sections count, exactly as in ``result.json``.
    """
    from evaluation.evaluate_qwen_models import (
        extract_ad_prediction,
        extract_anomaly_type_prediction,
    )
    from library.coverage import parse_output
    from library.metrics import SamplePrediction, normalize_type

    if len(generated) != len(rows):
        raise SystemExit(f"[xfer] {len(generated)} answers for {len(rows)} prompts")
    preds: List[Any] = []
    selects: collections.Counter = collections.Counter()
    for row, item in zip(rows, generated):
        text = str(item.get("raw_response") or item.get("response") or "")
        predicted = extract_ad_prediction(text)
        gt_is_anomaly = bool(row.label.get("has_anomaly"))
        preds.append(
            SamplePrediction(
                sample_id=row.sample_id,
                pred_is_anomaly=predicted,
                pred_type=(
                    normalize_type(extract_anomaly_type_prediction(text))
                    if predicted
                    else None
                ),
                gt_is_anomaly=gt_is_anomaly,
                gt_type=(
                    normalize_type(row.label.get("anomaly_type"))
                    if gt_is_anomaly
                    else None
                ),
                date=str(row.date or "unknown"),
                block_order="eval",
                select_mode="self",
                source=system,
            )
        )
        selects[parse_output(text)[2] or "none"] += 1
    return preds, selects


def run(args: argparse.Namespace) -> int:
    from library.eval_final import evaluator_command
    from library.metrics import evaluate_seen_unseen, save_preds
    from library.profile import load_profile
    from library.prompts import ALLOWED_ANOMALY_TYPES_BY_DATASET

    profile = load_profile(args.profile)
    out_dir = pathlib.Path(args.out_dir)
    metrics_path = out_dir / "metrics_test_self.json"
    if metrics_path.exists() and not args.force:
        print(f"[xfer] {metrics_path} exists, skipping (--force to rerun)")
        return 0
    rows, manifest, meta = build_rows(args, profile)
    data_dir = out_dir / "eval_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = data_dir / f"{args.dataset}_lib_test_self.jsonl"
    with dataset_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
    (data_dir / f"{dataset_path.stem}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[xfer] wrote {dataset_path} ({len(rows)} rows); prompt checks passed")
    if args.build_only:
        return 0

    # Scoring uses every label of the target; the prompt may offer fewer (No-Card).
    scored = ALLOWED_ANOMALY_TYPES_BY_DATASET[args.dataset]
    exp = args.exp or f"xfer_{out_dir.parent.name}_{out_dir.name}"
    command = evaluator_command(dataset_path, args.model, exp, profile)
    # The untuned model never closes its reasoning block, so it answers directly, the
    # way S4 solves blind. 4096 tokens is several times the longest answer format.
    command[command.index("--thinking-mode") + 1] = args.thinking_mode
    command[command.index("--max-tokens") + 1] = str(args.max_tokens)
    command += [
        "--anomaly-types", ",".join(scored), "--max-rounds", "12", "--keep-invalid",
    ]
    print("[xfer] " + " ".join(command))
    completed = subprocess.run(command, cwd=str(REPO_ROOT))
    if completed.returncode != 0:
        return completed.returncode
    output = pathlib.Path("results") / "zero-shot" / exp
    generated = json.loads((output / "generated_answer.json").read_text(encoding="utf-8"))
    preds, selects = collect_predictions(rows, generated, args.system)
    save_preds(out_dir / "preds_test_self.jsonl", preds)
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    metrics = evaluate_seen_unseen(
        preds, meta["seen_types"], meta["unseen_types"], meta["allowed_types"]
    )
    mismatch = {
        key: (metrics[key], result.get(key))
        for key in ("tp", "fp", "fn", "tn")
        if metrics[key] != result.get(key)
    }
    if mismatch:
        raise SystemExit(f"[xfer] preds disagree with the evaluator result: {mismatch}")
    metrics.update(meta)
    metrics["thinking_mode"] = args.thinking_mode
    metrics["max_tokens"] = args.max_tokens
    metrics["unparseable"] = sum(p.pred_is_anomaly is None for p in preds)
    metrics["select_distribution"] = dict(selects.most_common())
    metrics["exp"] = exp
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        key: metrics[key]
        for key in (
            "n", "tp", "fp", "fn", "tn", "ad_f1", "ad_acc", "ati_acc", "ati_macro_f1",
            "seen_ati_acc", "unseen_ad_recall", "unseen_ati_acc", "unparseable",
        )
    }
    print(f"[xfer] {args.src_model}->{args.dataset} {args.system}: {summary}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="target dataset")
    parser.add_argument("--manifest", required=True, help="target split_manifest.json")
    parser.add_argument("--library", required=True, help="library offered at test time")
    parser.add_argument("--allowed-types", required=True, help="type space of the prompt")
    parser.add_argument("--seen-types", default="", help="target labels seen in training")
    parser.add_argument("--unseen-types", default="", help="target labels not trained on")
    parser.add_argument("--model", default="LLMs/Qwen3.5-9B")
    parser.add_argument("--src-model", default="base", help="source tag recorded in metrics")
    parser.add_argument("--thinking-mode", choices=("on", "off"), default="on",
                        help="on for fine-tuned models, off for the untuned base model")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--system", required=True, help="ours | b1 | b2 | b3 | nocard | ...")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--exp", default=None, help="results/zero-shot/<exp> name")
    parser.add_argument("--norm-stats", default=None, help="metric_norm_stats.json (LOFO)")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
