"""Build and evaluate the 1440-row same-budget baseline (CPU orchestration).

The historical merged baseline was trained on 1800 rows. P0 uses D_tr = 1440, so the
non-inferiority comparison must use a baseline trained on the same 1440 rows with the
same bs/accum/epochs. This module prepares that split from the shipped 1800 self_disc
dataset and evaluates the resulting checkpoint on D_val and the 972-row test set.

The library pipeline trains the baseline; this module only does the CPU data work and
the evaluator invocation.

    python -m library.baseline_1440 --stage data --run-dir results/lib/r0
    python -m library.baseline_1440 --stage eval --split val --model checkpoints/...-merged
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = pathlib.Path("dataset/data/aiops_align/aiops2022/pos1_neg6")
SOURCE_TRAIN = DATA_DIR / "aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_train.jsonl"
SOURCE_TRAIN_TEXT = DATA_DIR / "aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_train_messages_text.jsonl"
SOURCE_TEST = DATA_DIR / "aiops2022_self_disc_llm_Qwen3.5-9B_972_no_test.jsonl"


def sample_id_from_prompt(text: str) -> str:
    """Recover ``window_start|trace_hash`` from a rendered self_disc prompt."""
    match = re.search(r"- start:\s*(.+)", text or "")
    if not match:
        raise ValueError("prompt has no '- start:' line")
    start = match.group(1).strip()
    if "Traces:\n" not in text or "\n\nMetrics:" not in text:
        raise ValueError("prompt has no Traces/Metrics block")
    traces = text.split("Traces:\n", 1)[1].split("\n\nMetrics:", 1)[0]
    digest = hashlib.sha1(traces.encode("utf-8")).hexdigest()[:10]
    return f"{start}|{digest}"


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: pathlib.Path, rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_data(
    run_dir: pathlib.Path,
    baseline_root: pathlib.Path,
    source_train: pathlib.Path = SOURCE_TRAIN,
    source_train_text: pathlib.Path = SOURCE_TRAIN_TEXT,
    source_test: pathlib.Path = SOURCE_TEST,
) -> Dict[str, Any]:
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    train_ids = {entry.sample_id for entry in manifest.by_split("train")}
    val_ids = {entry.sample_id for entry in manifest.by_split("val")}
    if len(train_ids) != 1440 or len(val_ids) != 360:
        raise SystemExit(
            f"[baseline] expected D_tr=1440 and D_val=360, got "
            f"{len(train_ids)} and {len(val_ids)}; regenerate split_manifest.json"
        )

    baseline_root.mkdir(parents=True, exist_ok=True)
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for row in _read_jsonl(source_train):
        sample_id = sample_id_from_prompt(str(row.get("input") or ""))
        if sample_id in train_ids:
            train_rows.append(row)
        elif sample_id in val_ids:
            # Evaluation rows must not carry the teacher output.
            val = dict(row)
            val["output"] = ""
            val["sample_id"] = sample_id
            val_rows.append(val)
    if len(train_rows) != 1440 or len(val_rows) != 360:
        raise SystemExit(
            f"[baseline] filtered train={len(train_rows)} val={len(val_rows)}, "
            "expected 1440/360; the source prompts do not match the manifest"
        )
    train_ids_seen = {sample_id_from_prompt(row["input"]) for row in train_rows}
    if train_ids_seen & val_ids:
        raise SystemExit("[baseline] D_val leaked into the 1440 training split")

    text_rows: List[Dict[str, Any]] = []
    for row in _read_jsonl(source_train_text):
        messages = row.get("messages") or []
        if not messages or messages[0].get("role") != "user":
            raise SystemExit("[baseline] messages_text row has no user message")
        sample_id = sample_id_from_prompt(str(messages[0].get("content") or ""))
        if sample_id in train_ids:
            text_rows.append(row)
    if len(text_rows) != 1440:
        raise SystemExit(
            f"[baseline] filtered messages_text={len(text_rows)}, expected 1440"
        )

    train_path = baseline_root / "train_1440.jsonl"
    text_path = baseline_root / "train_1440_messages_text.jsonl"
    # evaluate_qwen_models infers the dataset tag from the path; without "aiops2022"
    # it refuses the file before generation.
    val_path = baseline_root / "aiops2022_baseline_val_360.jsonl"
    test_path = baseline_root / "aiops2022_baseline_test_972.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(text_path, text_rows)
    _write_jsonl(val_path, val_rows)
    if not source_test.exists():
        raise SystemExit(f"[baseline] missing {source_test}")
    test_rows = []
    for row in _read_jsonl(source_test):
        item = dict(row)
        try:
            item["sample_id"] = sample_id_from_prompt(str(item.get("input") or ""))
        except ValueError:
            item["sample_id"] = str(item.get("sample_id") or "")
        test_rows.append(item)
    _write_jsonl(test_path, test_rows)

    stats = {
        "run_dir": str(run_dir),
        "baseline_root": str(baseline_root),
        "source_train": str(source_train),
        "source_train_text": str(source_train_text),
        "source_test": str(source_test),
        "train_rows": len(train_rows),
        "train_text_rows": len(text_rows),
        "val_rows": len(val_rows),
        "test_rows": len(_read_jsonl(test_path)),
        "train_ids_sha1": hashlib.sha1(
            "\n".join(sorted(train_ids_seen)).encode("utf-8")
        ).hexdigest(),
        "normal_weight": manifest.normal_weight,
        "split_policy": "train = D_tr (1440); val = D_val (360); test = shipped 972",
    }
    (baseline_root / "baseline_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[baseline] train={len(train_rows)} text={len(text_rows)} "
        f"val={len(val_rows)} test={stats['test_rows']}"
    )
    print(f"[baseline] wrote {baseline_root}")
    return stats


def evaluate(
    run_dir: pathlib.Path,
    baseline_root: pathlib.Path,
    profile: Any,
    split: str,
    model: str,
    exp: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    from library.eval_final import (
        collect_generated,
        evaluator_command,
        run_evaluator,
        select_agreement,
        write_metrics,
    )
    from library.split import SplitManifest

    dataset = baseline_root / (
        "aiops2022_baseline_val_360.jsonl"
        if split == "val"
        else "aiops2022_baseline_test_972.jsonl"
    )
    if not dataset.exists():
        raise SystemExit(f"[baseline] missing {dataset}; run --stage data first")
    exp = exp or f"baseline_1440_{split}"
    command = evaluator_command(dataset, model, exp, profile)
    print("[baseline] " + " ".join(command))
    if dry_run:
        return {"dry_run": True, "command": command}
    output = run_evaluator(dataset, model, exp, profile)
    result = json.loads((output / "result.json").read_text(encoding="utf-8")) if (output / "result.json").exists() else {}
    generated_path = output / "generated_answer.json"
    if not generated_path.exists():
        raise SystemExit(f"[baseline] missing {generated_path}")
    generated = json.loads(generated_path.read_text(encoding="utf-8"))
    rows = _read_jsonl(dataset)
    preds = collect_generated(rows, generated, split, "self", source="baseline_1440")
    agreement = select_agreement(rows, preds, generated)
    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    payload = write_metrics(
        baseline_root, split, "self", preds, manifest, result, agreement, model=model
    )
    # The report and eval_final read the stable names, not the mode suffix.
    source_preds = baseline_root / f"preds_{split}_self.jsonl"
    target_preds = baseline_root / f"preds_{split}.jsonl"
    shutil.copyfile(source_preds, target_preds)
    source_metrics = baseline_root / f"metrics_{split}_self.json"
    shutil.copyfile(source_metrics, baseline_root / f"metrics_{split}.json")
    (baseline_root / f"baseline_{split}_meta.json").write_text(
        json.dumps(
            {
                "model": model,
                "dataset": str(dataset),
                "exp": exp,
                "evaluator_result": result,
                "primary": payload["primary"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[baseline] {split}: {payload['primary']}")
    return payload


def selftest() -> int:
    text = (
        "Window:\n- start: 2022-05-01 00:02:04.681\n- end: x\n\nTraces:\n[T00] span\n"
        "\nMetrics:\n[M00] metric\n\nLogs:\n[L00] log\n"
    )
    sample_id = sample_id_from_prompt(text)
    assert sample_id.startswith("2022-05-01 00:02:04.681|"), sample_id
    print("library.baseline_1440 selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--baseline-root", default=None)
    parser.add_argument("--stage", default="data", choices=("data", "eval"))
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--exp", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    run_dir = pathlib.Path(args.run_dir)
    baseline_root = pathlib.Path(args.baseline_root or (run_dir / "baseline_1440"))
    if args.stage == "data":
        build_data(run_dir, baseline_root)
        return 0
    if not args.model:
        parser.error("--model is required for --stage eval")
    from library.profile import load_profile

    evaluate(
        run_dir,
        baseline_root,
        load_profile(args.profile),
        args.split,
        args.model,
        exp=args.exp,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
