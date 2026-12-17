"""Build and evaluate the 1440-row same-budget baseline (CPU orchestration).

The historical merged baseline was trained on 1800 rows. P0 uses D_tr = 1440, so the
non-inferiority comparison must use a baseline trained on the same 1440 rows with the
same bs/accum/epochs. This module prepares that split from the shipped 1800 self_disc
dataset and evaluates the resulting checkpoint on D_val and the 972-row test set.

``--with-digest`` builds the I8 control: the same 1440 self_disc targets and the same
budget, with the library's digest block inserted at the deployed position. It is the
only way to attribute a Gate B gap to the library block instead of the digest.

    python -m library.baseline_1440 --stage data --run-dir results/lib/r0
    python -m library.baseline_1440 --stage data --with-digest --run-dir results/lib/r0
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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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


SELF_DISC_ANCHOR = "### Step-by-Step Analysis Instructions:"
DIGEST_HEADING_MARKER = "### Signal Summary"
BASELINE_DIR = "baseline_1440"
BASELINE_DIGEST_DIR = "baseline_1440_digest"


def inject_digest_into_self_disc(prompt: str, digest: str) -> str:
    """Insert the library digest block into a self_disc prompt.

    Position matches the library prompt: task + guidance, digest, then the analysis /
    selection instructions. The evidence block is untouched, so ``sample_id`` and the
    ``<ts><ts/>`` placeholder count stay the same.
    """
    from library.prompts import digest_block_text

    if not (digest or "").strip():
        return prompt
    if DIGEST_HEADING_MARKER in prompt:
        raise ValueError("prompt already carries a digest block")
    if SELF_DISC_ANCHOR not in prompt:
        raise ValueError(f"missing anchor {SELF_DISC_ANCHOR!r} in self_disc prompt")
    block = digest_block_text(digest)
    return prompt.replace(SELF_DISC_ANCHOR, f"{block}\n\n{SELF_DISC_ANCHOR}", 1)


def _digests_for_splits(
    run_dir: pathlib.Path,
    manifest: Any,
    profile: Any,
) -> Tuple[Dict[str, str], str]:
    """``sample_id -> rendered digest`` for D_tr, D_val and D_test."""
    from knowledge.eg_lite import eg_config_from_profile, load_eg_split, render_digest

    config = eg_config_from_profile(profile, run_dir)
    graphs = {
        graph.sample_id: graph
        for graph in load_eg_split(run_dir / "eg.jsonl", manifest)
    }
    from library.eval_final import _graphs_for_split

    graphs.update(_graphs_for_split(run_dir, "test", manifest, profile))
    return {
        sample_id: render_digest(graph, config)
        for sample_id, graph in graphs.items()
    }, config.digest_version


def _with_digest(
    row: Mapping[str, Any],
    sample_id: str,
    digests: Mapping[str, str],
    split: str,
) -> Dict[str, Any]:
    """Inject the digest into ``input`` and, when present, the user message text."""
    digest = digests.get(sample_id)
    if digest is None:
        raise SystemExit(
            f"[baseline] no EG graph for {split} sample {sample_id}; "
            "rebuild eg.jsonl / eg_test.jsonl first"
        )
    updated = dict(row)
    before = row.get("input")
    if before is not None:
        after = inject_digest_into_self_disc(str(before), digest)
        if sample_id_from_prompt(after) != sample_id:
            raise SystemExit(
                f"[baseline] digest injection moved the sample id of {sample_id}"
            )
        if after.count("<ts><ts/>") != str(before).count("<ts><ts/>"):
            raise SystemExit(
                f"[baseline] digest injection changed placeholders of {sample_id}"
            )
        updated["input"] = after
    messages = row.get("messages")
    if messages:
        content = str(messages[0].get("content") or "")
        injected = inject_digest_into_self_disc(content, digest)
        if injected.count("<ts><ts/>") != content.count("<ts><ts/>"):
            raise SystemExit(
                f"[baseline] digest injection changed placeholders of {sample_id}"
            )
        messages = [dict(message) for message in messages]
        messages[0]["content"] = injected
        updated["messages"] = messages
    if "input" not in updated and not messages:
        raise SystemExit(
            f"[baseline] {split} sample {sample_id} has neither input nor messages"
        )
    return updated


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
    with_digest: bool = False,
    profile: Any = None,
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

    digests: Dict[str, str] = {}
    digest_version = ""
    if with_digest:
        if profile is None:
            raise SystemExit(
                "[baseline] --with-digest needs a profile\n"
                "fix: python -m library.baseline_1440 --stage data --with-digest "
                "--run-dir results/lib/r0 --profile 2gpu"
            )
        digests, digest_version = _digests_for_splits(run_dir, manifest, profile)

    baseline_root.mkdir(parents=True, exist_ok=True)
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for row in _read_jsonl(source_train):
        sample_id = sample_id_from_prompt(str(row.get("input") or ""))
        if sample_id in train_ids:
            train_rows.append(
                _with_digest(row, sample_id, digests, "train")
                if with_digest
                else row
            )
        elif sample_id in val_ids:
            # Evaluation rows must not carry the teacher output.
            val = dict(row)
            val["output"] = ""
            val["sample_id"] = sample_id
            val_rows.append(
                _with_digest(val, sample_id, digests, "val")
                if with_digest
                else val
            )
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
            text_rows.append(
                _with_digest(row, sample_id, digests, "train_text")
                if with_digest
                else row
            )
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
        if with_digest:
            item = _with_digest(item, item["sample_id"], digests, "test")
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
        "with_digest": bool(with_digest),
        "digest_version": digest_version,
        "digest_position": SELF_DISC_ANCHOR if with_digest else "",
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
    exp = exp or f"{baseline_root.name}_{split}"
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
    from library.prompts import digest_block_text

    text = (
        "### Anomaly Type Guidance\n- CPU: rises\n\n"
        "### Step-by-Step Analysis Instructions:\nStep 1: Check M00\n\n"
        "### Input Evidence\nWindow:\n- start: 2022-05-01 00:02:04.681\n- end: x\n\n"
        "Traces:\n[T00] span\n\nMetrics:\n[M00] metric <ts><ts/>\n\nLogs:\n[L00] log\n"
    )
    sample_id = sample_id_from_prompt(text)
    assert sample_id.startswith("2022-05-01 00:02:04.681|"), sample_id

    # The digest goes between the guidance and the analysis instructions, and the
    # evidence block must come out byte-identical.
    injected = inject_digest_into_self_disc(text, "- M00 cpu +50%")
    assert injected.count("### Signal Summary") == 1, injected
    assert injected.index("### Signal Summary") < injected.index(SELF_DISC_ANCHOR)
    assert SELF_DISC_ANCHOR in injected
    assert sample_id_from_prompt(injected) == sample_id
    assert injected.count("<ts><ts/>") == text.count("<ts><ts/>")
    assert injected.split("### Input Evidence")[-1] == text.split("### Input Evidence")[-1]
    assert digest_block_text("- M00 cpu +50%") in injected

    # Empty digest is a no-op; a second injection is refused instead of doubling it.
    assert inject_digest_into_self_disc(text, "") == text
    try:
        inject_digest_into_self_disc(injected, "- M00 cpu +50%")
    except ValueError:
        pass
    else:
        raise AssertionError("double digest injection was accepted")
    try:
        inject_digest_into_self_disc("no anchors here", "- M00 cpu +50%")
    except ValueError:
        pass
    else:
        raise AssertionError("prompt without anchor was accepted")

    # A messages-only row gets the same block in its user message.
    row = {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "x"}]}
    updated = _with_digest(row, sample_id, {sample_id: "- M00 cpu +50%"}, "train_text")
    assert "### Signal Summary" in updated["messages"][0]["content"]
    assert _with_digest({"input": text}, sample_id, {sample_id: "- M00 cpu +50%"}, "train")[
        "input"
    ].count("### Signal Summary") == 1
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
    parser.add_argument("--with-digest", action="store_true",
                        help="I8 control: self_disc targets + the library digest block")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    run_dir = pathlib.Path(args.run_dir)
    default_root = run_dir / (BASELINE_DIGEST_DIR if args.with_digest else BASELINE_DIR)
    baseline_root = pathlib.Path(args.baseline_root or default_root)
    if args.stage == "data":
        from library.profile import load_profile

        build_data(
            run_dir,
            baseline_root,
            with_digest=args.with_digest,
            profile=load_profile(args.profile) if args.with_digest else None,
        )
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
