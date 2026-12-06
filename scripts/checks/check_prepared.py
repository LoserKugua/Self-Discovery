#!/usr/bin/env python
"""Check that prepared intermediate artifacts are laid out correctly, and which stage to start from.

    python scripts/checks/check_prepared.py --dataset aiops2021
    python scripts/checks/check_prepared.py --dataset nezha
    python scripts/checks/check_prepared.py --dataset aiops2021 --variant pos1_neg6

Three layers live under `dataset/data/`:

    (1) dataset/data/context_evidence/<tag>/                    full evidence (--mode full)
    (2) dataset/data/context_evidence/<tag>_sampled/<variant>/  sampling + consistency validation
    (3) dataset/data/aiops_align/<tag>/<variant>/               final SFT data

If (2) or (3) already exist you can skip (1) (2-8h CPU) and (2) (4-8h GPU).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

DEFAULTS = {
    "aiops2021": "dataset/data",
    "aiops2022": "dataset/data",
    "aiops202203": "dataset/data",
    "aiops2025": "dataset/data",
    "nezha": "dataset/data",
}

# Default data mode per dataset; keep in sync with scripts/pipeline/*.sh
DEFAULT_MODE = {
    "aiops2021": "self_disc",
    "aiops2022": "free",
    "aiops202203": "free",
    "aiops2025": "self_disc",
    "nezha": "full",
}

REQUIRED_RECORD_KEYS = ("label", "metrics", "logs", "traces", "window_start", "window_end")


def ok(msg: str) -> None:
    print(f"  [ OK ] {msg}")


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def err(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def count_lines(path: pathlib.Path) -> int:
    with path.open("rt", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def peek_record(path: pathlib.Path) -> dict:
    with path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                return json.loads(line)
    return {}


def validate_evidence_file(path: pathlib.Path) -> int:
    """Return the number of problems found in one sampled-evidence jsonl."""
    problems = 0
    try:
        total = count_lines(path)
    except OSError as exc:
        err(f"cannot read {path}: {exc}")
        return 1
    if total == 0:
        err(f"{path.name} is empty")
        return 1
    ok(f"{path.name}: {total} samples")

    try:
        record = peek_record(path)
    except json.JSONDecodeError as exc:
        err(f"{path.name} first line is not valid JSON: {exc}")
        return 1

    missing = [key for key in REQUIRED_RECORD_KEYS if key not in record]
    if missing:
        err(f"{path.name} samples are missing fields {missing}")
        problems += 1
    else:
        metrics_text = str(record.get("metrics") or "")
        series = record.get("timeseries") or []
        placeholders = metrics_text.count("<ts><ts/>")
        print(
            f"         first sample: metric slots={placeholders} series={len(series)} "
            f"traces={len(record.get('traces') or [])} "
            f"label={sorted((record.get('label') or {}).keys())}"
        )
        if placeholders != len(series):
            warn(
                f"         <ts><ts/> count ({placeholders}) does not match timeseries length ({len(series)});"
                "filling the prompt will raise ValueError"
            )
    return problems


def suggest_moves(expected_dir: pathlib.Path, tag: str) -> None:
    """If the expected dir is missing, look for the folder somewhere under dataset/."""
    print(f"  looking for {tag}_sampled under dataset/ ...")
    found = sorted(pathlib.Path("dataset").rglob(f"{tag}_sampled"))
    if not found:
        print("    not found. Download dataset/context_evidence/%s_sampled from Drive." % tag)
        return
    for hit in found:
        print(f"    found: {hit}")
        rel = hit.relative_to(expected_dir.parent.parent)
        if str(rel) != expected_dir.parent.name:
            print(f"      it belongs in {expected_dir.parent}; you can:")
            print(f"        mkdir -p {expected_dir.parent}")
            print(f"        mv '{hit}' '{expected_dir.parent}/'")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="aiops2021", choices=tuple(DEFAULTS))
    parser.add_argument("--variant", default="pos1_neg6", help="default pos1_neg6")
    parser.add_argument(
        "--mode",
        default=None,
        help="data mode: ad/full/free/self_disc/skill_disc; defaults per dataset",
    )
    parser.add_argument("--root", default=DEFAULTS["aiops2021"], help="path to dataset/data")
    args = parser.parse_args()

    tag = args.dataset
    variant = args.variant
    mode = args.mode or DEFAULT_MODE.get(tag, "self_disc")
    data_root = pathlib.Path(args.root)

    ctx_dir = data_root / "context_evidence" / f"{tag}_sampled" / variant
    ctx_alt = data_root / "context_evidence" / f"{tag}_sampled"
    train_ctx = ctx_dir / f"{tag}_trace_evidence_sample_2000_train.jsonl"
    test_ctx = ctx_dir / f"{tag}_trace_evidence_sample_1000_test.jsonl"
    consistency = ctx_dir / f"{tag}_trace_evidence_consistency_candidates.jsonl"
    full_dir = data_root / "context_evidence" / tag
    align_dir = data_root / "aiops_align" / tag / variant

    print(f"=== checking {tag} (variant={variant}, mode={mode}) ===")
    print(f"dataset/data root: {data_root.resolve()}")
    problems = 0

    print("\n--- (1) full evidence (only needed to re-run --mode full) ---")
    if full_dir.is_dir():
        ok(f"{full_dir} present")
    else:
        print(f"  missing: {full_dir}  -> fine: (2) is all you need")

    print("\n--- (2) sampled evidence (input for stage 3) ---")
    if not ctx_dir.is_dir():
        err(f"missing directory {ctx_dir}")
        problems += 1
        # common mistake: jsonl files sit directly under <tag>_sampled/ without the variant level
        direct = [
            p
            for p in (ctx_alt.glob("*.jsonl") if ctx_alt.is_dir() else [])
        ]
        if direct:
            print(f"  {len(direct)} jsonl files sit directly under {ctx_alt}/ (missing the {variant}/ level)")
            print("  fix with either of these:")
            print(f"    mkdir -p '{ctx_dir}' && mv '{ctx_alt}'/*.jsonl '{ctx_dir}/'")
            print(f"    # or symlink: ln -sfn '{ctx_alt}' '{ctx_dir}'")
        else:
            suggest_moves(ctx_dir, tag)
    else:
        for path in (train_ctx, test_ctx):
            if path.is_file():
                problems += validate_evidence_file(path)
            else:
                err(f"missing {path.name}")
                problems += 1
        if consistency.is_file():
            ok(f"{consistency.name}: {count_lines(consistency)} consistency cache records"
               "(re-running --mode sampled can skip 4-8h of GPU)")
        else:
            print(f"  optional: {consistency.name} absent (only needed to re-sample)")

    # The builder names files after the actual row count. After dropping POD_FAILURE
    # (aiops2022 4-class) the files are ..._1800_no_train / ..._972_no_test, so do not
    # hard-code 2000/1000 here. Prefer the standard name, otherwise use the newest
    # matching file.
    def newest(pattern: str) -> pathlib.Path:
        matches = sorted(align_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
        return matches[-1] if matches else align_dir / pattern.replace("*", "2000", 1)

    preferred_train = align_dir / f"{tag}_{mode}_llm_Qwen3.5-9B_2000_no_train.jsonl"
    if preferred_train.is_file():
        no_train = preferred_train
    else:
        no_train = newest(f"{tag}_{mode}_llm_Qwen3.5-9B_*_no_train.jsonl")
    base = no_train.stem if no_train.is_file() else f"{tag}_{mode}_llm_Qwen3.5-9B_2000_no_train"
    messages = align_dir / f"{base}_messages.jsonl"
    messages_text = align_dir / f"{base}_messages_text.jsonl"
    preferred_test = align_dir / f"{tag}_{mode}_llm_Qwen3.5-9B_1000_no_test.jsonl"
    if preferred_test.is_file():
        test_set = preferred_test
    else:
        test_set = newest(f"{tag}_{mode}_llm_Qwen3.5-9B_*_no_test.jsonl")

    print(f"\n--- (3) SFT data triple (mode={mode}) ---")
    for path in (no_train, messages, messages_text, test_set):
        if path.is_file():
            ok(f"{path.name} ({count_lines(path)} lines)")
        else:
            print(f"  missing: {path.name}")
    if align_dir.is_dir():
        shown = {no_train.name, messages.name, messages_text.name, test_set.name}
        others = sorted(p.name for p in align_dir.glob("*.jsonl") if p.name not in shown)
        if others:
            print("  other files in this directory (not for the current mode):")
            for name in others:
                print(f"         {name}")

    print("\n" + "=" * 62)
    if problems:
        print(f"{problems} problem(s) found, follow the hints above")
        return 1

    print("result:")
    if train_ctx.is_file() and test_ctx.is_file():
        print("  (2) ready -> pipeline skips stages 1-2")
    else:
        print(f"  (2) missing -> python -m preprocessing.{tag}_extract_context_evidence --mode full")
        print(f"           python -m preprocessing.{tag}_extract_context_evidence --mode sampled")

    if messages_text.is_file():
        print("  SFT input ready -> stages 3-4 can be skipped")
    elif no_train.is_file():
        print("  only *_no_train.jsonl present -> run rationalization (CPU, minutes) to build the SFT input:")
        print("    python -m models.rationalization_assemble --prompt-mode <free|full> \\")
        print(f"      --input '{no_train}' \\")
        print(f"      --messages-output '{messages}' \\")
        print(f"      --text-output     '{messages_text}'")
        print("    (use full when the original output has exactly 5 steps, free when it varies)")
    else:
        print("  (3) missing -> data synthesis required (GPU 3-6h)")

    print(f"\n  one command (skips finished stages):  bash scripts/pipeline/{tag}_pipeline.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
