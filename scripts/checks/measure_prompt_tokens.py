#!/usr/bin/env python
"""Measure how long real prompts are, to pick max_model_len / --max_length.

        python scripts/checks/measure_prompt_tokens.py                      # auto-detect messages_text.jsonl
    python scripts/checks/measure_prompt_tokens.py --n 100
        python scripts/checks/measure_prompt_tokens.py --source train       # measure the input field
        python scripts/checks/measure_prompt_tokens.py --file some.jsonl

Why: an aiops2021 sample carries 1654 traces, so prompts can exceed max_model_len in
config/llm_context_limits.yaml. Oversized prompts cause three different failures:

    * data synthesis: LLMClient silently truncates to max_model_len-margin (drops trailing logs)
    * evaluation: raises immediately (it refuses to truncate evaluation evidence)
    * SFT: ms-swift truncates by --max_length (drops evidence before the assistant turn)

Measure first, then set max_model_len.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys

import yaml

# `python scripts/xxx.py` puts scripts/ on sys.path[0], not the repo root, so
# `import models.xxx` fails. Add the repo root explicitly.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Repo modules and config/ are read relative to cwd; chdir back when started elsewhere.
if not pathlib.Path("config/datagen_config.yaml").is_file():
    os.chdir(REPO_ROOT)

CONFIG_PATH = pathlib.Path("config/datagen_config.yaml")
LIMITS_PATH = pathlib.Path("config/llm_context_limits.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}


def load_limits(model_path: str) -> tuple[int, int]:
    limits = yaml.safe_load(LIMITS_PATH.read_text(encoding="utf-8")) or {}
    name = pathlib.Path(str(model_path).rstrip("/")).name
    merged = {**(limits.get("defaults") or {}), **((limits.get("models") or {}).get(name) or {})}
    return int(merged.get("max_model_len", 0)), int(merged.get("max_generation_tokens", 0))


DEFAULT_MODE = {
    "aiops2021": "self_disc",
    "aiops2022": "free",
    "aiops202203": "free",
    "aiops2025": "self_disc",
    "nezha": "full",
}


def render_evidence_prompt(record: dict, dataset: str, mode: str) -> str:
    """Render a prompt with the repository template (identical to stage 3)."""
    situation = "microservice"
    if mode == "self_disc":
        import models.build_ad_llm_self_discovery_dataset as builder

        builder.configure_dataset(dataset, 1, 6)
        # A representative CoT path placeholder (real paths are usually <= 12 steps)
        dummy_path = " -> ".join(f"Step {i}: inspect telemetry signal {i}" for i in range(1, 13))
        return builder.build_final_input_prompt(record, situation, dummy_path)

    try:
        import models.build_ad_llm_dataset as builder
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "cannot import models: %s" % exc
            + chr(10)
            + "  sys.path[0]=%s" % sys.path[0]
            + chr(10)
            + "  run from the repository root: cd %s && python scripts/checks/measure_prompt_tokens.py ..." % REPO_ROOT
        ) from exc

    builder.configure_dataset(dataset, mode, 1, 6)
    return builder.build_input_prompt(record, situation)


def report(counts: list[int], plain_limit: int, max_new: int, source: str) -> None:
    print(f"sampled {len(counts)} prompts")
    for label, value in (
        ("min", min(counts)),
        ("p50", statistics.median(counts)),
        ("p90", pct(counts, 0.90)),
        ("p99", pct(counts, 0.99)),
        ("max", max(counts)),
    ):
        print(f"  {label:<6} {value:>8.0f}")
    over = sum(1 for c in counts if c > plain_limit)
    print(f"  > max_model_len({plain_limit}): {over}/{len(counts)}")
    print()
    need = max(counts) + max_new
    print("inference (config/llm_context_limits.yaml max_model_len):")
    print(f"  max(prompt)={max(counts)} + max_generation_tokens={max_new} = {need}")
    if need > plain_limit:
        print(f"  -> current {plain_limit} is not enough, raise to {((need // 8192) + 1) * 8192}")
    else:
        print(f"  -> current {plain_limit} is enough")
    print()
    print("SFT (--max_length):")
    sft_need = max(counts) + 2048  # headroom for the assistant output
    if sft_need > 32768:
        print(f"  max(prompt)+2k = {sft_need} > 32768 -> set MAX_LENGTH="
              f"{((sft_need // 4096) + 1) * 4096}; otherwise long samples are dropped by truncation_strategy=delete")
    else:
        print(f"  max(prompt)+2k = {sft_need} <= 32768 -> default MAX_LENGTH is enough")


def pct(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return ordered[idx]


def pick_evenly(path: pathlib.Path, n: int) -> list[dict]:
    records = []
    with path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    if n and len(records) > n:
        step = len(records) / n
        records = [records[int(i * step)] for i in range(n)]
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="aiops2021")
    parser.add_argument("--variant", default="pos1_neg6")
    parser.add_argument(
        "--source",
        choices=["auto", "messages", "train", "evidence"],
        default="auto",
        help=(
            "messages=messages_text.jsonl (exact SFT input); "
            "train=the input field of *_no_train.jsonl (inference prompt); "
            "evidence=render from context_evidence directly (works before stage 3, recommended)"
        ),
    )
    parser.add_argument(
        "--mode",
        default=None,
        help="prompt template for evidence mode: ad/full/free/self_disc (defaults per dataset)",
    )
    parser.add_argument("--file", default=None, help="explicit jsonl path")
    parser.add_argument("--n", type=int, default=40, help="number of samples, 0 = all")
    args = parser.parse_args()

    config = load_config()
    model_path = config.get("dataset_llm_path", "LLMs/Qwen3.5-9B")
    plain_limit, max_new = load_limits(model_path)

    # mode applies to every source (previously only evidence used it)
    mode = args.mode or DEFAULT_MODE.get(args.dataset, "self_disc")
    if mode not in {"ad", "full", "free", "self_disc"}:
        raise SystemExit(f"unknown mode: {mode} (expected ad / full / free / self_disc)")

    align = pathlib.Path("dataset/data/aiops_align") / args.dataset / args.variant
    base = f"{args.dataset}_{mode}_llm_Qwen3.5-9B_2000_no_train"
    messages_file = align / f"{base}_messages_text.jsonl"
    train_file = align / f"{base}.jsonl"

    source = args.source
    if source == "evidence":
        # no need to wait for stage 3; render the prompt from stage 2 evidence
        variant = args.variant
        evidence = (
            pathlib.Path("dataset/data/context_evidence")
            / f"{args.dataset}_sampled"
            / variant
            / f"{args.dataset}_trace_evidence_sample_2000_train.jsonl"
        )
        if not evidence.is_file():
            print(f"sampled evidence not found: {evidence}")
            return 1
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        records = pick_evenly(evidence, args.n)
        counts = []
        for record in records:
            prompt = render_evidence_prompt(record, args.dataset, mode)
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
            )
            ids = ids.get("input_ids") if hasattr(ids, "get") else ids
            counts.append(len(ids))
        print(f"file: {evidence}")
        print(f"source: evidence (mode={mode}, rendered on the fly)")
        report(counts, plain_limit, max_new, source="evidence")
        return 0

    if args.file:
        target = pathlib.Path(args.file)
    elif source == "messages":
        target = messages_file
    elif source == "train":
        target = train_file
    else:  # auto: prefer messages_text, else train
        if messages_file.is_file():
            target, source = messages_file, "messages"
        elif train_file.is_file():
            target, source = train_file, "train"
        else:
            print(f"none of these files found (mode={mode}):")
            print(f"  {messages_file}")
            print(f"  {train_file}")
            print("  change mode: --mode free|full|ad|self_disc")
            print("  or pass --file <jsonl>")
            print("  (to measure evidence length before stage 3: --source evidence)")
            return 1

    if not target.is_file():
        print(f"file not found: {target}")
        return 1

    # sniff the fields: the test split has only input, messages_text has only messages
    if source == "auto":
        try:
            probe = pick_evenly(target, 1)[0]
        except (IndexError, json.JSONDecodeError):
            print(f"cannot read {target}")
            return 1
        if isinstance(probe.get("messages"), list):
            source = "messages"
        elif "input" in probe:
            source = "train"
        else:
            print(f"{target} has neither messages nor input; fields: {sorted(probe)} ")
            return 1

    print(f"model: {model_path}")
    print(f"context config: max_model_len={plain_limit} max_generation_tokens={max_new}")
    print(f"file: {target}")
    print(f"source: {source}")
    print()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)

    records = pick_evenly(target, args.n)
    counts: list[int] = []
    skipped = 0
    probe_keys: list[str] = sorted(records[0]) if records else []
    for record in records:
        if source == "messages":
            messages = record.get("messages")
            if not isinstance(messages, list):
                skipped += 1
                continue
            try:
                ids = tokenizer.apply_chat_template(messages, tokenize=True)
            except TypeError:
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        else:
            prompt = str(record.get("input") or "")
            if not prompt:
                skipped += 1
                continue
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
            )
        ids = ids.get("input_ids") if hasattr(ids, "get") else ids
        counts.append(len(ids))

    if not counts:
        print(f"no samples measured (source={source}, skipped {skipped})")
        print(f"file fields: {probe_keys}")
        print("  has messages -> use --source messages")
        print("  has input    -> use --source train")
        return 1
    if skipped:
        print(f"note: {skipped}/{len(records)} records lack '{'messages' if source == 'messages' else 'input'}', skipped")

    print(f"sampled {len(counts)} prompts")
    print(f"  min    {min(counts):>8}")
    print(f"  p50    {statistics.median(counts):>8.0f}")
    print(f"  p90    {pct(counts, 0.90):>8}")
    print(f"  p99    {pct(counts, 0.99):>8}")
    print(f"  max    {max(counts):>8}")
    over = sum(1 for c in counts if c > plain_limit)
    print(f"  > max_model_len({plain_limit}): {over}/{len(counts)}")
    print()

    if source == "messages":
        # SFT counts only input length (the assistant turn also counts toward max_length)
        recommended = pct(counts, 0.99)
        print("SFT (scripts/lora/*.sh --max_length):")
        print(f"  p99 = {recommended}, the script currently uses 32768")
        if recommended > 32768:
            print(f"  -> {recommended - 32768} tokens would be truncated; raise --max_length to "
                  f"{((recommended // 4096) + 1) * 4096}")
            print("     cost: doubling the sequence length roughly doubles activation memory, so "
                  "PER_DEVICE_BS")
        else:
            print("  -> 32768 is enough")
    else:
        need = max(counts) + max_new
        print("inference (config/llm_context_limits.yaml max_model_len):")
        print(f"  max(prompt)={max(counts)} + max_generation_tokens={max_new} = {need}")
        if need > plain_limit:
            print(f"  -> current {plain_limit} is not enough, raise to {((need // 8192) + 1) * 8192}")
            print("     note: max_model_len does not cost extra VRAM; vLLM just splits the KV pool"
                  "more finely (fewer concurrent sequences) as long as one sequence fits")
        else:
            print(f"  -> current {plain_limit} is enough")
    return 0


if __name__ == "__main__":
    sys.exit(main())
