#!/usr/bin/env python
"""Inspect raw outputs of samples that failed discovery validation.

Source: `discovery_failures_*.jsonl`, written by
`models/build_ad_llm_self_discovery_dataset.py` when retries are exhausted.

    python scripts/analysis/inspect_discovery_failures.py                 # newest file
    python scripts/analysis/inspect_discovery_failures.py --dataset aiops2022
    python scripts/analysis/inspect_discovery_failures.py --path some.jsonl
    python scripts/analysis/inspect_discovery_failures.py --chars 600

What it reports:
  1. failure reason histogram
  2. head/tail of each raw output (the tail shows truncation)
  3. whether the prompt contains a stop token (`<|im_end|>` / `<|endoftext|>`),
     which deterministically truncates generation to an empty string
  4. label distribution of the failing samples (to detect class bias)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")


def find_latest(dataset: str | None) -> pathlib.Path | None:
    pattern = "discovery_failures_*.jsonl"
    roots = list(pathlib.Path("dataset/data/aiops_align").glob(f"*/{pattern}"))
    roots += list(pathlib.Path("dataset/data/aiops_align").glob(f"*/*/{pattern}"))
    if dataset:
        roots = [p for p in roots if dataset in str(p)]
    if not roots:
        return None
    return max(roots, key=lambda p: p.stat().st_mtime)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=None, help="only look at this dataset")
    parser.add_argument("--path", default=None, help="explicit dump file")
    parser.add_argument("--chars", type=int, default=400, help="characters shown per output")
    args = parser.parse_args()
    # Some terminals use GBK and would crash on non-ASCII output.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    path = pathlib.Path(args.path) if args.path else find_latest(args.dataset)
    if path is None or not path.is_file():
        print("no discovery_failures_*.jsonl found.")
        print("it is only written when discovery retries are exhausted; run once to expose it.")
        return 1

    records = []
    with path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))

    # Detect class bias: a failure bunch on one label biases the mined global path.
    label_counts: Counter = Counter()
    for record in records:
        label = record.get("label") or {}
        label_counts[
            (str(label.get("anomaly_type") or "?"), bool(label.get("has_anomaly")))
        ] += 1
    if label_counts:
        total = sum(label_counts.values())
        share = total / 2000.0
        print(f"labels of failing samples (total {total}, {share:.2%} of 2000):")
        for (atype, has_anom), count in label_counts.most_common():
            kind = "anomaly" if has_anom else "normal"
            print(f"  {atype:12s} ({kind})  {count}")
        if len(label_counts) == 1 and total >= 3:
            print("  !!! all failures share one label: the mined global path may be biased")
        print()

    print(f"file: {path}")
    print(f"records: {len(records)}")
    print()

    reasons: Counter = Counter()
    for record in records:
        for name, count in (record.get("reasons") or {}).items():
            reasons[name] += count
    if reasons:
        print("=== failure reasons ===")
        for name, count in reasons.most_common():
            print(f"  {count:>4}x {name}")
        print()

    suspicious = [
        record
        for record in records
        if any(token in str(record.get("prompt_head") or "") for token in STOP_TOKENS)
    ]
    if suspicious:
        print("!!! prompt contains a stop token -> generation stops immediately (deterministic) !!!")
        for record in suspicious:
            print(f"    sample idx={record.get('sample_idx')}")
        print()

    print("=== per sample ===")
    for record in records:
        idx = record.get("sample_idx")
        chars = record.get("raw_output_chars", len(record.get("last_raw_output") or ""))
        print(f"--- sample idx={idx} | valid candidates {record.get('valid_candidates')}/4 | {chars} chars")
        print(f"    last reason: {record.get('last_failure_reason')}")
        raw = str(record.get("last_raw_output") or "")
        if not raw.strip():
            print("    empty output -> check for a stop token in the prompt, or immediate EOS")
        else:
            half = max(60, args.chars // 2)
            print(f"    head: {raw[:half].replace(chr(10), ' / ')}")
            print(f"    tail: {raw[-half:].replace(chr(10), ' / ')}")
        print()

    print("=== how to read this ===")
    print("  tail stops mid-sentence   -> truncated by max_tokens: DISCOVERY_MAX_NEW_TOKENS=12288")
    print("  tail has no </type>       -> same")
    print("  empty output              -> stop token in prompt / immediate EOS")
    print("  prose without sections    -> model ignored the format; DISCOVERY_ON_FAIL=partial")
    print("  sections present but wrong titles/order -> check RATIONALE_SECTION_PATTERN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
