#!/usr/bin/env python
"""Drop POD_FAILURE rows from an already-sampled context-evidence split.

Use this when the sampled splits are the only artifacts available (stage 1 full
evidence and the stage 2 sampler already ran elsewhere). It rewrites the train/test
jsonl in place after taking a .bak copy, then verifies the resulting distribution.

    python scripts/data/drop_pod_failure.py \
        --train dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_2000_train.jsonl \
        --test  dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_1000_test.jsonl

    # preview only
    python scripts/data/drop_pod_failure.py --train ... --test ... --dry-run

    # put the result somewhere else instead of in place
    python scripts/data/drop_pod_failure.py --train ... --test ... --out-dir /tmp/4class

Why the class is dropped (measured, not assumed)
-----------------------------------------------
`scripts/data/dryrun_pod_failure_evidence.py` on the shipped splits reports, for the 2022
POD_FAILURE class:

  * 167/200 training windows carry a service-level label and no metric row names that
    service; up to 15 sibling replicas are displayed, so the failing pod cannot be
    attributed to any series at all.
  * Of the 33 windows whose own pod does have a direct series, only 16 move at the
    window minute - and all 16 move UP, while a process termination must show the
    activity collapsing.
  * Those 16 usable windows come from a single injection, all on 2022-05-01.
  * The raw candidate pool holds 3648 POD_FAILURE windows from only 10 injections.
  * No log line in the dataset carries a lifecycle signal (0/200 train, 0/28 test).

So the class is neither learnable nor measurable on this data. Dropping it is a label
decision, not a model decision. Keep this script's output next to the results.

Safety
------
* Writes `<file>.bak` once (never overwrites an existing .bak).
* Idempotent: running twice drops nothing the second time.
* Verifies counts before replacing the original, and restores the original if the
  verification fails.
* Refuses to write a split with zero positives.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import shutil
import sys
from typing import Any, Dict, List, Tuple

DROPPED_TYPE = "POD_FAILURE"


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return records


def is_dropped(record: Dict[str, Any]) -> bool:
    label = record.get("label") or {}
    if not label.get("has_anomaly"):
        return False
    return str(label.get("anomaly_type") or "").upper() == DROPPED_TYPE


def profile(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    positives = [r for r in records if (r.get("label") or {}).get("has_anomaly")]
    negatives = [r for r in records if not (r.get("label") or {}).get("has_anomaly")]
    per_type = collections.Counter(
        str((r.get("label") or {}).get("anomaly_type") or "?") for r in positives
    )
    injections: Dict[str, set] = collections.defaultdict(set)
    for record in positives:
        label = record.get("label") or {}
        injections[str(label.get("anomaly_type") or "?")].add(
            (
                str(record.get("window_start") or "")[:10],
                str(label.get("failure_type") or ""),
                str(label.get("affected_entity") or ""),
            )
        )
    return {
        "windows": len(records),
        "positives": len(positives),
        "negatives": len(negatives),
        "positive_rate": (len(positives) / len(records)) if records else 0.0,
        "per_type": dict(sorted(per_type.items())),
        "per_type_injections": {k: len(v) for k, v in sorted(injections.items())},
        "injections_total": len({item for group in injections.values() for item in group}),
        "dates": dict(
            sorted(
                collections.Counter(
                    str(r.get("window_start") or "")[:10] for r in records
                ).items()
            )
        ),
    }


def format_profile(profile_data: Dict[str, Any]) -> List[str]:
    lines = [
        f"  windows          : {profile_data['windows']}",
        f"  positives        : {profile_data['positives']}"
        f"  negatives: {profile_data['negatives']}"
        f"  positive rate: {profile_data['positive_rate']:.1%}",
        f"  per type         : {profile_data['per_type']}",
        f"  injections/type  : {profile_data['per_type_injections']}",
        f"  injections total : {profile_data['injections_total']}",
        f"  windows per date : {profile_data['dates']}",
    ]
    return lines


def process(
    path: pathlib.Path,
    out_dir: pathlib.Path | None,
    dry_run: bool,
    expect_positives: int | None,
) -> Tuple[pathlib.Path, Dict[str, Any], Dict[str, Any]]:
    if not path.is_file():
        raise SystemExit(f"[error] missing {path}")
    records = load_jsonl(path)
    kept = [r for r in records if not is_dropped(r)]
    dropped = len(records) - len(kept)

    before = profile(records)
    after = profile(kept)

    print(f"\n{path}")
    print(f"  dropping {DROPPED_TYPE}: {dropped} window(s)")
    print("  before:")
    for line in format_profile(before):
        print(line)
    print("  after:")
    for line in format_profile(after):
        print(line)

    if after["positives"] == 0:
        raise SystemExit(f"[error] {path}: every positive would be removed, aborting")
    if expect_positives is not None and after["positives"] != expect_positives:
        print(
            f"  [warn] expected {expect_positives} positives, got {after['positives']}",
            file=sys.stderr,
        )
    if after["positives"] != after["windows"] - after["negatives"]:
        raise SystemExit("[error] internal count mismatch")

    if dry_run:
        print("  [dry-run] nothing written")
        return path, before, after

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / path.name
    else:
        target = path
        backup = path.with_suffix(path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(path, backup)
            print(f"  backup -> {backup}")

    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("wt", encoding="utf-8") as handle:
        for record in kept:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # verify what was actually written before touching the original
    written = load_jsonl(temporary)
    if len(written) != len(kept):
        temporary.unlink(missing_ok=True)
        raise SystemExit("[error] written row count mismatch, original left untouched")
    if any(is_dropped(r) for r in written):
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"[error] {DROPPED_TYPE} still present after write, aborting")

    os.replace(temporary, target)
    print(f"  wrote -> {target} ({len(written)} rows)")
    return target, before, after


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", required=True, help="train context-evidence jsonl")
    parser.add_argument("--test", default=None, help="test context-evidence jsonl")
    parser.add_argument("--out-dir", default=None,
                        help="write results here instead of in place")
    parser.add_argument("--dry-run", action="store_true", help="report only")
    parser.add_argument("--expect-train-pos", type=int, default=None)
    parser.add_argument("--expect-test-pos", type=int, default=None)
    parser.add_argument("--report", default=None, help="write a markdown summary here")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else None
    results = []
    results.append(
        process(
            pathlib.Path(args.train),
            out_dir,
            args.dry_run,
            args.expect_train_pos,
        )
    )
    if args.test:
        results.append(
            process(
                pathlib.Path(args.test),
                out_dir,
                args.dry_run,
                args.expect_test_pos,
            )
        )

    print("\n=== summary ===")
    for path, before, after in results:
        print(
            f"{path.name}: {before['windows']} -> {after['windows']} windows"
            f" | positives {before['positives']} -> {after['positives']}"
            f" | injections {before['injections_total']} -> {after['injections_total']}"
        )

    if args.report:
        lines = ["# Dropping POD_FAILURE from the aiops2022 split", ""]
        lines.append(f"- dropped type: `{DROPPED_TYPE}`")
        lines.append(f"- dry run: {args.dry_run}")
        lines.append("")
        for path, before, after in results:
            lines.append(f"## {path.name}")
            lines.append("")
            lines.append("| | before | after |")
            lines.append("|---|---|---|")
            lines.append(f"| windows | {before['windows']} | {after['windows']} |")
            lines.append(f"| positives | {before['positives']} | {after['positives']} |")
            lines.append(f"| negatives | {before['negatives']} | {after['negatives']} |")
            lines.append(
                f"| positive rate | {before['positive_rate']:.1%} | {after['positive_rate']:.1%} |"
            )
            lines.append(f"| injections | {before['injections_total']} | {after['injections_total']} |")
            lines.append("")
            lines.append(f"per type before: `{before['per_type']}`")
            lines.append("")
            lines.append(f"per type after: `{after['per_type']}`")
            lines.append("")
            lines.append(f"injections per type after: `{after['per_type_injections']}`")
            lines.append("")
            lines.append(f"windows per date after: `{after['dates']}`")
            lines.append("")
        report_path = pathlib.Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"report -> {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
