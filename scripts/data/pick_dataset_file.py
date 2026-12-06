#!/usr/bin/env python
"""Pick the newest dataset file whose labels fit a given anomaly-type set.

The dataset builder names its output after the actual row count
(`..._<count>_no_train.jsonl`), so a directory accumulates 5-class files
(2000/1000 rows) next to 4-class ones (1800/972 rows) after a class is dropped.
Training on the wrong one silently produces a model that still knows the removed
class, or a test set with labels the model cannot emit.

    python scripts/data/pick_dataset_file.py \
        --glob "dataset/data/aiops_align/aiops2022/pos1_neg6/*_no_train.jsonl" \
        --types CPU,MEMORY,NETWORK,DISK

    # print the chosen path only (for shell consumption)
    python scripts/data/pick_dataset_file.py --glob ... --types ... --quiet

Exit codes:
    0  found and printed on stdout
    1  candidates exist but none matches the type set
    2  no candidates at all
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys
from typing import Iterable, List, Set, Tuple


def label_types(path: pathlib.Path) -> Set[str]:
    """Anomaly types present in the file. Also reports whether it looks well-formed."""
    types: Set[str] = set()
    with path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            label = record.get("label") or {}
            if label.get("has_anomaly"):
                types.add(str(label.get("anomaly_type") or "").upper())
    return types


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--glob", required=True, help="pattern to expand")
    parser.add_argument(
        "--types",
        default="CPU,MEMORY,NETWORK,DISK",
        help="comma separated allowed anomaly types (default: the 4-class aiops2022 set)",
    )
    parser.add_argument("--quiet", action="store_true", help="print only the path")
    parser.add_argument(
        "--exclude",
        default=None,
        help="path substring to skip (e.g. a .bak file)",
    )
    args = parser.parse_args()

    allowed = {
        name.strip().upper() for name in args.types.split(",") if name.strip()
    }
    candidates = [
        pathlib.Path(p)
        for p in glob.glob(args.glob)
        if pathlib.Path(p).is_file()
        and not p.endswith(".bak")
        and not p.endswith(".tmp")
        and (args.exclude is None or args.exclude not in p)
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    if not candidates:
        print(f"[pick] no files match {args.glob}", file=sys.stderr)
        return 2

    rejected: List[Tuple[pathlib.Path, Set[str]]] = []
    chosen = None
    for path in candidates:
        try:
            found = label_types(path)
        except OSError as exc:
            print(f"[pick] cannot read {path}: {exc}", file=sys.stderr)
            continue
        if found and found <= allowed:
            chosen = path
            break
        rejected.append((path, found))

    if chosen is None:
        print(
            f"[pick] {len(candidates)} candidate(s) but none uses only "
            f"{{{', '.join(sorted(allowed))}}}",
            file=sys.stderr,
        )
        for path, found in rejected:
            print(f"[pick]   {path.name}: {sorted(found) or 'no positive rows'}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"[pick] chose {chosen.name}", file=sys.stderr)
        for path, found in rejected:
            print(
                f"[pick]   skipped {path.name}: {sorted(found) or 'no positive rows'}",
                file=sys.stderr,
            )
    print(chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
