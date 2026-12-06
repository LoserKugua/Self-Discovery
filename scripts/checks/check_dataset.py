#!/usr/bin/env python
"""Validate the raw dataset layout before wasting hours on extraction.

    python scripts/checks/check_dataset.py --dataset aiops2021
    python scripts/checks/check_dataset.py --dataset nezha

The extraction stages fail late and loudly (or, worse, silently produce zero
rows when the date-folder names do not match the groundtruth dates). This
script checks the layout first.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import sys
from collections import Counter

import yaml

CONFIG_PATH = pathlib.Path("config/datagen_config.yaml")

DEFAULTS = {
    "aiops2021": "dataset/AIOps_Challenge_2021",
    "aiops2022": "dataset/AIOps_Challenge_2022",
    "aiops202203": "dataset/AIOps_Challenge_2022train",
    "aiops2025": "dataset/AIOps_Challenge_2025",
    "nezha": "dataset/nezha",
}

AIOPS2021_REQUIRED_COLUMNS = ("service", "anomaly_type", "st_time", "ed_time")


def ok(msg: str) -> None:
    print(f"  [ OK ] {msg}")


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def err(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def human_size(n: int) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024.0
    return f"{n:.0f}P"


def tree_size(path: pathlib.Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def check_aiops2021(root: pathlib.Path) -> int:
    failures = 0
    gt_dates: Counter = Counter()
    gt = root / "groundtruth.csv"
    if not gt.is_file():
        err(f"missing {gt}")
        failures += 1
    else:
        with gt.open("rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        missing = [c for c in AIOPS2021_REQUIRED_COLUMNS if c not in fieldnames]
        if missing:
            err(f"groundtruth.csv missing columns {missing}; actual: {fieldnames}")
            failures += 1
        else:
            ok(f"groundtruth.csv: {len(rows)} labelled faults, columns OK")
        gt_dates = Counter(row["st_time"][:10] for row in rows if row.get("st_time"))
        print(f"         dates covered: {sorted(gt_dates)}")

    data_dir = root / "data"
    if not data_dir.is_dir():
        err(f"missing {data_dir}/ (date partitions belong here)")
        return failures + 1

    date_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not date_dirs:
        err(f"no date folders under {data_dir}/")
        return failures + 1
    ok(f"{len(date_dirs)} date folders under {data_dir}/")

    empty_dates = []
    total_metric = total_log = total_trace = 0
    for d in date_dirs:
        metric = list((d / "metric").rglob("*.csv")) if (d / "metric").is_dir() else []
        logs = []
        for name in ("log", "logs"):
            if (d / name).is_dir():
                logs += list((d / name).rglob("*.csv"))
        trace = list((d / "trace").rglob("*.csv")) if (d / "trace").is_dir() else []
        total_metric += len(metric)
        total_log += len(logs)
        total_trace += len(trace)
        if not (metric or logs or trace):
            empty_dates.append(d.name)

    print(f"         csv counts: metric={total_metric} log={total_log} trace={total_trace}")
    if empty_dates:
        err(f"{len(empty_dates)} date folders contain no metric/log/trace/*.csv: {empty_dates[:5]}")
        failures += 1
    if total_trace == 0:
        err("no trace/*.csv at all: samples are built from traces, so there would be none")
        failures += 1

    # date folder names must equal groundtruth st_time[:10]
    gt_keys = set(gt_dates)
    if gt_keys:
        mismatched = [d.name for d in date_dirs if d.name not in gt_keys]
        if mismatched:
            warn(
                f"{len(mismatched)} date folders are not among the groundtruth dates "
                f"(first 5: {mismatched[:5]}); samples from those days would all be normal"
            )
            warn(f"groundtruth date format example: {sorted(gt_keys)[:3]}")
    else:
        warn("cannot parse groundtruth dates, skipping the date-name check")

    return failures


def check_aiops2022(root: pathlib.Path) -> int:
    failures = 0
    gt = root / "groundtruth.csv"
    if not gt.is_file():
        err(f"missing {gt}")
        failures += 1
    else:
        ok(f"groundtruth.csv present ({human_size(gt.stat().st_size)})")
    data_dir = root / "data"
    if not data_dir.is_dir():
        err(f"missing {data_dir}/")
        return failures + 1
    date_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    ok(f"{len(date_dirs)} date folders under {data_dir}/")
    if not date_dirs:
        failures += 1
    return failures


def check_aiops202203(root: pathlib.Path) -> int:
    failures = 0
    if not (root / "groundtruth").is_dir():
        err(f"missing directory {root}/groundtruth/")
        failures += 1
    else:
        ok("groundtruth/ directory present")
    if not root.is_dir():
        err(f"missing {root}")
        return failures + 1
    subs = sorted(p for p in root.iterdir() if p.is_dir())
    ok(f"{len(subs)} subdirectories under {root}: {[p.name for p in subs[:5]]}")
    return failures


def check_aiops2025(root: pathlib.Path) -> int:
    failures = 0
    gt = root / "groundtruth.jsonl"
    if not gt.is_file():
        err(f"missing {gt}")
        failures += 1
    else:
        count = 0
        with gt.open("rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    json.loads(line)
                    count += 1
        ok(f"groundtruth.jsonl: {count} lines, JSON parses")
    if not root.is_dir():
        err(f"missing {root}")
        return failures + 1
    date_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    ok(f"{len(date_dirs)} subdirectories under {root}")
    if not date_dirs:
        failures += 1
    return failures


def check_nezha(root: pathlib.Path) -> int:
    failures = 0
    if not root.is_dir():
        err(f"missing {root}")
        return failures + 1
    subs = sorted(p for p in root.iterdir() if p.is_dir())
    ok(f"{len(subs)} subdirectories under {root}: {[p.name for p in subs[:5]]}")
    if not subs:
        failures += 1
    return failures


CHECKERS = {
    "aiops2021": check_aiops2021,
    "aiops2022": check_aiops2022,
    "aiops202203": check_aiops202203,
    "aiops2025": check_aiops2025,
    "nezha": check_nezha,
}

def scan_for_dataset(scan_root: pathlib.Path, max_depth: int = 4) -> list[tuple[pathlib.Path, str]]:
    """Look for anything that smells like a raw dataset under ``scan_root``."""
    hits: list[tuple[pathlib.Path, str]] = []
    if not scan_root.is_dir():
        return hits
    base_depth = len(scan_root.parts)
    for dirpath, dirnames, filenames in os.walk(scan_root):
        here = pathlib.Path(dirpath)
        if len(here.parts) - base_depth > max_depth:
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        if "groundtruth.csv" in filenames or "groundtruth.jsonl" in filenames:
            hits.append((here, "found a groundtruth file"))
        elif {"metric", "trace"} & set(dirnames):
            hits.append((here, "found a metric/ or trace/ subdirectory"))
    return hits


def report_missing(root: pathlib.Path, dataset: str) -> None:
    print(EXPECTED_LAYOUT)
    scan_root = pathlib.Path("dataset")
    print(f"probing {scan_root}/ ...")
    candidates = scan_for_dataset(scan_root) if scan_root.exists() else []
    if not candidates:
        print("  dataset/ is empty (or absent): the raw data has not been downloaded yet.")
        print()
        print("  download the dataset from the Google Drive link in README.md, then:")
        print(f"    mkdir -p {root.parent}")
        print(f"    cd {root.parent} && unzip -q <downloaded zip>")
        print("    # if the archive adds an extra level, move it or symlink it:")
        print(f"    ln -sfn /abs/path/extracted_dir {root}")
        print("  then re-run:  python scripts/checks/check_dataset.py --dataset %s" % dataset)
        return

    print("  candidates found (closest first):")
    for here, why in candidates[:10]:
        rel = here.as_posix()
        deepest = ""
        if (here / "groundtruth.csv").is_file() or (here / "groundtruth.jsonl").is_file():
            deepest = rel
        print(f"    - {rel}   ({why})")
    print()
    print("  fix with either of these:")
    print(f"    ln -sfn '<path chosen above>' {root}")
    print("    # or edit config/datagen_config.yaml:")
    print(f"    #   {dataset}_dataset_dir: \"<path chosen above>\"")
    print()
    print("  note: the chosen directory must contain both the groundtruth file and date folders")
    print("  (date folder name = first 10 chars of st_time in groundtruth).")

EXPECTED_LAYOUT = """
Expected layout (aiops2021):

  dataset/AIOps_Challenge_2021/
    |-- groundtruth.csv                columns: service, anomaly_type, st_time, ed_time, ...
    `-- data/
        `-- 2021-06-01/                <- folder name must equal the first 10 chars of st_time
            |-- metric/*.csv           <- searched recursively, any nesting is fine
            |-- log/*.csv              <- or logs/
            `-- trace/*.csv            <- required; no traces means no samples
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="aiops2021", choices=tuple(DEFAULTS))
    parser.add_argument(
        "--root",
        default=None,
        help="override the default path (from <dataset>_dataset_dir in config/datagen_config.yaml)",
    )
    args = parser.parse_args()

    config = {}
    if CONFIG_PATH.is_file():
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}

    key = f"{args.dataset}_dataset_dir"
    root = pathlib.Path(args.root or config.get(key) or DEFAULTS[args.dataset])

    print(f"=== checking {args.dataset} ===")
    print(f"config key: {key}")
    print(f"root: {root.resolve() if root.exists() else root} (cwd={pathlib.Path.cwd()})")
    if config.get(key):
        ok(f"datagen_config.yaml sets {key}: {config[key]}")
    else:
        warn(f"{key} not set in datagen_config.yaml, using default {DEFAULTS[args.dataset]}")

    if not root.is_dir():
        err(f"{root} does not exist")
        report_missing(root, args.dataset)
        sys.exit(1)

    print(f"size: {human_size(tree_size(root))}")
    failures = CHECKERS[args.dataset](root)

    print()
    if failures:
        print(f"=== {failures} problem(s) found; fix them before --mode full ===")
        print(EXPECTED_LAYOUT)
        sys.exit(1)
    print("=== passed; you can run --mode full ===")


if __name__ == "__main__":
    main()
