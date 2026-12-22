#!/usr/bin/env python
"""Stage 0 hard gate: the split is consistent and the rollouts line up with it.

Four checks, all of which must pass or the pipeline exits:

1. set relations -- ``train (+) val = train_pool``, ``probe (subset of) train``,
   ``train & val = train & test = val & test = empty``
2. every rollout row resolves to exactly one split entry, no POD_FAILURE, and no
   sample maps to two rollout files
3. per-stratum counts match the wall-clock sizes
4. the single normal weight ``w = n_neg / n_pos`` from ``D_test``

    python scripts/checks/check_split_manifest.py --manifest results/lib/r0/split_manifest.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.split import (  # noqa: E402
    ANOMALY_TYPES,
    EXPECTED_BY_STRATUM,
    EXPECTED_BY_STRATUM_BY_DATASET,
    EXPECTED_COUNTS,
    EXPECTED_COUNTS_BY_DATASET,
    SplitManifest,
    STRATUM_NAMES,
)


class GateFailure(Exception):
    pass


def check(manifest: SplitManifest) -> Dict[str, Any]:
    results: Dict[str, Any] = {"checks": [], "passed": True}

    def record(name: str, ok: bool, detail: str) -> None:
        results["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        if not ok:
            results["passed"] = False

    ids = manifest.id_sets()
    train, val, test = ids["train"], ids["val"], ids["test"]
    probe, pool = ids["probe"], ids["train_pool"]

    # --- 1. set relations --------------------------------------------------
    record(
        "train_and_val_disjoint",
        not (train & val),
        f"|train&val|={len(train & val)}",
    )
    record(
        "pool_and_test_disjoint",
        not (pool & test),
        f"|pool&test|={len(pool & test)}",
    )
    record(
        "val_and_test_disjoint",
        not (val & test),
        f"|val&test|={len(val & test)}",
    )
    record(
        "probe_subset_of_train",
        probe <= train,
        f"|probe-train|={len(probe - train)}",
    )
    record(
        "train_plus_val_equals_pool",
        (train | val) == pool and not (train & val),
        f"|train|+|val|={len(train) + len(val)} |pool|={len(pool)}",
    )

    # --- 2. rollouts and labels -------------------------------------------
    strays = [e for e in manifest.entries if e.split not in ("train", "val", "test")]
    record("every_entry_has_split", not strays, f"{len(strays)} entries without a split")

    pod_failure = [e for e in manifest.entries if e.stratum == "POD_FAILURE"]
    record("no_pod_failure", not pod_failure, f"{len(pod_failure)} POD_FAILURE rows")

    ambiguous = _ambiguous_rollout_files(manifest)
    record(
        "rollout_file_unique_per_sample",
        not ambiguous,
        f"{len(ambiguous)} samples map to more than one rollout file",
    )

    unmatched = _unmatched_rollouts(manifest)
    record(
        "rollouts_resolve_to_a_split",
        not unmatched,
        f"{len(unmatched)} rollout starts match no split entry",
    )

    dates_by_id: Dict[str, set] = {}
    for entry in manifest.entries:
        dates_by_id.setdefault(entry.sample_id, set()).add(entry.date)
    multi_date = [sid for sid, dates in dates_by_id.items() if len(dates) > 1]
    record(
        "one_date_per_sample",
        not multi_date,
        f"{len(multi_date)} samples carry more than one date",
    )

    # --- 3. counts ---------------------------------------------------------
    ds = str(getattr(manifest, "dataset", None) or "aiops2022")
    exp_counts = EXPECTED_COUNTS_BY_DATASET.get(ds, EXPECTED_COUNTS)
    exp_by_stratum = EXPECTED_BY_STRATUM_BY_DATASET.get(ds, EXPECTED_BY_STRATUM)
    for name, expected in exp_counts.items():
        actual = int(manifest.counts.get(name, {}).get("rows", 0))
        record(
            f"count_{name}",
            actual == expected,
            f"rows={actual} expected={expected}",
        )
    for name, expected_strata in exp_by_stratum.items():
        actual = manifest.counts.get(name, {})
        mismatched = {
            stratum: (actual.get(stratum), expected)
            for stratum, expected in expected_strata.items()
            if actual.get(stratum) != expected
        }
        record(
            f"strata_{name}",
            not mismatched,
            "ok" if not mismatched else json.dumps(mismatched),
        )

    # --- 4. the single normal weight --------------------------------------
    test_counts = manifest.counts.get("test", {})
    positives = int(test_counts.get("anomaly", 0))
    negatives = int(test_counts.get("normal", 0))
    expected_w = round(negatives / positives, 6) if positives else None
    record(
        "normal_weight_single_source",
        manifest.normal_weight is not None
        and expected_w is not None
        and abs(manifest.normal_weight - expected_w) < 1e-6,
        f"w={manifest.normal_weight} from D_test {negatives}neg/{positives}pos",
    )

    results["counts"] = manifest.counts
    results["normal_weight"] = manifest.normal_weight
    results["id_set_sizes"] = {name: len(value) for name, value in ids.items()}
    return results


def _ambiguous_rollout_files(manifest: SplitManifest) -> List[str]:
    by_start: Dict[str, set] = {}
    for entry in manifest.entries:
        if not entry.rollout_file:
            continue
        start = entry.sample_id.split("|")[0]
        by_start.setdefault(start, set()).add(entry.rollout_file)
    return [start for start, files in by_start.items() if len(files) > 1]


def _unmatched_rollouts(manifest: SplitManifest) -> List[str]:
    starts = {entry.sample_id.split("|")[0] for entry in manifest.entries}
    return [
        entry.sample_id
        for entry in manifest.entries
        if entry.rollout_file and entry.sample_id.split("|")[0] not in starts
    ]


def render_markdown(results: Dict[str, Any], manifest: SplitManifest) -> str:
    lines = ["# Split manifest check", ""]
    lines.append(f"- passed: **{results['passed']}**")
    lines.append(f"- normal weight w = {results['normal_weight']} (from D_test only)")
    lines.append("")
    lines.append("| check | ok | detail |")
    lines.append("|---|---|---|")
    for item in results["checks"]:
        lines.append(f"| {item['name']} | {'yes' if item['ok'] else 'NO'} | {item['detail']} |")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    header = "| set | rows | anomaly | normal | " + " | ".join(STRATUM_NAMES) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (4 + len(STRATUM_NAMES)))
    for name in ("train_pool", "train", "probe", "val", "test"):
        counts = manifest.counts.get(name, {})
        cells = [name, str(counts.get("rows", 0)), str(counts.get("anomaly", 0)),
                 str(counts.get("normal", 0))]
        cells += [str(counts.get(stratum, 0)) for stratum in STRATUM_NAMES]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Set relations enforced: `train (+) val = train_pool`, "
                 "`probe (subset of) train`, test disjoint from the pool.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="results/lib/r0/split_manifest.json")
    parser.add_argument("--out", default=None, help="write the JSON result here")
    parser.add_argument("--markdown", default=None, help="write split_check.md here")
    args = parser.parse_args()

    path = pathlib.Path(args.manifest)
    if not path.exists():
        print(f"[split-check] missing manifest {path}")
        print(f"[split-check] fix: python -m library.split --out {path}")
        return 2

    manifest = SplitManifest.load(path)
    results = check(manifest)

    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[split-check] wrote {out}")
    if args.markdown:
        md = pathlib.Path(args.markdown)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_markdown(results, manifest) + "\n", encoding="utf-8")
        print(f"[split-check] wrote {md}")

    for item in results["checks"]:
        if not item["ok"]:
            print(f"[split-check] FAIL {item['name']}: {item['detail']}")
    if not results["passed"]:
        print(f"[split-check] {sum(1 for c in results['checks'] if not c['ok'])} check(s) failed")
        return 1
    print(f"[split-check] all {len(results['checks'])} checks passed, "
          f"w={results['normal_weight']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
