"""Acceptance check for the digest scale (I7 / IMP-017) on one split.

Reads only artifacts of a finished stage 1: ``eg.jsonl`` (the digests are rendered from
it, exactly as the evaluator does), ``split_manifest.json`` and
``metric_norm_stats.json``. It answers two questions on the acceptance split:

1. does the window's largest printed deviation still separate anomalies from NORMAL
   (AUC of ``max |relative|`` over the rendered digest)?
2. how often does a NORMAL window print a strong (>= +100%) deviation, compared with an
   anomaly window?

The second number is the one the level gate exists to move. Note that the gate is applied
at extraction time: an ``eg.jsonl`` built with the norm stats is already level-gated, so
the "render only" row below differs from the other rows only in how the selected rows are
printed. To compare against the pre-I7 behaviour, rebuild ``eg.jsonl`` without
``--norm-stats``.

    python scripts/checks/check_digest_scale.py --run-dir results/lib/r0 --split val
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PERCENT = re.compile(r"([+-]?\d+)%")
STRONG_DEVIATION_PCT = 100.0
MIN_AUC = 0.787          # the current digest-lite-4 max-amplitude AUC on D_val
MIN_SEPARATION = 0.10    # anomaly strong-deviation rate minus the NORMAL one


def _auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    if not positives or not negatives:
        return float("nan")
    wins = 0.0
    for value in positives:
        for other in negatives:
            if value > other:
                wins += 1.0
            elif value == other:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def measure(
    graphs: Sequence[Any],
    config: Any,
    split: str,
) -> Dict[str, float]:
    from knowledge.eg_lite import render_digest

    rows: List[Tuple[float, float, bool]] = []
    for graph in graphs:
        if graph.split != split:
            continue
        text = render_digest(graph, config)
        signed = [int(match.group(1)) for match in PERCENT.finditer(text)]
        # AUC uses the amplitude (a -300% drop is still a large move); the trigger rate
        # uses the signed rise, because "strong deviation" means a rise of +100% or more.
        rows.append(
            (max((abs(value) for value in signed), default=0), max(signed, default=0),
             bool(graph.gt_is_anomaly))
        )
    positives = [amp for amp, _, anomaly in rows if anomaly]
    negatives = [amp for amp, _, anomaly in rows if not anomaly]
    normal_rate = sum(1 for _, rise, anomaly in rows if not anomaly and rise >= STRONG_DEVIATION_PCT) / max(
        sum(1 for _, _, anomaly in rows if not anomaly), 1
    )
    anomaly_rate = sum(1 for _, rise, anomaly in rows if anomaly and rise >= STRONG_DEVIATION_PCT) / max(
        sum(1 for _, _, anomaly in rows if anomaly), 1
    )
    return {
        "n": float(len(rows)),
        "n_normal": float(len(negatives)),
        "n_anomaly": float(len(positives)),
        "auc": _auc(positives, negatives),
        "normal_strong_rate": normal_rate,
        "anomaly_strong_rate": anomaly_rate,
        "separation": anomaly_rate - normal_rate,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--profile", default=None)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when the acceptance bar is not met",
    )
    args = parser.parse_args()

    from knowledge.eg_lite import (
        EvidenceGraph,
        eg_config_from_profile,
        load_eg_split,
        render_digest,
    )
    from knowledge.signals import EgConfig, load_metric_norm_stats
    from library.profile import load_profile
    from library.split import SplitManifest

    run_dir = pathlib.Path(args.run_dir)
    manifest_path = run_dir / "split_manifest.json"
    eg_path = run_dir / "eg.jsonl"
    for path in (manifest_path, eg_path):
        if not path.exists():
            raise SystemExit(
                f"[digest-scale] missing {path}\n"
                f"fix: python -m knowledge.eg_lite --split train --out {eg_path}"
            )
    manifest = SplitManifest.load(manifest_path)
    graphs = load_eg_split(eg_path, manifest)
    profile = load_profile(args.profile)
    base = eg_config_from_profile(profile, run_dir)

    norm_path = run_dir / "metric_norm_stats.json"
    norm_stats: Dict[str, Dict[str, float]] = {}
    if norm_path.exists():
        norm_stats = load_metric_norm_stats(norm_path)

    variants = [
        (
            "digest-lite-4 (render without norm stats)",
            EgConfig(
                signals_enabled=base.signals_enabled,
                digest_version="digest-lite-4",
                norm_stats={},
            ),
        ),
        (
            f"{base.digest_version} (norm stats, level_gate={base.level_gate})",
            base,
        ),
        (
            "digest-lite-5 (norm stats)",
            EgConfig(
                signals_enabled=base.signals_enabled,
                digest_version="digest-lite-5",
                norm_stats=norm_stats,
                level_gate=base.level_gate,
            ),
        ),
    ]
    print(f"[digest-scale] run={run_dir} split={args.split}")
    print(
        f"| variant | n | AUC(max |rel|) | NORMAL >=+{int(STRONG_DEVIATION_PCT)}% "
        f"| anomaly >=+{int(STRONG_DEVIATION_PCT)}% | diff |"
    )
    print("|---|---|---|---|---|---|")
    rows: List[Dict[str, Any]] = []
    for name, config in variants:
        if config.digest_version == "digest-lite-5" and not norm_stats:
            continue
        result = measure(graphs, config, args.split)
        rows.append({"variant": name, **result})
        print(
            f"| {name} | {int(result['n'])} | {result['auc']:.4f} "
            f"| {result['normal_strong_rate'] * 100:.1f}% "
            f"| {result['anomaly_strong_rate'] * 100:.1f}% "
            f"| {result['separation'] * 100:+.1f}pp |"
        )

    best = max(rows, key=lambda row: row["separation"])
    print(
        f"[digest-scale] best separation: {best['variant']} "
        f"({best['separation'] * 100:+.1f}pp), AUC={best['auc']:.4f}"
    )
    print(
        f"[digest-scale] acceptance: AUC >= {MIN_AUC} and separation >= "
        f"{MIN_SEPARATION * 100:.0f}pp"
    )
    failures = [
        f"{row['variant']}: AUC={row['auc']:.4f} < {MIN_AUC}"
        for row in rows
        if not (row["auc"] >= MIN_AUC)
    ] + [
        f"{row['variant']}: separation={row['separation'] * 100:.1f}pp < "
        f"{MIN_SEPARATION * 100:.0f}pp"
        for row in rows
        if not (row["separation"] >= MIN_SEPARATION)
    ]
    if failures:
        for failure in failures:
            print(f"[digest-scale] FAIL {failure}")
        return 1 if args.strict else 0
    print("[digest-scale] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
