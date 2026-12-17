#!/usr/bin/env python
"""Read-only diagnosis of library predictions: per type, per date, confusion matrix.

This script never fits, never selects and never writes library artifacts. It reads a
``preds_*.jsonl`` produced by the library evaluation and prints the breakdowns the
report needs. ``diagnostic_only = True``: not a gate, not a selection input.

    python scripts/analysis/diagnose_lib_eval.py --preds results/lib/r0/preds_val_self.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

diagnostic_only = True


def _summary(preds, normal_weight=None) -> dict:
    from library.metrics import evaluate

    report = evaluate(preds, normal_weight=normal_weight)
    support = report.support
    return {
        "n": report.n,
        "primary": report.primary.to_dict(),
        "unweighted": report.unweighted.to_dict(),
        "precision": report.precision,
        "recall": report.recall,
        "normal_false_positives": report.normal_false_positives,
        "normal_count": report.normal_count,
        "confusion": {
            "tp": support["tp"],
            "fp": support["fp"],
            "fn": support["fn"],
            "tn": support["tn"],
        },
        "per_type": report.per_type,
        "per_date": report.per_date,
        "block_order": dict(Counter(pred.block_order for pred in preds)),
        "select_mode": dict(Counter(pred.select_mode for pred in preds)),
        "source": dict(Counter(pred.source for pred in preds)),
    }


def _render(payload: dict) -> str:
    from library.metrics import Quad

    lines = []
    lines.append(f"n={payload['n']}")
    quad = Quad(**payload["primary"])
    lines.append("primary=" + quad.show())
    unweighted = payload.get("unweighted") or {}
    if unweighted:
        lines.append(
            "unweighted ad_f1={:.4f} ad_acc={:.4f} (reference only)".format(
                unweighted.get("ad_f1", 0.0), unweighted.get("ad_acc", 0.0)
            )
        )
    lines.append(
        f"precision={payload['precision']:.4f} recall={payload['recall']:.4f} "
        f"FP={payload['normal_false_positives']}/{payload['normal_count']}"
    )
    lines.append(f"confusion={payload['confusion']}")
    lines.append("| type | precision | recall | f1 | support |")
    lines.append("|---|---|---|---|---|")
    for label in ("CPU", "MEMORY", "NETWORK", "DISK"):
        row = payload["per_type"].get(label) or {}
        lines.append(
            f"| {label} | {row.get('precision')} | {row.get('recall')} | "
            f"{row.get('f1')} | {row.get('support')} |"
        )
    lines.append("| date | n | ad_f1 | ati_macro_f1 |")
    lines.append("|---|---|---|---|")
    for date, row in sorted(payload["per_date"].items()):
        primary = row.get("primary") or {}
        lines.append(
            f"| {date} | {row.get('n')} | {primary.get('ad_f1')} | "
            f"{primary.get('ati_macro_f1')} |"
        )
    lines.append(f"block_order={payload['block_order']}")
    lines.append(f"select_mode={payload['select_mode']}")
    lines.append(f"source={payload['source']}")
    return "\n".join(lines)


def selftest() -> int:
    from library.metrics import SamplePrediction, save_preds, load_preds

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "preds.jsonl"
        rows = [
            SamplePrediction("s1", True, "CPU", True, "CPU", date="d1"),
            SamplePrediction("s2", False, None, True, "MEMORY", date="d1"),
            SamplePrediction("s3", True, "CPU", False, None, date="d2"),
            SamplePrediction("s4", False, None, False, None, date="d2"),
        ]
        save_preds(path, rows)
        payload = _summary(load_preds(path))
        assert payload["n"] == 4
        assert payload["confusion"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
        assert "CPU" in _render(payload)
    print("diagnose_lib_eval selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", required=False)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument(
        "--split-manifest",
        default="results/lib/r0/split_manifest.json",
        help="source of w_test, so the printed ad_f1 follows the deployment prior",
    )
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if not args.preds:
        parser.error("--preds is required")
    from library.metrics import load_preds, resolve_normal_weight

    path = pathlib.Path(args.preds)
    if not path.exists():
        raise SystemExit(f"[diagnose] missing {path}")
    payload = _summary(
        load_preds(path),
        normal_weight=resolve_normal_weight(pathlib.Path(args.split_manifest)),
    )
    text = _render(payload)
    print(text)
    if args.json_out:
        out = pathlib.Path(args.json_out)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[diagnose] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
