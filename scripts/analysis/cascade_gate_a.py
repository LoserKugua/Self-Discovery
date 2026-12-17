#!/usr/bin/env python
"""Read-only post-hoc check of the E -> D cascade (digest first, library on NORMAL).

This is not a gate and never edits a verdict. It combines two existing prediction files
per sample:

    if base says NORMAL: use second's answer
    else:                keep base's answer

``base`` is the digest-only group E and ``second`` is the full-library group D, so the
policy asks the library only for windows the digest already calls NORMAL. The script
reports the paired bootstrap against E and against group A (R0 only).

    python scripts/analysis/cascade_gate_a.py \
        --base results/lib/r0/preds_group_E.jsonl \
        --second results/lib/r0/preds_group_D.jsonl \
        --baseline results/lib/r0/preds_group_A.jsonl \
        --out results/lib/r0/cascade_gate_a.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

diagnostic_only = True


def _load(path: pathlib.Path):
    from library.metrics import load_preds

    return load_preds(path)


def _cascade(base, second):
    from library.metrics import SamplePrediction

    base_by_id = {pred.sample_id: pred for pred in base}
    second_by_id = {pred.sample_id: pred for pred in second}
    if set(base_by_id) != set(second_by_id):
        raise SystemExit("[cascade] base and second cover different samples")
    rows = []
    for sample_id in sorted(base_by_id):
        source = second_by_id[sample_id] if not base_by_id[sample_id].pred_is_anomaly else base_by_id[sample_id]
        rows.append(
            SamplePrediction(
                sample_id=source.sample_id,
                pred_is_anomaly=source.pred_is_anomaly,
                pred_type=source.pred_type,
                gt_is_anomaly=source.gt_is_anomaly,
                gt_type=source.gt_type,
                date=source.date,
                block_order="eval",
                select_mode="cascade",
                source="cascade_E_D",
            )
        )
    return rows


def _delta(new, old):
    keys = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
    return {key: round(getattr(new, key) - getattr(old, key), 6) for key in keys}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="results/lib/r0/preds_group_E.jsonl")
    parser.add_argument("--second", default="results/lib/r0/preds_group_D.jsonl")
    parser.add_argument("--baseline", default="results/lib/r0/preds_group_A.jsonl")
    parser.add_argument("--out", default="results/lib/r0/cascade_gate_a.json")
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument(
        "--split-manifest", default="results/lib/r0/split_manifest.json"
    )
    args = parser.parse_args()

    from library.bootstrap import paired_bootstrap
    from library.metrics import (
        compute,
        effective_normal_weight,
        resolve_normal_weight,
    )

    w_test = resolve_normal_weight(pathlib.Path(args.split_manifest))

    def quad(preds):
        if w_test is None:
            return compute(preds)
        return compute(
            preds, weighted=True,
            normal_weight=effective_normal_weight(preds, w_test),
        )

    base = _load(pathlib.Path(args.base))
    second = _load(pathlib.Path(args.second))
    baseline = _load(pathlib.Path(args.baseline))
    cascade = _cascade(base, second)
    base_quad = quad(base)
    cascade_quad = quad(cascade)
    payload = {
        "note": (
            "post-hoc, not the pre-registered Gate A; the existing gate_a_verdict.json "
            "stays FAIL. base=E (digest only), second=D (full library), gate=E's class"
        ),
        "n": len(cascade),
        "normal_weight": w_test,
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior)"
            if w_test is not None
            else "unweighted (no w found)"
        ),
        "base": base_quad.to_dict(),
        "cascade": cascade_quad.to_dict(),
        "base_unweighted": compute(base).to_dict(),
        "cascade_unweighted": compute(cascade).to_dict(),
        "base_says_normal": sum(1 for pred in base if not pred.pred_is_anomaly),
        "second_changed_to_anomaly": sum(
            1
            for pred in base
            if not pred.pred_is_anomaly
            and next(p for p in second if p.sample_id == pred.sample_id).pred_is_anomaly
        ),
    }
    for name, old in (("H3c_vs_E", base), ("H2c_vs_A", baseline)):
        if {p.sample_id for p in old} != {p.sample_id for p in cascade}:
            raise SystemExit(f"[cascade] {name} sample sets differ")
        result = paired_bootstrap(
            old, cascade, draws=args.draws, target_neg_pos_ratio=w_test
        )
        payload[name] = {
            "delta": _delta(cascade_quad, quad(old)),
            "prob_gain": result.prob_gain(),
        }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"base={base_quad.show()}")
    print(f"cascade={cascade_quad.show()}")
    for name in ("H3c_vs_E", "H2c_vs_A"):
        print(f"{name}: delta={payload[name]['delta']} prob={payload[name]['prob_gain']}")
    print(f"[cascade] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
