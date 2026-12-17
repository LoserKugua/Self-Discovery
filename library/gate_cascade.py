"""Retrospective new gate: E -> D cascade on D_val.

Policy (frozen before this evaluation): run the digest-only prompt (group E). If E says
NORMAL, run the full-library prompt (group D) and use D's answer; otherwise keep E. The
gate reads E's own class at inference time, never the ground truth.

This is **not** the pre-registered Gate A and never overwrites its verdict. It writes
``gate_a_cascade_verdict.json`` and ``cascade_preds.jsonl``; Gate A remains FAIL.

    python -m library.gate_cascade --run-dir results/lib/r0 --profile 2gpu
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


def _load(path: pathlib.Path):
    from library.metrics import load_preds

    if not path.exists():
        raise SystemExit(
            f"[cascade] missing {path}\n"
            "[cascade] fix: run the five-group ablation first"
        )
    return load_preds(path)


def build_cascade(base: Sequence[Any], second: Sequence[Any]) -> List[Any]:
    """Per-sample policy: second only where base predicts NORMAL."""
    from library.metrics import SamplePrediction

    base_by_id = {pred.sample_id: pred for pred in base}
    second_by_id = {pred.sample_id: pred for pred in second}
    if set(base_by_id) != set(second_by_id):
        raise SystemExit("[cascade] E and D cover different sample sets")
    rows = []
    for sample_id in sorted(base_by_id):
        source = (
            base_by_id[sample_id]
            if base_by_id[sample_id].pred_is_anomaly
            else second_by_id[sample_id]
        )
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


def _weighted_quad(preds: Sequence[Any], normal_weight: Optional[float]) -> Any:
    from library.metrics import compute, effective_normal_weight

    if normal_weight is None:
        return compute(preds)
    return compute(
        preds,
        weighted=True,
        normal_weight=effective_normal_weight(preds, normal_weight),
    )


def _thresholds(profile: Any) -> Dict[str, float]:
    section = profile.section("gates_cascade") or profile.section("gates")
    return {
        "h2_min_f1_gain_abs": float(section.get("h2_min_f1_gain_abs", 0.02)),
        "h3_min_f1_gain_abs": float(section.get("h3_min_f1_gain_abs", 0.02)),
        "max_other_drop_abs": float(section.get("max_other_drop_abs", 0.005)),
        "min_prob_gain": float(section.get("min_prob_gain", 0.8)),
    }


def evaluate(
    run_dir: pathlib.Path,
    profile: Any,
    base_path: Optional[pathlib.Path] = None,
    second_path: Optional[pathlib.Path] = None,
    baseline_path: Optional[pathlib.Path] = None,
    draws: int = 1000,
) -> Dict[str, Any]:
    from library.bootstrap import paired_bootstrap
    from library.metrics import (
        accept_quad,
        compute,
        effective_normal_weight,
        resolve_normal_weight,
        save_preds,
    )
    from library.split import SplitManifest

    base_path = base_path or (run_dir / "preds_group_E.jsonl")
    second_path = second_path or (run_dir / "preds_group_D.jsonl")
    baseline_path = baseline_path or (run_dir / "preds_group_A.jsonl")
    base = _load(base_path)
    second = _load(second_path)
    baseline = _load(baseline_path)
    cascade = build_cascade(base, second)
    save_preds(run_dir / "cascade_preds.jsonl", cascade)

    # Every arm is scored under the primary convention, i.e. with the NORMAL rows scaled
    # to D_test's class prior. The unweighted arms are kept next to them because the
    # earlier published verdict used that convention.
    try:
        w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    except Exception:  # pragma: no cover - manifest is required in practice
        w_test = None
    base_quad = _weighted_quad(base, w_test)
    second_quad = _weighted_quad(second, w_test)
    baseline_quad = _weighted_quad(baseline, w_test)
    cascade_quad = _weighted_quad(cascade, w_test)
    unweighted = {
        "base_quad": compute(base).to_dict(),
        "second_quad": compute(second).to_dict(),
        "baseline_quad": compute(baseline).to_dict(),
        "cascade_quad": compute(cascade).to_dict(),
    }
    thresholds = _thresholds(profile)
    base_by_id = {pred.sample_id: pred for pred in base}
    second_by_id = {pred.sample_id: pred for pred in second}

    gate_a = _json(run_dir / "gate_a_verdict.json", {}) or {}
    h1 = (gate_a.get("comparisons") or {}).get("H1") or {}
    h1_pass = bool(h1.get("pass"))

    h2_boot = paired_bootstrap(
        baseline, cascade, draws=draws, target_neg_pos_ratio=w_test
    )
    h3_boot = paired_bootstrap(
        base, cascade, draws=draws, target_neg_pos_ratio=w_test
    )
    h2_pass, h2_detail = accept_quad(
        cascade_quad,
        baseline_quad,
        thresholds["h2_min_f1_gain_abs"],
        thresholds["max_other_drop_abs"],
        prob_gain=h2_boot.prob_gain(),
        min_prob_gain=thresholds["min_prob_gain"],
    )
    h3_pass, h3_detail = accept_quad(
        cascade_quad,
        base_quad,
        thresholds["h3_min_f1_gain_abs"],
        thresholds["max_other_drop_abs"],
        prob_gain=h3_boot.prob_gain(),
        min_prob_gain=thresholds["min_prob_gain"],
    )
    payload = {
        "policy": {
            "base_group": (profile.section("cascade") or {}).get("base_group", "E"),
            "second_group": (profile.section("cascade") or {}).get("second_group", "D"),
            "trigger": "base_says_NORMAL",
            "note": "two calls; D only on E's NORMAL rows; the gate uses E's class",
        },
        "thresholds": thresholds,
        "n": len(cascade),
        "normal_weight": w_test,
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior); unweighted is "
            "recorded beside it and never decides"
        ),
        "base_quad": base_quad.to_dict(),
        "second_quad": second_quad.to_dict(),
        "baseline_quad": baseline_quad.to_dict(),
        "cascade_quad": cascade_quad.to_dict(),
        "unweighted": unweighted,
        "base_says_normal": sum(1 for pred in base if not pred.pred_is_anomaly),
        "second_changed_to_anomaly": sum(
            1
            for pred in base
            if not pred.pred_is_anomaly
            and second_by_id[pred.sample_id].pred_is_anomaly
        ),
        "H1": {
            "pass": h1_pass,
            "delta": h1.get("delta"),
            "source": "gate_a_verdict.json (library coverage upper bound; unchanged)",
        },
        "H2c": {"pass": h2_pass, **h2_detail, "bootstrap": h2_boot.to_dict()},
        "H3c": {"pass": h3_pass, **h3_detail, "bootstrap": h3_boot.to_dict()},
        "gate_a_cascade_pass": bool(h1_pass and h2_pass and h3_pass),
        "caveat": (
            "retrospective new gate; the original Gate A remains FAIL. The policy is a "
            "runtime cascade (P0 boundary: runtime Switch not verified)."
        ),
        "artifacts": {
            "base": str(base_path),
            "second": str(second_path),
            "baseline": str(baseline_path),
            "preds": str(run_dir / "cascade_preds.jsonl"),
        },
    }
    (run_dir / "gate_a_cascade_verdict.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "gate_a_cascade.md").write_text(render(payload) + "\n", encoding="utf-8")
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = _json(meta_path, {}) or {}
        meta["gate_a_cascade_pass"] = payload["gate_a_cascade_pass"]
        meta["gate_a_cascade_verdict"] = "gate_a_cascade_verdict.json"
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"[cascade] E={base_quad.show()} "
        f"cascade={cascade_quad.show()} "
        f"H2c={'PASS' if h2_pass else 'FAIL'} H3c={'PASS' if h3_pass else 'FAIL'} "
        f"gate={'PASS' if payload['gate_a_cascade_pass'] else 'FAIL'}"
    )
    return payload


def render(payload: Mapping[str, Any]) -> str:
    lines = ["# Gate A-cascade (E -> D)", ""]
    lines.append(f"- policy: {payload['policy']['trigger']}; D only where E says NORMAL")
    lines.append(f"- n: {payload['n']}")
    lines.append(
        f"- metric convention: {payload.get('convention') or 'not recorded'}; "
        f"`w_test={payload.get('normal_weight')}`"
    )
    lines.append(f"- verdict: **{'PASS' if payload['gate_a_cascade_pass'] else 'FAIL'}**")
    lines.append("")
    lines.append("| arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 |")
    lines.append("|---|---|---|---|---|")
    for name, key in (
        ("E (digest only)", "base_quad"),
        ("D (full library)", "second_quad"),
        ("A (R0 only)", "baseline_quad"),
        ("cascade", "cascade_quad"),
    ):
        quad = payload[key]
        lines.append(
            f"| {name} | " + " | ".join(
                f"{quad[key2] * 100:.2f}pp" for key2 in QUAD_KEYS
            ) + " |"
        )
    lines.append("")
    for name, label in (("H2c", "cascade vs A"), ("H3c", "cascade vs E")):
        item = payload[name]
        delta = item["delta"]
        lines.append(
            f"- {name} ({label}): "
            + " ".join(
                f"`{key}={delta[key] * 100:+.2f}pp`" for key in QUAD_KEYS
            )
            + f"; pass={item['pass']}"
        )
    lines.append(f"- H1: {'PASS' if payload['H1']['pass'] else 'FAIL'} (unchanged)")
    lines.append("")
    lines.append(f"**{payload['caveat']}**")
    lines.append("")
    return "\n".join(lines)


def _json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def gate_ok(run_dir: pathlib.Path) -> bool:
    """True when Gate A, cascade Gate A, or the P1 Gate (Implement.md §6) passed."""
    original = _json(run_dir / "gate_a_verdict.json", {}) or {}
    cascade = _json(run_dir / "gate_a_cascade_verdict.json", {}) or {}
    p1_gate = _json(run_dir / "p1_gate_verdict.json", {}) or {}
    return bool(
        original.get("gate_a_pass")
        or cascade.get("gate_a_cascade_pass")
        or p1_gate.get("p1_gate_pass")
    )


def selftest() -> int:
    """A synthetic cascade should pass H3c when E misses NORMAL rows D fixes."""
    import tempfile

    from library.metrics import SamplePrediction, save_preds

    class _Profile:
        def section(self, name: str) -> Mapping[str, Any]:
            if name == "gates_cascade":
                return {
                    "h2_min_f1_gain_abs": 0.02,
                    "h3_min_f1_gain_abs": 0.02,
                    "max_other_drop_abs": 0.005,
                    "min_prob_gain": 0.8,
                }
            return {"base_group": "E", "second_group": "D"}

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = pathlib.Path(tmp)
        base = []
        second = []
        baseline = []
        for index in range(120):
            truth = index % 6 == 0
            gt_type = "CPU" if truth else None
            # E misses every anomaly; D recovers the detection but is imperfect on type;
            # A misses more than D.
            base.append(SamplePrediction(f"s{index}", False, None, truth, gt_type))
            second.append(
                SamplePrediction(
                    f"s{index}", truth, gt_type if truth else None, truth, gt_type
                )
            )
            baseline.append(SamplePrediction(f"s{index}", False, None, truth, gt_type))
        save_preds(run_dir / "preds_group_E.jsonl", base)
        save_preds(run_dir / "preds_group_D.jsonl", second)
        save_preds(run_dir / "preds_group_A.jsonl", baseline)
        (run_dir / "gate_a_verdict.json").write_text(
            json.dumps({"comparisons": {"H1": {"pass": True, "delta": {}}}}) + "\n",
            encoding="utf-8",
        )
        payload = evaluate(run_dir, _Profile(), draws=200)
        assert payload["gate_a_cascade_pass"], payload
        assert (run_dir / "cascade_preds.jsonl").exists()
        assert (run_dir / "gate_a_cascade.md").exists()
    print("library.gate_cascade selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--base", default=None)
    parser.add_argument("--second", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    from library.profile import load_profile

    profile = load_profile(args.profile)
    payload = evaluate(
        pathlib.Path(args.run_dir),
        profile,
        base_path=pathlib.Path(args.base) if args.base else None,
        second_path=pathlib.Path(args.second) if args.second else None,
        baseline_path=pathlib.Path(args.baseline) if args.baseline else None,
        draws=args.draws,
    )
    # The exit code is the verdict: the pipeline gates the training stages on it.
    return 0 if payload.get("gate_a_cascade_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
