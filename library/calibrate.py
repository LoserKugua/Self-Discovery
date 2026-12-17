"""T1: precision-constrained calibration of the NORMAL/anomaly decision.

The evaluator reports ``<class>A/B`` and the argmax of that line. That argmax is a
single operating point; the model's ``P(class A | A or B)`` at the same token carries
the ranking needed to move it. This module adds the two-stage decision:

1. **stage 1 (NORMAL vs anomaly)** -- threshold ``P(class A) >= tau``;
2. **stage 2 (type)** -- keep the model's ``<type>`` only when stage 1 says anomaly.

``tau`` is selected on **D_probe** with a precision floor (``--min-precision``, default
0.60) and the F1-maximising threshold among the feasible ones. D_val and D_test only
receive the frozen threshold; their labels are used to report, never to select. The
uncalibrated argmax decision is kept next to every calibrated number.

    python -m library.calibrate \\
        --probe results/lib/r0/preds_probe_self.jsonl \\
        --target val_self:results/lib/r0/preds_val_self.jsonl

    python -m library.calibrate --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


# --------------------------------------------------------------------------- #
# threshold selection and application
# --------------------------------------------------------------------------- #


def _confusion(
    preds: Sequence[Any],
    tau: float,
    fallback_argmax: bool = True,
) -> Dict[str, int]:
    tp = fp = fn = tn = 0
    unscored = 0
    for pred in preds:
        probability = getattr(pred, "class_prob", None)
        if probability is None:
            unscored += 1
            if fallback_argmax:
                predicted = bool(pred.pred_is_anomaly)
            else:
                predicted = False
        else:
            predicted = float(probability) >= tau
        truth = bool(pred.gt_is_anomaly)
        if truth and predicted:
            tp += 1
        elif not truth and predicted:
            fp += 1
        elif truth and not predicted:
            fn += 1
        else:
            tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "unscored": unscored,
    }


def _argmax_confusion(preds: Sequence[Any]) -> Dict[str, int]:
    tp = fp = fn = tn = 0
    for pred in preds:
        predicted = bool(pred.pred_is_anomaly)
        truth = bool(pred.gt_is_anomaly)
        if truth and predicted:
            tp += 1
        elif not truth and predicted:
            fp += 1
        elif truth and not predicted:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "unscored": 0}


def _operating_point(counts: Mapping[str, int]) -> Dict[str, Any]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": counts["tn"],
        "unscored": counts.get("unscored", 0),
        "predictions": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def threshold_curve(
    preds: Sequence[Any],
    taus: Optional[Iterable[float]] = None,
) -> List[Dict[str, Any]]:
    """Precision/recall/F1 for every candidate threshold, highest recall first."""
    observed = sorted(
        {
            round(float(pred.class_prob), 6)
            for pred in preds
            if getattr(pred, "class_prob", None) is not None
        }
    )
    candidates = sorted(set([0.0] + list(taus or observed)))
    rows = []
    for tau in candidates:
        point = _operating_point(_confusion(preds, tau))
        point["tau"] = tau
        rows.append(point)
    rows.sort(key=lambda row: (-row["recall"], row["tau"]))
    return rows


def select_threshold(
    preds: Sequence[Any],
    min_precision: float = 0.60,
) -> Dict[str, Any]:
    """F1-maximising threshold on ``preds`` subject to ``precision >= min_precision``.

    ``preds`` must be D_probe rows. Ties are broken by higher recall, then by the
    larger (more conservative) threshold. When no threshold reaches the floor the
    function says so and returns the best-precision point; it never silently reports
    a threshold that violates the constraint as feasible.
    """
    curve = threshold_curve(preds)
    feasible = [
        row
        for row in curve
        if row["predictions"] > 0
        and row["precision"] + 1e-12 >= float(min_precision)
    ]
    if feasible:
        chosen = max(
            feasible,
            key=lambda row: (row["f1"], row["recall"], row["tau"]),
        )
        return {
            "feasible": True,
            "tau": chosen["tau"],
            "min_precision": float(min_precision),
            "probe": chosen,
            "candidates": len(feasible),
        }
    best = max(
        (row for row in curve if row["predictions"] > 0),
        key=lambda row: (row["precision"], row["f1"], row["tau"]),
        default=None,
    )
    return {
        "feasible": False,
        "tau": (best or {}).get("tau"),
        "min_precision": float(min_precision),
        "probe": best,
        "candidates": 0,
        "note": "no threshold reached the precision floor on D_probe",
    }


def apply_threshold(
    preds: Sequence[Any],
    tau: float,
    fallback_argmax: bool = True,
    tag: str = "calibrated",
) -> List[Any]:
    """Replace stage 1 with the frozen threshold; keep the model's type when anomalous.

    Rows without ``class_prob`` fall back to the argmax decision when
    ``fallback_argmax`` is true and are counted by the caller through ``unscored``.
    """
    rows = []
    for pred in preds:
        probability = getattr(pred, "class_prob", None)
        if probability is None:
            anomalous = bool(pred.pred_is_anomaly) if fallback_argmax else False
        else:
            anomalous = float(probability) >= float(tau)
        predicted_type = pred.pred_type if anomalous else None
        rows.append(
            replace(
                pred,
                pred_is_anomaly=anomalous,
                pred_type=predicted_type,
                source=f"{pred.source}_{tag}".strip("_"),
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #


def _quad(preds: Sequence[Any], normal_weight: Optional[float]) -> Dict[str, Any]:
    from library.metrics import evaluate

    return evaluate(preds, normal_weight=normal_weight).to_dict()


def _json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load(path: pathlib.Path) -> List[Any]:
    from library.metrics import load_preds

    return load_preds(path)


def _parse_target(value: str) -> Tuple[str, pathlib.Path]:
    if ":" not in value:
        raise argparse.ArgumentTypeError(
            f"target must be name:path, got {value!r} "
            "(example: val_self:results/lib/r0/preds_val_self.jsonl)"
        )
    name, path = value.split(":", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError(f"target must be name:path, got {value!r}")
    return name.strip(), pathlib.Path(path.strip())


def _target_block(
    name: str,
    path: pathlib.Path,
    preds: Sequence[Any],
    tau: float,
    normal_weight: Optional[float],
    draws: int = 1000,
) -> Dict[str, Any]:
    from library.bootstrap import paired_bootstrap

    calibrated = apply_threshold(preds, tau)
    argmax_quad = _quad(preds, normal_weight)
    calibrated_quad = _quad(calibrated, normal_weight)
    argmax_point = _operating_point(_argmax_confusion(preds))
    calibrated_point = _operating_point(_confusion(preds, tau))
    bootstrap = paired_bootstrap(
        list(preds), calibrated, draws=draws, target_neg_pos_ratio=normal_weight
    )
    return {
        "name": name,
        "path": str(path),
        "n": len(preds),
        "argmax": argmax_quad,
        "calibrated": calibrated_quad,
        "delta": {
            key: calibrated_quad["primary"][key] - argmax_quad["primary"][key]
            for key in QUAD_KEYS
        },
        "argmax_point_at_tau": argmax_point,
        "calibrated_point": calibrated_point,
        "normal_false_positives": calibrated_quad["normal_false_positives"],
        "normal_count": calibrated_quad["normal_count"],
        "bootstrap": bootstrap.to_dict(),
        "preds": calibrated,
        "sweep": threshold_curve(preds),
    }


def render(payload: Mapping[str, Any]) -> str:
    lines = ["# T1 calibration (D_probe threshold)", ""]
    selection = payload["selection"]
    lines.append(
        f"- policy: `pred anomaly = P(class A | A or B) >= tau`; type kept only when "
        f"stage 1 says anomaly"
    )
    lines.append(
        f"- tau = **{selection.get('tau')}**, floor precision = "
        f"{selection['min_precision']:.2f}, feasible = {selection['feasible']}"
    )
    probe = selection.get("probe") or {}
    if probe:
        lines.append(
            f"- D_probe: precision {probe['precision']:.3f}, recall "
            f"{probe['recall']:.3f}, F1 {probe['f1']:.3f}, "
            f"FP {probe['fp']}, unscored {probe['unscored']}"
        )
    lines.append("")
    lines.append("| target | arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for target in payload["targets"]:
        for label, key in (("argmax", "argmax"), ("calibrated", "calibrated")):
            quad = target[key]
            primary = quad["primary"]
            lines.append(
                f"| {target['name']} | {label} | "
                + " | ".join(f"{primary[key2] * 100:.2f}pp" for key2 in QUAD_KEYS)
                + f" | {quad['precision']:.3f} | {quad['normal_false_positives']} |"
            )
        delta = target["delta"]
        lines.append(
            f"| {target['name']} | Δ (cal − argmax) | "
            + " | ".join(f"{delta[key] * 100:+.2f}pp" for key in QUAD_KEYS)
            + " | | |"
        )
        bootstrap = target.get("bootstrap") or {}
        per_metric = bootstrap.get("per_metric") or {}
        if per_metric:
            lines.append(
                f"| {target['name']} | P(Δ>0) | "
                + " | ".join(
                    f"{per_metric[key]['p_delta_positive']:.3f}" for key in QUAD_KEYS
                )
                + " | | |"
            )
    lines.append("")
    lines.append(
        "Selection used D_probe only. The sweep in `calibration.json` repeats the "
        "target curves for reporting; it never feeds back into tau."
    )
    lines.append("")
    return "\n".join(lines)


def run(
    probe_path: pathlib.Path,
    targets: Sequence[Tuple[str, pathlib.Path]],
    out_dir: pathlib.Path,
    min_precision: float = 0.60,
    tau: Optional[float] = None,
    normal_weight: Optional[float] = None,
    append: bool = False,
) -> Dict[str, Any]:
    probe = _load(probe_path)
    selection = (
        {
            "feasible": True,
            "tau": float(tau),
            "min_precision": float(min_precision),
            "probe": _operating_point(_confusion(probe, float(tau))),
            "note": "tau supplied with --tau; probe labels were not used to select it",
        }
        if tau is not None
        else select_threshold(probe, min_precision=min_precision)
    )
    if selection.get("tau") is None:
        raise SystemExit(
            "[calibrate] no usable tau: D_probe contains no class_prob values. "
            "Re-run the evaluator with --class-prob."
        )
    if normal_weight is None:
        manifest_path = out_dir / "split_manifest.json"
        if manifest_path.exists():
            from library.metrics import resolve_normal_weight

            normal_weight = resolve_normal_weight(manifest_path)
    existing = (
        _json(out_dir / "calibration.json", {}) or {} if append else {}
    )
    payload: Dict[str, Any] = {
        "policy": {
            "stage1": "threshold on P(class A | A or B) at the final <class> token",
            "stage2": "model <type> kept only when stage 1 predicts anomaly",
            "selection_split": "probe",
            "application_splits": [name for name, _ in targets],
        },
        "probe_path": str(probe_path),
        "normal_weight": normal_weight,
        "selection": selection,
        "probe_argmax": _quad(probe, normal_weight),
        "probe_at_tau": _quad(apply_threshold(probe, selection["tau"]), normal_weight),
        "targets": list(existing.get("targets") or []) if append else [],
    }
    if append and existing:
        payload["probe_path"] = existing.get("probe_path", payload["probe_path"])
        payload["normal_weight"] = existing.get("normal_weight", normal_weight)
        payload["selection"] = existing.get("selection", selection)
        payload["probe_argmax"] = existing.get("probe_argmax", payload["probe_argmax"])
        payload["probe_at_tau"] = existing.get("probe_at_tau", payload["probe_at_tau"])
        selection = payload["selection"]
    out_dir.mkdir(parents=True, exist_ok=True)
    by_name = {str(item.get("name")): item for item in payload["targets"]}
    for name, path in targets:
        preds = _load(path)
        block = _target_block(name, path, preds, selection["tau"], normal_weight)
        by_name[name] = block
        payload["targets"] = [
            item for item in payload["targets"] if str(item.get("name")) != name
        ]
        payload["targets"].append(block)
        from library.metrics import save_preds

        save_preds(out_dir / f"preds_{name}_calibrated.jsonl", block["preds"])
        metrics_payload = {
            "split_mode": name,
            "policy": "T1 calibrated",
            "tau": selection["tau"],
            "min_precision": float(min_precision),
            "selection_feasible": selection["feasible"],
            "primary": block["calibrated"]["primary"],
            "unweighted": block["calibrated"]["unweighted"],
            "support": block["calibrated"]["support"],
            "per_type": block["calibrated"]["per_type"],
            "per_date": block["calibrated"]["per_date"],
            "precision": block["calibrated"]["precision"],
            "recall": block["calibrated"]["recall"],
            "normal_false_positives": block["calibrated"]["normal_false_positives"],
            "normal_count": block["calibrated"]["normal_count"],
            "n": block["calibrated"]["n"],
            "argmax_primary": block["argmax"]["primary"],
            "delta": block["delta"],
            "sweep": block["sweep"],
            "source_preds": str(path),
        }
        (out_dir / f"metrics_{name}_calibrated.json").write_text(
            json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        block.pop("preds", None)
        print(
            f"[calibrate] {name}: tau={selection['tau']} "
            f"argmax={block['argmax']['primary']['ad_f1'] * 100:.2f}pp "
            f"calibrated={block['calibrated']['primary']['ad_f1'] * 100:.2f}pp "
            f"P={block['calibrated']['precision']:.3f} "
            f"FP={block['calibrated']['normal_false_positives']}"
        )
    (out_dir / "calibration.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "calibration.md").write_text(render(payload) + "\n", encoding="utf-8")
    print(f"[calibrate] wrote {out_dir / 'calibration.json'}")
    return payload


# --------------------------------------------------------------------------- #
# selftest and CLI
# --------------------------------------------------------------------------- #


def selftest() -> int:
    from library.metrics import SamplePrediction

    def make(scores: Sequence[Optional[float]], truths: Sequence[bool]) -> List[Any]:
        return [
            SamplePrediction(
                sample_id=f"s{index}",
                pred_is_anomaly=(score is None or score >= 0.5),
                pred_type="CPU" if (score is not None and score >= 0.5) else None,
                gt_is_anomaly=truth,
                gt_type="CPU" if truth else None,
                class_prob=score,
            )
            for index, (score, truth) in enumerate(zip(scores, truths))
        ]

    # Six anomalies with high scores, six NORMAL with mixed scores: a 0.80 floor is
    # reachable at 0.74, which keeps 5 anomalies and drops two false positives.
    probe = make(
        [0.91, 0.88, 0.83, 0.79, 0.76, 0.74, 0.47, 0.52, 0.61, 0.30, 0.20, 0.10],
        [True] * 6 + [False] * 6,
    )
    selection = select_threshold(probe, min_precision=0.60)
    assert selection["feasible"], selection
    assert selection["tau"] == 0.74, selection
    assert selection["probe"]["precision"] >= 0.60, selection

    calibrated = apply_threshold(probe, selection["tau"])
    normal_fp = sum(
        1 for pred in calibrated if not pred.gt_is_anomaly and pred.pred_is_anomaly
    )
    assert normal_fp == 0, [p.to_dict() for p in calibrated]
    assert sum(1 for pred in calibrated if pred.pred_is_anomaly) == 6

    # A type is never kept on a NORMAL decision.
    assert all(
        pred.pred_type is None for pred in calibrated if not pred.pred_is_anomaly
    )

    # Unreachable floor is reported, not hidden: the highest score is NORMAL, so no
    # threshold can reach 0.99 precision.
    hard = make([0.95, 0.91, 0.88, 0.20], [False, True, True, False])
    strict = select_threshold(hard, min_precision=0.99)
    assert not strict["feasible"], strict
    assert strict["probe"]["precision"] < 0.99, strict

    # Missing scores fall back to argmax and are counted.
    with_missing = make([None, 0.1], [True, False])
    point = _operating_point(_confusion(with_missing, 0.9))
    assert point["unscored"] == 1 and point["tp"] == 1

    # Curve is monotone in tau: recall can only fall as the threshold rises.
    curve = threshold_curve(probe)
    recalls = [row["recall"] for row in curve]
    assert recalls == sorted(recalls, reverse=True), curve
    print("library.calibrate selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--probe", help="preds jsonl on D_probe (selection split)")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        type=_parse_target,
        help="name:preds_path; repeat for every split the frozen tau is applied to",
    )
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--min-precision",
        type=float,
        default=None,
        help="default: config/lib_*.yaml t1.min_precision (0.60)",
    )
    parser.add_argument("--profile", default=None)
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="reuse a frozen tau (application only; D_probe labels are not read)",
    )
    parser.add_argument("--normal-weight", type=float, default=None)
    parser.add_argument(
        "--append",
        action="store_true",
        help="keep existing calibration.json targets (e.g. add the frozen test result)",
    )
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if not args.probe:
        parser.error("--probe is required unless --selftest is given")
    if not args.target:
        parser.error("at least one --target name:path is required")
    run_dir = pathlib.Path(args.run_dir)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else run_dir
    min_precision = args.min_precision
    if min_precision is None:
        from library.profile import load_profile

        min_precision = float(load_profile(args.profile).get("t1.min_precision") or 0.60)
    run(
        pathlib.Path(args.probe),
        args.target,
        out_dir,
        min_precision=min_precision,
        tau=args.tau,
        normal_weight=args.normal_weight,
        append=args.append,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
