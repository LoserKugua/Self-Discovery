"""T1 stage 1: a calibrated evidence classifier for the NORMAL/anomaly decision.

The LLM's own ``P(class A)`` is saturated on this SFT model (A ~ 1.0, B ~ 0.00), so a
threshold on it cannot move the operating point. This module provides the other
two-stage design: a cheap classifier over the EG ``sig`` vector decides NORMAL vs
anomaly, and the LLM's ``<type>`` is used only on rows stage 1 calls anomalous.

Everything is fitted on D_probe with 5-fold out-of-fold predictions. ``tau`` is the
F1-maximising threshold whose OOF precision is at least ``t1.min_precision``. D_val and
D_test receive the frozen threshold; their labels are used only to report.

    python -m library.stage1 --stage fit --run-dir results/lib/r0
    python -m library.stage1 --stage apply --target val_self:results/lib/r0/preds_val_self.jsonl
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")


# --------------------------------------------------------------------------- #
# feature loading
# --------------------------------------------------------------------------- #


def _graphs(run_dir: pathlib.Path, profile: Any, split: str) -> Dict[str, Any]:
    """``sample_id -> graph`` for the split, reusing eg.jsonl / eg_test.jsonl."""
    from knowledge.eg_lite import (
        EvidenceGraph,
        _default_evidence_path,
        build_eg,
        eg_config_from_profile,
        load_records,
    )

    if split in ("probe", "val"):
        path = run_dir / "eg.jsonl"
    else:
        path = run_dir / "eg_test.jsonl"
        if not path.exists():
            config = eg_config_from_profile(profile, run_dir)
            rows = []
            for record in load_records(_default_evidence_path("aiops2022", "test"), "test"):
                graph = build_eg(record, config, split="test")
                rows.append(json.dumps(graph.to_dict(), ensure_ascii=False))
            path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    graphs: Dict[str, Any] = {}
    if not path.exists():
        return graphs
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            graph = EvidenceGraph.from_dict(json.loads(line))
            graphs[graph.sample_id] = graph
    return graphs


def _probe_ids(run_dir: pathlib.Path, profile: Any) -> List[str]:
    from library.coverage_runner import stratify_entries
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    entries = stratify_entries(
        manifest.probe_entries(),
        int(profile.get("coverage.probe_size") or 0),
        manifest.seed,
    )
    return [entry.sample_id for entry in entries]


def load_matrix(
    run_dir: pathlib.Path,
    profile: Any,
    split: str,
) -> Tuple[List[str], Any, List[bool], List[str]]:
    """``(sample_ids, X, gt_is_anomaly, dimension_names)`` for one split."""
    import numpy as np
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    graphs = _graphs(run_dir, profile, split)
    if split == "probe":
        ids = [sid for sid in _probe_ids(run_dir, profile) if sid in graphs]
    else:
        ids = [
            entry.sample_id
            for entry in manifest.by_split(split)
            if entry.sample_id in graphs
        ]
    if not ids:
        raise SystemExit(
            f"[stage1] no graphs for split={split}; run stage 1 (EG) first"
        )
    labels = {
        entry.sample_id: bool(entry.label_has_anomaly) for entry in manifest.entries
    }
    names: List[str] = []
    rows = []
    truths = []
    for sample_id in ids:
        graph = graphs[sample_id]
        names = list(graph.dimension_names)
        rows.append(list(graph.signature))
        truths.append(labels[sample_id])
    return ids, np.asarray(rows, dtype=np.float64), truths, names


# --------------------------------------------------------------------------- #
# fit / apply
# --------------------------------------------------------------------------- #


def _rows_for_threshold(scores: Sequence[float], truths: Sequence[bool]) -> List[Any]:
    from library.metrics import SamplePrediction

    return [
        SamplePrediction(
            sample_id=f"s{index}",
            pred_is_anomaly=float(score) >= 0.5,
            pred_type=None,
            gt_is_anomaly=bool(truth),
            gt_type=None,
            class_prob=float(score),
        )
        for index, (score, truth) in enumerate(zip(scores, truths))
    ]


def fit(
    run_dir: pathlib.Path,
    profile: Any,
    min_precision: Optional[float] = None,
    folds: Optional[int] = None,
) -> Dict[str, Any]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from library.calibrate import select_threshold
    from library.metrics import SamplePrediction, compute

    ids, x, truths, names = load_matrix(run_dir, profile, "probe")
    y = np.asarray([1 if truth else 0 for truth in truths], dtype=int)
    if min_precision is None:
        min_precision = float(profile.get("t1.min_precision") or 0.60)
    folds = int(folds or profile.get("t1.stage1_folds") or 5)
    c = float(profile.get("t1.stage1_c") or 1.0)
    max_iter = int(profile.get("t1.stage1_max_iter") or 2000)

    def make_model() -> Any:
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c,
                max_iter=max_iter,
                class_weight="balanced",
                random_state=42,
                solver="lbfgs",
            ),
        )

    oof = np.zeros(len(y), dtype=float)
    splitter = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=42
    )
    for train_index, test_index in splitter.split(x, y):
        model = make_model()
        model.fit(x[train_index], y[train_index])
        oof[test_index] = model.predict_proba(x[test_index])[:, 1]

    selection = select_threshold(
        _rows_for_threshold(oof, truths), min_precision=min_precision
    )
    model = make_model()
    model.fit(x, y)
    out_dir = run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    import pickle

    with (out_dir / "stage1_model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "tau": selection.get("tau"),
                "min_precision": float(min_precision),
                "dimension_names": names,
            },
            handle,
        )

    oof_preds = [
        SamplePrediction(
            sample_id=sample_id,
            pred_is_anomaly=float(prob) >= float(selection["tau"]),
            pred_type=None,
            gt_is_anomaly=bool(truth),
            gt_type=None,
        )
        for sample_id, prob, truth in zip(ids, oof, truths)
    ]
    payload = {
        "policy": "stage1 = logistic regression on EG sig; stage2 = LLM type only",
        "selection_split": "probe",
        "features": names,
        "folds": folds,
        "c": c,
        "min_precision": float(min_precision),
        "selection": selection,
        "probe_oof": compute(oof_preds).to_dict(),
        "n": len(ids),
        "positives": int(y.sum()),
        "artifact": str(out_dir / "stage1_model.pkl"),
    }
    (out_dir / "stage1_calibration.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[stage1] probe n={len(ids)} pos={int(y.sum())} "
        f"tau={selection.get('tau')} P={selection.get('probe', {}).get('precision')} "
        f"R={selection.get('probe', {}).get('recall')} "
        f"F1={selection.get('probe', {}).get('f1')}"
    )
    return payload


def _load_model(run_dir: pathlib.Path) -> Dict[str, Any]:
    import pickle

    path = run_dir / "stage1_model.pkl"
    if not path.exists():
        raise SystemExit(
            f"[stage1] missing {path}\n[stage1] fix: run --stage fit first"
        )
    with path.open("rb") as handle:
        return pickle.load(handle)


def apply(
    run_dir: pathlib.Path,
    profile: Any,
    targets: Sequence[Tuple[str, pathlib.Path]],
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    from library.bootstrap import paired_bootstrap
    from library.metrics import evaluate, load_preds, save_preds

    bundle = _load_model(run_dir)
    model = bundle["model"]
    tau = float(bundle["tau"])
    payload: Dict[str, Any] = {
        "policy": "stage1 evidence classifier on EG sig; LLM type only",
        "tau": tau,
        "targets": [],
    }
    if normal_weight is None:
        from library.metrics import resolve_normal_weight

        manifest_path = run_dir / "split_manifest.json"
        if manifest_path.exists():
            normal_weight = resolve_normal_weight(manifest_path)
    for name, path in targets:
        ids, x, truths, _ = load_matrix(run_dir, profile, name.split("_")[0])
        probabilities = model.predict_proba(x)[:, 1]
        by_id = dict(zip(ids, probabilities))
        llm_preds = load_preds(path)
        combined = []
        for pred in llm_preds:
            probability = by_id.get(pred.sample_id)
            if probability is None:
                combined.append(pred)
                continue
            anomalous = float(probability) >= tau
            predicted_type = pred.pred_type if anomalous else None
            combined.append(
                replace(
                    pred,
                    pred_is_anomaly=anomalous,
                    pred_type=predicted_type,
                    source=f"{pred.source}_stage1",
                )
            )
        llm_report = evaluate(llm_preds, normal_weight=normal_weight)
        stage_report = evaluate(combined, normal_weight=normal_weight)
        bootstrap = paired_bootstrap(
            llm_preds, combined, draws=1000,
            target_neg_pos_ratio=normal_weight,
        )
        save_preds(run_dir / f"preds_{name}_stage1.jsonl", combined)
        block = {
            "name": name,
            "path": str(path),
            "tau": tau,
            "llm": llm_report.to_dict(),
            "stage1": stage_report.to_dict(),
            "delta": {
                key: stage_report.primary.to_dict()[key] - llm_report.primary.to_dict()[key]
                for key in QUAD_KEYS
            },
            "bootstrap": bootstrap.to_dict(),
        }
        payload["targets"].append(block)
        (run_dir / f"metrics_{name}_stage1.json").write_text(
            json.dumps({"primary": stage_report.primary.to_dict(),
                        "support": stage_report.support,
                        "per_type": stage_report.per_type,
                        "precision": stage_report.precision,
                        "recall": stage_report.recall,
                        "tau": tau,
                        "llm_primary": llm_report.primary.to_dict(),
                        "delta": block["delta"]},
                       ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[stage1] {name}: llm={llm_report.primary.ad_f1 * 100:.2f}pp "
            f"stage1={stage_report.primary.ad_f1 * 100:.2f}pp "
            f"P={stage_report.precision:.3f} FP={stage_report.normal_false_positives} "
            f"P(Δ>0)={bootstrap.prob_gain()['ad_f1']:.3f}"
        )
    (run_dir / "stage1_apply.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


# --------------------------------------------------------------------------- #
# selftest and CLI
# --------------------------------------------------------------------------- #


def selftest() -> int:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.5).astype(int)
    model = LogisticRegression(max_iter=500).fit(x, y)
    probability = model.predict_proba(x)[:, 1]
    assert probability.min() >= 0.0 and probability.max() <= 1.0
    # A score threshold is a stage-1 decision; the type never comes from it.
    from library.calibrate import select_threshold

    rows = _rows_for_threshold(probability, [bool(v) for v in y])
    selection = select_threshold(rows, min_precision=0.5)
    assert selection["tau"] is not None, selection
    print("library.stage1 selftest: ok")
    return 0


def _parse_target(value: str) -> Tuple[str, pathlib.Path]:
    if ":" not in value:
        raise argparse.ArgumentTypeError(
            f"target must be name:path, got {value!r}"
        )
    name, path = value.split(":", 1)
    return name.strip(), pathlib.Path(path.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--stage", choices=("fit", "apply"), default="fit")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--min-precision", type=float, default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--target", action="append", default=[], type=_parse_target)
    parser.add_argument("--normal-weight", type=float, default=None)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_dir = pathlib.Path(args.run_dir)
    if args.stage == "fit":
        fit(
            run_dir,
            profile,
            min_precision=args.min_precision,
            folds=args.folds,
        )
        return 0
    if not args.target:
        parser.error("--stage apply needs at least one --target name:path")
    apply(
        run_dir,
        profile,
        args.target,
        normal_weight=args.normal_weight,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
