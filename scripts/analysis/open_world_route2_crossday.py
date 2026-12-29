"""False alarms on normal windows of other days (aiops2021, aiops2025).

    python scripts/analysis/open_world_route2_crossday.py extract DATASET DATE [--windows 400]
    python scripts/analysis/open_world_route2_crossday.py score DATASET
    python scripts/analysis/open_world_route2_crossday.py multiday DATASET FOLD

The shipped normal windows come from one or two days per dataset, the faults from many, so
a gate could mistake "another day" for "abnormal". ``extract`` samples fault-free windows
of one day from the raw telemetry with the repository's own extractor. The days that the
benchmark uses are extracted as well: they show what the missing LLM consistency filter
alone costs, and only the difference to the other days is the effect of the day.
``score`` applies the router and gate of every fold. ``multiday`` refits them with the same
number of normal windows drawn evenly from all days but one and tests on the day left out;
fault recall is measured on D_val with the same models. Writes results/lib/r2/crossday/.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import pathlib
import shutil
import sys
from collections import defaultdict

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)

DATASETS = ("aiops2021", "aiops2025")


def out_dir(dataset):
    return r2.ROOT / "crossday" / dataset


def key_of(request):
    return hashlib.sha1(str(request.get("trace_id")).encode()).hexdigest()


def extract(dataset, date, windows):
    target = out_dir(dataset) / f"{date}.jsonl"
    if target.exists():
        return
    evidence = importlib.import_module(f"helper.{dataset}_evidence")
    settings = importlib.import_module(f"preprocessing.{dataset}_extract_context_evidence")
    collect = evidence.collect_date_trace_requests
    # Oversample: windows inside or near a fault are dropped by the extractor afterwards.
    evidence.collect_date_trace_requests = (
        lambda *args, **kwargs: sorted(collect(*args, **kwargs), key=key_of)[: 4 * windows])
    work = out_dir(dataset) / f"work_{date}"
    shutil.rmtree(work, ignore_errors=True)
    if dataset == "aiops2025":
        evidence.process_date_dir(
            settings.DATASET_ROOT / date, settings.GROUNDTRUTH_PATH, work, dataset,
            settings.CONTEXT_EVIDENCE_SHARD_HOURS, settings.CONTEXT_EVIDENCE_FLUSH_EVERY,
            settings.ENCODING_METHOD, settings.LOW_VARIATION_RELATIVE_RANGE,
            settings.LOG_AGGREGATION_BUCKET_MS)
    else:
        truth = settings.load_aiops_2021_groundtruth(settings.GROUNDTRUTH_PATH)
        evidence.process_date_dir(
            settings.DATASET_ROOT / "data" / date, truth.get(date, []), work, dataset,
            settings.CONTEXT_EVIDENCE_SHARD_HOURS, settings.CONTEXT_EVIDENCE_FLUSH_EVERY,
            settings.ENCODING_METHOD, settings.FILTER_METRIC_CONTEXT_CONTAMINATED_NEGATIVES)
    records = [json.loads(line) for path in sorted(work.rglob("*.jsonl"))
               for line in path.open(encoding="utf-8")]
    normal = sorted((r for r in records if not (r.get("label") or {}).get("has_anomaly")),
                    key=key_of)[:windows]
    r2.write_rows(target, normal)
    shutil.rmtree(work)


def score(dataset):
    import numpy as np

    from knowledge.eg_lite import build_eg, graph_vector_for_dimensions, strip_injection_logs
    from library.novelty_gate import feature_matrix, feature_names, fit_transform
    from library.router import Router

    config, train = r2.load_split(dataset, "train")
    entries = json.loads((r2.data_dir(dataset) / "split_manifest.json").read_text("utf-8"))
    used = {e["sample_id"][:10] for e in entries["entries"] if not e["label_has_anomaly"]}
    graphs = []
    for path in sorted(out_dir(dataset).glob("????-??-??.jsonl")):
        for line in path.open(encoding="utf-8"):
            graphs.append(build_eg(strip_injection_logs(json.loads(line)), config, split="train"))
    choice = json.loads((r2.ROOT / "gate_selection.json").read_text(encoding="utf-8"))
    days = np.array([g.date for g in graphs])
    result = defaultdict(dict)
    for fold in (f for f in r2.FOLDS.values() if f.dataset == dataset):
        fit = [g for _, g in train if g.gt_type not in fold.held_out]
        normal = [g for g in fit if not g.gt_is_anomaly]
        faults = [g for g in fit if g.gt_is_anomaly]
        names = feature_names(normal + faults)
        table = fit_transform(feature_matrix(normal, names), [g.window_start for g in normal],
                              feature_matrix(faults, names),
                              {"x": feature_matrix(graphs, names)})["x"]
        router = Router.load(r2.router_dir(fold.tag) / "router.json")
        probs = router.ad_model.predict_proba(
            [graph_vector_for_dimensions(g, router.dimension_names) for g in graphs])
        ids = [s for s in router.strategy_ids if s != "G"]
        cols = np.array([[p[router.strategy_ids.index(s)] for s in ids] for p in probs])
        p_norm = cols[:, ids.index("H_NORM")] / cols.sum(axis=1)
        alone = np.array(ids)[cols.argmax(axis=1)] != "H_NORM"
        gate = (table[choice["score"]] > choice["quantile"]) | (
            alone if choice["router_rule"] == "argmax" else p_norm < choice["router_rule"])
        for day in sorted(set(days)):
            result[fold.key][day] = {"n": int((days == day).sum()), "benchmark_day": day in used,
                                     "router_fpr": float(alone[days == day].mean()),
                                     "gate_fpr": float(gate[days == day].mean())}
    out = r2.ROOT / "crossday" / f"{dataset}_fpr.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    first = next(iter(result.values()))
    for day, row in first.items():
        router = np.mean([f[day]["router_fpr"] for f in result.values()])
        gate = np.mean([f[day]["gate_fpr"] for f in result.values()])
        print(f"{dataset} {day} n={row['n']} {'benchmark' if row['benchmark_day'] else 'other'}"
              f" router_fpr={100 * router:.1f} gate_fpr={100 * gate:.1f}")
    print(f"wrote {out}")


def multiday(dataset, fold_key):
    import tempfile

    import numpy as np

    from knowledge.eg_lite import build_eg, strip_injection_logs
    from open_world_route2_gate import router_flags

    fold = r2.FOLDS[fold_key]
    out = r2.ROOT / "crossday" / f"{dataset}_multiday_{fold_key}.json"
    if out.exists():
        return
    config, train = r2.load_split(dataset, "train")
    _, val = r2.load_split(dataset, "val")
    val = [p for p in val if p[1].gt_type]     # normals of the benchmark days are a test day
    entries = json.loads((r2.data_dir(dataset) / "split_manifest.json").read_text("utf-8"))
    template = next(e for e in entries["entries"]
                    if e["split"] == "train" and not e["label_has_anomaly"])
    days = {}
    for path in sorted(out_dir(dataset).glob("????-??-??.jsonl")):
        records = [strip_injection_logs(json.loads(line)) for line in path.open(encoding="utf-8")]
        days[path.stem] = [(r, build_eg(r, config, split="train")) for r in records]
    benchmark = {e["sample_id"][:10] for e in entries["entries"] if not e["label_has_anomaly"]}
    known = {e["sample_id"] for e in entries["entries"]}
    choice = json.loads((r2.ROOT / "gate_selection.json").read_text(encoding="utf-8"))
    faults = [p for p in train if p[1].gt_is_anomaly and p[1].gt_type not in fold.held_out]
    old = {g.sample_id for _, g in train if not g.gt_is_anomaly}
    size = len(old)
    result = {}
    for left_out in (d for d in days if d not in benchmark):
        others = [d for d in days if d != left_out]
        extra = [p for d in others for p in days[d][: size // len(others)]
                 if p[1].sample_id not in known or p[1].sample_id in old]
        target = [*days[left_out], *val]
        new = [p for p in extra if p[1].sample_id not in old]
        keep = {p[1].sample_id for p in extra}
        with tempfile.TemporaryDirectory(dir=r2.ROOT / "crossday") as work:
            path = pathlib.Path(work)
            r2.fit_router_without(fold.tag, path, old - keep, added=[
                ({**template, "sample_id": g.sample_id, "date": g.sample_id[:10],
                  "crossfit_fold": i % 2}, g) for i, (_, g) in enumerate(new)])
            rows = r2.detector_rows([*extra, *faults], target, path)
        flags = {"router": router_flags(rows, "argmax")}
        flags["gate"] = router_flags(rows, choice["router_rule"]) | np.array(
            [r["s"][choice["score"]] > choice["quantile"] for r in rows])
        kinds = np.array([r["type"] for r in rows])
        result[left_out] = {name: {
            "fpr": float(f[kinds == "NORMAL"].mean()),
            "seen_recall": float(f[np.isin(kinds, fold.seen)].mean()),
            "unseen_recall": float(f[np.isin(kinds, fold.held_out)].mean()),
        } for name, f in flags.items()}
        print(fold_key, left_out, json.dumps(result[left_out]), flush=True)
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    one = sub.add_parser("extract")
    one.add_argument("dataset", choices=DATASETS)
    one.add_argument("date")
    one.add_argument("--windows", type=int, default=400)
    sub.add_parser("score").add_argument("dataset", choices=DATASETS)
    two = sub.add_parser("multiday")
    two.add_argument("dataset", choices=DATASETS)
    two.add_argument("fold", choices=sorted(r2.FOLDS))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "extract":
        extract(args.dataset, args.date, args.windows)
    elif args.stage == "multiday":
        multiday(args.dataset, args.fold)
    else:
        score(args.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
