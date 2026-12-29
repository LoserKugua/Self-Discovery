"""One-shot D_test comparison of the frozen system with its baselines and ablations.

    python scripts/analysis/open_world_route2_final.py

Reads ``frozen.json``: ``gate`` (score, quantile, router_rule), ``arm`` (``<arm>.<tag>``)
and ``rule`` (a ``stack1`` setting of open_world_route2_system.py). The logistic models are
refitted on the grouped non-test rows of the other three datasets, as in the selection.

Systems, all on the same windows:

    router           B0: gate and type from the seen-class router
    llm_all          the deployed prompt on every window, no gate
    route1.1         the earlier split: the router alone passes windows with P(normal) >= 0.85
                     and names confident seen types (top class >= 0.85, normalised entropy
                     <= 0.35); the deployed prompt decides the rest, normal included
    router+llm       router gate, the deployed prompt names every type
    gate+unseen      new gate, every escalated window is called the unseen type (trivial)
    gate+router      new gate, type from the router
    gate+llm         new gate, the slow path names every type
    gate+stack0      new gate, unseen decision without a model
    final            new gate, unseen decision with the slow-path answer
    final_loose      the same at the second cut frozen in advance (``loose_cut``)

Faults cut from one injection are not independent, so the bootstrap draws injections within
each type and one-hour blocks of normal windows. Writes results/lib/r2/final.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)
from open_world_route2_arms import deploy_answer  # noqa: E402
from open_world_route2_gate import load_scores, router_flags  # noqa: E402
from open_world_route2_system import (  # noqa: E402
    fit_stack, gate_flags, read_arm, stack_inputs, type_probs,
)

SYSTEMS = ("router", "llm_all", "route1.1", "router+llm", "gate+unseen", "gate+router", "gate+llm",
           "gate+stack0", "final", "final_loose")
METRICS = ("ad_f1", "fpr", "seen_recall", "unseen_recall", "seen_type", "unseen_type", "saved")


def stack_models(gate, arm):
    """Per dataset, ``{stack0, stack1}`` fitted on the other datasets' grouped rows."""
    answers = {d: {**read_arm("train", d, arm), **read_arm("val", d, arm)} for d in r2.TYPES}
    pools, done = defaultdict(list), set()
    for fold in r2.FOLDS.values():
        for pseudo, tag in r2.pseudo_tags(fold).items():
            if (tag, pseudo) in done:
                continue
            done.add((tag, pseudo))
            rows = [r for r in load_scores("gcv", tag) if r["type"] not in fold.held_out]
            rows = [r for r, f in zip(rows, gate_flags(rows, gate)) if f
                    and r["type"] != "NORMAL" and (r["trained"] or r["type"] == pseudo)]
            inputs = np.array([stack_inputs(r, answers[fold.dataset].get(r["id"], []),
                                            [pseudo], gate) for r in rows])
            pools[fold.dataset].append((inputs, np.array([r["type"] == pseudo for r in rows])))
    out = {}
    for dataset in r2.TYPES:
        pool = [case for d, cases in pools.items() if d != dataset for case in cases]
        out[dataset] = {"stack0": fit_stack(pool, 4), "stack1": fit_stack(pool, 8)}
    return out


def predictions(fold, frozen, models):
    """``(rows, {system: (flag, type, calls)})`` of one fold; type is None when not flagged."""
    gate, arm = frozen["gate"], frozen["arm"]
    rows = load_scores("test", fold.tag)
    ranks = read_arm("test", fold.dataset, arm)
    deploy = {}
    path = r2.ROOT / "arms" / "test" / fold.dataset / "deploy.base.out.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            deploy[row["id"]] = deploy_answer(row["texts"][0])
    unseen = list(fold.held_out)
    probs = [type_probs(r) for r in rows]
    top = [max(p, key=p.get) for p in probs]
    allowed = {*fold.seen, *unseen}
    slow = [next((k for k in ranks.get(r["id"], []) if k in allowed), t)
            for r, t in zip(rows, top)]
    # Among several unseen types the slow path decides; the trivial rule takes the first.
    new = [next((k for k in ranks.get(r["id"], []) if k in unseen), unseen[0]) for r in rows]
    x = np.array([stack_inputs(r, ranks.get(r["id"], []), unseen, gate) for r in rows])
    cut = frozen["rule"][1]
    chance = models[fold.dataset]["stack1"].predict_proba(x)[:, 1]
    p0 = models[fold.dataset]["stack0"].predict_proba(x[:, :4])[:, 1] > cut
    old, now = router_flags(rows, "argmax"), gate_flags(rows, gate)
    every = np.ones(len(rows), dtype=bool)
    said = [deploy.get(r["id"], (False, None)) for r in rows]
    named = [kind if flag and kind in allowed else t for (flag, kind), t in zip(said, top)]
    none = np.zeros(len(rows), dtype=bool)
    full = np.array([list(r["p"].values()) for r in rows])
    entropy = -(full * np.log(np.maximum(full, 1e-12))).sum(axis=1) / np.log(full.shape[1])
    passed = np.array([r["p"]["H_NORM"] < 0.85 for r in rows])
    sure = passed & old & (full.max(axis=1) >= 0.85) & (entropy <= 0.35)
    asked = np.array([bool(f) for f, _ in said])
    return rows, {
        "router": (old, top, none),
        "llm_all": (np.array([bool(f) for f, _ in said]), [k for _, k in said], every),
        "route1.1": (passed & (sure | asked), [t if c else k for c, t, k in zip(
            sure, top, named)], passed & ~sure),
        "router+llm": (old, named, old),
        "gate+unseen": (now, [unseen[0]] * len(rows), none),
        "gate+router": (now, top, none),
        "gate+llm": (now, slow, now),
        "gate+stack0": (now, [unseen[0] if u else t for u, t in zip(p0, top)], none),
        "final": (now, [n if c > cut else t for n, c, t in zip(new, chance, top)], now),
        "final_loose": (now, [n if c > frozen["loose_cut"] else t
                              for n, c, t in zip(new, chance, top)], now),
    }


def blocks_of(rows, injection):
    """Resampling units: ``{stratum: [row index arrays]}``."""
    units = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        unit = row["id"][:13] if row["type"] == "NORMAL" else injection[row["id"]]
        units[row["type"]][unit].append(i)
    return {k: [np.array(v) for v in u.values()] for k, u in units.items()}


def table_of(rows, preds, fold):
    kinds = np.array([r["type"] for r in rows])
    out = {}
    for name, (flag, kind, calls) in preds.items():
        right = np.array([f and k == t for f, k, t in zip(flag, kind, kinds)])
        out[name] = (np.asarray(flag, dtype=bool), right, np.asarray(calls, dtype=bool))
    seen, unseen = np.isin(kinds, fold.seen), np.isin(kinds, fold.held_out)
    return kinds, seen, unseen, out


def measure(index, kinds, seen, unseen, entry):
    flag, right, calls = (a[index] for a in entry)
    s, u, fault = seen[index], unseen[index], kinds[index] != "NORMAL"
    tp, fp, fn = (flag & fault).sum(), (flag & ~fault).sum(), (~flag & fault).sum()
    by_type = [right[kinds[index] == k].mean() for k in np.unique(kinds[index][s])]
    return [2 * tp / max(2 * tp + fp + fn, 1), flag[~fault].mean(), flag[s].mean(),
            flag[u].mean(), np.mean(by_type), right[u].mean(), 1 - calls.mean()]


def evaluate_fold(job):
    number, fold, frozen, models, injection, shared, resamples = job
    rng = np.random.default_rng([0, number])
    rows, preds = predictions(fold, frozen, models)
    kinds, seen, unseen, entries = table_of(rows, preds, fold)
    units = blocks_of(rows, injection)
    whole = np.arange(len(rows))
    point = {n: measure(whole, kinds, seen, unseen, e) for n, e in entries.items()}
    samples = {n: np.empty((resamples, len(METRICS))) for n in entries}
    for b in range(resamples):
        index = np.concatenate([part[j] for part in units.values()
                                for j in rng.integers(0, len(part), len(part))])
        for name, entry in entries.items():
            samples[name][b] = measure(index, kinds, seen, unseen, entry)
    info = {
        "dataset": fold.dataset, "role": fold.role, "held_out": fold.held_out,
        "unseen_windows": int(unseen.sum()),
        "unseen_injections": sum(len(units[k]) for k in fold.held_out),
        "seen_sharing_injection_with_training": float(np.mean(
            [shared[r["id"]] for r, s in zip(rows, seen) if s]))}
    saved = [{"fold": fold.key, "id": r["id"], "type": r["type"],
              **{n: (preds[n][1][i] if preds[n][0][i] else "NORMAL") for n in SYSTEMS}}
             for i, r in enumerate(rows)]
    return fold.key, point, samples, info, saved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    path = r2.ROOT / "frozen.json"
    if not path.exists():
        raise SystemExit(f"[r2] freeze the choice in {path} first")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    models = stack_models(frozen["gate"], frozen["arm"])
    injection, shared = {}, {}
    for dataset in r2.TYPES:
        pairs = {s: r2.load_split(dataset, s)[1] for s in ("train", "val", "test")}
        ids = r2.injection_ids([p for part in pairs.values() for p in part])
        injection.update({k: v for k, v in ids.items()})
        fitted = {ids[g.sample_id] for _, g in pairs["train"] if g.gt_is_anomaly}
        shared.update({g.sample_id: ids[g.sample_id] in fitted
                       for _, g in pairs["test"] if g.gt_is_anomaly})
    points, draws, info, saved_rows = {}, {}, {}, []
    jobs = [(number, fold, frozen, models, injection, shared, args.resamples)
            for number, fold in enumerate(r2.FOLDS.values())]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for key, *parts in executor.map(evaluate_fold, jobs):
            points[key], draws[key], info[key], rows = parts
            saved_rows += rows

    def pool(keys, source):
        """Mean over the folds of a dataset, then over datasets."""
        groups = defaultdict(list)
        for key in keys:
            groups[info[key]["dataset"]].append(key)
        return {n: np.mean([np.mean([source[k][n] for k in ks], axis=0)
                            for ks in groups.values()], axis=0) for n in SYSTEMS}

    report = {"frozen": frozen, "folds": info, "metrics": METRICS, "groups": {}}
    groups = {"clean": [k for k, f in info.items() if f["role"] == "clean"],
              "dev": [k for k, f in info.items() if f["role"] == "dev"]}
    for dataset in r2.TYPES:
        groups[f"clean/{dataset}"] = [k for k in groups["clean"]
                                      if info[k]["dataset"] == dataset]
    groups.update({k: [k] for k in info})
    for group, keys in groups.items():
        point, sample = pool(keys, points), pool(keys, draws)
        entry = {}
        for name in SYSTEMS:
            ci = np.percentile(sample[name], [2.5, 97.5], axis=0)
            entry[name] = {m: [float(point[name][j]), float(ci[0][j]), float(ci[1][j])]
                           for j, m in enumerate(METRICS)}
        for pivot in ("final", "final_loose"):
            entry[f"{pivot}_minus"] = {}
            for name in (n for n in SYSTEMS if n != pivot):
                ci = np.percentile(sample[pivot] - sample[name], [2.5, 97.5], axis=0)
                entry[f"{pivot}_minus"][name] = {
                    m: [float(point[pivot][j] - point[name][j]), float(ci[0][j]),
                        float(ci[1][j])] for j, m in enumerate(METRICS)}
        report["groups"][group] = entry
    (r2.ROOT / "final.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    r2.write_rows(r2.ROOT / "final_predictions.jsonl", saved_rows)
    for group in [g for g in groups if g in ("clean", "dev") or "/" in g]:
        print(f"\n{group}\n{'system':14s} " + " ".join(f"{m:>13s}" for m in METRICS))
        for name in SYSTEMS:
            print(f"{name:14s} " + " ".join(
                f"{100 * report['groups'][group][name][m][0]:13.1f}" for m in METRICS))
        if "/" in group:
            continue
        for pivot, name in itertools.product(("final", "final_loose"),
                                             ("router", "route1.1", "gate+stack0")):
            print(f"{pivot} - {name:12s} " + "  ".join(
                "{} {:+.1f} [{:+.1f},{:+.1f}]".format(
                    m, *(100 * v for v in report["groups"][group][f"{pivot}_minus"][name][m]))
                for m in METRICS))
    print("\nseen test faults sharing an injection with training: "
          + " ".join(f"{k}:{v['seen_sharing_injection_with_training']:.2f}"
                     for k, v in info.items()))
    print(f"wrote {r2.ROOT / 'final.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
