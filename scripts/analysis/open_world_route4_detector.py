"""Detector of the Route 3 folds: metric scale fitted on one day (r3) or on all days (r4).

    python scripts/analysis/open_world_route4_detector.py

Both roots score the same D_test windows and the same unused days (aiops2021, aiops2025).
``router`` is the open-world router alone, ``gate`` adds the novelty gate that each root chose
on grouped D_tr+D_val rows. ``seen_other`` is the recall of known faults on days without a
normal window in the shipped training set, the measure of the date shortcut in Route 3. Folds are averaged within a dataset. Intervals of the difference
r4 - r3 resample injections and the hours of normal windows (2,000 paired draws).
Writes ``results/lib/r4/detector.json``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from collections import defaultdict

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route4_rl as r4  # noqa: E402  (sets the experiment environment)
from open_world_route2_gate import load_scores, router_flags  # noqa: E402
from open_world_route2_system import gate_flags  # noqa: E402

r2 = r4.r2
ROOTS = {"r3": r4.OLD, "r4": r4.ROOT}
METRICS = ("ad_f1", "seen", "seen_other", "unseen", "fpr", "fresh_fpr", "fresh_ad_f1")
BOOT = 2000


def flags_of(split, tag, wanted=None):
    """Rows of ``split`` in one order and ``{system: alarms}`` under both roots."""
    out, rows = {}, None
    for name, root in ROOTS.items():
        r2.ROOT = root
        gate = json.loads((root / "frozen.json").read_text())["gates"][tag.split("__")[0]]
        found = {r["id"]: r for r in load_scores(split, tag)}
        rows = rows or list(found)
        if set(rows) != set(found):
            raise SystemExit(f"[r4] {split} {tag}: the roots scored different windows")
        ordered = [found[i] for i in rows]
        out[f"{name} router"] = router_flags(ordered, "argmax")
        out[f"{name} gate"] = gate_flags(ordered, gate)
    r2.ROOT = r4.ROOT
    return ordered, out


def shipped_days(dataset):
    """Days of the training normals before Route 3 spread them."""
    path = r2.plan.RESULTS / "r2" / "data" / dataset / "split_manifest.json"
    return {e["sample_id"][:10] for e in json.loads(path.read_text())["entries"]
            if e["split"] == "train" and not e["label_has_anomaly"]}


def weights(units, rng):
    """Point weights and bootstrap weights; ``units`` names the block of every row."""
    names, index = np.unique(units, return_inverse=True)
    counts = rng.multinomial(len(names), [1 / len(names)] * len(names), size=BOOT)
    return np.vstack([np.ones(len(units)), counts[:, index]])


def share(w, flag):
    return w @ flag / np.maximum(w.sum(1), 1)


def fold_results(tag, injection, number):
    """``{system: (1 + BOOT) x METRICS}``."""
    rng = np.random.default_rng([4, number])
    dataset, missing = tag.split("__")
    rows, flags = flags_of("test", tag)
    kinds = np.array([r["type"] for r in rows])
    normal, unseen = kinds == "NORMAL", np.isin(kinds, missing.split("+"))
    seen = ~normal & ~unseen
    days = shipped_days(dataset)
    other = seen & np.array([r["id"][:10] not in days for r in rows])
    fault_w = np.zeros((BOOT + 1, len(rows)))
    for kind in np.unique(kinds):
        mask = kinds == kind
        units = [r["id"][:13] if kind == "NORMAL" else injection[r["id"]]
                 for r, m in zip(rows, mask) if m]
        fault_w[:, mask] = weights(units, rng)
    fresh_rows = fresh_flags = None
    if dataset in r4.MULTI_DAY:
        fresh_rows, fresh_flags = flags_of("fresh", tag)
        fresh_w = weights([r["id"][:13] for r in fresh_rows], rng)
    out = {}
    for name, flag in flags.items():
        flag = flag.astype(float)
        tp, fn = fault_w[:, ~normal] @ flag[~normal], fault_w[:, ~normal] @ (1 - flag[~normal])
        fpr = share(fault_w[:, normal], flag[normal])

        def f1(rate):
            return 2 * tp / (2 * tp + fn + rate * normal.sum())

        fresh = share(fresh_w, fresh_flags[name].astype(float)) if fresh_rows else np.nan * fpr
        out[name] = 100 * np.stack([
            f1(fpr), share(fault_w[:, seen], flag[seen]),
            share(fault_w[:, other], flag[other]) if other.any() else np.nan * fpr,
            share(fault_w[:, unseen], flag[unseen]), fpr, fresh, f1(fresh)], 1)
    return out


def main() -> int:
    os.chdir(REPO_ROOT)
    r4.require_frozen()
    parts = defaultdict(list)
    injection = {}
    for dataset in r2.TYPES:
        injection.update(r2.injection_ids(
            [p for s in ("train", "val", "test") for p in r2.load_split(dataset, s)[1]]))
    for number, path in enumerate(sorted((r4.ROOT / "scores" / "test").glob("*.jsonl"))):
        parts[path.stem.split("__")[0]].append(fold_results(path.stem, injection, number))
    report = {}
    for dataset, folds in parts.items():
        mean = {n: np.mean([f[n] for f in folds], axis=0) for n in folds[0]}
        entry = {n: dict(zip(METRICS, np.round(v[0], 1).tolist())) for n, v in mean.items()}
        for system in ("router", "gate"):
            delta = mean[f"r4 {system}"] - mean[f"r3 {system}"]
            low, high = np.percentile(delta[1:], (2.5, 97.5), axis=0)
            entry[f"{system}: r4 - r3"] = {
                m: [round(float(x), 1) for x in (delta[0, i], low[i], high[i])]
                for i, m in enumerate(METRICS)}
        report[dataset] = {"folds": len(folds), **entry}
        print(f"\n{dataset} ({len(folds)} folds)\n{'':12s}" + "".join(f"{m:>13s}" for m in METRICS))
        for name in mean:
            print(f"{name:12s}" + "".join(f"{x:13.1f}" for x in mean[name][0]))
        for system in ("router", "gate"):
            print(f"{system} r4-r3  " + "  ".join(
                "{} {:+.1f} [{:+.1f},{:+.1f}]".format(m, *v)
                for m, v in entry[f"{system}: r4 - r3"].items()))
    out = r4.ROOT / "detector.json"
    out.write_text(json.dumps(report, indent=1).replace("NaN", "null") + "\n", encoding="utf-8")
    print(f"[r4] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
