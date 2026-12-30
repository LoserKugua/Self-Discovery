"""Choose the open-world gate on D_val with pseudo-unseen faults (CPU, saved scores only).

    python scripts/analysis/open_world_route2_gate.py [--max-loss 0.015] [--top 12]

For every fold and every seen type S, the router and the novelty scores were refitted
without S (tag ``<held-out>+S``), so S plays the unseen fault. Windows of the really
held-out types are dropped. A window is escalated when the router calls it a fault or a
novelty score passes its threshold. NORMAL windows are reweighted to the D_test share.

The rule: highest mean pseudo-unseen recall among settings that lose at most ``--max-loss``
AD F1 against the router alone on every dataset and save at least 80 % of the calls. A bound
on the mean would let a gain on one dataset pay for a collapse on another.
Writes results/lib/r2/gate_selection.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
from collections import defaultdict

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)

ROUTER_RULES = ("argmax", 0.5, 0.7, 0.85, 0.95)   # argmax, or p(NORMAL) below the value
QUANTILES = (0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 1.0, 1.25, 1.5, 2.0)


def load_scores(split, tag):
    path = r2.ROOT / "scores" / split / f"{tag}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def router_flags(rows, rule):
    p_norm = np.array([r["p"].get("H_NORM", 0.0) for r in rows])
    if rule == "argmax":
        return np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
    return p_norm < rule


def test_normal_ratio(dataset):
    entries = json.loads((r2.data_dir(dataset) / "split_manifest.json").read_text("utf-8"))
    test = [e for e in entries["entries"] if e["split"] == "test"]
    faults = sum(e["label_has_anomaly"] for e in test)
    return (len(test) - faults) / faults


def measure(flags, kinds, pseudo, ratio):
    normal, unseen = kinds == "NORMAL", kinds == pseudo
    seen = ~normal & ~unseen
    weight = ratio * (~normal).sum() / normal.sum()
    tp, fn = flags[~normal].sum(), (~flags[~normal]).sum()
    fp, tn = weight * flags[normal].sum(), weight * (~flags[normal]).sum()
    return {"ad_f1": 2 * tp / (2 * tp + fp + fn), "unseen": flags[unseen].mean(),
            "seen": flags[seen].mean() if seen.any() else np.nan,
            "fpr": flags[normal].mean(), "saved": (tn + fn) / (tp + fn + fp + tn)}


def choose_per_dataset(args, table, settings, keys) -> int:
    out = {"rule": "per dataset: max AD F1, pseudo-unseen recall >= router + "
                   f"{args.min_gain}, saved >= 0.80", "gates": {}, "chosen": {}, "router_alone": {}}
    for dataset in r2.TYPES:
        score = {s: {k: float(np.nanmean([m[k] for m in table[s][dataset]])) for k in keys}
                 for s in settings}
        base = score[("router", None, "argmax")]
        ok = [s for s in settings if s[1] is not None and score[s]["saved"] >= 0.80
              and score[s]["unseen"] >= base["unseen"] + args.min_gain]
        best = max(ok, key=lambda s: (round(score[s]["ad_f1"], 4), score[s]["unseen"]))
        out["gates"][dataset] = {"score": best[0], "quantile": best[1], "router_rule": best[2]}
        out["chosen"][dataset], out["router_alone"][dataset] = score[best], base
        for name, row in ((("router",), base), (best, score[best])):
            print(f"{dataset} {str(name):32s} "
                  + " ".join(f"{k}={100 * row[k]:.1f}" for k in keys))
    for name in ("router_alone", "chosen"):
        print(f"mean {name:12s} " + " ".join(
            f"{k}={100 * np.mean([r[k] for r in out[name].values()]):.1f}" for k in keys))
    path = r2.ROOT / f"gate_selection_{args.source}_per_dataset.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=("val", "gcv"), default="val",
                        help="gcv: D_tr and D_val windows of injections absent from the fit")
    parser.add_argument("--max-loss", type=float, default=0.015)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--per-dataset", action="store_true",
                        help="choose one gate per dataset by AD F1, given --min-gain")
    parser.add_argument("--min-gain", type=float, default=0.08,
                        help="unseen recall over the router alone, with --per-dataset")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    from library.novelty_gate import MIXES, ROBUST, SCORES

    first = next(iter(r2.pseudo_tags(next(iter(r2.FOLDS.values()))).values()))
    stored = load_scores(args.source, first)[0]["s"]
    names = [n for n in (*SCORES, *MIXES, *ROBUST) if n in stored]

    settings = [("router", None, rule) for rule in ROUTER_RULES]
    settings += list(itertools.product(names, QUANTILES, ROUTER_RULES))
    table = defaultdict(lambda: defaultdict(list))      # setting -> dataset -> metrics
    seen_tags = set()
    for fold in r2.FOLDS.values():
        for pseudo, tag in r2.pseudo_tags(fold).items():
            # Folds CPU and DISK share the tag CPU+DISK, with the roles swapped.
            if (tag, pseudo) in seen_tags:
                continue
            seen_tags.add((tag, pseudo))
            rows = [r for r in load_scores(args.source, tag) if r["type"] not in fold.held_out]
            kinds = np.array([r["type"] for r in rows])
            ratio = test_normal_ratio(fold.dataset)
            flags = {rule: router_flags(rows, rule) for rule in ROUTER_RULES}
            scores = {n: np.array([r["s"][n] for r in rows]) for n in names}
            for name, q, rule in settings:
                hit = flags[rule] if q is None else flags[rule] | (scores[name] > q)
                table[(name, q, rule)][fold.dataset].append(measure(hit, kinds, pseudo, ratio))

    def mean(setting, key):
        # Datasets count equally, whatever their number of folds.
        return float(np.mean([np.nanmean([m[key] for m in rows])
                              for rows in table[setting].values()]))

    keys = ("ad_f1", "unseen", "seen", "fpr", "saved")
    summary = {s: {k: mean(s, k) for k in keys} for s in settings}
    base = summary[("router", None, "argmax")]

    def worst_loss(setting):
        return max(np.nanmean([m["ad_f1"] for m in table[("router", None, "argmax")][d]])
                   - np.nanmean([m["ad_f1"] for m in rows])
                   for d, rows in table[setting].items())

    ok = [s for s in settings if worst_loss(s) <= args.max_loss and summary[s]["saved"] >= 0.80]
    ok.sort(key=lambda s: (-round(summary[s]["unseen"], 4), -summary[s]["ad_f1"]))

    def show(setting):
        row = summary[setting]
        per = " ".join(
            f"{d[-4:]}:{100 * np.nanmean([m['unseen'] for m in rows]):.0f}"
            f"/{100 * np.nanmean([m['ad_f1'] for m in rows]):.0f}"
            for d, rows in sorted(table[setting].items()))
        print(f"{str(setting):38s} " + " ".join(f"{k}={100 * row[k]:.1f}" for k in keys)
              + f"  unseen/ad: {per}")

    print(f"pseudo-unseen cases: {len(seen_tags)}\nrouter alone:")
    for rule in ROUTER_RULES:
        show(("router", None, rule))
    print("\nbest admissible:")
    for setting in ok[: args.top]:
        show(setting)
    print("\nbest admissible per score:")
    for name in names:
        best = next((s for s in ok if s[0] == name), None)
        print(f"{name}: none") if best is None else show(best)
    if args.per_dataset:
        return choose_per_dataset(args, table, settings, keys)
    chosen = ok[0]
    out = r2.ROOT / ("gate_selection.json" if args.source == "val"
                     else f"gate_selection_{args.source}.json")
    out.write_text(json.dumps({
        "rule": f"max pseudo-unseen recall, AD F1 loss <= {args.max_loss} on every dataset, saved >= 0.80",
        "score": chosen[0], "quantile": chosen[1], "router_rule": chosen[2],
        "chosen": summary[chosen], "router_alone": base,
        "per_dataset": {d: {k: float(np.nanmean([m[k] for m in rows])) for k in keys}
                        for d, rows in table[chosen].items()},
    }, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
