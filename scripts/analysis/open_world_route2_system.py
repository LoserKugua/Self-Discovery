"""Combine gate, router and slow path, with the rule chosen on D_val.

    python scripts/analysis/open_world_route2_system.py select [--arm compact-card-cot.base]

Every escalated window gets a type from one of these rules:

    router        the most probable seen type; an unseen fault can never be named
    new(t)        the unseen type when the router's top seen type is below t, without a model
    llm           the slow-path answer for every escalated window
    split(t)      the router when its top seen type reaches t, otherwise the slow path
    fam(q)        the unseen type when no training fault is near (familiarity above q)
    famllm(q,m)   the router below q; above it the slow path, unless it answers one of the
                  router's m most probable seen types, which counts as "unseen" too
    stack0(c)     the unseen type when a logistic model of router confidence, familiarity
                  and novelty exceeds c, otherwise the router
    stack1(c)     the same with four more inputs from the slow-path answer
    fuse(b,g,t)   argmax of log p_router(seen) + b per rank position gained in the slow-path
                  ranking, an unseen type starting from g; the router alone answers above t

``select`` replays the pseudo-unseen cases of the gate selection and keeps the setting with
the best unseen type accuracy among those that lose at most ``--max-seen-loss`` on seen
types against ``router``. The logistic models are fitted on the other three datasets. Windows whose rule needs no model are saved calls.

Many evaluation windows were cut from an injection that also supplies training windows.
``--source gcv`` uses grouped out-of-fold rows instead, where every injection is new.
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
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)
from open_world_route2_gate import load_scores, router_flags, test_normal_ratio  # noqa: E402

from library.open_world_gate import STRATEGY_TO_FAMILY  # noqa: E402

TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.01)
FIRST_ROUND = "compact-card-cot"
NO_MODEL = ("router", "new", "fam", "stack0")
CUTS = tuple(round(0.2 + 0.05 * i, 2) for i in range(15))
BETAS = (0.5, 1.0, 1.5, 2.0, 3.0)
QS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98)
GAMMAS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0)


def read_arm(split, dataset, arm_tag):
    """``{sample id: ranked types}`` of one arm; the first entry is the answer.

    Repeats of a window (``<id>#<k>``) are merged by the summed rank position. ``pair`` only
    reorders the two best types of the first round and falls back to it for other windows.
    """
    from library.open_world_attrib import parse_answer

    arm, tag = arm_tag.rsplit(".", 1)
    folder = r2.ROOT / "arms" / split / dataset
    names = {}
    with (folder / f"{arm}.in.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            names[row["id"]] = row["names"]
    repeats = defaultdict(list)
    with (folder / f"{arm}.{tag}.out.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            repeats[row["id"].split("#", 1)[0]].append(
                parse_answer(row["texts"][0], names[row["id"]])["rank"])
    out = {}
    for sample, ranks in repeats.items():
        kinds = list(dict.fromkeys(k for r in ranks for k in r))
        out[sample] = sorted(kinds, key=lambda k: (
            sum(r.index(k) if k in r else len(kinds) for r in ranks), kinds.index(k)))
    if arm == "pair":
        for sample, rank in read_arm(split, dataset, f"{FIRST_ROUND}.{tag}").items():
            best = out.get(sample, [])
            out[sample] = [*best, *(k for k in rank if k not in best)]
    return out


def gate_flags(rows, choice):
    score = np.array([r["s"][choice["score"]] for r in rows])
    return (score > choice["quantile"]) | router_flags(rows, choice["router_rule"])


def rules():
    yield ("router",)
    yield ("llm",)
    for t in TAUS:
        yield ("new", t)
        yield ("split", t)
    for q in QS:
        yield ("fam", q)
        yield ("famllm", q, 0)
        yield ("famllm", q, 1)
    for c in CUTS:
        yield ("stack0", c)
        yield ("stack1", c)
    for b, g, t in itertools.product(BETAS, GAMMAS, (0.9, 0.98, 1.01)):
        yield ("fuse", b, g, t)


def name_type(rule, probs, ranking, unseen, fam):
    """``(type, needs a model call)`` for one escalated window."""
    kinds = sorted(probs, key=lambda k: -probs[k])
    top = kinds[0]
    if rule[0] == "router":
        return top, False
    if rule[0] == "new":
        return (top if probs[top] >= rule[1] else unseen[0]), False
    if rule[0] == "fam":
        return (top if fam <= rule[1] else unseen[0]), False
    offered = [k for k in ranking if k in probs or k in unseen]
    if rule[0] == "llm":
        return (offered[0] if offered else top), True
    if rule[0] == "famllm":
        if fam <= rule[1]:
            return top, False
        answer = offered[0] if offered else unseen[0]
        return (unseen[0] if answer in kinds[:rule[2]] else answer), True
    if probs[top] >= rule[-1]:
        return top, False
    if rule[0] == "split":
        return (offered[0] if offered else top), True
    _, beta, gamma, _ = rule
    everything = [*kinds, *unseen]
    place = {k: i for i, k in enumerate(offered)}
    def total(kind):
        prior = np.log(max(probs[kind], 1e-3)) if kind in probs else gamma
        return prior + beta * (len(everything) - place.get(kind, len(everything)))
    return max(everything, key=total), True


def type_probs(row):
    p = {STRATEGY_TO_FAMILY[k]: v for k, v in row["p"].items() if k != "H_NORM"}
    total = sum(p.values()) or 1.0
    return {k: v / total for k, v in p.items()}


def stack_inputs(row, ranking, unseen, choice):
    """Inputs of ``stack1``; ``stack0`` uses the first four."""
    probs = type_probs(row)
    top = max(probs, key=probs.get)
    offered = [k for k in ranking if k in probs or k in unseen]
    answer = offered[0] if offered else None
    ptop = min(max(probs[top], 1e-3), 1 - 1e-3)
    # With one seen type the share is always 1, so the absolute confidence is an input too.
    return [np.log(ptop / (1 - ptop)), min(row["fam"], 2.0), row["p"]["H_NORM"],
            min(row["s"][choice["score"]], 2.0),
            float(answer in unseen), float(answer == top),
            float(offered.index(top) if top in offered else len(offered)),
            float(min((offered.index(u) for u in unseen if u in offered),
                      default=len(offered)))]


def fit_stack(cases, width):
    """``cases``: ``[(inputs, is unseen)]`` per case; every case and class weighs the same."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x, y, w = [], [], []
    for inputs, target in cases:
        for value in (0, 1):
            size = max(int((target == value).sum()), 1)
            w += [1.0 / size] * int((target == value).sum())
            x.append(inputs[target == value][:, :width])
            y += [value] * int((target == value).sum())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(np.vstack(x), y, logisticregression__sample_weight=np.array(w))


def evaluate(rows, flags, ranking, unseen, rule, ratio, stacked=None):
    """Counts of one case; ``rows`` holds normal, seen and unseen windows."""
    fault = np.array([r["type"] != "NORMAL" for r in rows])
    weight = ratio * fault.sum() / max((~fault).sum(), 1)
    hit = defaultdict(list)
    calls = 0.0
    for i, (row, flag, bad) in enumerate(zip(rows, flags, fault)):
        kind, call = None, False
        if flag:
            p = type_probs(row)
            if stacked is not None:
                kind = unseen[0] if stacked[i] > rule[1] else max(p, key=p.get)
                call = rule[0] == "stack1"
            else:
                kind, call = name_type(rule, p, ranking.get(row["id"], []), unseen, row["fam"])
        calls += call * (1.0 if bad else weight)
        if bad:
            hit[row["type"]].append(kind == row["type"])
    size = fault.sum() + weight * (~fault).sum()
    seen = [np.mean(v) for k, v in hit.items() if k not in unseen]
    return {"seen": float(np.mean(seen)) if seen else np.nan,
            "unseen": float(np.mean([np.mean(v) for k, v in hit.items() if k in unseen])),
            "all": float(np.mean([x for v in hit.values() for x in v])),
            "saved": float(1 - calls / size)}


def select(args):
    suffix = "" if args.source == "val" else f"_{args.source}"
    gate_file = args.gate or f"gate_selection{suffix}.json"
    choice = json.loads((r2.ROOT / gate_file).read_text(encoding="utf-8"))
    table = defaultdict(lambda: defaultdict(list))
    done = set()
    arms = args.arm.split(",")
    splits = ("val",) if args.source == "val" else ("train", "val")
    answers = {(d, a): {k: v for split in splits for k, v in read_arm(split, d, a).items()}
               for d in r2.TYPES for a in arms}
    cases = []
    for fold in r2.FOLDS.values():
        for pseudo, tag in r2.pseudo_tags(fold).items():
            if (tag, pseudo) in done:
                continue
            done.add((tag, pseudo))
            rows = [r for r in load_scores(args.source, tag)
                    if r["type"] not in fold.held_out and (r["type"] in ("NORMAL", pseudo)
                                                           or r.get("trained", True))]
            cases.append((fold.dataset, pseudo, rows, gate_flags(rows, choice)))
    for arm in arms:
        inputs = [np.array([stack_inputs(r, answers[(d, arm)].get(r["id"], []), [u], choice)
                            for r in rows]) for d, u, rows, _ in cases]
        models = {}
        for dataset in r2.TYPES:
            pool = [(x[f & (t != "NORMAL")], (t == u)[f & (t != "NORMAL")])
                    for x, (d, u, rows, f) in zip(inputs, cases) if d != dataset
                    for t in [np.array([r["type"] for r in rows])]]
            models[dataset] = {"stack0": fit_stack(pool, 4), "stack1": fit_stack(pool, 8)}
        for x, (dataset, pseudo, rows, flags) in zip(inputs, cases):
            ratio = test_normal_ratio(dataset)
            stacked = {k: m.predict_proba(x[:, :4 if k == "stack0" else 8])[:, 1]
                       for k, m in models[dataset].items()}
            for rule in rules():
                if rule[0] in NO_MODEL and arm != arms[0]:
                    continue
                key = ("-" if rule[0] in NO_MODEL else arm, rule)
                table[key][dataset].append(evaluate(
                    rows, flags, answers[(dataset, arm)], [pseudo], rule, ratio,
                    stacked.get(rule[0])))

    def mean(key, metric):
        return float(np.mean([np.nanmean([m[metric] for m in rows])
                              for rows in table[key].values()]))

    keys = ("seen", "unseen", "all", "saved")
    summary = {k: {m: mean(k, m) for m in keys} for k in table}
    base = summary[("-", ("router",))]
    ok = [k for k in summary if summary[k]["seen"] >= base["seen"] - args.max_seen_loss]
    ok.sort(key=lambda k: (-round(summary[k]["unseen"], 4), -summary[k]["all"]))

    def show(key):
        per = " ".join(f"{d[-4:]}:{100 * np.nanmean([m['unseen'] for m in rows]):.0f}"
                       for d, rows in sorted(table[key].items()))
        print(f"{key[0]:34s} {str(key[1]):28s} "
              + " ".join(f"{m}={100 * summary[key][m]:.1f}" for m in keys) + f"  unseen {per}")

    show(("-", ("router",)))
    for kind in ("new", "fam", "stack0", "llm", "split", "famllm", "stack1", "fuse"):
        print(f"\nbest {kind}:")
        for key in [k for k in ok if k[1][0] == kind][:4]:
            show(key)
        rest = sorted((k for k in summary if k[1][0] == kind), key=lambda k: -summary[k]["all"])
        print("  best overall accuracy, no bound on seen types:")
        show(rest[0])
    best = ok[0]
    out = r2.ROOT / ("system_selection.json" if args.source == "val"
                     else f"system_selection_{args.source}.json")
    out.write_text(json.dumps({
        "rule": f"max pseudo-unseen type accuracy, seen loss <= {args.max_seen_loss}",
        "arm": best[0], "setting": list(best[1]), "chosen": summary[best], "router": base,
        "best_without_model": max(
            ({"setting": list(k[1]), **summary[k]} for k in ok if k[1][0] in NO_MODEL[1:]),
            key=lambda r: r["unseen"], default=None),
    }, indent=1) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("select",))
    parser.add_argument("--arm", default="compact-card-cot.base",
                        help="comma separated <arm>.<model tag> list")
    parser.add_argument("--source", choices=("val", "gcv"), default="val")
    parser.add_argument("--gate", default="", help="gate selection file; default per source")
    parser.add_argument("--max-seen-loss", type=float, default=0.02)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    select(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
