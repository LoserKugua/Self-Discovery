"""Route 5 scores: recipes and decoders on the same tickets and the same windows.

    python scripts/analysis/open_world_route5_eval.py held [--recipes cont,bal] [--sweep]

A run is scored on the windows whose injection is outside its tickets. A score averages over
fault types, then ticket draws, then source-target pairs. Differences compare with the greedy
answer of ``cont`` on the same runs and windows; their intervals resample injections within
each fault type (``BOOT`` draws). Decoders:

    greedy        one answer                    vote     greedy and 10 samples
    views         8 renamed copies              all      vote and views
    <a>&<b>       (as a recipe) votes of two adapted models with equal weight
    <x>+r<w>      with the router at weight w    <x>+e<w>  with the name-free ranker
    <x>+t<w>      with the name-free type classifier
    none          the same sources without the language model

Writes ``results/lib/r5/eval_<part>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from collections import defaultdict

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_route5 as r5  # noqa: E402  (sets the experiment environment)

r4 = r5.r4
KEYS = ("entity1", "entity3", "type", "joint")
BOOT = 1000
DECODERS = ("greedy", "vote", "views", "all", "all+r0.6", "all+r0.6+e0.6",
            "vote+r0.6+e0.6+t0.6", "all+r0.6+e0.6+t0.6")


def lines(path):
    return {r["id"]: r["texts"] for r in r4.read_rows(path)}


class Target:
    """Windows, component inventory and cached answers of one dataset."""

    def __init__(self, dataset, part):
        self.dataset, self.part = dataset, part
        folder = r5.ROOT / "prompts" / dataset
        self.rows = r4.read_rows(folder / f"{part}.rows.jsonl")
        self.back = json.loads((folder / f"{part}.back.json").read_text())
        self.cache = {}

    def votes(self, tag):
        """``{window: (greedy pair, vote shares, view shares)}`` or None while unfinished."""
        from library.diagnosis_fusion import read_pair, shares
        from library.entity_rename import restore

        if tag in self.cache:
            return self.cache[tag]
        if "&" in tag:
            return self.pooled_votes(tag)
        recipe = tag.split("-")[2] if "-" in tag else ""
        folder = r5.input_folder(self.dataset, self.part, recipe)
        paths = [folder / f"{m}.{tag}.out.jsonl" for m in ("cot", "cot-draws", "views")]
        if not all(p.exists() for p in paths):
            return None
        greedy, draws, views = map(lines, paths)
        out = {}
        for row in self.rows:
            i = row["id"]
            first = read_pair(greedy[i][0])
            seen = []
            for j in range(r5.VIEWS):
                pair = read_pair(views[f"{i}#{j}"][0])
                seen.append(pair and (restore(pair[0], self.back[f"{i}#{j}"]), pair[1]))
            out[i] = (first, shares([first] * 2 + [read_pair(t) for t in draws[i]]),
                      shares(seen))
        self.cache[tag] = out
        return out


    def pooled_votes(self, tag):
        """Votes of several models with equal weight; the greedy answer is the first model's."""
        from library.diagnosis_fusion import mix

        members = [self.votes(t) for t in tag.split("&")]
        if any(m is None for m in members):
            return None
        return {i: (members[0][i][0], *(mix([(1, m[i][j]) for m in members]) for j in (1, 2)))
                for i in members[0]}


def decode(name, answer, router, ranker, head):
    """``<votes>[+r<router>][+e<ranker>][+t<type classifier>]``; ``none`` has no votes."""
    from library.diagnosis_fusion import fuse, mix

    base, *extras = name.split("+")
    weight = {x[0]: float(x[1:]) for x in extras}
    if base == "none":
        votes = {}
    elif base == "greedy":
        votes = {answer[0]: 1.0} if answer[0] else {}
        if not votes:
            return [], ""
    else:
        _, vote, views = answer
        votes = {"vote": vote, "views": views, "all": mix([(1, vote), (1, views)])}[base]
    return fuse(votes, router, weight.get("r", 0.0), ranker, weight.get("e", 0.0),
                head if "t" in weight else None, weight.get("t", 0.0))


def mark(names, kind, meta):
    from library.xfer_rl_reward import is_true_entity

    hits = [is_true_entity(n, meta) for n in names[:3]]
    first, right = bool(hits and hits[0]), kind == meta["type"]
    return [first, any(hits), right, first and right]


def averager(rows, seed):
    """Type-averaged mean over the windows, for the point estimate and resampled injections."""
    rng = np.random.default_rng(seed)
    kinds, names = (np.array([r[k] for r in rows]) for k in ("type", "injection"))
    weights = np.ones((BOOT + 1, len(rows)))
    for t in np.unique(kinds):
        groups, inverse = np.unique(names[kinds == t], return_inverse=True)
        counts = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=BOOT)
        weights[1:, kinds == t] = counts[:, inverse]
    masks = [kinds == t for t in np.unique(kinds)]

    def mean(values):
        return 100 * np.mean([weights[:, m] @ values[m] / weights[:, m].sum(1, keepdims=True)
                              for m in masks], axis=0)
    return mean


def score_runs(part, recipes, decoders):
    """``{(recipe, decoder): {run key: draws x KEYS}}`` and the split by known component."""
    targets, table = {}, defaultdict(dict)
    split = defaultdict(lambda: [[], []])
    for source, short in (("25", "22"), ("25", "21"), ("25", "nz"), ("22", "25"), ("22", "21")):
        dataset = r4.NAMES[short]
        if not (r5.ROOT / "prompts" / dataset / f"{part}.done").exists():
            continue
        target = targets.setdefault(dataset, Target(dataset, part))
        gold = {r["id"]: r["meta"]["gold"] for r in r4.read_rows(
            r4.ROOT / "prompts" / dataset / "pool.rows.jsonl")}
        # With all tickets (k = 0) no held-out injection is left, so only D_test scores it.
        for k, seed in (*r4.RUN_TICKETS, *([(0, 0)] if part == "test" else [])):
            router = r5.router_rows(dataset, k, seed, part)
            path = r5.ROOT / "ranker" / part / f"{dataset}-k{k}-s{seed}.json"
            if router is None or not path.exists():
                continue
            ranker = json.loads(path.read_text())
            head = json.loads((r5.ROOT / "types" / part / path.name).read_text())
            rows = [r for r in target.rows if r["id"] in router]
            info = r4.ROOT / "adapt" / f"{source}-{short}-cont-k{k}-s{seed}" / "info.json"
            known = {g for i in json.loads(info.read_text())["ids"] for g in gold[i]}
            seen = np.array([any(g in known for g in r["meta"]["gold"]) for r in rows])
            mean = averager(rows, seed)
            key = (source, short, k, seed)
            systems = [("source", f"src{source}")] + [
                (x, "&".join(f"{source}-{short}-{y}-k{k}-s{seed}" for y in x.split("&")))
                for x in recipes]
            for recipe, tag in [("no LLM", None)] + systems:
                answers = target.votes(tag) if tag else {r["id"]: None for r in rows}
                if answers is None:
                    continue
                for decoder in decoders if tag else ("none", "none+t1"):
                    values = np.array([mark(*decode(
                        decoder, answers[r["id"]], router[r["id"]], ranker[r["id"]],
                        head[r["id"]]), r["meta"])
                        for r in rows], float)
                    table[(recipe, decoder)][key] = mean(values)
                    for side in (0, 1):
                        split[(recipe, decoder)][side].append(values[seen != bool(side)])
    return table, split


def pooled(parts, keys):
    """Mean over ticket draws and budgets within a pair, then over the pairs."""
    pairs = defaultdict(list)
    for key in keys:
        pairs[key[:2]].append(parts[key])
    return np.mean([np.mean(v, axis=0) for v in pairs.values()], axis=0)


def print_by_tickets(table, payload):
    """Every ticket budget on its own; k = 5 is the main setting, k = 0 uses all tickets."""
    budgets = sorted({key[2] for parts in table.values() for key in parts},
                     key=lambda k: (k == 0, k))
    print("\nE@1 / type / joint by tickets per type, mean of the pairs\n" + " " * 28
          + "".join(f"{f'k={k}' if k else 'all':>20s}" for k in budgets))
    for (recipe, decoder), parts in table.items():
        cells = []
        for k in budgets:
            keys = [key for key in parts if key[2] == k]
            if not keys:
                cells.append("-")
                continue
            scores = interval(pooled(parts, keys))
            entry = payload[f"{recipe}|{decoder}"].setdefault("by_k", {})
            entry[str(k)] = {"runs": len(keys), "scores": scores}
            base = table.get(("cont", "greedy"), {})
            if all(key in base for key in keys):
                entry[str(k)]["difference"] = interval(pooled(parts, keys) - pooled(base, keys))
            cells.append(" / ".join(f"{scores[x][0]:.1f}" for x in ("entity1", "type", "joint")))
        print(f"{recipe + '|' + decoder:28s}" + "".join(f"{c:>20s}" for c in cells))
    print("\nk = 5, difference to cont greedy: E@1, type, joint")
    for name, entry in payload.items():
        diff = entry.get("by_k", {}).get("5", {}).get("difference")
        if diff:
            print(f"{name:28s} " + "  ".join("{:+.1f} [{:+.1f},{:+.1f}]".format(*diff[x])
                                             for x in ("entity1", "type", "joint")))


def interval(draws):
    low, high = np.percentile(draws[1:], (2.5, 97.5), axis=0)
    return {k: [round(float(x[i]), 1) for x in (draws[0], low, high)]
            for i, k in enumerate(KEYS)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("held", "test"))
    parser.add_argument("--recipes", default="cont,bal,ren,star,rep")
    parser.add_argument("--decoders", default=",".join(DECODERS))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.part == "test":
        r5.require_frozen()
    table, split = score_runs(args.part, args.recipes.split(","), args.decoders.split(","))
    base = table.get(("cont", "greedy"), {})
    payload = {}
    print(f"{'system':28s} {'runs':>4s} " + " ".join(f"{k:>8s}" for k in KEYS)
          + "   E@1 known/new   difference to cont greedy on the same runs: E@1, type, joint")
    for (recipe, decoder), parts in table.items():
        keys = sorted(set(parts) & set(base)) if base else sorted(parts)
        if not keys:
            continue
        entry = {"runs": len(keys), "scores": interval(pooled(parts, keys))}
        text = " ".join(f"{entry['scores'][k][0]:8.1f}" for k in KEYS)
        sides = split.get((recipe, decoder))
        shown = ""
        if sides:
            entry["entity1_known_new"] = [round(100 * float(np.concatenate(s)[:, 0].mean()), 1)
                                          for s in sides]
            shown = "/".join(f"{x:.1f}" for x in entry["entity1_known_new"])
        if base:
            entry["difference"] = interval(pooled(parts, keys) - pooled(base, keys))
            shown = f"{shown:>13s}   " + "  ".join(
                "{:+.1f} [{:+.1f},{:+.1f}]".format(*entry["difference"][k])
                for k in ("entity1", "type", "joint"))
        by_pair = defaultdict(list)
        for key in keys:
            by_pair["-".join(key[:2])].append(parts[key][0])
        entry["pairs"] = {p: dict(zip(KEYS, np.round(np.mean(v, axis=0), 1).tolist()))
                          for p, v in by_pair.items()}
        payload[f"{recipe}|{decoder}"] = entry
        print(f"{recipe + '|' + decoder:28s} {len(keys):4d} {text}   {shown}")
    print("\nsame decoder, difference to cont on the same runs: E@1, type, joint")
    for (recipe, decoder), parts in table.items():
        other = table.get(("cont", decoder), {})
        keys = sorted(set(parts) & set(other))
        if recipe in ("no LLM", "source", "cont") or not keys:
            continue
        diff = interval(pooled(parts, keys) - pooled(other, keys))
        payload[f"{recipe}|{decoder}"]["difference_same_decoder"] = diff
        print(f"{recipe + '|' + decoder:28s} {len(keys):4d}   " + "  ".join(
            "{:+.1f} [{:+.1f},{:+.1f}]".format(*diff[k]) for k in ("entity1", "type", "joint")))
    print("\njoint by pair")
    for name, entry in payload.items():
        print(f"{name:28s} " + "  ".join(f"{p} {v['joint']:.1f}" for p, v in entry["pairs"].items()))
    print_by_tickets(table, payload)
    out = r5.ROOT / f"eval_{args.part}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[r5] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
