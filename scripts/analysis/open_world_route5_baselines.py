"""Route 5 against its two stronger baselines, with paired intervals per ticket budget.

    python scripts/analysis/open_world_route5_baselines.py held|test [--workers 4] [--preds DIR]

``routed`` is the combination Route 4 recommended: the component from the greedy answer of
``cont``, the type from the router. ``no LLM`` uses the router, the component ranker and the
type classifier alone. Both were added after D_test was scored and played no part in the choice.
Writes ``results/lib/r5/baselines_<part>.json``; ``--preds`` also stores the type and the first
three components of every window, without prompts or answers.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route5_eval as ev  # noqa: E402

r4, r5 = ev.r4, ev.r5
FUSED = "all+r0.6+e0.6+t0.6"
PAIRS = (("25", "22"), ("25", "21"), ("25", "nz"), ("22", "25"), ("22", "21"))
COMPARE = (("ren fused", "cont greedy"), ("ren fused", "routed"), ("ren fused", "no LLM"),
           ("ren fused", "cont fused"), ("cont fused", "routed"), ("cont fused", "no LLM"))


def score_pair(job):
    """``{system: {run key: draws x KEYS}}`` of one source-target pair, and its predictions."""
    part, source, short = job
    os.chdir(REPO_ROOT)
    dataset, table, told = r4.NAMES[short], {}, []
    if not (r5.ROOT / "prompts" / dataset / f"{part}.done").exists():
        return table, told
    target = ev.Target(dataset, part)
    for k, seed in (*r4.RUN_TICKETS, *([(0, 0)] if part == "test" else [])):
        name = f"{dataset}-k{k}-s{seed}.json"
        router = r5.router_rows(dataset, k, seed, part)
        if router is None:
            continue
        ranker, head = (json.loads((r5.ROOT / folder / part / name).read_text())
                        for folder in ("ranker", "types"))
        rows = [r for r in target.rows if r["id"] in router]
        mean = ev.averager(rows, seed)
        votes = {x: target.votes(f"{source}-{short}-{x}-k{k}-s{seed}") for x in ("cont", "ren")}

        def answer(system, i):
            sources = router[i], ranker[i], head[i]
            if system == "no LLM":
                return ev.decode("none+t1", None, *sources)
            if system == "routed":
                names, _ = ev.decode("greedy", votes["cont"][i], *sources)
                return names, max(router[i], key=router[i].get)
            recipe, decoder = system.split()
            return ev.decode(FUSED if decoder == "fused" else decoder, votes[recipe][i], *sources)

        for system in ("no LLM", "routed", "cont greedy", "cont fused", "ren fused"):
            recipe = "ren" if system.startswith("ren") else "cont"
            if system != "no LLM" and votes[recipe] is None:
                continue
            answers = [answer(system, r["id"]) for r in rows]
            values = np.array([ev.mark(*a, r["meta"]) for a, r in zip(answers, rows)], float)
            told += [{"id": r["id"], "true_type": r["type"], "gold": r["meta"]["gold"],
                      "run": f"{source}-{short}-k{k}-s{seed}", "system": system, "type": kind,
                      "entities": names[:3]} for (names, kind), r in zip(answers, rows)]
            table.setdefault(system, {})[(source, short, k, seed)] = mean(values)
    return table, told


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("held", "test"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--preds", type=pathlib.Path)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.part == "test":
        r5.require_frozen()
    table, told = {}, {}
    with ProcessPoolExecutor(args.workers) as pool:
        for (_, short), (part, rows) in zip(PAIRS, pool.map(
                score_pair, [(args.part, *p) for p in PAIRS])):
            told.setdefault(r4.NAMES[short], []).extend(rows)
            for system, runs in part.items():
                table.setdefault(system, {}).update(runs)
    if args.preds:
        args.preds.mkdir(parents=True, exist_ok=True)
        for dataset, rows in told.items():
            if rows:
                text = "".join(json.dumps(row) + "\n" for row in rows)
                (args.preds / f"{args.part}_{dataset}.jsonl.gz").write_bytes(
                    gzip.compress(text.encode(), mtime=0))
    payload = {"scores": {}, "pairs": {}, "differences": {}}
    budgets = sorted({key[2] for runs in table.values() for key in runs},
                     key=lambda k: (k == 0, k))
    for k in (*budgets, "mean"):
        label = {0: "all", "mean": "mean"}.get(k, f"k={k}")
        picked = {s: {key for key in runs if k in ("mean", key[2])} for s, runs in table.items()}
        keys = sorted(set.intersection(*picked.values()))     # the same runs for every system
        if not keys:
            continue
        pairs = sorted({"-".join(key[:2]) for key in keys})
        print(f"\n{label}: {len(keys)} runs, pairs {' '.join(pairs)}")
        for system, runs in table.items():
            scores = ev.interval(ev.pooled(runs, keys))
            by_pair = {p: np.round(np.mean([runs[key][0] for key in keys
                                            if "-".join(key[:2]) == p], axis=0), 1).tolist()
                       for p in pairs}
            payload["scores"].setdefault(label, {})[system] = scores
            payload["pairs"].setdefault(label, {})[system] = by_pair
            print(f"  {system:12s} " + " / ".join(
                f"{scores[x][0]:.1f}" for x in ("entity1", "type", "joint"))
                + "   joint " + "  ".join(f"{p} {v[3]:.1f}" for p, v in by_pair.items()))
        for one, other in COMPARE:
            diff = ev.interval(ev.pooled(table[one], keys) - ev.pooled(table[other], keys))
            payload["differences"].setdefault(label, {})[f"{one} - {other}"] = diff
            print(f"  {one} - {other:12s} " + "  ".join(
                "{} {:+.1f} [{:+.1f},{:+.1f}]".format(x, *diff[x])
                for x in ("entity1", "type", "joint")))
    out = r5.ROOT / f"baselines_{args.part}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[r5] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
