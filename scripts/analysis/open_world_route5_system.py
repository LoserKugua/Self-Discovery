"""Route 5 end to end: the Route 4 detector followed by the repaired attribution.

    python scripts/analysis/open_world_route5_system.py held|test

The gate is the one frozen in ``results/lib/r4/frozen.json``; only the attribution of the
windows with an alarm changes. Type and joint scores are shares of all fault windows, so a
missed fault counts as wrong. They are averaged over fault types, then over ticket draws.
Writes ``results/lib/r5/system_<part>.json``.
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
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route4_system as base  # noqa: E402
import open_world_route5_eval as ev  # noqa: E402

r4, r5 = ev.r4, ev.r5
FUSED = "all+r0.6+e0.6+t0.6"
SYSTEMS = (("no LLM", "none+t1"), ("cont", "greedy"), ("cont", FUSED), ("ren", FUSED))


def detector_rows(part, dataset, k, seed):
    root = r5.ROOT if part == "held" else r4.ROOT
    path = root / "detect" / part / f"{dataset}-k{k}-s{seed}.jsonl"
    return r4.read_rows(path) if path.exists() else None


def experts(part, dataset, k, seed):
    name = f"{dataset}-k{k}-s{seed}.json"
    return [r5.router_rows(dataset, k, seed, part)] + [
        json.loads((r5.ROOT / folder / part / name).read_text()) for folder in ("ranker", "types")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("held", "test"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.part == "test":
        r5.require_frozen()
    gate = json.loads((r4.ROOT / "frozen.json").read_text())["detector"]
    payload = {}
    for dataset in ("aiops2021", "nezha", "aiops2025"):
        target, ratio = ev.Target(dataset, args.part), base.normal_ratio(dataset)
        short = next(s for s, name in r4.NAMES.items() if name == dataset)
        metas = {r["id"]: r["meta"] for r in target.rows}
        for k in r4.STEPS:
            pooled = defaultdict(list)
            for seed in base.SEEDS[k]:
                everything = detector_rows(args.part, dataset, k, seed)
                if everything is None:
                    continue
                # Rows without an origin of this part are normal windows of other dates.
                rows = [r for r in everything if r["origin"] == args.part]
                flag = base.alarms(rows, gate)
                faults = [r["id"] for r in rows if r["type"] != "NORMAL"]
                sources = experts(args.part, dataset, k, seed)
                for source in r4.SOURCES:
                    for recipe, decoder in SYSTEMS:
                        tag = f"{source}-{short}-{recipe}-k{k}-s{seed}"
                        votes = None if recipe == "no LLM" else target.votes(tag)
                        if recipe != "no LLM" and votes is None:
                            continue
                        told = {i: ev.decode(decoder, votes and votes[i], *(s[i] for s in sources))
                                for i in faults}
                        names = [(told.get(r["id"], ([],))[0] or [""])[0] for r in rows]
                        kinds = [told.get(r["id"], ([], ""))[1] for r in rows]
                        name = "no LLM" if votes is None else f"{source}-{recipe}|{decoder}"
                        if name == "no LLM" and source != r4.SOURCES[0]:
                            continue
                        pooled[name].append(base.measure(rows, flag, kinds, names, metas, ratio))
            if not pooled:
                continue
            entry = {name: dict(zip(base.METRICS, np.round(
                100 * np.mean(v, axis=0), 1).tolist())) | {"draws": len(v)}
                for name, v in pooled.items()}
            payload[f"{dataset} k={k}"] = entry
            first = next(iter(entry.values()))
            print(f"\n{dataset} k={k or 'all'}: "
                  + " ".join(f"{m}={first[m]}" for m in base.METRICS[:4]))
            for name, values in entry.items():
                print(f"  {name:30s} type={values['type']:5.1f} entity={values['entity']:5.1f} "
                      f"joint={values['joint']:5.1f}  draws={values['draws']}")
    out = r5.ROOT / f"system_{args.part}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[r5] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
