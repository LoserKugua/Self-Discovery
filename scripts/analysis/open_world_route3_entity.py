"""Root-cause entity of unseen fault types: entity-only training against earlier models.

    python scripts/analysis/open_world_route3_entity.py [--split val|test]

A cell is one fault type of one dataset, answered by the model whose training rows lack that
type. Entity@1 is the greedy answer. Entity@3 adds the most frequent answers of 20 draws
behind it, or for ``max-z`` the next components by metric deviation; ``sft hint+z`` puts the
most deviating component second. The Route 2 models give
one answer and have no Entity@3. Intervals resample injections within a cell.

Writes ``results/lib/r3/entity_<split>.json``.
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

import open_world_route3 as r3  # noqa: E402  (sets the experiment environment)

r2 = r3.r2


def tag_of(group):
    return group.replace("+", "-")


def group_of(kind):
    return next(g for g in r2.SFT_GROUPS if kind in g.split("+"))


def answers(path):
    return {r["id"]: r["texts"] for r in r3.read_rows(path)}


def entity_lists(split, dataset, pairs, config):
    """``{system: {sample id: ranked components}}`` with the group model of each type."""
    from library.open_world_attrib import deviating_entities, ranked_entities, service_of

    faults = {g.sample_id: (r, g) for r, g in pairs if g.gt_is_anomaly}
    out = {"max-z": {i: [service_of(e) for e, _, _ in deviating_entities(r, config, dataset)][:3]
                     for i, (r, _) in faults.items()}}
    old = r3.OLD / "arms" / split / dataset
    sources = {"route2 base": lambda kind: old / "compact-card-cot.base.out.jsonl",
               "route2 sft": lambda kind:
               old / f"compact-card-direct.sft_{tag_of(group_of(kind))}_named.out.jsonl"}
    folder = r3.NEW / "entity" / split / dataset
    for mode in r3.ENTITY_MODES:
        sources[f"base {mode}"] = lambda kind, m=mode: folder / f"{m}.base.out.jsonl"
        sources[f"sft {mode}"] = lambda kind, m=mode: \
            folder / f"{m}.sft_{tag_of(group_of(kind))}_{m}.out.jsonl"
    cache = {}
    for name, locate in sources.items():
        lists = {}
        for i, (_, graph) in faults.items():
            path = locate(graph.gt_type)
            for p in (path, path.with_name(path.name.replace(".", "-draws.", 1))):
                if p not in cache:
                    cache[p] = answers(p) if p.exists() else None
            if cache[path] is None:
                lists = None
                break
            first = ranked_entities(cache[path][i])
            draws = cache[path.with_name(path.name.replace(".", "-draws.", 1))] or {}
            lists[i] = list(dict.fromkeys([*first, *ranked_entities(draws.get(i, []))]))[:3]
        if lists is not None:
            out[name] = lists
    if "sft hint" in out:
        out["sft hint+z"] = {i: list(dict.fromkeys(
            [*entry[:1], *out["max-z"][i][:1], *entry[1:], *out["max-z"][i][1:]]))[:3]
            for i, entry in out["sft hint"].items()}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    from library.open_world_attrib import gold_entity, service_of

    clean = {(f.dataset, t) for f in r2.FOLDS.values() if f.role == "clean" for t in f.held_out}
    cells = {}
    for dataset in r2.TYPES:
        config, pairs = r2.load_split(dataset, args.split)
        lists = entity_lists(args.split, dataset, pairs, config)
        units = r2.injection_ids(pairs)
        groups = defaultdict(lambda: defaultdict(list))
        for record, graph in pairs:
            if graph.gt_is_anomaly:
                i, gold = graph.sample_id, service_of(gold_entity(record["label"])[0])
                groups[graph.gt_type][units[i]].append(
                    [[gold in entry[i][:1], gold in entry[i][:3]] for entry in lists.values()])
        for kind, blocks in groups.items():
            cells[(dataset, kind)] = (list(lists), [np.array(b, float) for b in blocks.values()])
    systems = [s for s in next(iter(cells.values()))[0] if all(s in n for n, _ in cells.values())]
    rng = np.random.default_rng(0)
    report = {"cells": {}, "pooled": {}}
    for (dataset, kind), (names, blocks) in cells.items():
        mean = np.vstack(blocks).mean(axis=0)
        report["cells"][f"{dataset}/{kind}"] = {
            "windows": sum(map(len, blocks)), "injections": len(blocks),
            **{n: mean[names.index(n)].tolist() for n in systems}}
    for role, keys in (("clean", sorted(clean)), ("dev", sorted(set(cells) - clean)),
                       ("all", sorted(cells))):
        def table(draw):
            rows = []
            for key in keys:
                names, blocks = cells[key]
                pick = rng.integers(0, len(blocks), len(blocks)) if draw else range(len(blocks))
                mean = np.vstack([blocks[j] for j in pick]).mean(axis=0)
                rows.append([mean[names.index(s)] for s in systems])
            return np.mean(rows, axis=0)

        point = table(False)
        draws = np.array([table(True) for _ in range(args.resamples)])
        entry = {"cells": len(keys)}
        for a, name in enumerate(systems):
            entry[name] = {"at1": float(point[a, 0]), "at3": float(point[a, 1])}
            for rival in ("max-z", "route2 sft"):
                if rival in systems and rival != name:
                    b = systems.index(rival)
                    for j, metric in enumerate(("at1", "at3")):
                        if metric == "at3" and (rival != "max-z" or name.startswith("route2")):
                            continue
                        low, high = np.percentile(draws[:, a, j] - draws[:, b, j], [2.5, 97.5])
                        entry[name][f"{metric}_minus_{rival}"] = [
                            float(point[a, j] - point[b, j]), float(low), float(high)]
        report["pooled"][role] = entry
        print(f"\n{role}: {len(keys)} cells")
        for name in systems:
            row = entry[name]
            print(f"  {name:12s} @1 {100 * row['at1']:5.1f}  @3 {100 * row['at3']:5.1f}  " + "  ".join(
                "{} {:+.1f} [{:+.1f},{:+.1f}]".format(k, *(100 * v for v in row[k]))
                for k in row if "minus" in k))
    out = r3.NEW / f"entity_{args.split}.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
