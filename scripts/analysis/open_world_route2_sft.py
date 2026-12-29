"""Track A: does anomaly-only attribution training transfer to fault types it never saw?

    python scripts/analysis/open_world_route2_sft.py [--split val]

Every trained model misses the types of its group in all datasets. Its answers are
paired with those of the base model on the same prompts. Accuracy is averaged over the
(dataset, type) cells, unseen and seen cells apart; intervals resample injections within a
cell. ``base best`` is the base model with its best prompt (written analysis), the fair
opponent of a trained model; for entities ``max-z`` answers the entity of the most
deviating series. Rows are printed for the type and for the root-cause entity;
unseen cells share no injection with the training rows, seen cells mostly do. Writes results/lib/r2/sft_<split>.json.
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)
from open_world_route2_arms import heuristic_entities  # noqa: E402

BEST_BASE = "compact-card-cot"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    from library.open_world_attrib import entity_match, gold_entity, parse_answer

    folder = r2.ROOT / "arms" / args.split
    truth, units, gold, largest = {}, {}, {}, {}
    for dataset in r2.TYPES:
        config, pairs = r2.load_split(dataset, args.split)
        truth.update({g.sample_id: (dataset, g.gt_type) for _, g in pairs if g.gt_is_anomaly})
        gold.update({g.sample_id: gold_entity(r["label"])[0]
                     for r, g in pairs if g.gt_is_anomaly})
        largest.update({g.sample_id: entity_match(
            heuristic_entities(r, config, dataset)["max-z"], gold[g.sample_id])
            for r, g in pairs if g.gt_is_anomaly})
        units.update(r2.injection_ids(pairs))

    def hits(arm, tag, target):
        out = {}
        for dataset in r2.TYPES:
            path = folder / dataset / f"{arm}.{tag}.out.jsonl"
            if not path.exists():
                return None
            with (folder / dataset / f"{arm}.in.jsonl").open(encoding="utf-8") as handle:
                names = {r["id"]: r["names"] for r in map(json.loads, handle)}
            with path.open(encoding="utf-8") as handle:
                for row in map(json.loads, handle):
                    if row["id"] in truth:
                        said = parse_answer(row["texts"][0], names[row["id"]])
                        out[row["id"]] = (
                            said["type"] == truth[row["id"]][1] if target == "type"
                            else entity_match(said["entity"], gold[row["id"]]))
        return out

    rng = np.random.default_rng(0)
    clean = {(f.dataset, t) for f in r2.FOLDS.values() if f.role == "clean" for t in f.held_out}
    pooled = defaultdict(list)      # (target, mode, arm, role) -> unseen cells
    best = {t: hits(BEST_BASE, "base", t) for t in ("type", "entity")}
    results = []
    for group in r2.SFT_GROUPS:
        missing = set(group.split("+"))
        for mode in ("anon", "named"):
            tag = f"sft_{group.replace('+', '-')}_{mode}"
            arms = sorted({p.name.split(".sft_")[0] for p in folder.glob(f"*/*.{tag}.out.jsonl")})
            for arm, target in ((a, t) for a in arms for t in ("type", "entity")):
                trained, base = hits(arm, tag, target), hits(arm, "base", target)
                if trained is None or base is None:
                    continue
                row = {"group": group, "mode": mode, "arm": arm, "target": target}
                for part in ("unseen", "seen"):
                    cells = defaultdict(lambda: defaultdict(list))
                    for i, (dataset, kind) in truth.items():
                        if (kind in missing) == (part == "unseen"):
                            cells[(dataset, kind)][units[i]].append(i)
                    table = [[np.array([[s[i] for s in (trained, base, best[target], largest)] for i in ids],
                                       dtype=float) for ids in c.values()] for c in cells.values()]
                    if part == "unseen":
                        for cell, blocks in zip(cells, table):
                            role = "clean" if cell in clean else "dev"
                            pooled[(target, mode, arm, role)].append(blocks)
                    point = np.mean([np.vstack(c).mean(axis=0) for c in table], axis=0)
                    draws = np.array([np.mean([
                        np.vstack([c[j] for j in rng.integers(0, len(c), len(c))]).mean(axis=0)
                        for c in table], axis=0) for _ in range(args.resamples)])
                    row[part] = {"trained": point[0], "base": point[1], "base_best": point[2]}
                    if target == "entity":
                        row[part]["max_z"] = point[3]
                    for name, column in (
                            ("minus_base", 1), ("minus_base_best", 2), ("minus_max_z", 3))[
                                : 3 if target == "entity" else 2]:
                        low, high = np.percentile(draws[:, 0] - draws[:, column], [2.5, 97.5])
                        row[part][name] = [point[0] - point[column], float(low), float(high)]
                results.append(row)
    for row in results:
        text = "  ".join("{}: {:.1f} vs base {:.1f} / base best {:.1f}, diff to best {:+.1f} "
                         "[{:+.1f},{:+.1f}]".format(
                             part, *(100 * row[part][k] for k in ("trained", "base", "base_best")),
                             *(100 * v for v in row[part]["minus_base_best"]))
                         for part in ("unseen", "seen"))
        print(f"{row['group']:26s} {row['mode']:5s} {row['arm']:25s} {row['target']:6s} {text}")
    for key in sorted({(r["target"], r["mode"], r["arm"]) for r in results}):
        rows = [r for r in results if (r["target"], r["mode"], r["arm"]) == key]
        print(f"mean over {len(rows)} groups {' '.join(key):40s} " + "  ".join(
            f"{part}: " + " ".join(f"{k} {100 * np.mean([r[part][k] for r in rows]):.1f}"
                                   for k in ("trained", "base", "base_best", "max_z")
                                   if k in rows[0][part])
            for part in ("unseen", "seen")))
    summary = {}
    for key, cells in sorted(pooled.items()):
        point = np.mean([np.vstack(c).mean(axis=0) for c in cells], axis=0)
        draws = np.array([np.mean([
            np.vstack([c[j] for j in rng.integers(0, len(c), len(c))]).mean(axis=0)
            for c in cells], axis=0) for _ in range(args.resamples)])
        names = ("trained", "base", "base_best", "max_z")[: 4 if key[0] == "entity" else 3]
        row = {"cells": len(cells), **{n: float(point[i]) for i, n in enumerate(names)}}
        for i, name in list(enumerate(names))[1:]:
            low, high = np.percentile(draws[:, 0] - draws[:, i], [2.5, 97.5])
            row[f"minus_{name}"] = [float(point[0] - point[i]), float(low), float(high)]
        summary[" ".join(key)] = row
        print(f"unseen {' '.join(key):46s} {len(cells)} cells " + " ".join(
            f"{n} {100 * row[n]:.1f}" for n in names) + " | " + " ".join(
            "vs {} {:+.1f} [{:+.1f},{:+.1f}]".format(n, *(100 * v for v in row[f"minus_{n}"]))
            for n in names[1:]))
    out = r2.ROOT / f"sft_{args.split}.json"
    out.write_text(json.dumps({"groups": results, "unseen_pooled": summary}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
