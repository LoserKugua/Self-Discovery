"""Score the automatic cards of a new fault type against no card and the human card (CPU).

    python scripts/analysis/open_world_route2_cards.py [--split val]

``blank`` offers the new type as "matches none of the others", ``name`` only its real name,
``human`` the human guide and card under a neutral name, ``kN~dM`` an automatic card written
from N example windows (draw M). Recovery is (auto - blank) / (human - blank).
``nnN`` is the baseline without a model: the window takes the type of its nearest fault
among the same N examples and the training faults of the seen types.

Windows of an injection that supplied an example are left out of that example's score, and
``nnN`` ignores training faults of the window's own injection. Writes
results/lib/r2/cards/<split>_scores.json.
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

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    from library.open_world_attrib import parse_answer
    from library.open_world_cards import NOVEL

    from library.novelty_gate import feature_matrix, feature_names

    support = json.loads((r2.ROOT / "cards" / "support.json").read_text(encoding="utf-8"))
    table = {}
    for dataset in r2.TYPES:
        train = r2.load_split(dataset, "train")[1]
        target = r2.load_split(dataset, args.split)[1]
        kinds = {g.sample_id: g.gt_type for _, g in target}
        injection = r2.injection_ids([*train, *target])
        graphs = {g.sample_id: g for _, g in [*train, *target]}
        normal = [g for _, g in train if not g.gt_is_anomaly]
        faults = [g for _, g in train if g.gt_is_anomaly]
        folder = r2.ROOT / "cards" / args.split / dataset
        for case, fold, new in r2.card_cases(dataset):
            answers = folder / f"{case}.base.out.jsonl"
            if not answers.exists():
                continue
            names = {}
            with (folder / f"{case}.in.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    names[row["id"]] = row["names"]
            hits = defaultdict(lambda: defaultdict(list))
            with answers.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    option, sample = row["id"].split("|", 1)
                    used = {injection[i] for i in support.get(f"{case}~{option}", [])}
                    if injection[sample] in used:
                        continue
                    said = parse_answer(row["texts"][0], names[row["id"]])["type"]
                    truth = kinds[sample]
                    ok = said in ((new, NOVEL) if truth == new else (truth,))
                    hits["new" if truth == new else "seen"][option].append(ok)
            samples = sorted({i.split("|", 1)[1] for i in names})
            known = [g for g in faults if g.gt_type in fold.seen]
            columns = feature_names(normal + known)
            both = feature_matrix(normal + known, columns)
            spread = np.percentile(both, 95, axis=0) - np.percentile(both, 5, axis=0)
            scale = np.where(spread > 1e-6, spread, 1.0)
            center = np.median(both[:len(normal)], axis=0)

            def place(items):
                return np.clip((feature_matrix(items, columns) - center) / scale, -5.0, 5.0)

            points, reference = place([graphs[i] for i in samples]), place(known)
            to_known = np.linalg.norm(points[:, None] - reference[None], axis=2)
            own = np.array([[injection[i] == injection[g.sample_id] for g in known]
                            for i in samples])
            to_known[own] = np.inf
            for key in (k for k in support if k.startswith(case + "~k")):
                examples = place([graphs[i] for i in support[key]])
                to_new = np.linalg.norm(points[:, None] - examples[None], axis=2).min(axis=1)
                used = {injection[i] for i in support[key]}
                option = "nn" + key.split("~k", 1)[1]
                for j, i in enumerate(samples):
                    if injection[i] in used:
                        continue
                    nearest = int(to_known[j].argmin())
                    said = new if to_new[j] < to_known[j, nearest] else known[nearest].gt_type
                    hits["new" if kinds[i] == new else "seen"][option].append(said == kinds[i])
            groups = defaultdict(lambda: defaultdict(list))
            for part, options in hits.items():
                for option, values in options.items():
                    groups[option.split("~")[0]][part].append(float(np.mean(values)))
            table[case] = {"role": fold.role, "dataset": dataset, "scores": {
                option: {part: float(np.mean(v)) for part, v in parts.items()}
                for option, parts in groups.items()}}

    options = ("blank", "name", "k1", "k3", "k5", "human", "nn1", "nn3", "nn5")
    print(f"{'case (new type acc | seen type acc)':36s} "
          + " ".join(f"{o:>11s}" for o in options))
    for case, entry in table.items():
        print(f"{case + ' ' + entry['role']:36s} " + " ".join(
            f"{100 * entry['scores'][o]['new']:5.0f}|{100 * entry['scores'][o]['seen']:4.0f} "
            if len(entry["scores"].get(o, {})) == 2 else " " * 11 for o in options))
    summary = {}
    for role in ("clean", "dev"):
        by_dataset = defaultdict(list)
        for entry in table.values():
            if entry["role"] == role:
                by_dataset[entry["dataset"]].append(entry["scores"])
        if not by_dataset:
            continue
        mean = {o: {p: float(np.mean([np.mean([s[o][p] for s in scores if p in s.get(o, {})])
                                      for scores in by_dataset.values()]))
                    for p in ("new", "seen")} for o in options}
        gain = mean["human"]["new"] - mean["blank"]["new"]
        summary[role] = {"mean": mean, "recovery": {
            o: (mean[o]["new"] - mean["blank"]["new"]) / gain if gain > 0 else None
            for o in ("k1", "k3", "k5")}}
        print(f"\n{role}: " + "  ".join(
            f"{o} {100 * m['new']:.1f}|{100 * m['seen']:.1f}" for o, m in mean.items()))
        print("  recovery " + "  ".join(
            f"{o}: {v:.2f}" if v is not None else f"{o}: undefined"
            for o, v in summary[role]["recovery"].items()))
    out = r2.ROOT / "cards" / f"{args.split}_scores.json"
    out.write_text(json.dumps({"cases": table, "summary": summary}, indent=1) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
