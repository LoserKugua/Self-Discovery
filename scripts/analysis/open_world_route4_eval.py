"""Route 4 scores: few-shot adaptation methods on the same tickets and the same windows.

    python scripts/analysis/open_world_route4_eval.py dev
    python scripts/analysis/open_world_route4_eval.py test

``dev`` compares every finished run on the held-out injections of aiops2022. ``test`` applies
the variant and answer mode of ``results/lib/r4/frozen.json`` to D_test of the other targets.
A score is the mean over fault types; seeds are averaged per window. Intervals resample
injections within each fault type (2,000 draws), jointly for the systems of a difference.

Entity@1 and type come from the greedy answer; Entity@3 adds the most frequent components of
10 draws. A component counts when it is one end of a two-component edge label; ``strict``
asks for the whole label as in Route 2 and 3. Writes ``results/lib/r4/eval_<part>.json``.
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

import open_world_route4_rl as r4  # noqa: E402  (sets the experiment environment)

KEYS = ("entity1", "entity3", "type", "joint", "strict1", "unreadable")
BOOT = 2000
COMPARED = [("grpo", m) for m in ("max-z", "zero-shot", "scratch", "cont", "rft")] + [
    ("cont", m) for m in ("max-z", "zero-shot", "scratch", "rft")] + [("both", "cont")]
SHORT = {v: k for k, v in r4.NAMES.items()}
# Both sources, aiops2025 and part of nezha run Online Boutique; the rest is another application.
SAME, OTHER = "same application", "another application"


def windows(dataset, part):
    return r4.read_rows(r4.ROOT / "prompts" / dataset / f"{part}.rows.jsonl")


def max_z(dataset, part):
    """The components with the largest metric deviations, cached next to the prompts."""
    path = r4.ROOT / "prompts" / dataset / f"{part}.maxz.json"
    if not path.exists():
        from library.open_world_attrib import deviating_entities, service_of

        wanted = {r["id"] for r in windows(dataset, part)}
        out = {}
        for split in ("test",) if part == "test" else ("train", "val"):
            config, pairs = r4.r2.load_split(dataset, split)
            for record, graph in pairs:
                if graph.sample_id in wanted:
                    out[graph.sample_id] = [service_of(e) for e, _, _ in deviating_entities(
                        record, config, dataset)[:3]]
        path.write_text(json.dumps(out) + "\n")
    return json.loads(path.read_text())


def score(names, kind, row):
    from library.open_world_attrib import entity_match
    from library.xfer_rl_reward import is_true_entity

    meta = row["meta"]
    hits = [is_true_entity(n, meta) for n in names[:3]]
    first = bool(hits and hits[0])
    return [first, any(hits), kind == meta["type"], first and kind == meta["type"],
            first and entity_match(names[0], ", ".join(meta["gold"])), not names]


def answers(folder, mode, tag, rows):
    """``windows x KEYS`` of one model in one answer mode, or None while it is unfinished."""
    from library.open_world_attrib import ENTITY_TAG, TYPE_TAG, ranked_entities, service_of

    paths = [folder / f"{mode}{s}.{tag}.out.jsonl" for s in ("", "-draws")]
    if not all(p.exists() for p in paths):
        return None
    greedy, draws = ({r["id"]: r["texts"] for r in r4.read_rows(p)} for p in paths)
    out = []
    for row in rows:
        text = greedy[row["id"]][0].split("</think>")[-1]
        entity, kind = ENTITY_TAG.findall(text), TYPE_TAG.findall(text)
        first = [service_of(entity[-1])] if entity else []
        names = list(dict.fromkeys(first + ranked_entities(draws[row["id"]]))) if first else []
        out.append(score(names, kind[-1].upper().strip("*` ") if kind else None, row))
    return np.array(out, float)


class Sampler:
    """Shared resampling weights, so every interval of one target uses the same draws."""

    def __init__(self, rows):
        rng = np.random.default_rng(0)
        self.types = sorted({r["type"] for r in rows})
        kind = np.array([r["type"] for r in rows])
        names = np.array([r["injection"] for r in rows])
        self.weights = np.zeros((BOOT + 1, len(rows)))
        self.weights[0] = 1
        for t in self.types:
            groups = sorted(set(names[kind == t]))
            counts = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=BOOT)
            for j, g in enumerate(groups):
                self.weights[1:, names == g] = counts[:, [j]]
        self.masks = [kind == t for t in self.types]

    def __call__(self, values):
        """Point estimate and draws of the type-averaged mean, per key."""
        parts = [self.weights[:, m] @ values[m] / self.weights[:, m].sum(1, keepdims=True)
                 for m in self.masks]
        return 100 * np.mean(parts, axis=0)


def interval(draws):
    low, high = np.percentile(draws[1:], (2.5, 97.5), axis=0)
    return {k: [round(float(draws[0, i]), 1), round(float(low[i]), 1), round(float(high[i]), 1)]
            for i, k in enumerate(KEYS)}


def runs_of(dataset):
    """``{(source, method, k, variant): {seed: run}}`` of the finished runs."""
    out = defaultdict(dict)
    for path in (r4.ROOT / "adapt").glob("*/done"):
        source, target, method, k, seed, variant = r4.parse_run(path.parent.name)
        if target == dataset:
            out[(source, method, k, variant)][seed] = path.parent.name
    return out


def evaluate(dataset, part, modes):
    """All systems of one target: ``{name: windows x KEYS averaged over seeds}`` and seeds."""
    rows = windows(dataset, part)
    folder = r4.ROOT / "prompts" / dataset / part
    table, seeds = {}, {}
    table["max-z"] = np.array([score(max_z(dataset, part)[r["id"]], None, r) for r in rows], float)
    for mode in modes:
        for tag in ["base"] + [f"src{s}" for s in r4.SOURCES]:
            values = answers(folder, mode, tag, rows)
            if values is not None:
                table[f"{tag}|{mode}"] = values
        for (source, method, k, variant), by_seed in runs_of(dataset).items():
            found = {s: answers(folder, mode, run, rows) for s, run in sorted(by_seed.items())}
            found = {s: v for s, v in found.items() if v is not None}
            if found:
                name = f"{source}-{method}-k{k}{'-' + variant if variant else ''}|{mode}"
                table[name] = np.mean(list(found.values()), axis=0)
                seeds[name] = found
    return rows, table, seeds


def by_component(dataset, rows, seeds, base):
    """Entity@1 and joint on windows whose component a ticket named, and on the others.

    Every window counts once per seed. ``gain`` compares with ``base`` (the unadapted source
    model) on the same windows, with an interval from resampled injections.
    """
    meta = {r["id"]: r["meta"] for r in r4.read_rows(
        r4.ROOT / "prompts" / dataset / "pool.rows.jsonl")}
    names = np.array([r["injection"] for r in rows])
    groups = sorted(set(names))
    member = (names[:, None] == np.array(groups)).astype(float)
    weights = np.random.default_rng(0).multinomial(
        len(groups), [1 / len(groups)] * len(groups), size=BOOT) @ member.T
    weights = np.vstack([np.ones(len(rows)), weights])
    out = {}
    for name, found in seeds.items():
        source, method, k, *variant = name.split("|")[0].split("-")
        hits = {"seen": 0, "new": 0}
        for seed, values in found.items():
            run = "-".join([source, SHORT[dataset], method, k, f"s{seed}", *variant])
            ids = json.loads((r4.ROOT / "adapt" / run / "info.json").read_text())["ids"]
            known = {g for i in ids for g in meta[i]["gold"]}
            seen = np.array([any(g in known for g in r["meta"]["gold"]) for r in rows])
            stack = np.stack([np.ones(len(rows)), values[:, 0], values[:, 3], base[:, 0]], 1)
            hits["seen"] = hits["seen"] + stack * seen[:, None]
            hits["new"] = hits["new"] + stack * ~seen[:, None]
        out[name] = {}
        for group, values in hits.items():
            count, entity, joint, zero = (weights @ values).T
            if not count[0]:
                continue
            gain = 100 * (entity - zero)[count > 0] / count[count > 0]
            out[name][group] = {
                "windows_per_seed": round(float(count[0]) / len(found), 1),
                "entity1": round(float(100 * entity[0] / count[0]), 1),
                "joint": round(float(100 * joint[0] / count[0]), 1),
                "zero_shot": round(float(100 * zero[0] / count[0]), 1),
                "gain": [round(float(x), 1) for x in (
                    gain[0], *np.percentile(gain[1:], (2.5, 97.5)))]}
    return out


def report(dataset, part, modes):
    rows, table, seeds = evaluate(dataset, part, modes)
    sampler = Sampler(rows)
    draws = {name: sampler(values) for name, values in table.items()}
    out = {"windows": len(rows), "injections": len({r["injection"] for r in rows}), "systems": {}}
    for name in sorted(draws):
        entry = interval(draws[name])
        if name in seeds:
            each = np.array([sampler(v)[0] for v in seeds[name].values()])
            entry["seeds"] = {str(s): [round(float(x), 1) for x in each[i]]
                              for i, s in enumerate(seeds[name])}
        out["systems"][name] = entry
    out["by_component"] = {}
    for source in r4.SOURCES:
        if f"src{source}|cot" in table:
            out["by_component"].update(by_component(
                dataset, rows, {n: f for n, f in seeds.items() if n.startswith(f"{source}-")},
                table[f"src{source}|cot"]))
    return out, draws


def application(dataset, row):
    """Whether the target window comes from the application of the source systems."""
    train_ticket = row["meta"]["gold"][0].startswith("ts-")
    return OTHER if dataset == "aiops2021" or train_ticket else SAME


def by_application(dataset, names):
    """``{group: {system: draws}}`` on the windows of each application."""
    rows, table, _ = evaluate(dataset, "test", ("cot", "direct"))
    groups = np.array([application(dataset, r) for r in rows])
    out = {}
    for group in sorted(set(groups)):
        sampler = Sampler([r for r, g in zip(rows, groups) if g == group])
        out[group] = {n: sampler(table[n][groups == group]) for n in names if n in table}
    return out


def print_table(title, systems):
    print(f"\n{title}\n{'system':34s} {'E@1':>5s} {'E@3':>5s} {'type':>5s} {'joint':>5s} "
          f"{'strict':>6s} {'bad':>5s}  E@1 by seed")
    for name, entry in systems.items():
        by_seed = " ".join(f"{v[0]:.0f}" for v in entry.get("seeds", {}).values())
        print(f"{name:34s} " + " ".join(f"{entry[k][0]:5.1f}" for k in KEYS) + f"  {by_seed}")


def print_components(result):
    print(f"\n{'Entity@1 / joint by component':34s} {'in a ticket':>18s} {'in no ticket':>18s}"
          "   gain over zero-shot in no ticket")
    for name, parts in result["by_component"].items():
        cells = [f"{p['entity1']:5.1f} / {p['joint']:5.1f}" if p else "-"
                 for p in (parts.get("seen"), parts.get("new"))]
        gain = parts["new"]["gain"] if "new" in parts else None
        print(f"{name:34s} {cells[0]:>18s} {cells[1]:>18s}   "
              + (f"{gain[0]:+.1f} [{gain[1]:+.1f},{gain[2]:+.1f}]" if gain else "-"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.part == "dev":
        result, _ = report(r4.DEV, "dev", ("cot", "direct", "cot-entity"))
        print_table(f"{r4.DEV}: {result['windows']} windows, {result['injections']} injections",
                    result["systems"])
        print_components(result)
        payload = {r4.DEV: result}
    else:
        r4.require_frozen()
        frozen = json.loads((r4.ROOT / "frozen.json").read_text())
        payload, pooled, split = {}, defaultdict(dict), defaultdict(dict)
        targets = [d for d in ("aiops2021", "nezha", "aiops2025")
                   if (r4.ROOT / "prompts" / d / "test.done").exists()]
        for dataset in targets:
            result, draws = report(dataset, "test", ("cot", "direct"))
            result["differences"] = {}
            parts_of = by_application(dataset, list(draws))
            for source in r4.SOURCES:
                for k in r4.STEPS:
                    name = {m: f"{source}-{m}-k{k}{'-' + v if v else ''}|{frozen['mode'][m]}"
                            for m, v in frozen["variant"].items()}
                    name.update({"max-z": "max-z",
                                 "zero-shot": f"src{source}|{frozen['mode']['source']}"})
                    for group, found in parts_of.items():
                        for method, full in name.items():
                            if full in found and f"src{source}|cot" in found:
                                split[(group, k, method)][(source, dataset)] = found[full]
                    for ours, rival in COMPARED:
                        if name[ours] in draws and name[rival] in draws:
                            delta = draws[name[ours]] - draws[name[rival]]
                            result["differences"][f"{source}-k{k} {ours} - {rival}"] = \
                                interval(delta)
                            pooled[(k, f"{ours} - {rival}")][(source, dataset)] = delta
            print_table(f"{dataset}: {result['windows']} windows, "
                        f"{result['injections']} injections", result["systems"])
            print_components(result)
            for name, entry in result["differences"].items():
                print(f"  {name:28s} " + "  ".join(
                    f"{key} {entry[key][0]:+.1f} [{entry[key][1]:+.1f},{entry[key][2]:+.1f}]"
                    for key in ("entity1", "entity3", "type", "joint")))
            payload[dataset] = result
        # Two sources on one target share its windows and its resampling draws; targets do not.
        payload["pooled"] = {}
        for (k, m), parts in sorted(pooled.items()):
            entry = interval(np.mean(list(parts.values()), axis=0))
            entry["pairs"] = [f"{s}-{SHORT[d]}" for s, d in parts]
            payload["pooled"][f"{m}, k={k}"] = entry
            print(f"pooled k={k:<2d} {m:18s} ({len(parts)} pairs) " + "  ".join(
                f"{key} {entry[key][0]:+.1f} [{entry[key][1]:+.1f},{entry[key][2]:+.1f}]"
                for key in ("entity1", "type", "joint")))
        payload["by_application"] = {}
        for (group, k, method), parts in sorted(split.items()):
            entry = interval(np.mean(list(parts.values()), axis=0))
            entry["pairs"] = [f"{s}-{SHORT[d]}" for s, d in parts]
            zero = split[(group, k, "zero-shot")]
            entry["gain"] = interval(np.mean([v - zero[p] for p, v in parts.items()], axis=0))
            payload["by_application"][f"{group}, k={k}, {method}"] = entry
            print(f"{group:20s} k={k:<2d} {method:10s} ({len(parts)} pairs) " + "  ".join(
                f"{key} {entry[key][0]:.1f} (over zero-shot {entry['gain'][key][0]:+.1f} "
                f"[{entry['gain'][key][1]:+.1f},{entry['gain'][key][2]:+.1f}])"
                for key in ("entity1", "joint")))
    out = r4.ROOT / f"eval_{args.part}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[r4] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
