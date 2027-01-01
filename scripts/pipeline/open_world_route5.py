"""Route 5: repair the continued fine-tuning (``cont``) of Route 4.

    python scripts/pipeline/open_world_route5.py prompts DATASET PART      # CPU: held|test
    python scripts/pipeline/open_world_route5.py hints DATASET             # CPU: label-guided chains
    python scripts/pipeline/open_world_route5.py adapt RUN                 # CPU: training rows
    python scripts/pipeline/open_world_route5.py settings RUN              # shell variables of a run
    python scripts/pipeline/open_world_route5.py detect DATASET K SEED PART  # CPU: router scores
    python scripts/pipeline/open_world_route5.py features DATASET PART     # CPU: pool|test
    python scripts/pipeline/open_world_route5.py rank DATASET PART         # CPU: held|test
    python scripts/pipeline/open_world_route5.py types DATASET PART        # CPU: held|test
    python scripts/pipeline/open_world_route5.py audit                     # CPU: leak checks

``RUN`` is ``<source>-<target>-<recipe>-k<k>-s<seed>``. Tickets, start model and hyperparameters
are those of ``cont`` in Route 4. ``cont`` itself reuses the Route 4 adapter; any other recipe
joins one or more changes to its training rows with ``_``:

    bal    every type gets the same number of rows, and so does every component within a type
    ren    half of the rows exchange the component names (library/entity_rename.py)
    star   half of the rows carry an analysis the source model wrote for the known label
    rep    rows of the source system are added, half as many as ticket rows
    nrm    span lines also show the normal self time of the call, in training and at inference

All recipes keep the row count of ``cont``, so apart from ``rep`` the optimizer steps are equal.

``held`` measures choices: fault injections of the ticket pool, at most ``HELD_WINDOWS`` windows
each. A run is scored on the injections outside its own tickets. Injections shared with D_test
are left out. ``test`` is D_test and needs ``results/lib/r5/frozen.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import sys
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_route4_rl as r4  # noqa: E402  (sets the experiment environment)

r2 = r4.r2
ROOT = r2.plan.RESULTS / "r5"
CHANGES = ("bal", "ren", "star", "rep", "nrm")
HELD_WINDOWS = 3
VIEWS = 8                   # renamed copies of a window at inference
HINT_DRAWS = 8
LEAK = re.compile(r"review|confirm|ground truth|known (?:answer|diagnosis|cause)|"
                  r"given (?:answer|diagnosis|label)|as stated|label", re.I)


def gold_names(label):
    from library.xfer_rl_data import gold_names as names

    return names(label)


def require_frozen():
    if not (ROOT / "frozen.json").exists():
        raise SystemExit(f"[r5] freeze the choice in {ROOT / 'frozen.json'} first")


def known_names(dataset, pool):
    """Component names of the fault pool: the inventory of the system."""
    from library.open_world_attrib import candidate_entities

    return sorted({n for record, _ in pool for n in candidate_entities(record, dataset)})


def input_folder(dataset, part, recipe):
    """Prompts of a recipe: ``nrm`` reads those with normal span times."""
    return ROOT / "prompts" / dataset / (part + "_nrm" * ("nrm" in recipe.split("_")))


def span_baseline(dataset):
    """Normal self times of the calls, from the normal windows of D_tr."""
    from library.component_ranker import Baseline

    return Baseline([r for r, g in r2.load_split(dataset, "train")[1] if not g.gt_is_anomaly])


def held_windows(dataset, pool, injection, blocked):
    """At most ``HELD_WINDOWS`` windows of every injection a choice may be measured on."""
    if dataset == r4.DEV:       # its blocked injections are the ones kept for measuring
        usable = {n for n in injection.values()}
    else:
        usable = set(injection.values()) - blocked
    kept, seen = [], Counter()
    for record, graph in random.Random(f"held|{dataset}").sample(pool, len(pool)):
        name = injection[graph.sample_id]
        if name in usable and seen[name] < HELD_WINDOWS:
            seen[name] += 1
            kept.append((record, graph))
    return kept


def write_prompts(dataset, part, normal=False):
    """Plain prompts and renamed views; ``normal`` adds the normal span times to the same text."""
    from library.entity_rename import rename
    from library.xfer_rl_data import build_request, solution_meta

    folder = ROOT / "prompts" / dataset
    inputs = input_folder(dataset, part, "nrm" if normal else "cont")
    done = folder / f"{inputs.name}.done"
    if done.exists():
        return
    if part == "test":
        require_frozen()
    config, pool, test, injection, blocked = r4.tickets(dataset)
    pairs = test if part == "test" else held_windows(dataset, pool, injection, blocked)
    names = {**injection, **r2.injection_ids(test)} if part == "test" else injection
    knowledge, kinds, inventory = r4.guides(dataset), r2.TYPES[dataset], known_names(dataset, pool)
    show = span_baseline(dataset).annotate if normal else str
    plain, views, back, metas = [], [], {}, []
    for record, graph in pairs:
        i = graph.sample_id
        row = build_request(record, config, dataset, i, kinds, knowledge, "cot")
        row = {**row, "user": show(row["user"])}
        plain.append(row)
        metas.append({"id": i, "type": graph.gt_type, "injection": names[i],
                      "meta": solution_meta(record, dataset, kinds, graph.gt_type,
                                            row["user"], "cot")})
        for j in range(VIEWS):
            view = build_request(record, config, dataset, i, kinds, knowledge, "cot", f"v{j}")
            text, _, undo = rename(show(view["user"]), "", f"{i}|v{j}", inventory)
            views.append({**view, "id": f"{i}#{j}", "user": text, "temperature": 1.0})
            back[f"{i}#{j}"] = undo
    r2.write_rows(inputs / "cot.in.jsonl", plain)
    r2.write_rows(inputs / "cot-draws.in.jsonl",
                  [{**row, "n": r4.DRAWS, "temperature": 1.0} for row in plain])
    r2.write_rows(inputs / "views.in.jsonl", views)
    if normal:      # the windows and the renaming are those of the plain prompts
        assert back == json.loads((folder / f"{part}.back.json").read_text())
    else:
        (folder / f"{part}.back.json").write_text(json.dumps(back) + "\n")
        r2.write_rows(folder / f"{part}.rows.jsonl", metas)
    print(f"[r5] {dataset} {inputs.name}: {len(pairs)} windows, "
          f"{len({m['injection'] for m in metas})} injections, "
          f"{dict(sorted(Counter(m['type'] for m in metas).items()))}")
    done.touch()


def write_hints(dataset):
    """Prompts that show the source model the ticket label and ask for the analysis."""
    from library.xfer_rl_data import build_request, draw_tickets, listed_gold

    out = ROOT / "prompts" / dataset / "hints" / "hints.in.jsonl"
    if out.exists():
        return
    config, pool, _, injection, blocked = r4.tickets(dataset)
    wanted = set()
    for k, seed in (*r4.RUN_TICKETS, (0, 0)):
        wanted |= set(draw_tickets(injection, blocked, k, seed, r4.WINDOW_CAP)[0])
    knowledge, kinds, rows = r4.guides(dataset), r2.TYPES[dataset], []
    for record, graph in pool:
        entity = listed_gold(record, dataset)
        if graph.sample_id not in wanted or not entity:
            continue
        row = build_request(record, config, dataset, graph.sample_id, kinds, knowledge, "cot")
        hint = (f"### Result of the incident review\nFault type {graph.gt_type}, root cause "
                f"entity {entity}. Write the analysis that leads from the evidence to this "
                "result. Use only what the evidence shows, and write as if the result were not "
                "known: never mention the review or that an answer was provided.\n\n### Answer\n")
        assert row["user"].count("### Answer\n") == 1
        rows.append({**row, "user": row["user"].replace("### Answer\n", hint),
                     "n": HINT_DRAWS, "temperature": 1.0})
    r2.write_rows(out, rows)
    print(f"[r5] hints {dataset}: {len(rows)} windows")


def parse_run(run):
    found = re.match(r"(\w+)-(\w+)-([a-z_]+)-k(\d+)-s(\d+)$", run)
    if not found:
        raise SystemExit(f"[r5] bad run name {run!r}")
    source, target, recipe, k, seed = found.groups()
    parts = [] if recipe == "cont" else recipe.split("_")
    if source not in r4.SOURCES or target not in r4.NAMES or set(parts) - set(CHANGES):
        raise SystemExit(f"[r5] unknown source, target or recipe in {run!r}")
    if parts != [c for c in CHANGES if c in parts]:
        raise SystemExit(f"[r5] list the changes in the order {CHANGES}")
    return source, r4.NAMES[target], parts, int(k), int(seed)


def settings(run):
    source, dataset, parts, k, seed = parse_run(run)
    return {"SOURCE": source, "TARGET": dataset, "TRAIN": int(bool(parts)), "START": (
        r2.plan.CKPT / f"r4_src{source}" / "MERGED").read_text().strip(), "EPOCHS": 4,
        "LR": 1e-4, "SUFFIX": "_nrm" if "nrm" in parts else ""}


def balanced_slots(chosen, injection, count, rng):
    """``count`` pairs ``(window, use)``: types in turn, then components, then windows.

    Several injections may hit one component, so equal injections would still favour it.
    """
    tree = {}
    for i in chosen:
        kind, component = injection[i].split("|")[:2]
        tree.setdefault(kind, {}).setdefault(component, []).append(i)
    queues = {}
    for kind, groups in sorted(tree.items()):
        names = sorted(groups)
        rng.shuffle(names)
        for name in names:
            rng.shuffle(groups[name])
        queues[kind] = (names, groups)
    used, turn, slots = Counter(), Counter(), []
    while len(slots) < count:
        for kind, (names, groups) in queues.items():
            name = names[turn[kind] % len(names)]
            turn[kind] += 1
            i = groups[name][used[name] % len(groups[name])]
            used[name] += 1
            slots.append(i)
    uses = Counter()
    out = []
    for i in slots[:count]:
        out.append((i, uses[i]))
        uses[i] += 1
    return out


def guided_chains(dataset, source, metas):
    """Label-guided analyses that pass the reward checks and do not betray the label."""
    path = ROOT / "prompts" / dataset / "hints" / f"hints.src{source}.out.jsonl"
    out = {}
    for row in r4.read_rows(path):
        clean = [t for t in row["texts"] if not LEAK.search(t.split("<type>")[0])]
        out[row["id"]] = r4.good_chains(clean, metas[row["id"]], HINT_DRAWS)
    return out


def write_adapt(run):
    from library.entity_rename import rename
    from library.xfer_rl_data import (
        assert_separate, build_request, draw_tickets, listed_gold,
    )

    source, dataset, parts, k, seed = parse_run(run)
    folder = ROOT / "adapt" / run
    if (folder / "info.json").exists():
        return
    config, pool, test, injection, blocked = r4.tickets(dataset)
    chosen, count = draw_tickets(injection, blocked, k, seed, r4.WINDOW_CAP)
    everything = r2.injection_ids(pool + test)
    assert_separate(chosen, [g.sample_id for _, g in test], everything)
    by_id = {g.sample_id: (r, g) for r, g in pool}
    gold = {i: listed_gold(by_id[i][0], dataset) for i in chosen}
    usable = [i for i in chosen if gold[i]]
    knowledge, kinds, inventory = r4.guides(dataset), r2.TYPES[dataset], known_names(dataset, pool)
    metas = {r["id"]: r["meta"] for r in r4.read_rows(
        r4.ROOT / "prompts" / dataset / "pool.rows.jsonl")}
    chains = guided_chains(dataset, source, metas) if "star" in parts else {}
    # The draw depends on the tickets only, so recipes differ by their changes alone.
    rng = random.Random(f"r5|{dataset}|{k}|{seed}")
    slots = balanced_slots(
        usable, injection, 2 * len(usable), rng) if "bal" in parts else [
        (i, use) for i in usable for use in (0, 1)]
    show = span_baseline(dataset).annotate if "nrm" in parts else str
    rows, told, renamed, without = [], Counter(), 0, set()
    for i, use in slots:
        record, graph = by_id[i]
        coins = random.Random(f"r5|{dataset}|{i}|{use}")
        with_chain, new_names = coins.random() < 0.5, coins.random() < 0.5
        reply, mode = r4.chain_text(graph.gt_type, gold[i]), "direct"
        if "star" in parts and with_chain:
            if chains.get(i):
                reply, mode = chains[i][use % len(chains[i])], "cot"
                told["analysis"] += 1
            else:
                without.add(i)
        user = show(build_request(record, config, dataset, i, kinds, knowledge, mode,
                                  f"c{use}" if use else "")["user"])
        if "ren" in parts and new_names:
            user, reply, _ = rename(user, reply, f"{i}|{use}", inventory)
            renamed += 1
        rows.append(r4.message_row(user, reply))
    ticket_rows = len(rows)
    if "rep" in parts:
        rows += random.Random(f"replay|{run}").sample(
            r4.read_rows(r4.ROOT / "sft" / f"src{source}" / "train.jsonl"), ticket_rows // 2)
    random.Random(run).shuffle(rows)
    r2.write_rows(folder / "train.jsonl", rows)
    info = {"run": run, "injections": count, "windows": len(chosen), "rows": len(rows),
            "ticket_rows": ticket_rows, "with_analysis": told["analysis"], "renamed": renamed,
            "windows_without_chain": len(without), "ids": chosen}
    (folder / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[r5] {run}: { {x: v for x, v in info.items() if x != 'ids'} }")


def write_detect(dataset, k, seed, part):
    """Router and novelty scores fitted on D_tr normals and the tickets, as in Route 4.

    ``held`` rows are the measured faults outside the tickets and the D_val normals.
    """
    import tempfile

    from library.xfer_rl_data import assert_separate, draw_tickets

    out = ROOT / "detect" / part / f"{dataset}-k{k}-s{seed}.jsonl"
    if out.exists():
        return
    config, pool, _, injection, blocked = r4.tickets(dataset)
    chosen = set(draw_tickets(injection, blocked, k, seed, r4.WINDOW_CAP)[0])
    tickets = {injection[i] for i in chosen}
    train = r2.load_split(dataset, "train")[1]
    entries = json.loads((r2.data_dir(dataset) / "split_manifest.json").read_text())["entries"]
    entry_of = {e["sample_id"]: e for e in entries}
    in_train = {g.sample_id for _, g in train}
    added = [({**entry_of[g.sample_id], "split": "train", "crossfit_fold": j % 2}, g)
             for j, (_, g) in enumerate(p for p in pool if p[1].sample_id in chosen
                                        and p[1].sample_id not in in_train)]
    fit = [p for p in train if not p[1].gt_is_anomaly] + [
        p for p in pool if p[1].sample_id in chosen]
    wanted = {r["id"] for r in r4.read_rows(ROOT / "prompts" / dataset / "held.rows.jsonl")
              if r["injection"] not in tickets}
    assert_separate(chosen, wanted, injection)
    target = [p for p in pool if p[1].sample_id in wanted] + [
        p for p in r2.load_split(dataset, "val")[1] if not p[1].gt_is_anomaly]
    drop = {g.sample_id for _, g in pool} - chosen
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        r2.fit_router_without(f"{dataset}__", pathlib.Path(work), drop, added)
        rows = r2.detector_rows(fit, target, pathlib.Path(work))
    near = r4.nearest_types([g for _, g in fit if not g.gt_is_anomaly],
                            [g for _, g in fit if g.gt_is_anomaly], [g for _, g in target])
    r2.write_rows(out, [{**row, "near": kind, "origin": part} for row, kind in zip(rows, near)])


def write_features(dataset, part):
    """Candidate features of every pool fault (``pool``) or D_test fault (``test``)."""
    from library.component_ranker import features

    out = ROOT / "ranker" / f"{dataset}.{part}.jsonl"
    if out.exists():
        return
    if part == "test":
        require_frozen()
    config, pool, test, injection, _ = r4.tickets(dataset)
    baseline = span_baseline(dataset)
    names = injection if part == "pool" else r2.injection_ids(test)
    r2.write_rows(out, [
        {"id": g.sample_id, "type": g.gt_type, "injection": names[g.sample_id],
         "gold": gold_names(r["label"]), "rows": features(r, config, dataset, baseline)}
        for r, g in (pool if part == "pool" else test)])


RIDGE, SURE = 30.0, 0.85


def write_rank(dataset, part):
    """Component probabilities of the name-free ranker, one file per ticket draw.

    The ranker sees the tickets only. Types, then components count equally. In training the
    ticket type gets the odds ``SURE``; at inference the router of the same tickets gives them.
    """
    import numpy as np

    from library.component_ranker import fit, log_softmax, matrix
    from library.open_world_attrib import entity_match
    from library.xfer_rl_data import draw_tickets

    pool = {r["id"]: r for r in r4.read_rows(ROOT / "ranker" / f"{dataset}.pool.jsonl")}
    rows = pool if part == "held" else {
        r["id"]: r for r in r4.read_rows(ROOT / "ranker" / f"{dataset}.test.jsonl")}
    kinds = r2.TYPES[dataset]
    _, _, _, injection, blocked = r4.tickets(dataset)
    for k, seed in (*r4.RUN_TICKETS, (0, 0)):
        scores = router_rows(dataset, k, seed, part)
        out = ROOT / "ranker" / part / f"{dataset}-k{k}-s{seed}.json"
        if out.exists() or scores is None:
            continue
        chosen, _ = draw_tickets(injection, blocked, k, seed, r4.WINDOW_CAP)
        size = Counter((pool[i]["type"], pool[i]["injection"]) for i in chosen)
        per_type = Counter(kind for kind, _ in size)
        train = []
        for i in chosen:
            row = pool[i]
            odds = {t: SURE if t == row["type"] else (1 - SURE) / (len(kinds) - 1) for t in kinds}
            truth = np.array([any(entity_match(n, g) for g in row["gold"]) for n in row["rows"]])
            train.append((matrix(row["rows"], odds), truth, 1 / (
                per_type[row["type"]] * size[(row["type"], row["injection"])])))
        beta = fit(train, RIDGE)
        result = {}
        for i, posterior in scores.items():
            chance = np.exp(log_softmax(matrix(rows[i]["rows"], posterior) @ beta))
            result[i] = {n: round(float(p), 4) for n, p in zip(rows[i]["rows"], chance)}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result) + "\n")
        print(f"[r5] ranker {dataset} {part} k={k} s={seed}: {len(result)} windows")


def write_types(dataset, part):
    """Type odds of the name-free classifier, one file per ticket draw."""
    import numpy as np

    from library.type_head import fit, ticket_weights, vector
    from library.xfer_rl_data import draw_tickets

    pool = {r["id"]: r for r in r4.read_rows(ROOT / "ranker" / f"{dataset}.pool.jsonl")}
    rows = pool if part == "held" else {
        r["id"]: r for r in r4.read_rows(ROOT / "ranker" / f"{dataset}.test.jsonl")}
    _, _, _, injection, blocked = r4.tickets(dataset)
    for k, seed in (*r4.RUN_TICKETS, (0, 0)):
        scores = router_rows(dataset, k, seed, part)
        out = ROOT / "types" / part / f"{dataset}-k{k}-s{seed}.json"
        if out.exists() or scores is None:
            continue
        chosen = [pool[i] for i in draw_tickets(injection, blocked, k, seed, r4.WINDOW_CAP)[0]]
        kinds = [r["type"] for r in chosen]
        predict = fit(np.array([vector(r["rows"]) for r in chosen]), kinds,
                      ticket_weights(kinds, [r["injection"] for r in chosen]), RIDGE)
        odds = predict(np.array([vector(rows[i]["rows"]) for i in scores]))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({i: {t: round(p, 4) for t, p in row.items()}
                                   for i, row in zip(scores, odds)}) + "\n")
        print(f"[r5] types {dataset} {part} k={k} s={seed}: {len(odds)} windows")


def router_rows(dataset, k, seed, part):
    """``{fault window: odds of the fault types}`` of the router of one ticket draw."""
    from library.open_world_gate import STRATEGY_TO_FAMILY

    base = ROOT if part == "held" else r4.ROOT
    path = base / "detect" / part / f"{dataset}-k{k}-s{seed}.jsonl"
    if not path.exists():
        return None
    out = {}
    for row in r4.read_rows(path):
        if row["type"] != "NORMAL" and row["origin"] == part:
            p = {STRATEGY_TO_FAMILY[s]: v for s, v in row["p"].items() if s != "H_NORM"}
            total = sum(p.values()) or 1.0
            out[row["id"]] = {t: v / total for t, v in p.items()}
    return out


def audit():
    """Dates and router text in prompts, tickets shared with D_test, label hints in answers."""
    failures, cache = [], {}
    for path in sorted(ROOT.glob("prompts/*/**/*.in.jsonl")) + sorted(
            ROOT.glob("adapt/*/train.jsonl")):
        bad = Counter()
        for row in r4.read_rows(path):
            text = row.get("user") or row["messages"][0]["content"]
            bad["dates"] += bool(re.search(r"\b20\d\d-\d\d-\d\d", text))
            bad["router"] += bool(re.search(
                r"(?<![a-z])router(?![a-z])|posterior|probabilit", text, re.I))
            if path.name == "train.jsonl":
                bad["hint"] += "incident review" in text
        failures += [f"{path}: {n} rows with {what}" for what, n in bad.items() if n]
    for path in sorted(ROOT.glob("adapt/*/info.json")):
        info = json.loads(path.read_text())
        _, dataset, _, _, _ = parse_run(info["run"])
        if dataset not in cache:
            _, pool, test, _, blocked = r4.tickets(dataset)
            names = r2.injection_ids(pool + test)
            cache[dataset] = names, {names[g.sample_id] for _, g in test}
        names, tested = cache[dataset]
        if {names[i] for i in info["ids"]} & tested:
            failures.append(f"{info['run']}: injections shared with D_test")
    print(f"[r5] audit failures: {failures or 'none'}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("prompts", "hints", "detect"):
        stage = sub.add_parser(name)
        stage.add_argument("dataset", choices=sorted(r2.TYPES))
        if name == "detect":
            stage.add_argument("k", type=int)
            stage.add_argument("seed", type=int)
            stage.add_argument("part", choices=("held",))
        if name == "prompts":
            stage.add_argument("part", choices=("held", "test"))
            stage.add_argument("--normal", action="store_true", help="inputs of the nrm recipe")
    for name in ("rank", "types"):
        stage = sub.add_parser(name)
        stage.add_argument("dataset", choices=sorted(r2.TYPES))
        stage.add_argument("part", choices=("held", "test"))
    stage = sub.add_parser("features")
    stage.add_argument("dataset", choices=sorted(r2.TYPES))
    stage.add_argument("part", choices=("pool", "test"))
    for name in ("adapt", "settings"):
        sub.add_parser(name).add_argument("run")
    sub.add_parser("audit")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "prompts":
        write_prompts(args.dataset, args.part, args.normal)
    elif args.stage == "hints":
        write_hints(args.dataset)
    elif args.stage == "rank":
        write_rank(args.dataset, args.part)
    elif args.stage == "types":
        write_types(args.dataset, args.part)
    elif args.stage == "features":
        write_features(args.dataset, args.part)
    elif args.stage == "adapt":
        write_adapt(args.run)
    elif args.stage == "settings":
        print("\n".join(f"{k}={v}" for k, v in settings(args.run).items()))
    elif args.stage == "detect":
        write_detect(args.dataset, args.k, args.seed, args.part)
    else:
        return audit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
