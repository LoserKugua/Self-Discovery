"""Route 4: few-shot adaptation of a source-trained diagnosis model to another system.

    python scripts/pipeline/open_world_route4_rl.py data DATASET         # CPU: multi-day norm stats
    python scripts/pipeline/open_world_route4_rl.py prompts DATASET PART # CPU: PART pool|dev|test
    python scripts/pipeline/open_world_route4_rl.py source DATASET       # CPU: source training rows
    python scripts/pipeline/open_world_route4_rl.py adapt RUN            # CPU: rows of one adaptation
    python scripts/pipeline/open_world_route4_rl.py settings RUN         # shell variables of a run
    python scripts/pipeline/open_world_route4_rl.py detect DATASET K SEED PART  # CPU: dev|test
    python scripts/pipeline/open_world_route4_rl.py stats                # CPU: reward spread per source
    python scripts/pipeline/open_world_route4_rl.py audit                # CPU: leak checks

``RUN`` is ``<source>-<target>-<method>-k<k>-s<seed>[-<variant>]``, for example
``25-22-grpo-k3-s0``; ``k0`` takes every injection. Methods: ``scratch`` (labels, untrained
base), ``cont`` (labels, source model), ``rft`` (own correct chains, sampled offline with the
budget of GRPO), ``grpo``, ``dpo`` (own correct against own wrong chains), ``both`` (GRPO on
top of the finished ``cont`` adapter of the same tickets), ``mix`` (labels and correct chains).

aiops2022 is the only target used for choices, and only its D_tr and D_val: ``DEV_POOL``
injections per type feed the adaptation, the others measure it. Every other target takes its
tickets from D_tr and D_val and is measured on D_test, once ``results/lib/r4/frozen.json``
exists. Injections of a target that continue into D_test never become tickets.

Results go to ``results/lib/r4``; a stage skips outputs that exist.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import random
import re
import shutil
import sys
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

os.environ.setdefault("LIB_OW_ROOT", "r4")
import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)

OLD = r2.plan.RESULTS / "r3"
ROOT = r2.plan.RESULTS / "r4"
MULTI_DAY = ("aiops2021", "aiops2025")
NAMES = {"21": "aiops2021", "22": "aiops2022", "25": "aiops2025", "nz": "nezha"}
SOURCES = ("25", "22")
DEV = "aiops2022"
DEV_POOL = 8                # injections per type the dev adaptations may draw from
WINDOW_CAP = 8              # windows per injection used for training
DEV_WINDOWS = 4             # windows per injection used for measuring on the dev target
DRAWS = 10                  # draws that rank the components behind the greedy answer
BASE_DRAWS = 12             # samples per source window of the untrained model
POOL_DRAWS = 32             # offline samples per ticket window of the source model
FULL_DRAWS = 16             # the same for windows that only the full budget uses
POOL_PARTS = 4
GROUP, PROMPTS = 8, 4       # GRPO: completions per prompt, prompts per step
RUN_TICKETS = ((1, 0), (3, 0), (3, 1), (3, 2), (5, 0), (5, 1), (5, 2), (10, 0))   # (k, seed)
STEPS = {1: 30, 3: 60, 5: 100, 10: 150, 0: 300}
SFT_EPOCHS = {"scratch": 4, "cont": 4, "rft": 2, "dpo": 2, "mix": 4}
CHAINS = 4                  # chains kept per window for rft and dpo
# Beyond the five rivals: ``both`` runs GRPO on top of the ``cont`` model of the same tickets,
# ``mix`` trains on the bare labels and the good chains together.
METHODS = ("scratch", "cont", "rft", "grpo", "dpo", "both", "mix")
RL = ("grpo", "both")
VARIANTS = {
    "": {},
    "e2": {"epochs": 2}, "e4": {"epochs": 4}, "e8": {"epochs": 8}, "e16": {"epochs": 16},
    "lr3": {"lr": 3e-5}, "lr5": {"lr": 5e-5}, "lr10": {"lr": 1e-4},
    "nocaller": {"caller": 0.0}, "beta0": {"beta": 0.0}, "x2": {"step_factor": 2},
    "lr5x2": {"lr": 5e-5, "step_factor": 2}, "lr5b0": {"lr": 5e-5, "beta": 0.0},
    "lr5nc": {"lr": 5e-5, "caller": 0.0},
    "lr20": {"lr": 2e-4}, "lr10b0": {"lr": 1e-4, "beta": 0.0},
    "lr10nc": {"lr": 1e-4, "caller": 0.0},
    "ent": {"lr": 1e-4, "mode": "cot-entity"},
}


def read_rows(path):
    with pathlib.Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def require_frozen():
    if not (ROOT / "frozen.json").exists():
        raise SystemExit(f"[r4] freeze the choice in {ROOT / 'frozen.json'} first")


def prep_data(dataset):
    """Route 3 data; the metric scale is refitted on the normal windows of all days."""
    from knowledge.eg_lite import (
        _default_evidence_path, build_eg, eg_config_from_profile, load_records, sample_id_for,
    )
    from knowledge.signals import (
        fit_metric_norm_stats, load_metric_norm_stats, norm_stats_payload,
    )
    from library.profile import load_profile
    from library.split import SplitManifest

    source, out = OLD / "data" / dataset, ROOT / "data" / dataset
    if (out / "done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        shutil.copy(path, out / path.name)
    if dataset in MULTI_DAY:
        manifest = SplitManifest.load(out / "split_manifest.json")
        records = {"train": list(load_records(_default_evidence_path(dataset, "train"), "train"))
                   + read_rows(out / "extra_records.jsonl"),
                   "test": list(load_records(_default_evidence_path(dataset, "test"), "test"))}
        stats = fit_metric_norm_stats(records["train"], manifest, dataset=dataset)
        path = out / "metric_norm_stats.json"
        path.write_text(json.dumps(norm_stats_payload(stats, manifest), indent=1) + "\n")
        config = dataclasses.replace(
            eg_config_from_profile(load_profile(r2.plan.PROFILE), None, dataset=dataset),
            norm_stats=load_metric_norm_stats(path))
        for part, name in (("train", "eg.jsonl"), ("test", "eg_test.jsonl")):
            wanted = {row["sample_id"] for row in read_rows(source / name)}
            graphs = {}
            for record in records[part]:
                if sample_id_for(record) in wanted:
                    graph = build_eg(record, config, split=part)
                    graphs[graph.sample_id] = graph.to_dict()
            assert set(graphs) == wanted, (dataset, name, len(wanted), len(graphs))
            r2.write_rows(out / name, [graphs[i] for i in sorted(graphs)])
    (out / "done").touch()


def guides(dataset):
    """Hand-written type definitions; strategy cards are left out as a new system has none."""
    from library.prompts import assemble_guidance

    return {kind: {"guide": assemble_guidance(dataset=dataset, allowed_types=(kind,))
                   .split(f"- {kind}: ", 1)[1].strip()} for kind in r2.TYPES[dataset]}


def tickets(dataset):
    """``(config, pool pairs, test pairs, injection ids, injections that may not be used)``"""
    from library.xfer_rl_data import order_injections

    pairs = {}
    for split in ("train", "val", "test"):
        config, rows = r2.load_split(dataset, split)
        pairs[split] = [(r, g) for r, g in rows if g.gt_is_anomaly]
    pool = pairs["train"] + pairs["val"]
    injection = r2.injection_ids(pool + pairs["test"])
    test_side = {injection[g.sample_id] for _, g in pairs["test"]}
    ours = {g.sample_id: injection[g.sample_id] for _, g in pool}
    blocked = set(ours.values()) & test_side
    if dataset == DEV:
        for names in order_injections(ours, blocked, 77).values():
            blocked |= set(names[DEV_POOL:])
    return config, pool, pairs["test"], ours, blocked


def write_prompts(dataset, part):
    from library.xfer_rl_data import build_request, draw_tickets, solution_meta

    folder = ROOT / "prompts" / dataset
    if (folder / f"{part}.done").exists():
        return
    if part == "test":
        require_frozen()
    config, pool, test, injection, blocked = tickets(dataset)
    knowledge, kinds = guides(dataset), r2.TYPES[dataset]
    if part == "pool":
        pairs, modes = pool, ("cot",)
    elif part == "test":
        pairs, modes = test, ("cot", "direct", "cot-entity")
    else:
        if dataset != DEV:
            raise SystemExit(f"[r4] the dev part exists for {DEV} only")
        kept, seen = [], Counter()
        order = random.Random("dev").sample(pool, len(pool))
        for record, graph in order:
            name = injection[graph.sample_id]
            if name in blocked and seen[name] < DEV_WINDOWS:
                seen[name] += 1
                kept.append((record, graph))
        pairs, modes = kept, ("cot", "direct", "cot-entity")
    folder.mkdir(parents=True, exist_ok=True)
    everything = {**injection, **r2.injection_ids(test)}
    metas = {}
    for mode in modes:
        rows = [build_request(r, config, dataset, g.sample_id, kinds, knowledge, mode)
                for r, g in pairs]
        for row, (record, graph) in zip(rows, pairs):
            metas.setdefault(graph.sample_id, {
                "id": graph.sample_id, "type": graph.gt_type,
                "injection": everything[graph.sample_id],
                "meta": solution_meta(record, dataset, kinds, graph.gt_type, row["user"], mode)})
        if part == "pool":
            few, full = set(), set(draw_tickets(injection, blocked, 0, 0, WINDOW_CAP)[0])
            for k, seed in RUN_TICKETS:
                few |= set(draw_tickets(injection, blocked, k, seed, WINDOW_CAP)[0])
            named = {"base": [{**row, "n": BASE_DRAWS} for row in rows],
                     "tickets": [{**row, "n": POOL_DRAWS if row["id"] in few else FULL_DRAWS}
                                 for row in rows if row["id"] in few | full]}
            for name, part_rows in named.items():   # parts are sampled by separate jobs
                if name == "base" and dataset not in [NAMES[x] for x in SOURCES]:
                    continue
                for i in range(POOL_PARTS):
                    r2.write_rows(folder / "pool" / f"{name}-{i}.in.jsonl",
                                  [{**row, "temperature": 1.0} for row in part_rows[i::POOL_PARTS]])
            continue
        r2.write_rows(folder / part / f"{mode}.in.jsonl", rows)
        r2.write_rows(folder / part / f"{mode}-draws.in.jsonl",
                      [{**row, "n": DRAWS, "temperature": 1.0} for row in rows])
    r2.write_rows(folder / f"{part}.rows.jsonl", list(metas.values()))
    print(f"[r4] {dataset} {part}: {len(pairs)} windows, "
          f"{len({m['injection'] for m in metas.values()})} injections")
    (folder / f"{part}.done").touch()


def chain_text(kind, entity, analysis=""):
    head = f"{analysis}\n" if analysis else ""
    return f"<think>\n\n</think>\n\n{head}<type>{kind}</type>\n<entity>{entity}</entity>"


def good_chains(texts, meta, limit):
    """Distinct correct answers in sampling order, rewritten to the exact answer format."""
    from library.xfer_rl_reward import is_good_chain, read_answer

    out = {}
    for text in texts:
        if is_good_chain(text, meta):
            answer = read_answer(text, meta)
            out.setdefault(answer["analysis"], chain_text(
                answer["type"], answer["entity"], answer["analysis"]))
        if len(out) == limit:
            break
    return list(out.values())


def message_row(user, reply):
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": reply}]}


def pool_samples(dataset, tag):
    """Sampled answers of one model: ``base`` for source rows, else for ticket windows."""
    name = "base" if tag == "base" else "tickets"
    paths = [ROOT / "prompts" / dataset / "pool" / f"{name}-{i}.{tag}.out.jsonl"
             for i in range(POOL_PARTS)]
    if name == "base" and not paths[0].exists():
        paths = sorted(paths[0].parent.glob("samples-*.base.out.jsonl"))
    return [row for path in paths for row in read_rows(path)]


def write_source(dataset):
    """Source rows: two sampled correct chains and one direct answer per D_tr fault window."""
    from knowledge.eg_lite import assert_no_test, assert_no_val
    from library.xfer_rl_data import build_request, listed_gold

    key = next(k for k, v in NAMES.items() if v == dataset)
    out = ROOT / "sft" / f"src{key}" / "train.jsonl"
    if out.exists():
        return
    folder = ROOT / "prompts" / dataset
    samples = {r["id"]: r["texts"] for r in pool_samples(dataset, "base")}
    metas = {r["id"]: r["meta"] for r in read_rows(folder / "pool.rows.jsonl")}
    config, pairs = r2.load_split(dataset, "train")
    pairs = [(r, g) for r, g in pairs if g.gt_is_anomaly]
    assert_no_val([g for _, g in pairs], context="route4 source")
    assert_no_test([g for _, g in pairs], context="route4 source")
    knowledge, kinds = guides(dataset), r2.TYPES[dataset]
    rows, count = [], Counter()
    for record, graph in pairs:
        i, kind = graph.sample_id, graph.gt_type

        def prompt(mode, salt):
            return build_request(record, config, dataset, i, kinds, knowledge, mode, salt)["user"]

        chains = good_chains(samples[i], metas[i], 2)
        count[f"{kind} windows"] += 1
        count[f"{kind} with a chain"] += bool(chains)
        rows += [message_row(prompt("cot", f"c{j}" if j else ""), chain)
                 for j, chain in enumerate(chains)]
        entity = listed_gold(record, dataset)
        if entity:
            rows.append(message_row(prompt("direct", ""), chain_text(kind, entity)))
    random.Random(f"source|{dataset}").shuffle(rows)
    r2.write_rows(out, rows)
    print(f"[r4] source {dataset}: {len(rows)} rows; {dict(sorted(count.items()))}")


def parse_run(run):
    found = re.match(r"(\w+)-(\w+)-(\w+)-k(\d+)-s(\d+)(?:-(\w+))?$", run)
    if not found:
        raise SystemExit(f"[r4] bad run name {run!r}")
    source, target, method, k, seed, variant = found.groups()
    if method not in METHODS or source not in SOURCES or target not in NAMES:
        raise SystemExit(f"[r4] unknown method, source or target in {run!r}")
    if NAMES[source] == NAMES[target]:
        raise SystemExit("[r4] source and target are the same dataset")
    return source, NAMES[target], method, int(k), int(seed), variant or ""


def settings(run):
    source, dataset, method, k, seed, variant = parse_run(run)
    change = VARIANTS[variant]
    # ``both`` starts from the source model too; run.slurm merges the ``cont`` adapter first.
    start = "LLMs/Qwen3.5-9B" if method == "scratch" else \
        (r2.plan.CKPT / f"r4_src{source}" / "MERGED").read_text().strip()
    return {"METHOD": method, "TARGET": dataset, "START": start,
            "EPOCHS": change.get("epochs", SFT_EPOCHS.get(method, 0)),
            "STEPS": STEPS[k] * change.get("step_factor", 1),
            "LR": change.get("lr", 1e-5 if method in RL else 1e-4),
            "BETA_KL": change.get("beta", 0.02), "CALLER": change.get("caller", 0.2),
            "PART": "dev" if dataset == DEV else "test"}


def write_adapt(run):
    """Training rows of one adaptation, all from the same tickets for the same k and seed."""
    from library.xfer_rl_data import (
        assert_separate, build_request, draw_tickets, listed_gold,
    )
    from library.xfer_rl_reward import grade

    source, dataset, method, k, seed, variant = parse_run(run)
    folder = ROOT / "adapt" / run
    if (folder / "info.json").exists():
        return
    if dataset != DEV:
        require_frozen()
    config, pool, test, injection, blocked = tickets(dataset)
    chosen, count = draw_tickets(injection, blocked, k, seed, WINDOW_CAP)
    measured = {g.sample_id: r2.injection_ids(pool + test)[g.sample_id] for _, g in test} \
        if dataset != DEV else {i: n for i, n in injection.items() if n in blocked}
    assert_separate(chosen, measured, {**injection, **measured})
    by_id = {g.sample_id: (r, g) for r, g in pool}
    knowledge, kinds = guides(dataset), r2.TYPES[dataset]
    metas = {r["id"]: r["meta"] for r in read_rows(
        ROOT / "prompts" / dataset / "pool.rows.jsonl")}
    mode = VARIANTS[variant].get("mode", "direct" if method in ("scratch", "cont") else "cot")
    samples = {}
    draws = min(POOL_DRAWS, -(-settings(run)["STEPS"] * PROMPTS * GROUP // len(chosen)))
    if method in ("rft", "dpo", "mix"):
        samples = {r["id"]: r["texts"][:draws] for r in pool_samples(
            dataset, f"src{source}")}
    rows, unused = [], 0
    for i in chosen:
        record, graph = by_id[i]

        def prompt(salt, mode=mode):
            return build_request(record, config, dataset, i, kinds, knowledge, mode, salt)["user"]

        if method in ("scratch", "cont", "mix"):
            entity = listed_gold(record, dataset)
            unused += not entity
            rows += [message_row(prompt(salt, "direct"), chain_text(graph.gt_type, entity))
                     for salt in ("", "c1")] if entity else []
        if method in ("scratch", "cont"):
            continue
        if method in RL:
            meta = json.dumps({**metas[i], "entity_only": mode == "cot-entity"})
            rows += [{"messages": [{"role": "user", "content": prompt(salt)}], "solution": meta}
                     for salt in ("", "c1")]
        else:
            chains = good_chains(samples[i], metas[i], CHAINS)
            if method != "dpo":
                unused += not chains and method == "rft"
                rows += [message_row(prompt(f"c{j}" if j else ""), chain)
                         for j, chain in enumerate(chains)]
                continue
            wrong = sorted({t for t in samples[i] if grade(t, metas[i])["entity"] <= 0},
                           key=lambda t: sum(grade(t, metas[i]).values()))
            unused += not (chains and wrong)
            rows += [{**message_row(prompt(f"c{j}" if j else ""), good),
                      "rejected_response": "<think>\n\n</think>\n\n" + bad.strip()}
                     for j, (good, bad) in enumerate(zip(chains, wrong))]
    if not rows:
        raise SystemExit(f"[r4] {run}: no training rows")
    random.Random(run).shuffle(rows)
    r2.write_rows(folder / "train.jsonl", rows)
    info = {"run": run, "windows": len(chosen), "injections": count, "rows": len(rows),
            "windows_without_rows": unused, "draws_per_window": draws if samples else 0,
            "ids": chosen}
    (folder / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[r4] {run}: {len(rows)} rows, {len(chosen)} windows, {count}, unused {unused}")


def nearest_types(normal, shots, target):
    """Type of the closest ticket window for every target graph, on the normal scale."""
    import numpy as np

    from library.novelty_gate import feature_matrix, feature_names

    columns = feature_names(normal + shots)
    base = feature_matrix(normal + shots, columns)
    spread = np.percentile(base, 95, axis=0) - np.percentile(base, 5, axis=0)
    scale = np.where(spread > 1e-6, spread, 1.0)
    center = np.median(base[:len(normal)], axis=0)
    a, b = (np.clip((feature_matrix(x, columns) - center) / scale, -5.0, 5.0)
            for x in (target, shots))
    return [shots[int(np.linalg.norm(b - row, axis=1).argmin())].gt_type for row in a]


def write_detect(dataset, k, seed, part):
    """Detector of a new system: normal windows of D_tr and the tickets, no other fault.

    ``dev`` rows are the held-out dev faults and the D_val normals. ``test`` rows are D_test
    and, where further days exist, the days of ``FRESH_DAYS`` in Route 3.
    """
    import tempfile

    from knowledge.eg_lite import build_eg, strip_injection_logs
    from library.xfer_rl_data import assert_separate, draw_tickets

    out = ROOT / "detect" / part / f"{dataset}-k{k}-s{seed}.jsonl"
    if out.exists():
        return
    if part == "test":
        require_frozen()
    config, pool, test, injection, blocked = tickets(dataset)
    chosen = set(draw_tickets(injection, blocked, k, seed, WINDOW_CAP)[0])
    train = r2.load_split(dataset, "train")[1]
    entries = json.loads((r2.data_dir(dataset) / "split_manifest.json").read_text())["entries"]
    entry_of = {e["sample_id"]: e for e in entries}
    in_train = {g.sample_id for _, g in train}
    added = [({**entry_of[g.sample_id], "split": "train", "crossfit_fold": j % 2}, g)
             for j, (_, g) in enumerate(p for p in pool if p[1].sample_id in chosen
                                        and p[1].sample_id not in in_train)]
    fit = [p for p in train if not p[1].gt_is_anomaly] + [
        p for p in pool if p[1].sample_id in chosen]
    if part == "dev":
        wanted = {r["id"] for r in read_rows(ROOT / "prompts" / dataset / "dev.rows.jsonl")}
        target = [p for p in pool if p[1].sample_id in wanted] + [
            p for p in r2.load_split(dataset, "val")[1] if not p[1].gt_is_anomaly]
        assert_separate(chosen, wanted, injection)
    else:
        target = r2.load_split(dataset, "test")[1]
    origin = [part] * len(target)
    if part == "test" and dataset in MULTI_DAY:
        for path in sorted((OLD / "crossday" / dataset).glob("*.jsonl")):
            fresh = [(r, build_eg(r, config, split="test"))
                     for r in map(strip_injection_logs, read_rows(path))]
            target += fresh
            origin += ["fresh"] * len(fresh)
    drop = {g.sample_id for _, g in pool} - chosen
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        r2.fit_router_without(f"{dataset}__", pathlib.Path(work), drop, added)
        rows = r2.detector_rows(fit, target, pathlib.Path(work))
    near = nearest_types([g for _, g in fit if not g.gt_is_anomaly],
                         [g for _, g in fit if g.gt_is_anomaly], [g for _, g in target])
    r2.write_rows(out, [{**row, "near": kind, "origin": where}
                        for row, kind, where in zip(rows, near, origin)])


def print_stats():
    """How often sampled groups of 8 disagree, i.e. how much GRPO can learn from."""
    from library.xfer_rl_reward import grade

    report = {}
    for path in sorted((ROOT / "prompts").glob("*/pool/*-0.*.out.jsonl")):
        dataset, tag = path.parent.parent.name, path.name.split(".")[1]
        rows = {r["id"]: r for r in read_rows(path.parent.parent / "pool.rows.jsonl")}
        spread, totals, hits, broken, cut, good = [], Counter(), [], [], [], []
        for row in pool_samples(dataset, tag):
            marks = [grade(t, rows[row["id"]]["meta"]) for t in row["texts"]]
            group = marks[:GROUP]
            spread.append(len({round(sum(m.values()), 3) for m in group}) > 1)
            right = [m["entity"] == 1.0 for m in group]
            totals["entity all" if all(right) else "entity mixed" if any(right)
                   else "entity none"] += 1
            hits += [m["entity"] == 1.0 for m in marks]
            broken += [m["fmt"] < 0 for m in marks]
            cut += [f == "length" for f in row["finish"]]
            good.append(any(m["entity"] == 1 and m["type"] > 0 and m["faith"] > 0 for m in marks))

        def mean(values):
            return round(100 * sum(values) / max(len(values), 1), 1)

        report[f"{dataset} by {tag}"] = {
            "windows": len(spread), "groups with reward spread": mean(spread),
            **{k: round(100 * v / len(spread), 1) for k, v in sorted(totals.items())},
            "entity right": mean(hits), "bad format": mean(broken), "cut off": mean(cut),
            "windows with a good chain": mean(good)}
    print(json.dumps(report, indent=1))
    (ROOT / "reward_spread.json").write_text(json.dumps(report, indent=1) + "\n")


def audit():
    """Dates, router fields, normal windows, foreign reasoning, shared injections."""
    failures = []
    for path in sorted(ROOT.glob("prompts/*/**/*.in.jsonl")) + sorted(
            ROOT.glob("adapt/*/train.jsonl")) + sorted(ROOT.glob("sft/*/train.jsonl")):
        dated = routed = 0
        for row in read_rows(path):
            text = row.get("user") or row["messages"][0]["content"]
            dated += bool(re.search(r"\b20\d\d-\d\d-\d\d", text))
            routed += bool(re.search(r"(?<![a-z])router(?![a-z])|posterior|probabilit", text, re.I))
        if dated or routed:
            failures.append(f"{path}: {dated} dated prompts, {routed} with router text")
    blocked_by = {}
    for path in sorted(ROOT.glob("adapt/*/info.json")):
        info = json.loads(path.read_text())
        _, dataset, method, _, _, _ = parse_run(info["run"])
        if dataset not in blocked_by:
            _, pool, _, injection, blocked = tickets(dataset)
            blocked_by[dataset] = (injection, blocked, {g.sample_id for _, g in pool})
        injection, blocked, faults = blocked_by[dataset]
        if not set(info["ids"]) <= faults:
            failures.append(f"{info['run']}: windows outside the fault pool")
        if {injection[i] for i in info["ids"]} & blocked:
            failures.append(f"{info['run']}: blocked injections used")
        if method in ("scratch", "cont"):
            bare = re.compile(r"<think>\n\n</think>\n\n<type>[^<]+</type>\n<entity>[^<]+</entity>$")
            if not all(bare.match(r["messages"][1]["content"])
                       for r in read_rows(path.with_name("train.jsonl"))):
                failures.append(f"{info['run']}: more than labels in the rows")
    print(f"[r4] audit failures: {failures or 'none'}")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("data", "prompts", "source"):
        stage = sub.add_parser(name)
        stage.add_argument("dataset", choices=sorted(r2.TYPES))
        if name == "prompts":
            stage.add_argument("part", choices=("pool", "dev", "test"))
    for name in ("adapt", "settings"):
        sub.add_parser(name).add_argument("run")
    detect = sub.add_parser("detect")
    detect.add_argument("dataset", choices=sorted(r2.TYPES))
    detect.add_argument("k", type=int)
    detect.add_argument("seed", type=int)
    detect.add_argument("part", choices=("dev", "test"))
    sub.add_parser("stats")
    sub.add_parser("audit")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "data":
        prep_data(args.dataset)
    elif args.stage == "prompts":
        write_prompts(args.dataset, args.part)
    elif args.stage == "source":
        write_source(args.dataset)
    elif args.stage == "adapt":
        write_adapt(args.run)
    elif args.stage == "settings":
        print("\n".join(f"{k}={v}" for k, v in settings(args.run).items()))
    elif args.stage == "detect":
        write_detect(args.dataset, args.k, args.seed, args.part)
    elif args.stage == "stats":
        print_stats()
    else:
        return audit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
