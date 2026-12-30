"""Route 3: normal windows of many days, cards behind the fusion rule, entity-only model.

    python scripts/pipeline/open_world_route3.py data DATASET          # CPU: graphs and manifest
    python scripts/pipeline/open_world_route3.py fresh TAG             # CPU: scores on unused days
    python scripts/pipeline/open_world_route3.py cards-eval SPLIT DATASET   # CPU: prompts per card
    python scripts/pipeline/open_world_route3.py entity SPLIT DATASET  # CPU: entity prompts
    python scripts/pipeline/open_world_route3.py entity-sft GROUP MODE # CPU: entity training rows

Results go to ``results/lib/r3``. The stages ``router``, ``gcv`` and ``scores`` are those of
``open_world_route2.py`` run with ``LIB_OW_ROOT=r3``. aiops2021 and aiops2025 get as many
normal training windows as before, drawn evenly from every extracted day; aiops2022 and
nezha keep their windows, because no further day of theirs is available.

The days in ``FRESH_DAYS`` serve the final test alone. Stages that touch them or D_test
refuse to run before ``results/lib/r3/frozen.json`` holds the choice.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import random
import shutil
import sys
from collections import Counter

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

os.environ.setdefault("LIB_OW_ROOT", "r3")
import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)

OLD = r2.plan.RESULTS / "r2"
NEW = r2.plan.RESULTS / "r3"
MULTI_DAY = ("aiops2021", "aiops2025")
FRESH_DAYS = {"aiops2021": ("2021-03-07", "2021-03-12", "2021-03-24"),
              "aiops2025": ("2025-06-12", "2025-06-17", "2025-06-20", "2025-06-24")}


def require_frozen() -> None:
    if not (r2.ROOT / "frozen.json").exists():
        raise SystemExit(f"[r3] freeze the choice in {r2.ROOT / 'frozen.json'} first")


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def eg_config(dataset):
    from knowledge.eg_lite import eg_config_from_profile
    from knowledge.signals import load_metric_norm_stats
    from library.profile import load_profile

    return dataclasses.replace(
        eg_config_from_profile(load_profile(r2.plan.PROFILE), None, dataset=dataset),
        norm_stats=load_metric_norm_stats(OLD / "data" / dataset / "metric_norm_stats.json"))


def prep_data(dataset: str) -> None:
    """Data directory of one dataset; the normals of D_tr and D_val come from all days."""
    from knowledge.eg_lite import build_eg, sample_id_for, strip_injection_logs

    source, out = OLD / "data" / dataset, NEW / "data" / dataset
    if (out / "eg.jsonl").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metric_norm_stats.json", "library_full.json", "eg_test.jsonl"):
        shutil.copy(source / name, out / name)
    if dataset not in MULTI_DAY:
        shutil.copy(source / "split_manifest.json", out / "split_manifest.json")
        shutil.copy(source / "eg.jsonl", out / "eg.jsonl")
        return
    payload = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    entries = payload["entries"]
    known = {e["sample_id"] for e in entries}
    shipped = {s: [e for e in entries if e["split"] == s and not e["label_has_anomaly"]]
               for s in ("train", "val")}
    template = shipped["train"][0]
    benchmark = {e["sample_id"][:10] for part in shipped.values() for e in part}
    extracted = {p.stem: p for p in (OLD / "crossday" / dataset).glob("????-??-??.jsonl")}
    days = sorted(benchmark | set(extracted))
    assert not set(days) & set(FRESH_DAYS[dataset])
    rng = random.Random(f"r3|{dataset}")
    pools = {}
    for day in days:
        if day in benchmark:            # these passed the consistency filter of the dataset
            pools[day] = {}
            for split, part in shipped.items():
                rows = [e for e in part if e["sample_id"][:10] == day]
                pools[day][split] = rng.sample(rows, len(rows))
        else:                           # the files are in hash order, so a prefix is random
            rows = [r for r in map(strip_injection_logs, read_rows(extracted[day]))
                    if sample_id_for(r) not in known]
            cut = len(rows) * 4 // 5
            pools[day] = {"train": rows[:cut], "val": rows[cut:]}
    chosen, records = [], []
    for split, part in shipped.items():
        # Days short of windows pass their share on to the days that have more.
        quota, open_days = Counter(), list(days)
        while sum(quota.values()) < len(part):
            for day in open_days:
                if sum(quota.values()) < len(part) and quota[day] < len(pools[day][split]):
                    quota[day] += 1
        for day in days:
            for i, row in enumerate(pools[day][split][: quota[day]]):
                if day not in benchmark:
                    records.append(row)
                    row = {**template, "sample_id": sample_id_for(row), "date": day}
                chosen.append({**row, "split": split,
                               "crossfit_fold": i % 2 if split == "train" else -1})
    payload["entries"] = [e for e in entries
                          if e["split"] == "test" or e["label_has_anomaly"]] + chosen
    keep = {e["sample_id"] for e in payload["entries"]}
    with (source / "eg.jsonl").open(encoding="utf-8") as handle:
        lines = [line for line in handle if json.loads(line)["sample_id"] in keep]
    config = eg_config(dataset)
    lines += [json.dumps(build_eg(r, config, split="train").to_dict(), ensure_ascii=False) + "\n"
              for r in records]
    r2.write_rows(out / "extra_records.jsonl", records)
    (out / "split_manifest.json").write_text(json.dumps(payload, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    (out / "eg.jsonl").write_text("".join(lines), encoding="utf-8")
    for split in shipped:
        per_day = Counter(e["sample_id"][:10] for e in chosen if e["split"] == split)
        print(f"[r3] {dataset} {split}: normals per day {dict(sorted(per_day.items()))}")


def write_fresh(tag: str) -> None:
    """Detector rows of the unused days under the models of the current root."""
    from knowledge.eg_lite import build_eg, strip_injection_logs

    require_frozen()
    dataset, missing = tag.split("__")
    out = r2.ROOT / "scores" / "fresh" / f"{tag}.jsonl"
    if out.exists() or dataset not in MULTI_DAY:
        return
    config, train = r2.load_split(dataset, "train")
    fit = [p for p in train if p[1].gt_type not in set(missing.split("+"))]
    target = []
    for day in FRESH_DAYS[dataset]:
        for record in map(strip_injection_logs,
                          read_rows(NEW / "crossday" / dataset / f"{day}.jsonl")):
            target.append((record, build_eg(record, config, split="test")))
    r2.write_rows(out, r2.detector_rows(fit, target, r2.router_dir(tag)))


CARD_OPTIONS = {"train": ("blank", "k3~d0"), "val": ("blank", "k3~d0"),
                "test": ("blank", "k1~d0", "k3~d0", "k3~d1", "k3~d2")}


def card_groups(split: str, dataset: str):
    """``(file key, new types)``: one type at a time, on D_test the held-out set of a fold."""
    if split == "test":
        return [(f.key, f.held_out) for f in r2.FOLDS.values() if f.dataset == dataset]
    return [(kind, (kind,)) for kind in r2.TYPES[dataset]]


def write_card_eval(split: str, dataset: str) -> None:
    """All fault windows with one or two new types behind neutral names and written cards.

    The known types keep their hand-written cards. Cards come from the D_tr examples of
    Route 2 (``cards/cards.json``); ``blank`` says only that the type is none of the others.
    """
    from library.open_world_attrib import build_request, human_knowledge
    from library.open_world_cards import NOVEL, UNKNOWN_GUIDE
    from library.strategy import Library

    if split == "test":
        require_frozen()
    cards = json.loads((OLD / "cards" / "cards.json").read_text(encoding="utf-8"))["cards"]
    written = {}
    for case, fold, kind in r2.card_cases():
        for key, card in cards.items():
            if key.startswith(case + "~k"):
                written[(fold.dataset, kind, key.split("~", 2)[2])] = card
    config, pairs = r2.load_split(dataset, split)
    human = human_knowledge(dataset, Library.load(r2.data_dir(dataset) / "library_full.json"))
    for key, new in card_groups(split, dataset):
        names = {kind: NOVEL if len(new) == 1 else f"{NOVEL}_{'AB'[i]}"
                 for i, kind in enumerate(new)}
        for option in CARD_OPTIONS[split]:
            name = f"{key}.{option.replace('~', '-')}.in.jsonl"
            out = r2.ROOT / "cards" / split / dataset / name
            if out.exists():
                continue
            entries = {}
            for kind in new:
                entry = {"guide": UNKNOWN_GUIDE}
                if option != "blank":
                    if (dataset, kind, option) in written:
                        entry = written[(dataset, kind, option)]
                    else:
                        print(f"[r3] {dataset}/{kind}: no accepted card {option}, blank used")
                entries[kind] = {k: v.replace(NOVEL, names[kind]) for k, v in entry.items()}
            known = {k: v for k, v in human.items() if k not in new}
            r2.write_rows(out, [build_request(
                record, "", config, dataset, graph.sample_id, r2.TYPES[dataset],
                "compact-card-cot", {**known, **entries}, rename=names)
                for record, graph in pairs if graph.gt_is_anomaly])


ENTITY_MODES = ("plain", "hint")
ENTITY_DRAWS = 20
ENTITY_CAP = 160
ENTITY_COPIES = 2


def write_entity(split: str, dataset: str) -> None:
    from library.open_world_attrib import build_entity_request

    if split == "test":
        require_frozen()
    config, pairs = r2.load_split(dataset, split)
    for mode in ENTITY_MODES:
        for suffix, draws in (("", 0), ("-draws", ENTITY_DRAWS)):
            r2.write_rows(r2.ROOT / "entity" / split / dataset / f"{mode}{suffix}.in.jsonl", [
                build_entity_request(r, config, dataset, g.sample_id, mode == "hint",
                                     samples=draws) for r, g in pairs if g.gt_is_anomaly])


def write_entity_sft(group: str, mode: str) -> None:
    """Entity rows from D_tr faults of all datasets, without the types of ``group``."""
    from knowledge.eg_lite import assert_no_test, assert_no_val
    from library.open_world_attrib import (
        build_entity_request, candidate_entities, entity_match, gold_entity,
    )

    missing = set(group.split("+"))
    out = r2.ROOT / "sft" / f"{group}_{mode}"
    if (out / "train.jsonl").exists():
        return
    rng = random.Random(f"entity|{group}")
    rows, counts, unlisted = [], Counter(), 0
    for dataset in r2.TYPES:
        config, pairs = r2.load_split(dataset, "train")
        for kind in (t for t in r2.TYPES[dataset] if t not in missing):
            pool = [p for p in pairs if p[1].gt_type == kind]
            used = rng.sample(pool, min(ENTITY_CAP, len(pool)))
            assert_no_val([g for _, g in used], context="route3 entity sft")
            assert_no_test([g for _, g in used], context="route3 entity sft")
            for record, graph in used:
                gold = gold_entity(record["label"])[0]
                listed = [e for e in candidate_entities(record, dataset) if entity_match(e, gold)]
                if not listed:
                    unlisted += 1
                    continue
                entity = next((e for e in listed if e.lower() == str(gold).lower()), listed[0])
                counts[f"{dataset}/{kind}"] += 1
                for copy in range(ENTITY_COPIES):
                    row = build_entity_request(record, config, dataset, graph.sample_id,
                                               mode == "hint", salt=f"copy{copy}")
                    # The empty reasoning block is what the template emits with thinking off.
                    rows.append({"messages": [
                        {"role": "user", "content": row["user"]},
                        {"role": "assistant", "content":
                         f"<think>\n\n</think>\n\n<entity>{entity}</entity>"}]})
    leaked = [k for k in counts if k.split("/")[1] in missing]
    if leaked:
        raise SystemExit(f"[r3] held-out types in the training rows: {leaked}")
    rng.shuffle(rows)
    r2.write_rows(out / "train.jsonl", rows)
    print(f"[r3] {group} {mode}: {dict(counts)}; gold entity not in the evidence: {unlisted}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("data").add_argument("dataset", choices=sorted(r2.TYPES))
    sub.add_parser("fresh").add_argument("tag")
    for name in ("cards-eval", "entity"):
        stage = sub.add_parser(name)
        stage.add_argument("split", choices=("train", "val", "test"))
        stage.add_argument("dataset", choices=sorted(r2.TYPES))
    sft = sub.add_parser("entity-sft")
    sft.add_argument("group", choices=r2.SFT_GROUPS)
    sft.add_argument("mode", choices=ENTITY_MODES)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "data":
        prep_data(args.dataset)
    elif args.stage == "fresh":
        write_fresh(args.tag)
    elif args.stage == "cards-eval":
        write_card_eval(args.split, args.dataset)
    elif args.stage == "entity":
        write_entity(args.split, args.dataset)
    else:
        write_entity_sft(args.group, args.mode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
