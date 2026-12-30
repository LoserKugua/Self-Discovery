"""Route 2: Clean-LOFO benchmark, pseudo-LOFO routers and the slow-path experiments.

    python scripts/pipeline/open_world_route2.py data DATASET     # CPU: evidence graphs, norm stats
    python scripts/pipeline/open_world_route2.py routers          # list the router fits
    python scripts/pipeline/open_world_route2.py router TAG [...] # CPU: fit routers without held-out types
    python scripts/pipeline/open_world_route2.py audit            # CPU: injector residue, overlap, isolation
    python scripts/pipeline/open_world_route2.py arms SPLIT DATASET [--arms A,B]  # CPU: slow-path prompts
    python scripts/pipeline/open_world_route2.py second SPLIT DATASET  # CPU: pairwise and voting rounds
    python scripts/pipeline/open_world_route2.py scores SPLIT TAG # CPU: router and novelty scores
    python scripts/pipeline/open_world_route2.py gcv TAG          # CPU: scores on new injections
    python scripts/pipeline/open_world_route2.py sft GROUP MODE   # CPU: attribution training rows
    python scripts/pipeline/open_world_route2.py cards-gen        # CPU: requests for automatic cards
    python scripts/pipeline/open_world_route2.py cards-eval SPLIT DATASET  # CPU: prompts per card

A fold holds out one or more fault types of one dataset. ``clean`` folds carry the main
result; ``dev`` folds are the LOFO-A/B/C groups that earlier work already looked at. A
router tag is ``<dataset>__<TYPE>[+<TYPE>...]``: the types missing from its training data.
Gate calibration also needs routers that miss one more, seen, type (pseudo-unseen).

``arms train`` asks the untrained base model about D_tr faults, for the ``gcv`` rows only.
``arms test`` refuses every arm that ``frozen.json`` does not list, except the ``deploy``
baseline: D_test prompts exist only after the choice made on D_val is written down.

Injector logs are always removed (``LIB_DROP_INJECTION_LOGS=1``). Stages skip existing
outputs; delete the output directory to force a rerun.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

os.environ["LIB_DROP_INJECTION_LOGS"] = "1"
import xfer_plan as plan  # noqa: E402  (sets the shared experiment environment)

# Route 3 reruns the same stages on other normal windows in its own directory.
ROOT = plan.RESULTS / os.environ.get("LIB_OW_ROOT", "r2")
TYPES = plan.TYPES


class Fold(NamedTuple):
    key: str
    dataset: str
    held_out: Tuple[str, ...]
    role: str                   # clean | dev

    @property
    def seen(self) -> Tuple[str, ...]:
        return tuple(t for t in TYPES[self.dataset] if t not in self.held_out)

    @property
    def tag(self) -> str:
        return router_tag(self.dataset, self.held_out)


def router_tag(dataset: str, held_out: Sequence[str]) -> str:
    return f"{dataset}__{'+'.join(sorted(held_out))}"


def _folds() -> Dict[str, Fold]:
    clean = {
        "aiops2022": ("CPU", "MEMORY", "NETWORK", "DISK"),
        "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
        "aiops2021": ("CPU", "MEMORY", "NETWORK", "DISK"),
        "aiops2025": ("CPU", "MEMORY", "NETWORK"),
    }
    rows = [Fold(f"{plan.SHORT[d]}_{t.lower()}", d, (t,), "clean")
            for d, types in clean.items() for t in types]
    rows += [
        Fold("dev_a", "aiops2025", ("PORT_MISCONFIG", "CODE_ERROR"), "dev"),
        Fold("dev_b", "aiops2025", ("JVM", "DISK"), "dev"),
        Fold("dev_c", "aiops2021", ("JVM",), "dev"),
    ]
    return {fold.key: fold for fold in rows}


FOLDS = _folds()


def pseudo_tags(fold: Fold) -> Dict[str, str]:
    """Seen type treated as unseen -> tag of the router that misses it as well."""
    return {s: router_tag(fold.dataset, (*fold.held_out, s)) for s in fold.seen}


def router_tags() -> List[str]:
    tags = {fold.tag for fold in FOLDS.values()}
    for fold in FOLDS.values():
        tags.update(pseudo_tags(fold).values())
    return sorted(tags)


def data_dir(dataset: str) -> pathlib.Path:
    return ROOT / "data" / dataset


def router_dir(tag: str) -> pathlib.Path:
    return ROOT / "routers" / tag


def prep_data(dataset: str) -> None:
    out = data_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "split_manifest.json"
    if not manifest.exists():
        shutil.copy(plan.TARGETS / dataset / "split_manifest.json", manifest)
    stats = out / "metric_norm_stats.json"
    if not stats.exists():
        plan.sh("-m", "knowledge.eg_lite", "--dataset", dataset, "--split", "train",
                "--fit-norm-stats", "--manifest", manifest, "--out", stats)
    for split, name in (("train", "eg.jsonl"), ("test", "eg_test.jsonl")):
        if (out / name).exists():
            continue
        partial = out / f"{name}.partial"
        plan.sh("-m", "knowledge.eg_lite", "--dataset", dataset, "--split", split,
                "--manifest", manifest, "--norm-stats", stats, "--out", partial,
                "--profile", plan.PROFILE)
        partial.rename(out / name)
    plan.build_library(out, dataset, TYPES[dataset], "library_full.json")


def fit_router(tag: str) -> None:
    """Fit the seen-class router on copies that contain no window of the missing types."""
    out = router_dir(tag)
    if (out / "router_fold1.json").exists() and not (out / "eg.jsonl").exists():
        return
    fit_router_without(tag, out, set())


def fit_router_without(tag: str, out: pathlib.Path, extra: set,
                       added: Sequence[Tuple[Dict[str, Any], Any]] = ()) -> None:
    """Router fit without the types of ``tag`` and without the windows ``extra``.

    ``added`` holds further ``(manifest entry, graph)`` training windows.
    """
    dataset, missing = tag.split("__")
    held_out = set(missing.split("+"))
    source = data_dir(dataset)
    out.mkdir(parents=True, exist_ok=True)
    payload = json.loads((source / "split_manifest.json").read_text(encoding="utf-8"))
    dropped = {
        e["sample_id"] for e in payload["entries"]
        if e["split"] != "test" and (e["sample_id"] in extra or (
            e["label_has_anomaly"] and str(e["anomaly_type"]).upper() in held_out))
    }
    payload["entries"] = [e for e in payload["entries"] if e["sample_id"] not in dropped]
    payload["entries"] += [entry for entry, _ in added]
    (out / "split_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    with (source / "eg.jsonl").open(encoding="utf-8") as reader:
        kept = [line for line in reader if json.loads(line)["sample_id"] not in dropped]
    kept += [json.dumps(graph.to_dict(), ensure_ascii=False) + "\n" for _, graph in added]
    (out / "eg.jsonl").write_text("".join(kept), encoding="utf-8")
    shutil.copy(source / "metric_norm_stats.json", out / "metric_norm_stats.json")
    seen = [t for t in TYPES[dataset] if t not in held_out]
    plan.build_library(out, dataset, seen, "library_it0.json")
    plan.fit_router(out)
    (out / "eg.jsonl").unlink()


def audit() -> int:
    """Injector residue, split overlap and held-out isolation; non-zero on any violation."""
    from knowledge.eg_lite import _INJECTION_LOG_RE, _default_evidence_path, load_records

    failures: List[str] = []
    report: Dict[str, Any] = {}
    for dataset in TYPES:
        manifest = json.loads((data_dir(dataset) / "split_manifest.json").read_text("utf-8"))
        ids: Dict[str, set] = {}
        for entry in manifest["entries"]:
            ids.setdefault(entry["split"], set()).add(entry["sample_id"])
        names = sorted(ids)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if ids[a] & ids[b]:
                    failures.append(f"{dataset}: {a}/{b} share windows")
        residue, templates = 0, {}
        for split in ("train", "test"):
            for record in load_records(_default_evidence_path(dataset, split), split):
                label = record.get("label") or {}
                kind = str(label.get("anomaly_type")) if label.get("has_anomaly") else "NORMAL"
                seen = set()
                for line in str(record.get("logs") or "").split("\n"):
                    message = line.split("message=", 1)[-1]
                    residue += bool(_INJECTION_LOG_RE.search(message))
                    seen.add(re.sub(r"\d+", "#", message.lower())[:90])
                if split == "train":
                    for text in seen:
                        templates.setdefault(text, Counter())[kind] += 1
        if residue:
            failures.append(f"{dataset}: {residue} injector log lines left")
        exclusive = sorted(
            ((c.most_common(1)[0][1], c.most_common(1)[0][0], text)
             for text, c in templates.items()
             if c.most_common(1)[0][0] != "NORMAL" and c.most_common(1)[0][1] >= 8
             and c.most_common(1)[0][1] >= 0.9 * sum(c.values())), reverse=True)[:25]
        report[dataset] = {"injector_lines_left": residue, "class_exclusive_logs": exclusive}
        print(f"[r2] {dataset}: residue={residue}")
        for count, kind, text in exclusive:
            print(f"[r2]   {count:4d} {kind:15s} {text}")
    for tag in router_tags():
        path = router_dir(tag) / "split_manifest.json"
        if not path.exists():
            failures.append(f"{tag}: router missing")
            continue
        held_out = set(tag.split("__")[1].split("+"))
        entries = json.loads(path.read_text("utf-8"))["entries"]
        leaked = sum(e["split"] != "test" and str(e["anomaly_type"]).upper() in held_out
                     for e in entries)
        if leaked:
            failures.append(f"{tag}: {leaked} held-out windows in the training manifest")
    (ROOT / "audit.json").write_text(
        json.dumps({"failures": failures, **report}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(f"[r2] audit failures: {failures or 'none'}")
    return 1 if failures else 0

# Slow-path arms compared on D_val; a trailing ``.anon`` hides the type names.
DEV_ARMS = (
    "deploy",
    "full-name-cot", "full-guide-cot", "full-card-cot", "full-card-direct",
    "compact-name-cot", "compact-guide-cot", "compact-card-cot",
    "compact-name-direct", "compact-guide-direct", "compact-card-direct",
    "compact-name-think", "compact-guide-think", "compact-card-think",
    "compact-guide-direct.anon", "compact-card-direct.anon", "compact-card-cot.anon",
)


def load_split(dataset: str, split: str) -> Tuple[Any, List[Tuple[Dict[str, Any], Any]]]:
    """``(eg config, [(record, graph)])`` of one split, in sample-id order."""
    import dataclasses

    from knowledge.eg_lite import (
        EvidenceGraph, _default_evidence_path, eg_config_from_profile, load_records,
        sample_id_for,
    )
    from knowledge.signals import load_metric_norm_stats
    from library.profile import load_profile
    from library.split import SplitManifest

    base = data_dir(dataset)
    config = dataclasses.replace(
        eg_config_from_profile(load_profile(plan.PROFILE), None, dataset=dataset),
        norm_stats=load_metric_norm_stats(base / "metric_norm_stats.json"))
    wanted = {e.sample_id for e in
              SplitManifest.load(base / "split_manifest.json").by_split(split)}
    source = "test" if split == "test" else "train"
    graphs = {}
    with (base / ("eg_test.jsonl" if split == "test" else "eg.jsonl")).open("rb") as handle:
        for line in handle:
            graph = EvidenceGraph.from_dict(json.loads(line))
            if graph.sample_id in wanted:
                graphs[graph.sample_id] = graph
    records = {sample_id_for(r): r
               for r in load_records(_default_evidence_path(dataset, source), source)}
    extra = base / "extra_records.jsonl"        # normal windows of further days
    if extra.exists():
        with extra.open(encoding="utf-8") as handle:
            records.update((sample_id_for(r), r) for r in map(json.loads, handle))
    return config, [(records[i], graphs[i]) for i in sorted(wanted)]


def frozen_arms() -> List[str]:
    path = ROOT / "frozen.json"
    return json.loads(path.read_text(encoding="utf-8"))["arms"] if path.exists() else []


def write_rows(path: pathlib.Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    print(f"[r2] wrote {path} ({len(rows)} rows)")


def write_arms(split: str, dataset: str, arms: Sequence[str]) -> None:
    from knowledge.eg_lite import render_digest_with_p1
    from library.open_world_attrib import build_request, human_knowledge
    from library.prompts import render_deploy_prompt
    from library.strategy import Library

    allowed = {"deploy", *frozen_arms()}
    refused = [a for a in arms if a not in allowed]
    if split == "test" and refused:
        raise SystemExit(f"[r2] {refused} not frozen; choose on D_val and write "
                         f"{ROOT / 'frozen.json'} first")
    out = ROOT / "arms" / split / dataset
    todo = [a for a in arms if not (out / f"{a}.in.jsonl").exists()]
    config, pairs = load_split(dataset, split)
    library = Library.load(data_dir(dataset) / "library_full.json")
    knowledge = human_knowledge(dataset, library)
    for arm in todo:
        rows = []
        for record, graph in pairs:
            digest = render_digest_with_p1(graph, config, None)
            if arm == "deploy":
                _, text = render_deploy_prompt(record, library, digest, select_mode="self",
                                               dataset=dataset, allowed_types=TYPES[dataset])
                rows.append({"id": graph.sample_id, "max_tokens": 2048,
                             "user": text})
            elif graph.gt_is_anomaly or split == "test":
                name, anon = arm.replace(".anon", ""), arm.endswith(".anon")
                # The digest tags entities with family names, which symbols must not reveal.
                rows.append(build_request(record, "" if anon else digest, config, dataset,
                                          graph.sample_id, TYPES[dataset], name, knowledge,
                                          anon=anon))
        dated = sum(bool(re.search(r"\b20\d\d-\d\d-\d\d", r["user"])) for r in rows)
        if dated:
            raise SystemExit(f"[r2] {dataset}/{arm}: {dated} prompts contain a calendar date")
        write_rows(out / f"{arm}.in.jsonl", rows)


VOTES = 5


def write_second_round(split: str, dataset: str, arm: str = "compact-card-cot") -> None:
    """Follow-ups to the answers of ``arm``: ``pair`` compares its two best types again,
    twice in shuffled order; ``vote`` asks the full question in ``VOTES`` new orders.

    Row ids are ``<sample id>#<repeat>``.
    """
    from knowledge.eg_lite import render_digest_with_p1
    from library.open_world_attrib import build_request, human_knowledge, parse_answer
    from library.strategy import Library

    if split == "test" and not frozen_arms():
        raise SystemExit(f"[r2] freeze the choice in {ROOT / 'frozen.json'} first")
    folder = ROOT / "arms" / split / dataset
    with (folder / f"{arm}.in.jsonl").open(encoding="utf-8") as handle:
        names = {r["id"]: r["names"] for r in map(json.loads, handle)}
    with (folder / f"{arm}.base.out.jsonl").open(encoding="utf-8") as handle:
        first = {r["id"]: parse_answer(r["texts"][0], names[r["id"]])["rank"]
                 for r in map(json.loads, handle)}
    config, pairs = load_split(dataset, split)
    library = Library.load(data_dir(dataset) / "library_full.json")
    knowledge = human_knowledge(dataset, library)
    second: Dict[str, List[Dict[str, Any]]] = {"pair": [], "vote": []}
    for record, graph in pairs:
        i = graph.sample_id
        if i not in first:
            continue
        digest = render_digest_with_p1(graph, config, None)
        asks = [("vote", TYPES[dataset], k) for k in range(VOTES)]
        if len(first[i]) >= 2:
            asks += [("pair", first[i][:2], k) for k in range(2)]
        for name, kinds, k in asks:
            row = build_request(record, digest, config, dataset, i, kinds, arm, knowledge,
                                salt=f"{name}{k}")
            second[name].append({**row, "id": f"{i}#{k}"})
    for name, rows in second.items():
        write_rows(folder / f"{name}.in.jsonl", rows)


def injection_key(record: Dict[str, Any], graph: Any) -> Tuple[str, float]:
    """Label and start time that identify the injection a window was cut from."""
    from datetime import datetime

    from library.open_world_attrib import gold_entity

    start = datetime.fromisoformat(str(graph.window_start).replace("Z", "+00:00")).timestamp()
    if not graph.gt_is_anomaly:
        return f"NORMAL|{graph.sample_id}", start
    return f"{graph.gt_type}|{str(gold_entity(record['label'])[0]).lower()}", start


def write_detector_rows(split: str, tag: str) -> None:
    """Router probabilities and novelty scores of one split under the router ``tag``."""
    from knowledge.eg_lite import graph_vector_for_dimensions
    from library.novelty_gate import (
        familiarity, feature_matrix, feature_names, fit_transform,
    )
    from library.router import Router

    if split == "test" and not frozen_arms():
        raise SystemExit(f"[r2] freeze the choice in {ROOT / 'frozen.json'} first")
    out = ROOT / "scores" / split / f"{tag}.jsonl"
    if out.exists():
        return
    dataset, missing = tag.split("__")
    held_out = set(missing.split("+"))
    _, train = load_split(dataset, "train")
    _, target = load_split(dataset, split)
    fit = [(r, g) for r, g in train if g.gt_type not in held_out]
    write_rows(out, detector_rows(fit, target, router_dir(tag)))


def detector_rows(fit: Sequence[Any], target: Sequence[Any],
               router_path: pathlib.Path) -> List[Dict[str, Any]]:
    from knowledge.eg_lite import graph_vector_for_dimensions
    from library.novelty_gate import (
        familiarity, feature_matrix, feature_names, fit_transform,
    )
    from library.router import Router

    normal = [g for _, g in fit if not g.gt_is_anomaly]
    faults = [g for _, g in fit if g.gt_is_anomaly]
    graphs = [g for _, g in target]
    names = feature_names(normal + faults)
    table = fit_transform(
        feature_matrix(normal, names), [g.window_start for g in normal],
        feature_matrix(faults, names), {"target": feature_matrix(graphs, names)})["target"]
    fam = familiarity(
        feature_matrix(normal, names), feature_matrix(faults, names),
        [injection_key(r, g) for r, g in fit if g.gt_is_anomaly],
        feature_matrix(graphs, names), [injection_key(r, g) for r, g in target])
    router = Router.load(router_path / "router.json")
    probs = router.ad_model.predict_proba(
        [graph_vector_for_dimensions(g, router.dimension_names) for g in graphs])
    rows = []
    for i, graph in enumerate(graphs):
        p = {s: float(probs[i][j]) for j, s in enumerate(router.strategy_ids) if s != "G"}
        total = sum(p.values()) or 1.0
        rows.append({"id": graph.sample_id, "type": graph.gt_type or "NORMAL",
                     "p": {k: round(v / total, 5) for k, v in p.items()},
                     "s": {k: round(float(v[i]), 5) for k, v in table.items()},
                     "fam": round(float(fam["fam"][i]), 5),
                     "fam_strict": round(float(fam["fam_strict"][i]), 5),
                     "shared": bool(fam["shared"][i])})
    return rows


GROUP_FOLDS = 5
INJECTION_GAP = 1200.0      # seconds between windows of one injection


def injection_ids(pairs: Sequence[Any]) -> Dict[str, str]:
    """``{sample id: injection}``: chains of equal type and entity with short gaps."""
    chains: Dict[str, List[Tuple[float, str]]] = {}
    for record, graph in pairs:
        if graph.gt_is_anomaly:
            name, start = injection_key(record, graph)
            chains.setdefault(name, []).append((start, graph.sample_id))
    out = {}
    for name, items in chains.items():
        number, last = 0, None
        for start, sample_id in sorted(items):
            number += last is not None and start - last > INJECTION_GAP
            last = start
            out[sample_id] = f"{name}|{number}"
    return out


def group_folds(pairs: Sequence[Any]) -> Dict[str, int]:
    """Fold of every window: faults by injection within a type, normals by time block."""
    from library.novelty_gate import time_folds

    injection = injection_ids(pairs)
    kind = {g.sample_id: g.gt_type for _, g in pairs}
    size = Counter(injection.values())
    folds: Dict[str, int] = {}
    for fault_type in sorted({kind[i] for i in injection}):
        load = [0] * GROUP_FOLDS
        members = sorted({v for i, v in injection.items() if kind[i] == fault_type},
                         key=lambda v: (-size[v], v))
        for name in members:        # largest injection first, into the emptiest fold
            folds[name] = load.index(min(load))
            load[folds[name]] += size[name]
    out = {i: folds[name] for i, name in injection.items()}
    normal = [g for _, g in pairs if not g.gt_is_anomaly]
    blocks = time_folds([g.window_start for g in normal], GROUP_FOLDS)
    out.update({g.sample_id: int(b) for g, b in zip(normal, blocks)})
    return out


def write_group_rows(tag: str) -> None:
    """Out-of-fold scores of D_tr and D_val windows whose injection is absent from the fit.

    The plain split cuts training and evaluation windows from the same injections, so it
    rewards recognising an injection. These rows measure new injections of a seen type.
    """
    import tempfile

    out = ROOT / "scores" / "gcv" / f"{tag}.jsonl"
    if out.exists():
        return
    dataset, missing = tag.split("__")
    held_out = set(missing.split("+"))
    _, train = load_split(dataset, "train")
    _, val = load_split(dataset, "val")
    pairs = [*train, *val]
    fold_of = group_folds(pairs)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for fold in range(GROUP_FOLDS):
        fit = [(r, g) for r, g in train
               if fold_of[g.sample_id] != fold and g.gt_type not in held_out]
        target = [(r, g) for r, g in pairs if fold_of[g.sample_id] == fold]
        left = {g.gt_type for _, g in fit if g.gt_is_anomaly}
        with tempfile.TemporaryDirectory(dir=ROOT / "scores") as work:
            work_dir = pathlib.Path(work)
            fit_router_without(tag, work_dir, {i for i, f in fold_of.items() if f == fold})
            part = detector_rows(fit, target, work_dir)
        for row in part:
            row["fold"] = fold
            # A type whose only injection sits in this fold cannot be answered as seen.
            row["trained"] = row["type"] in left
        rows += part
    assert not any(r["shared"] for r in rows)
    write_rows(out, rows)


# Types missing from one attribution model, in every dataset. The two-type groups are the
# dev folds; they also serve the clean folds of the types they contain.
SFT_GROUPS = ("CPU", "MEMORY", "NETWORK", "CODE_ERROR+PORT_MISCONFIG", "DISK+JVM")
SFT_CAP = 100       # windows per dataset and type
SFT_COPIES = 2      # each copy has new symbols, option order and distractors


def write_sft(group: str, mode: str) -> None:
    """Answer-only attribution rows from D_tr faults of all datasets, without ``group``."""
    import random

    from knowledge.eg_lite import assert_no_test, assert_no_val, render_digest_with_p1
    from library.open_world_attrib import (
        build_request, candidate_entities, entity_match, gold_entity, human_knowledge,
    )
    from library.strategy import Library

    missing = set(group.split("+"))
    anon = mode == "anon"
    out = ROOT / "sft" / f"{group}_{mode}"
    if (out / "train.jsonl").exists():
        return
    rng = random.Random(f"{group}|{mode}")
    rows, counts = [], Counter()
    for dataset in TYPES:
        config, pairs = load_split(dataset, "train")
        kinds = [t for t in TYPES[dataset] if t not in missing]
        library = Library.load(data_dir(dataset) / "library_full.json")
        knowledge = {k: v for k, v in human_knowledge(dataset, library).items() if k in kinds}
        used = []
        for kind in kinds:
            pool = [p for p in pairs if p[1].gt_type == kind]
            used += rng.sample(pool, min(SFT_CAP, len(pool)))
        assert_no_val([g for _, g in used], context="route2 sft")
        assert_no_test([g for _, g in used], context="route2 sft")
        for record, graph in used:
            gold, _ = gold_entity(record["label"])
            listed = [e for e in candidate_entities(record, dataset) if entity_match(e, gold)]
            # Answer with the labelled name when the prompt lists it, else its closest form.
            entity = next((e for e in listed if e.lower() == str(gold).lower()),
                          listed[0] if listed else None)
            for copy in range(SFT_COPIES):
                rivals = [k for k in kinds if k != graph.gt_type]
                keep = rng.randint(max(1, len(rivals) - 2), len(rivals)) if rivals else 0
                options = [graph.gt_type, *rng.sample(rivals, keep)]
                arm = f"compact-{rng.choice(('guide', 'card'))}-direct"
                row = build_request(
                    record, "" if anon else render_digest_with_p1(graph, config, None),
                    config, dataset, graph.sample_id, options, arm, knowledge,
                    anon=anon, salt=f"sft{copy}")
                answer = f"<type>{row['names'][graph.gt_type]}</type>"
                if entity:
                    answer += f"\n<entity>{entity}</entity>"
                # The empty reasoning block is what the chat template emits with thinking off.
                rows.append({"messages": [
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": f"<think>\n\n</think>\n\n{answer}"}]})
            counts[f"{dataset}/{graph.gt_type}"] += 1
    leaked = [k for k in counts if k.split("/")[1] in missing]
    if leaked:
        raise SystemExit(f"[r2] held-out types in the training rows: {leaked}")
    if anon:
        for row in rows:
            block = row["messages"][0]["content"].split("### Signal summary")[0]
            shown = [t for t in ("MEMORY", "NETWORK", "CODE_ERROR", "PORT_MISCONFIG")
                     if re.search(rf"(?<!\w){t}(?!\w)", block)]
            if shown:
                raise SystemExit(f"[r2] type names left in an anonymous row: {shown}")
    rng.shuffle(rows)
    write_rows(out / "train.jsonl", rows)
    (out / "stats.json").write_text(json.dumps(
        {"rows": len(rows), "windows": dict(counts)}, indent=1) + "\n", encoding="utf-8")
    print(f"[r2] {group} {mode}: {dict(counts)}")


CARD_SHOTS = (1, 3, 5)
CARD_DRAWS = 3
CARD_SEEN_WINDOWS = 15      # seen faults per type in the D_val comparison


def card_cases(dataset: str = "") -> List[Tuple[str, Fold, str]]:
    """``(case key, fold, new type)`` for every held-out type of every fold."""
    return [(f"{fold.key}~{kind}", fold, kind) for fold in FOLDS.values()
            for kind in fold.held_out if dataset in ("", fold.dataset)]


def write_card_requests() -> None:
    from library.open_world_attrib import compact_evidence, human_knowledge, strip_dates
    from library.open_world_cards import card_request, pick_support
    from library.strategy import Library

    rows, support = [], {}
    for dataset in TYPES:
        config, pairs = load_split(dataset, "train")
        library = Library.load(data_dir(dataset) / "library_full.json")
        knowledge = human_knowledge(dataset, library)
        by_id = {g.sample_id: r for r, g in pairs}
        for case, fold, kind in card_cases(dataset):
            windows = [(g.sample_id, g.window_start) for _, g in pairs if g.gt_type == kind]
            for k in CARD_SHOTS:
                for draw in range(CARD_DRAWS):
                    ids = pick_support(windows, k, draw)
                    texts = [strip_dates(compact_evidence(by_id[i], config, dataset))
                             for i in ids]
                    key = f"{case}~k{k}~d{draw}"
                    support[key] = ids
                    rows.append(card_request(texts, {t: knowledge[t] for t in fold.seen}, key))
    write_rows(ROOT / "cards" / "gen.in.jsonl", rows)
    (ROOT / "cards" / "support.json").write_text(json.dumps(support, indent=0) + "\n",
                                                 encoding="utf-8")


def load_cards() -> Dict[str, Dict[str, str]]:
    """Accepted automatic cards by request key; also writes the acceptance report."""
    from library.open_world_attrib import candidate_entities, service_of
    from library.open_world_cards import first_valid

    support = json.loads((ROOT / "cards" / "support.json").read_text(encoding="utf-8"))
    answers = {}
    with (ROOT / "cards" / "gen.base.out.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            answers[row["id"]] = row["texts"]
    cards, report = {}, {}
    for dataset in TYPES:
        _, pairs = load_split(dataset, "train")
        by_id = {g.sample_id: r for r, g in pairs}
        for case, _, _ in card_cases(dataset):
            for key in (k for k in support if k.startswith(case + "~k")):
                names = {n for i in support[key]
                         for n in candidate_entities(by_id[i], dataset)}
                names |= {service_of(n) for n in names}
                card, reasons = first_valid(answers[key], sorted(n for n in names if len(n) > 3))
                report[key] = {"accepted": card is not None, "rejected_first": reasons}
                if card:
                    cards[key] = card
    (ROOT / "cards" / "cards.json").write_text(
        json.dumps({"cards": cards, "report": report}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(f"[r2] cards accepted {len(cards)}/{len(support)}")
    return cards


def write_card_eval(split: str, dataset: str, arm: str) -> None:
    """One prompt file per case: the new type without knowledge, with each card, by hand.

    The digest is left out, because its family tags are hand-written knowledge of every type.
    """
    from library.open_world_attrib import build_request, human_knowledge, option_order
    from library.open_world_cards import NOVEL, UNKNOWN_GUIDE
    from library.strategy import Library

    if split == "test" and "cards" not in frozen_arms():
        raise SystemExit(f"[r2] cards are not frozen in {ROOT / 'frozen.json'}")
    cards_path = ROOT / "cards" / "cards.json"
    cards = (json.loads(cards_path.read_text("utf-8"))["cards"] if cards_path.exists()
             else load_cards())
    config, pairs = load_split(dataset, split)
    library = Library.load(data_dir(dataset) / "library_full.json")
    human = human_knowledge(dataset, library)
    for case, fold, kind in card_cases(dataset):
        chosen = [(r, g) for r, g in pairs if g.gt_type == kind]
        for seen in fold.seen:
            pool = [(r, g) for r, g in pairs if g.gt_type == seen]
            pool.sort(key=lambda p: option_order(p[1].sample_id, [str(i) for i in range(9)]))
            chosen += pool if split == "test" else pool[:CARD_SEEN_WINDOWS]
        options = {"blank": {"guide": UNKNOWN_GUIDE}, "human": human[kind]}
        options.update({key.split("~", 2)[2]: card for key, card in cards.items()
                        if key.startswith(case + "~k")})
        kinds = [*fold.seen, kind]
        known = {t: human[t] for t in fold.seen}
        rows = []
        for name, entry in [*options.items(), ("name", {})]:
            for record, graph in chosen:
                row = build_request(
                    record, "", config, dataset, graph.sample_id, kinds, arm,
                    {**known, kind: entry}, rename=None if name == "name" else {kind: NOVEL})
                rows.append({**row, "id": f"{name}|{graph.sample_id}"})
        write_rows(ROOT / "cards" / split / dataset / f"{case}.in.jsonl", rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("data").add_argument("dataset", choices=sorted(TYPES))
    sub.add_parser("routers")
    sub.add_parser("audit")
    router = sub.add_parser("router")
    router.add_argument("tags", nargs="*", help="default: every tag")
    router.add_argument("--jobs", type=int, default=1)
    arms = sub.add_parser("arms")
    arms.add_argument("split", choices=("train", "val", "test"))
    arms.add_argument("dataset", choices=sorted(TYPES))
    arms.add_argument("--arms", default=",".join(DEV_ARMS))
    scores = sub.add_parser("scores")
    scores.add_argument("split", choices=("val", "test"))
    scores.add_argument("tag")
    sft = sub.add_parser("sft")
    sft.add_argument("group", choices=SFT_GROUPS)
    sft.add_argument("mode", choices=("named", "anon"))
    second = sub.add_parser("second")
    second.add_argument("split", choices=("train", "val", "test"))
    second.add_argument("dataset", choices=sorted(TYPES))
    sub.add_parser("gcv").add_argument("tag")
    sub.add_parser("cards-gen")
    cards = sub.add_parser("cards-eval")
    cards.add_argument("split", choices=("val", "test"))
    cards.add_argument("dataset", choices=sorted(TYPES))
    cards.add_argument("--arm", default="compact-card-cot")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "data":
        prep_data(args.dataset)
    elif args.stage == "routers":
        print("\n".join(router_tags()))
    elif args.stage == "router":
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(fit_router, args.tags or router_tags()))
    elif args.stage == "arms":
        write_arms(args.split, args.dataset, args.arms.split(","))
    elif args.stage == "scores":
        write_detector_rows(args.split, args.tag)
    elif args.stage == "sft":
        write_sft(args.group, args.mode)
    elif args.stage == "second":
        write_second_round(args.split, args.dataset)
    elif args.stage == "gcv":
        write_group_rows(args.tag)
    elif args.stage == "cards-gen":
        write_card_requests()
    elif args.stage == "cards-eval":
        write_card_eval(args.split, args.dataset, args.arm)
    elif args.stage == "audit":
        return audit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
