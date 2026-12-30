"""Route 3 system: multi-day gate, fusion rule first, automatic card second.

    python scripts/analysis/open_world_route3_system.py select   # grouped D_tr+D_val rows
    python scripts/analysis/open_world_route3_system.py final    # D_test, needs frozen.json

A logistic model decides for every escalated window whether the fault is of an unseen type.
Seen ones keep the router's type, unseen ones get the new type; among several new types the
slow path decides. The variants differ in the inputs of that model:

    stack0      router confidence, distance to the nearest known fault, p(normal), novelty
    stack0nn    also: how much nearer the three examples of the new type are; no model call
    blank       stack0 and the slow-path answer, the new type described as "none of these"
    auto        stack0 and the slow-path answer with the card written from three examples
    autonn      stack0nn and that answer
    human       stack0 and the slow-path answer with real names and hand-written cards; a
                reference, because no such card exists for a new type

``select`` keeps the variant and cut with the best pseudo-unseen type accuracy among those
that lose at most 2 points on seen types; the second cut may lose 4. The model is fitted on
the other three datasets. Windows of the injections that supplied the examples are left out.

``final`` compares with Route 2 on the same D_test windows and measures false alarms on days
that no fit or choice has used.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route3 as r3  # noqa: E402  (sets the experiment environment)
import open_world_route2_final as f2  # noqa: E402
from open_world_route2_gate import load_scores, router_flags, test_normal_ratio  # noqa: E402
from open_world_route2_system import (  # noqa: E402
    CUTS, evaluate, fit_stack, gate_flags, read_arm, stack_inputs, type_probs,
)
from open_world_route3_entity import entity_lists  # noqa: E402

r2 = r3.r2
BASE, NEAR, ANSWER = [0, 1, 2, 3], [8], [4, 5, 6, 7]
VARIANTS = {            # answer source, input columns
    "stack0": (None, BASE), "stack0nn": (None, BASE + NEAR),
    "blank": ("blank", BASE + ANSWER), "auto": ("k3-d0", BASE + ANSWER),
    "autonn": ("k3-d0", BASE + NEAR + ANSWER), "human": ("human", BASE + ANSWER),
}
MAX_LOSS, MAX_LOSS_LOOSE = 0.02, 0.04


def read_cards(split, dataset, key, option):
    """``{sample id: ranked types}`` of one card option."""
    from library.open_world_attrib import parse_answer

    folder = r2.ROOT / "cards" / split / dataset
    names = {r["id"]: r["names"] for r in r3.read_rows(folder / f"{key}.{option}.in.jsonl")}
    return {r["id"]: parse_answer(r["texts"][0], names[r["id"]])["rank"]
            for r in r3.read_rows(folder / f"{key}.{option}.base.out.jsonl")}


def at_old_root(function, *args):
    """Call a Route 2 reader on the Route 2 results."""
    r2.ROOT = r3.OLD
    try:
        return function(*args)
    finally:
        r2.ROOT = r3.NEW


def support_of(dataset, kind, shots="k3~d0"):
    support = json.loads((r3.OLD / "cards" / "support.json").read_text(encoding="utf-8"))
    return next(support[f"{case}~{shots}"] for case, fold, new in r2.card_cases(dataset)
                if new == kind)


def nearness(train, target, seen, examples, injection):
    """``log(distance to the nearest known fault / to the nearest example)`` per window id.

    Known faults of the window's own injection do not count.
    """
    from library.novelty_gate import feature_matrix, feature_names

    normal = [g for _, g in train if not g.gt_is_anomaly]
    known = [g for _, g in train if g.gt_type in seen]
    shots = [g for _, g in train if g.sample_id in examples]
    columns = feature_names(normal + known + shots)
    both = feature_matrix(normal + known, columns)
    spread = np.percentile(both, 95, axis=0) - np.percentile(both, 5, axis=0)
    scale = np.where(spread > 1e-6, spread, 1.0)
    center = np.median(both[:len(normal)], axis=0)

    def distances(items):
        a, b = (np.clip((feature_matrix(x, columns) - center) / scale, -5.0, 5.0)
                for x in ([g for _, g in target], items))
        return np.sqrt(np.maximum(
            (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0.0))

    to_known = distances(known)
    ids = [g.sample_id for _, g in target]
    mine = np.array([injection.get(i, "") for i in ids])
    to_known[mine[:, None] == np.array([injection[g.sample_id] for g in known])[None]] = np.inf
    ratio = np.log((to_known.min(axis=1) + 0.1) / (distances(shots).min(axis=1) + 0.1))
    return dict(zip(ids, np.clip(ratio, -3.0, 3.0)))


def inputs_of(rows, ranking, unseen, gate, near):
    base = [stack_inputs(r, ranking.get(r["id"], []), unseen, gate) for r in rows]
    return np.array([[*x, near[r["id"]]] for x, r in zip(base, rows)])


# The gates differ per dataset; the fusion model needs one novelty score for all of them.
NOVELTY = {"score": "mix_env_knn"}


def development_cases(gates):
    """Pseudo-unseen cases of the grouped rows, with inputs per answer source."""
    cases, done = [], set()
    for dataset in r2.TYPES:
        train = r2.load_split(dataset, "train")[1]
        pairs = [*train, *r2.load_split(dataset, "val")[1]]
        injection = r2.injection_ids(pairs)
        human = {k: v for s in ("train", "val")
                 for k, v in at_old_root(read_arm, s, dataset, "compact-card-cot.base").items()}
        for fold in (f for f in r2.FOLDS.values() if f.dataset == dataset):
            for pseudo, tag in r2.pseudo_tags(fold).items():
                if (tag, pseudo) in done:
                    continue
                done.add((tag, pseudo))
                examples = support_of(dataset, pseudo)
                used = {injection[i] for i in examples}
                rows = [r for r in load_scores("gcv", tag)
                        if r["type"] not in fold.held_out and injection.get(r["id"]) not in used
                        and (r["type"] in ("NORMAL", pseudo) or r["trained"])]
                seen = [t for t in fold.seen if t != pseudo]
                near = nearness(train, pairs, seen, examples, injection)
                sources = {o: {k: v for s in ("train", "val")
                               for k, v in read_cards(s, dataset, pseudo, o).items()}
                           for o in ("blank", "k3-d0")}
                sources["human"] = human
                cases.append({
                    "dataset": dataset, "pseudo": pseudo, "rows": rows,
                    "flags": gate_flags(rows, gates[dataset]),
                    "inputs": {o: inputs_of(rows, a, [pseudo], NOVELTY, near)
                               for o, a in sources.items()}})
    return cases


def fit_models(cases, variant):
    """One model per dataset, fitted on the cases of the others."""
    source, columns = VARIANTS[variant]
    models = {}
    for dataset in r2.TYPES:
        pool = []
        for case in (c for c in cases if c["dataset"] != dataset):
            kind = np.array([r["type"] for r in case["rows"]])
            keep = case["flags"] & (kind != "NORMAL")
            pool.append((case["inputs"][source or "blank"][keep][:, columns],
                         (kind == case["pseudo"])[keep]))
        models[dataset] = fit_stack(pool, len(columns))
    return models


def select(args) -> int:
    cases = development_cases(json.loads(
        (r2.ROOT / "gate_selection_gcv_per_dataset.json").read_text(encoding="utf-8"))["gates"])
    table = defaultdict(lambda: defaultdict(list))
    models = {v: fit_models(cases, v) for v in VARIANTS}
    for case in cases:
        ratio = test_normal_ratio(case["dataset"])
        common = (case["rows"], case["flags"], {}, [case["pseudo"]])
        table[("router", 0)][case["dataset"]].append(evaluate(*common, ("router",), ratio))
        for variant, (source, columns) in VARIANTS.items():
            chance = models[variant][case["dataset"]].predict_proba(
                case["inputs"][source or "blank"][:, columns])[:, 1]
            for cut in CUTS:
                rule = ("stack1" if source else "stack0", cut)
                table[(variant, cut)][case["dataset"]].append(
                    evaluate(*common, rule, ratio, chance))
    summary = {key: {m: float(np.mean([np.nanmean([r[m] for r in rows])
                                       for rows in entry.values()]))
                     for m in ("seen", "unseen", "all", "saved")} for key, entry in table.items()}
    router = summary[("router", 0)]

    def best(names, loss):
        ok = [k for k in summary if k[0] in names and summary[k]["seen"] >= router["seen"] - loss]
        return max(ok, key=lambda k: (round(summary[k]["unseen"], 4), summary[k]["all"]))

    def show(key):
        per = " ".join(f"{d[-4:]}:{100 * np.nanmean([r['unseen'] for r in rows]):.0f}"
                       for d, rows in sorted(table[key].items()))
        print(f"{key[0]:9s} {key[1]:<5} " + " ".join(
            f"{m}={100 * v:.1f}" for m, v in summary[key].items()) + f"  unseen {per}")

    print(f"{len(cases)} pseudo-unseen cases")
    show(("router", 0))
    report = {}
    for loss in (MAX_LOSS, MAX_LOSS_LOOSE):
        print(f"\nseen loss <= {loss}")
        for variant in VARIANTS:
            key = best([variant], loss)
            show(key)
            report.setdefault(variant, {})[str(loss)] = {"cut": key[1], **summary[key]}
    deployable = [v for v in VARIANTS if v != "human"]
    variant, cut = best(deployable, MAX_LOSS)
    chosen = {"rule": f"max pseudo-unseen type accuracy, seen loss <= {MAX_LOSS} "
                      f"(second cut <= {MAX_LOSS_LOOSE})",
              "variant": variant, "cut": cut, "loose_cut": best([variant], MAX_LOSS_LOOSE)[1],
              "router": router, "variants": report}
    out = r2.ROOT / "system_selection_gcv.json"
    out.write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    print(f"\nchosen {variant} at {cut}, second cut {chosen['loose_cut']}; wrote {out}")
    return 0


METRICS = (*f2.METRICS, "seen_joint", "unseen_joint")
PIVOTS = ("route3", "route3_loose", "gate+stack0nn")
FROM_ROUTE2 = {"router": "router", "route1.1": "route1.1", "route2": "final",
               "route2_loose": "final_loose"}


def test_predictions(fold, frozen, old_frozen, old_models, models, injection):
    """``(rows, {system: (flag, type, calls, entity system)})`` of one fold."""
    old_rows, old = at_old_root(f2.predictions, fold, old_frozen, old_models)
    rows, gate = load_scores("test", fold.tag), frozen["gates"][fold.dataset]
    assert [r["id"] for r in rows] == [r["id"] for r in old_rows]
    out = {name: (*old[source], "max-z" if source == "router" else "route2 sft")
           for name, source in FROM_ROUTE2.items()}
    unseen, allowed = list(fold.held_out), {*fold.seen, *fold.held_out}
    top = [max(p, key=p.get) for p in map(type_probs, rows)]
    now, none = gate_flags(rows, gate), np.zeros(len(rows), dtype=bool)
    train = r2.load_split(fold.dataset, "train")[1]
    target = r2.load_split(fold.dataset, "test")[1]
    ask = frozen["entity"]
    answers = {o: read_cards("test", fold.dataset, fold.key, o)
               for o in ("blank", "k1-d0", "k3-d0", "k3-d1", "k3-d2")}
    answers["human"] = at_old_root(read_arm, "test", fold.dataset, "compact-card-cot.base")
    used, distance = set(), {}
    for shots in ("k1~d0", "k3~d0", "k3~d1", "k3~d2"):
        examples = {kind: support_of(fold.dataset, kind, shots) for kind in unseen}
        used |= {injection[i] for ids in examples.values() for i in ids}
        distance[shots.replace("~", "-")] = {
            kind: nearness(train, target, fold.seen, ids, injection)
            for kind, ids in examples.items()}

    def system(variant, cut, shots="k3-d0"):
        source, columns = VARIANTS[variant]
        source = shots if source == "k3-d0" else source
        ranks = answers[source] if source else {}
        by_kind = distance[shots]
        near = {r["id"]: max(d[r["id"]] for d in by_kind.values()) for r in rows}
        chance = models[variant][fold.dataset].predict_proba(
            inputs_of(rows, ranks, unseen, NOVELTY, near)[:, columns])[:, 1]
        new = [next((k for k in ranks.get(r["id"], []) if k in unseen),
                    max(unseen, key=lambda k: by_kind[k][r["id"]])) for r in rows]
        return (now, [n if c > cut else t for n, c, t in zip(new, chance, top)],
                now if source else none, ask if source else "max-z")

    chosen, cut = frozen["variant"], frozen["cut"]
    out["router_multiday"] = (router_flags(rows, "argmax"), top, none, "max-z")
    out["gate+router"] = (now, top, none, "max-z")
    out["gate+card"] = (now, [next((k for k in answers["k3-d0"].get(r["id"], [])
                                    if k in allowed), t) for r, t in zip(rows, top)], now, ask)
    for variant in VARIANTS:
        out[f"gate+{variant}"] = system(variant, frozen["cuts"][variant])
    out["route3"] = (*system(chosen, cut)[:3], ask)
    out["route3_loose"] = (*system(chosen, frozen["loose_cut"])[:3], ask)
    for shots in ("k1-d0", "k3-d1", "k3-d2"):
        out[f"route3_{shots}"] = (*system(chosen, cut, shots)[:3], ask)
    keep = [i for i, r in enumerate(rows)
            if not (r["type"] in unseen and injection[r["id"]] in used)]
    return [rows[i] for i in keep], {
        n: (np.asarray(f)[keep], [k[i] for i in keep], np.asarray(c)[keep], e)
        for n, (f, k, c, e) in out.items()}


def measure(index, kinds, seen, unseen, entry):
    flag, right, calls, both = entry
    values = f2.measure(index, kinds, seen, unseen, (flag, right, calls))
    s, u, joint = seen[index], unseen[index], both[index]
    of = kinds[index]
    return [*values, np.mean([joint[of == k].mean() for k in np.unique(of[s])]), joint[u].mean()]


def evaluate_fold(job):
    number, fold, frozen, old_frozen, old_models, models, injection, found, resamples = job
    rng = np.random.default_rng([3, number])
    rows, preds = test_predictions(fold, frozen, old_frozen, old_models, models, injection)
    kinds, seen, unseen, entries = f2.table_of(rows, {n: p[:3] for n, p in preds.items()}, fold)
    for name, (flag, right, calls) in list(entries.items()):
        hit = found[preds[name][3]]
        entries[name] = (flag, right, calls,
                         right & np.array([hit.get(r["id"], False) for r in rows]))
    units = f2.blocks_of(rows, injection)
    whole = np.arange(len(rows))
    point = {n: measure(whole, kinds, seen, unseen, e) for n, e in entries.items()}
    samples = {n: np.empty((resamples, len(METRICS))) for n in entries}
    for b in range(resamples):
        index = np.concatenate([part[j] for part in units.values()
                                for j in rng.integers(0, len(part), len(part))])
        for name, entry in entries.items():
            samples[name][b] = measure(index, kinds, seen, unseen, entry)
    info = {"dataset": fold.dataset, "role": fold.role, "unseen_windows": int(unseen.sum()),
            "unseen_injections": sum(len(units.get(k, [])) for k in fold.held_out)}
    if fold.dataset in r3.MULTI_DAY:
        info["fresh"] = fresh_days(fold, frozen["gates"][fold.dataset], old_frozen["gate"], rng)
    saved = [{"fold": fold.key, "id": r["id"], "type": r["type"],
              **{n: (preds[n][1][i] if preds[n][0][i] else "NORMAL") for n in preds}}
             for i, r in enumerate(rows)]
    return fold.key, point, samples, info, saved


def fresh_days(fold, gate, old_gate, rng):
    """False alarms on unused days, and AD F1 with those days as the normal test windows."""
    out = {}
    for name, root, choice in (("router", r3.OLD, None), ("route2", r3.OLD, old_gate),
                               ("router_multiday", r3.NEW, None), ("route3", r3.NEW, gate)):
        r2.ROOT = root
        rows, test = load_scores("fresh", fold.tag), load_scores("test", fold.tag)
        r2.ROOT = r3.NEW
        flag, fault = (router_flags(x, "argmax") if choice is None else gate_flags(x, choice)
                       for x in (rows, [r for r in test if r["type"] != "NORMAL"]))
        days = np.array([r["id"][:10] for r in rows])
        blocks = defaultdict(list)
        for i, r in enumerate(rows):
            blocks[r["id"][:13]].append(i)
        parts = [flag[v] for v in blocks.values()]
        draws = [np.concatenate([parts[j] for j in rng.integers(0, len(parts), len(parts))]).mean()
                 for _ in range(1000)]
        normal = sum(r["type"] == "NORMAL" for r in test)
        tp, fn, fp = fault.sum(), (~fault).sum(), normal * flag.mean()
        out[name] = {"fpr": float(flag.mean()), "ci": np.percentile(draws, [2.5, 97.5]).tolist(),
                     "ad_f1": float(2 * tp / (2 * tp + fp + fn)),
                     "per_day": {d: float(flag[days == d].mean()) for d in sorted(set(days))}}
    return out


def final(args) -> int:
    r3.require_frozen()
    from library.open_world_attrib import gold_entity, service_of

    frozen = json.loads((r3.NEW / "frozen.json").read_text(encoding="utf-8"))
    old_frozen = json.loads((r3.OLD / "frozen.json").read_text(encoding="utf-8"))
    old_models = at_old_root(f2.stack_models, old_frozen["gate"], old_frozen["arm"])
    cases = development_cases(frozen["gates"])
    models = {v: fit_models(cases, v) for v in VARIANTS}
    injection, found = {}, defaultdict(dict)
    for dataset in r2.TYPES:
        config, test = r2.load_split(dataset, "test")
        injection.update(r2.injection_ids(
            [*r2.load_split(dataset, "train")[1], *r2.load_split(dataset, "val")[1], *test]))
        gold = {g.sample_id: service_of(gold_entity(r["label"])[0])
                for r, g in test if g.gt_is_anomaly}
        for name, lists in entity_lists("test", dataset, test, config).items():
            found[name].update({i: gold[i] in entry[:1] for i, entry in lists.items()})
    points, draws, info, saved = {}, {}, {}, []
    jobs = [(n, fold, frozen, old_frozen, old_models, models, injection, dict(found),
             args.resamples) for n, fold in enumerate(r2.FOLDS.values())]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for key, *parts in executor.map(evaluate_fold, jobs):
            points[key], draws[key], info[key], rows = parts
            saved += rows
    systems = list(next(iter(points.values())))

    def pool(keys, source):
        groups = defaultdict(list)
        for key in keys:
            groups[info[key]["dataset"]].append(key)
        return {n: np.mean([np.mean([source[k][n] for k in ks], axis=0)
                            for ks in groups.values()], axis=0) for n in systems}

    groups = {r: [k for k, f in info.items() if f["role"] == r] for r in ("clean", "dev")}
    for dataset in r2.TYPES:
        groups[f"clean/{dataset}"] = [k for k in groups["clean"] if info[k]["dataset"] == dataset]
    groups.update({k: [k] for k in info})
    report = {"frozen": frozen, "folds": info, "metrics": METRICS, "groups": {}}
    rivals = ("router", "route1.1", "route2", "route2_loose", "router_multiday", "gate+router",
              "gate+stack0", "gate+stack0nn")
    for group, keys in groups.items():
        point, sample = pool(keys, points), pool(keys, draws)
        entry = {n: {m: [float(point[n][j]), *np.percentile(sample[n][:, j], [2.5, 97.5])]
                     for j, m in enumerate(METRICS)} for n in systems}
        for pivot in PIVOTS:
            entry[f"{pivot}_minus"] = {n: {
                m: [float(point[pivot][j] - point[n][j]),
                    *np.percentile(sample[pivot][:, j] - sample[n][:, j], [2.5, 97.5])]
                for j, m in enumerate(METRICS)} for n in rivals}
        report["groups"][group] = entry
        if group in info:
            continue
        print(f"\n{group}\n{'system':16s} " + " ".join(f"{m:>13s}" for m in METRICS))
        for name in systems:
            print(f"{name:16s} " + " ".join(f"{100 * entry[name][m][0]:13.1f}" for m in METRICS))
        if "/" not in group:
            for pivot in PIVOTS:
                for name in rivals:
                    print(f"{pivot} - {name:13s} " + "  ".join(
                        "{} {:+.1f} [{:+.1f},{:+.1f}]".format(m, *(100 * v for v in row))
                        for m, row in entry[f"{pivot}_minus"][name].items()))
    print("\nunused days, mean over the folds of a dataset")
    for dataset in r3.MULTI_DAY:
        keys = [k for k in info if info[k]["dataset"] == dataset]
        for name in ("router", "route2", "router_multiday", "route3"):
            rows = [info[k]["fresh"][name] for k in keys]
            print(f"{dataset} {name:16s} fpr {100 * np.mean([r['fpr'] for r in rows]):.1f} "
                  f"ad_f1 {100 * np.mean([r['ad_f1'] for r in rows]):.1f}  " + " ".join(
                      f"{d}:{100 * np.mean([r['per_day'][d] for r in rows]):.1f}"
                      for d in rows[0]["per_day"]))
    (r3.NEW / "final.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    r2.write_rows(r3.NEW / "final_predictions.jsonl", saved)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("select", "final"))
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    return select(args) if args.stage == "select" else final(args)


if __name__ == "__main__":
    sys.exit(main())
