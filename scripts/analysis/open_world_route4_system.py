"""Route 4 end to end: a detector and an attribution step built from the same few tickets.

    python scripts/analysis/open_world_route4_system.py dev
    python scripts/analysis/open_world_route4_system.py test

The detector saw the normal windows of D_tr and the tickets only (``open_world_route4_rl.py
detect``). A window raises an alarm when its novelty score passes a quantile of the training
normals or, with ``argmax``, when the ticket router prefers a fault. One gate serves all
targets, since a new system has no labels to choose one: ``dev`` ranks the gates on the
held-out injections of aiops2022 and the D_val normals, ``test`` reads the choice from
``results/lib/r4/frozen.json``.

The type comes from the ticket router, from the nearest ticket window or from the language
model; the component from the largest metric deviation or from the language model. Type and
joint scores are shares of all fault windows, so a missed fault counts as wrong. They are
averaged over fault types, then over seeds. ``saved`` is the share of windows without an alarm.
Writes ``results/lib/r4/system_<part>.json``.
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
sys.path.insert(0, str(REPO_ROOT / "scripts" / "analysis"))

import open_world_route4_eval as ev  # noqa: E402  (sets the experiment environment)

r4 = ev.r4
SCORES = ("env", "maha", "iforest", "knn", "mix_unsup", "mix_env_knn", "mix_all", "mix_det_knn")
QUANTILES = (0.95, 0.96, 0.97, 0.98, 0.99, 1.0)
METRICS = ("ad_f1", "fpr", "detected", "saved", "type", "entity", "joint")
SEEDS = {k: [s for kk, s in r4.RUN_TICKETS if kk == k] or [0] for k in r4.STEPS}


def detector_rows(part, dataset, k, seed):
    path = r4.ROOT / "detect" / part / f"{dataset}-k{k}-s{seed}.jsonl"
    return r4.read_rows(path) if path.exists() else None


def alarms(rows, gate):
    score, quantile, router = gate
    flag = np.array([r["s"][score] > quantile for r in rows])
    if router:
        flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
    return flag


def router_type(row):
    from library.open_world_gate import STRATEGY_TO_FAMILY

    faults = {k: v for k, v in row["p"].items() if k != "H_NORM"}
    return STRATEGY_TO_FAMILY[max(faults, key=faults.get)]


def language_model(part, dataset, tag, mode):
    """``{window: (component, type)}`` of the greedy answers."""
    from library.open_world_attrib import ENTITY_TAG, TYPE_TAG

    path = r4.ROOT / "prompts" / dataset / part / f"{mode}.{tag}.out.jsonl"
    if not path.exists():
        return None
    out = {}
    for row in r4.read_rows(path):
        text = row["texts"][0].split("</think>")[-1]
        entity, kind = ENTITY_TAG.findall(text), TYPE_TAG.findall(text)
        out[row["id"]] = (entity[-1] if entity else "",
                          kind[-1].upper().strip("*` ") if kind else "")
    return out


def normal_ratio(dataset):
    entries = json.loads((r4.r2.data_dir(dataset) / "split_manifest.json").read_text())["entries"]
    test = [e for e in entries if e["split"] == "test"]
    faults = sum(e["label_has_anomaly"] for e in test)
    return (len(test) - faults) / faults


def measure(rows, flag, kinds, names, metas, ratio):
    """Scores at the normal-to-fault ratio of the shipped test set of the dataset."""
    from library.xfer_rl_reward import is_true_entity

    of = np.array([r["type"] for r in rows])
    fault = of != "NORMAL"
    fpr, hit = flag[~fault].mean(), flag[fault].mean()
    ids = [r["id"] for r in rows]
    right_type = np.array([f and k == t for f, k, t in zip(flag, kinds, of)])
    right_name = np.array([bool(f and t != "NORMAL" and is_true_entity(n, metas[i]))
                           for f, n, t, i in zip(flag, names, of, ids)])

    def mean(values):
        return np.mean([values[of == t].mean() for t in np.unique(of[fault])])

    return [2 * hit / (2 * hit + ratio * fpr + 1 - hit), fpr, mean(flag),
            1 - (hit + ratio * fpr) / (1 + ratio), mean(right_type), mean(right_name),
            mean(right_type & right_name)]


def systems(part, dataset, k, seed, rows, frozen):
    """``{name: (types, components)}`` for the windows of ``rows``."""
    deviating = ev.max_z(dataset, part)
    router = [router_type(r) for r in rows]
    near = [r["near"] for r in rows]
    largest = [(deviating.get(r["id"]) or [""])[0] for r in rows]
    out = {"router + max-z": (router, largest), "nearest + max-z": (near, largest)}
    for source in r4.SOURCES:
        if r4.NAMES[source] == dataset:
            continue
        for method in ("source", *r4.METHODS):
            variant = frozen["variant"].get(method, "")
            tag = f"src{source}" if method == "source" else \
                f"{source}-{ev.SHORT[dataset]}-{method}-k{k}-s{seed}{'-' + variant if variant else ''}"
            told = language_model(part, dataset, tag, frozen["mode"].get(method, "cot"))
            if told is None:
                continue
            names = [told.get(r["id"], ("", ""))[0] for r in rows]
            kinds = [told.get(r["id"], ("", ""))[1] for r in rows]
            out[f"{source}-{method}"] = (kinds, names)
            out[f"router + {source}-{method}"] = (router, names)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("dev", "test"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    path = r4.ROOT / "frozen.json"
    if args.part == "test":
        r4.require_frozen()
    frozen = json.loads(path.read_text()) if path.exists() else {"variant": {}, "mode": {
        "scratch": "direct", "cont": "direct"}}
    targets = [r4.DEV] if args.part == "dev" else ["aiops2021", "nezha", "aiops2025"]
    payload = {}
    if args.part == "dev":
        ratio, table = normal_ratio(r4.DEV), {}
        for score in SCORES:
            for quantile in QUANTILES:
                for router in (True, False):
                    values = []
                    for k in (3, 5):
                        for seed in SEEDS[k]:
                            rows = detector_rows("dev", r4.DEV, k, seed)
                            flag = alarms(rows, (score, quantile, router))
                            of = np.array([r["type"] != "NORMAL" for r in rows])
                            hit, fpr = flag[of].mean(), flag[~of].mean()
                            values.append([2 * hit / (2 * hit + ratio * fpr + 1 - hit), fpr, hit])
                    table[(score, quantile, router)] = np.mean(values, axis=0)
        order = sorted(table, key=lambda g: -table[g][0])
        payload["gates"] = [[*g, *np.round(100 * table[g], 1).tolist()] for g in order[:10]]
        for row in payload["gates"]:
            print("gate", row)
        frozen.setdefault("detector", list(order[0]))
    gate = frozen["detector"]
    for dataset in targets:
        ratio = normal_ratio(dataset)
        metas = {r["id"]: r["meta"] for r in ev.windows(dataset, args.part)}
        for k in r4.STEPS:
            pooled, fresh = defaultdict(list), []
            for seed in SEEDS[k]:
                everything = detector_rows(args.part, dataset, k, seed)
                if everything is None:
                    continue
                rows = [r for r in everything if r["origin"] == args.part]
                other = [r for r in everything if r["origin"] == "fresh"]
                flag = alarms(rows, gate)
                if other:
                    fresh.append(float(alarms(other, gate).mean()))
                for name, (kinds, names) in systems(
                        args.part, dataset, k, seed, rows, frozen).items():
                    pooled[name].append(measure(rows, flag, kinds, names, metas, ratio))
            if not pooled:
                continue
            entry = {name: dict(zip(METRICS, np.round(100 * np.mean(v, axis=0), 1).tolist()))
                     | {"seeds": len(v)} for name, v in pooled.items()}
            payload[f"{dataset} k={k}"] = {"fresh_fpr": round(100 * float(np.mean(fresh)), 1)
                                           if fresh else None, "systems": entry}
            first = next(iter(entry.values()))
            print(f"\n{dataset} k={k}: " + " ".join(f"{m}={first[m]}" for m in METRICS[:4])
                  + (f" fresh FPR={100 * np.mean(fresh):.1f}" if fresh else ""))
            for name, values in entry.items():
                print(f"  {name:26s} type={values['type']:5.1f} entity={values['entity']:5.1f} "
                      f"joint={values['joint']:5.1f}  seeds={values['seeds']}")
    out = r4.ROOT / f"system_{args.part}.json"
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[r4] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
