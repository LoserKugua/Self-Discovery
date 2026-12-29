"""Route 1.1 zero-retrain diagnosis: digest, card, gate and injector-log effects (CPU).

    python scripts/analysis/open_world_v2_diag.py [--draws 5000] [--seed 0]

Reads the saved base-model predictions of the previous and the IMP-032 prompts, applies the
previous / drift-pruned / no-envelope gates offline, and compares them on the same D_test
windows with a paired bootstrap. Writes results/lib/ow_v2_diag.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_plan as ow  # noqa: E402  (sets the experiment environment)
from scripts.analysis.open_world_bootstrap import METRICS, outcomes, score  # noqa: E402

KEYS = ("ad_f1", "ati_acc", "seen_ati_acc", "unseen_ad_recall", "unseen_ati_acc",
        "llm_calls_saved_rate")
QUIET = "all families quiet"


def read_preds(folder):
    from library.metrics import load_preds

    return {p.sample_id: p for p in load_preds(folder / "preds_test_self.jsonl")}


def decisions_for(run_dir):
    """Decisions of the full gate and of the same gate without the NORMAL envelope."""
    from knowledge.eg_lite import EvidenceGraph, graph_vector_for_dimensions
    from library.open_world_gate import OpenWorldGate, any_rule_fired, discriminative_rules
    from library.router import Router

    with (run_dir / "eg_test.jsonl").open(encoding="utf-8") as handle:
        graphs = [EvidenceGraph.from_dict(json.loads(line)) for line in handle]
    router = Router.load(run_dir / "router.json")
    rules = discriminative_rules(run_dir / "knowledge_rules.json")
    inputs = [(g, router.probabilities(graph_vector_for_dimensions(g, router.dimension_names)),
               any_rule_fired(rules, g)) for g in graphs]
    result = []
    for envelope in (True, False):
        gate = OpenWorldGate.load(run_dir / "open_world_gate.json")
        if not envelope:
            gate.tau_ood = float("inf")
        result.append((graphs, [gate.decide(g.sample_id, g, probs, p1_disc_fired=fired)
                                for g, probs, fired in inputs]))
    return result


def pct(value):
    return "-" if value is None else f"{100 * value:.1f}"


def false_positives(preds):
    normal = [p for p in preds.values() if not p.gt_is_anomaly]
    kinds = collections.Counter(str(p.pred_type) for p in normal if p.pred_is_anomaly)
    return {"normal": len(normal), "fp": sum(kinds.values()), "fp_types": dict(kinds.most_common())}


def quiet_split(folder, preds):
    """How often the model still flags windows whose digest says that nothing rose."""
    table = collections.defaultdict(collections.Counter)
    path = next((folder / "eval_data").glob("*_lib_test_self.jsonl"))
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            pred = preds[row["sample_id"]]
            group = "NORMAL" if not pred.gt_is_anomaly else str(pred.gt_type)
            state = "quiet" if QUIET in row["input"] else "loud"
            table[group][state] += 1
            table[group][state + "_flagged"] += bool(pred.pred_is_anomaly)
    return {k: dict(v) for k, v in sorted(table.items())}


def lofo_group(key):
    from library.metrics import evaluate_seen_unseen
    from library.open_world_gate import branch_summary, combine_open_world_predictions

    results = ow.plan.RESULTS
    old, new = ow.OLD[key], ow.NEW[key]
    seen, unseen = ow.plan.seen_unseen(new, new.dataset)
    offered = ow.plan.TYPES[new.dataset]
    v2 = results / f"ow_v2_{old.run_dir.name}"
    folders = {"old": results / f"lofo_base_{new.dataset}" / "b2", "v2": v2 / "base_withcard"}
    # The relaxed H_CODE card only exists for aiops2025.
    card = results / f"ow_v2_olddigest_{new.dataset}" / "base_withcard"
    if card.exists():
        folders["old+card"] = card
    noinj = results / f"ow_v2_noinj_{old.run_dir.name}"
    if noinj.exists():
        folders["v2 noinj"] = noinj / "base_withcard"
    preds = {name: read_preds(folder) for name, folder in folders.items()}
    gates = {}
    gates["old"], gates["old no-env"] = decisions_for(new.run_dir)
    gates["v2"], gates["v2 no-env"] = decisions_for(v2)
    combos = [("old", "old"), ("old", "old no-env"), ("old", "v2"), ("v2", "old"), ("v2", "v2"),
              ("v2", "v2 no-env")]
    if noinj.exists():
        gates["v2 noinj"] = decisions_for(noinj)[0]
        combos.append(("v2 noinj", "v2 noinj"))
    if "old+card" in folders:
        combos.append(("old+card", "old"))

    rows = []
    for name, items in preds.items():
        rows.append({"group": key, "preds": name, "gate": "none", "seen_confident": "-",
                     "llm_calls_saved_rate": 0.0,
                     **evaluate_seen_unseen(list(items.values()), seen, unseen, offered)})
    for name, gate in combos:
        graphs, decisions = gates[gate]
        for source in ("llm", "router"):
            row = combine_open_world_predictions(
                decisions, preds[name], seen, unseen, offered, source)
            row["branches"] = branch_summary(decisions, graphs, unseen)
            rows.append({"group": key, "preds": name, "gate": gate, "seen_confident": source,
                         **row})
    detail = {
        "false_positives": {n: false_positives(p) for n, p in preds.items()},
        "quiet": {n: quiet_split(folders[n], preds[n]) for n in folders if n.startswith("v2")},
        "unseen_predictions": {
            n: {t: dict(collections.Counter(
                str(p.pred_type) if p.pred_is_anomaly else "NORMAL"
                for p in items.values() if p.gt_type == t).most_common()) for t in unseen}
            for n, items in preds.items()},
        "guarded_by_type": {
            g: {t: sum(d.branch == "guard_normal" for d in dec
                       if preds["v2"][d.sample_id].gt_type == t) for t in unseen}
            for g, (_, dec) in gates.items()},
    }
    matrices = {}
    for label, name, gate, mode in (
            ("old", "old", "old", "none"), ("v2", "v2", "v2", "none"),
            ("old+gate", "old", "old", "gate"), ("old+v2 gate", "old", "v2", "gate"),
            ("v2+gate", "v2", "v2", "gate"), ("v2+no-env", "v2", "v2 no-env", "gate"),
            ("escalate_all v2", "v2", "v2", "escalate"),
            ("escalate_all no-env", "v2", "v2 no-env", "escalate")):
        matrices[label] = outcomes(preds[name], gates[gate][1], set(unseen), mode)
    return rows, detail, matrices


def cross_system():
    from library.metrics import evaluate_seen_unseen

    results, table = ow.plan.RESULTS, {}
    for key, target in ow.ZFIX.items():
        source = ow.plan.SOURCES[key]
        item = next(i for i in ow.plan.evaluations()
                    if i.src == key and i.target == target and i.system == "ours_ep2")
        folders = {"old": item.out_dir, "v2": results / f"ow_zfix_v2_{source.key}_to_{target}" / "ours_ep2"}
        for name, folder in folders.items():
            preds = read_preds(folder)
            metrics = evaluate_seen_unseen(list(preds.values()), item.seen, item.unseen, item.allowed)
            table[f"{key}->{target} {name}"] = {
                **{k: metrics[k] for k in ("tp", "fp", "fn", "tn", "ad_f1", "ati_acc",
                                           "seen_ati_acc", "unseen_ati_acc")},
                "false_positives": false_positives(preds)}
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    rng = np.random.default_rng(args.seed)
    rows, details, points, draws = [], {}, collections.defaultdict(list), collections.defaultdict(list)
    with ProcessPoolExecutor(len(ow.KEYS) + 1) as pool:
        groups = {key: pool.submit(lofo_group, key) for key in ow.KEYS}
        cross_job = pool.submit(cross_system)
        groups = {key: job.result() for key, job in groups.items()}
        cross = cross_job.result()
    for key in ow.KEYS:
        found, details[key], matrices = groups[key]
        rows += found
        size = len(next(iter(matrices.values())))
        weights = rng.multinomial(size, np.ones(size) / size, size=args.draws).astype(float)
        for name, matrix in matrices.items():
            points[name].append(score(np.ones(size), matrix))
            draws[name].append(score(weights, matrix))
    pairs = (("v2", "old"), ("v2+gate", "old+gate"), ("old+v2 gate", "old+gate"),
             ("v2+gate", "old+v2 gate"), ("v2+gate", "escalate_all v2"),
             ("v2+no-env", "escalate_all no-env"), ("v2+gate", "v2+no-env"))
    diffs = {}
    for left, right in pairs:
        delta = np.mean(draws[left], axis=0) - np.mean(draws[right], axis=0)
        low, high = np.percentile(delta, [2.5, 97.5], axis=0)
        point = np.mean(points[left], axis=0) - np.mean(points[right], axis=0)
        diffs[f"{left} - {right}"] = {
            m: [round(100 * float(v[i]), 1) for v in (point, low, high)] for i, m in enumerate(METRICS)}
    out = ow.plan.RESULTS / "ow_v2_diag.json"
    out.write_text(json.dumps({"rows": rows, "details": details, "differences": diffs,
                               "systems": {n: [round(100 * float(x), 1) for x in np.mean(p, axis=0)]
                                           for n, p in points.items()},
                               "cross_system": cross}, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print("| group | preds | gate | seen_confident | " + " | ".join(KEYS) + " | tp | fp | fn |")
    print("|" + "---|" * (7 + len(KEYS)))
    for r in rows:
        print(f"| {r['group']} | {r['preds']} | {r['gate']} | {r['seen_confident']} | "
              + " | ".join(pct(r[k]) for k in KEYS) + f" | {r['tp']} | {r['fp']} | {r['fn']} |")
    for name, value in diffs.items():
        print(f"[ow] {name}: {value}")
    for name, value in cross.items():
        print(f"[ow] {name}: {value}")
    print(f"[ow] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
