"""Paired bootstrap for the Route 1 LOFO comparisons (CPU, reads saved predictions only).

    python scripts/analysis/open_world_bootstrap.py [--draws 5000] [--seed 0]

Every system is scored on the same resampled D_test windows; a draw is the mean over the
three LOFO groups. ``escalate_all`` calls every window the gate does not clear an anomaly
without any LLM, so it isolates what the LLM adds to detection.
Writes results/lib/ow_bootstrap.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_plan as ow  # noqa: E402  (sets the experiment environment)

# name -> (prediction set, how the gate is applied)
SYSTEMS = {
    "b0": ("b0", "none"),
    "escalate_all": ("ow", "escalate"),
    "base+gate": ("base", "gate"),
    "prev": ("prev", "none"),
    "prev+gate": ("prev", "gate"),
    "ow+gate": ("ow", "gate"),
    "ow_bal+gate": ("ow_bal", "gate"),
}
PAIRS = (
    ("ow+gate", "b0"), ("ow+gate", "escalate_all"), ("ow+gate", "base+gate"),
    ("ow+gate", "prev+gate"), ("ow+gate", "prev"), ("ow_bal+gate", "ow+gate"),
    ("ow_bal+gate", "prev+gate"),
)
METRICS = ("ad_f1", "seen_ati_acc", "unseen_ati_acc")


def load_group(key):
    from knowledge.eg_lite import EvidenceGraph
    from library.metrics import load_preds
    from library.open_world_gate import OpenWorldGate, decide_graphs, discriminative_rules
    from library.router import Router

    old, new = ow.OLD[key], ow.NEW[key]
    _, unseen = ow.plan.seen_unseen(new, new.dataset)
    with (new.run_dir / "eg_test.jsonl").open(encoding="utf-8") as handle:
        graphs = [EvidenceGraph.from_dict(json.loads(line)) for line in handle]
    decisions = decide_graphs(
        OpenWorldGate.load(new.run_dir / "open_world_gate.json"), graphs,
        Router.load(new.run_dir / "router.json"),
        discriminative_rules(new.run_dir / "knowledge_rules.json"))
    folders = {
        "b0": old.run_dir / "b0",
        "base": ow.plan.RESULTS / f"lofo_base_{new.dataset}" / "b2",
        "prev": old.run_dir / "withcard_ep2",
        "ow": new.run_dir / "withcard_ep2",
        "ow_bal": ow.NEW[key + "_bal"].run_dir / "withcard_ep2",
    }
    preds = {name: {p.sample_id: p for p in load_preds(folder / "preds_test_self.jsonl")}
             for name, folder in folders.items()}
    return set(unseen), decisions, preds


def outcomes(preds, decisions, unseen, mode):
    """Per-window columns: tp, fp, fn, seen, unseen, seen type correct, unseen type correct."""
    rows = []
    for decision in decisions:
        pred = preds[decision.sample_id]
        flagged, kind = bool(pred.pred_is_anomaly), pred.pred_type
        if mode == "escalate":
            flagged, kind = decision.branch != "guard_normal", None
        elif mode == "gate" and decision.branch == "guard_normal":
            flagged, kind = False, None
        truth = bool(pred.gt_is_anomaly)
        new = truth and pred.gt_type in unseen
        correct = truth and flagged and kind == pred.gt_type
        rows.append((flagged and truth, flagged and not truth, truth and not flagged,
                     truth and not new, new, correct and not new, correct and new))
    return np.array(rows, dtype=float)


def score(weights, rows):
    tp, fp, fn, seen, unseen, seen_ok, unseen_ok = np.moveaxis(weights @ rows, -1, 0)
    return np.stack([2 * tp / (2 * tp + fp + fn), seen_ok / seen, unseen_ok / unseen], -1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    rng = np.random.default_rng(args.seed)
    points = {name: [] for name in SYSTEMS}
    draws = {name: [] for name in SYSTEMS}
    for key in ow.KEYS:
        unseen, decisions, preds = load_group(key)
        size = len(decisions)
        weights = rng.multinomial(size, np.ones(size) / size, size=args.draws).astype(float)
        for name, (source, mode) in SYSTEMS.items():
            rows = outcomes(preds[source], decisions, unseen, mode)
            points[name].append(score(np.ones(size), rows))
            draws[name].append(score(weights, rows))

    def pack(values):
        return {m: round(100 * float(v), 1) for m, v in zip(METRICS, values)}

    result = {"draws": args.draws, "seed": args.seed, "systems": {}, "differences": {}}
    for name in SYSTEMS:
        result["systems"][name] = pack(np.mean(points[name], axis=0))
        print(f"[ow] {name:14s} {result['systems'][name]}")
    for left, right in PAIRS:
        delta = np.mean(draws[left], axis=0) - np.mean(draws[right], axis=0)
        low, high = np.percentile(delta, [2.5, 97.5], axis=0)
        entry = {"diff": pack(np.mean(points[left], axis=0) - np.mean(points[right], axis=0)),
                 "low": pack(low), "high": pack(high)}
        result["differences"][f"{left} - {right}"] = entry
        print(f"[ow] {left} - {right}: " + ", ".join(
            f"{m} {entry['diff'][m]:+.1f} [{entry['low'][m]:+.1f}, {entry['high'][m]:+.1f}]"
            for m in METRICS))
    out = ow.plan.RESULTS / "ow_bootstrap.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[ow] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
