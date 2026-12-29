"""Route 1: open-world gate plus a slow-path LLM retrained on hard NORMALs (LOFO only).

    python scripts/pipeline/open_world_plan.py prep          # CPU: run dirs, graphs, libraries,
                                                             # routers, P1 rules, gate, D_val audit
    python scripts/pipeline/open_world_plan.py s4 SRC        # GPU: SFT targets
    python scripts/pipeline/open_world_plan.py check SRC     # audit of the SFT training text
    python scripts/pipeline/open_world_plan.py eval SRC EP CARD   # GPU: CARD is nocard | withcard
    python scripts/pipeline/open_world_plan.py zfix SRC      # GPU: src25 | src22 on one target with
                                                             # the floored z_norm (TODO optional-1)
    python scripts/pipeline/open_world_plan.py report        # gate x predictions table

SRC is lofoa | lofob | lofoc, or the same with ``_bal``. The plain arm drops every NORMAL the
gate handles (``--skip-guard-normals``), which leaves about 0.05 NORMAL per anomaly. The
``_bal`` arm keeps the hardest NORMALs up to one per anomaly.

Stages skip outputs that already exist. Splits and norm stats are those of the previous
LOFO round (scripts/pipeline/xfer_plan.py), so its predictions stay comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import xfer_plan as plan  # noqa: E402  (sets the experiment environment)

KEYS = ("lofoa", "lofob", "lofoc")
OLD: Dict[str, plan.Source] = {k: plan.SOURCES[k] for k in KEYS}
NEW: Dict[str, plan.Source] = {
    k + suffix: s._replace(key=k + suffix, run_dir=plan.RESULTS / f"{prefix}_{s.run_dir.name}")
    for suffix, prefix in (("", "ow"), ("_bal", "ow_bal")) for k, s in OLD.items()
}
SHARED = ("split_manifest.json", "metric_norm_stats.json", "eg.jsonl", "eg_test.jsonl",
          "library_it0.json", "router.json", "router_fold0.json", "router_fold1.json",
          "knowledge_rules.json", "open_world_gate.json")
OW_TARGETS = plan.RESULTS / "ow_targets"
ZFIX = {"src25": "aiops2021", "src22": "aiops2025"}
QUANTILE, TAU_NORM, TAU_SEEN, TAU_ENT, TAU_OOD = "99.5", "0.85", "0.85", "0.35", "0.50"


def full_library(dataset: str) -> pathlib.Path:
    return OW_TARGETS / dataset / "library_full.json"


def prep_group(key: str) -> None:
    old, new = OLD[key], NEW[key]
    run = new.run_dir
    seen_dir = run / "router_seen"
    seen_dir.mkdir(parents=True, exist_ok=True)
    for name in ("split_manifest.json", "metric_norm_stats.json"):
        shutil.copy(old.run_dir / name, run / name)
        shutil.copy(old.run_dir / "router_seen" / name, seen_dir / name)
    stats = run / "metric_norm_stats.json"
    if not (run / "eg.jsonl").exists():
        plan.sh("-m", "knowledge.eg_lite", "--dataset", new.dataset, "--split", "train",
                "--manifest", run / "split_manifest.json", "--norm-stats", stats,
                "--out", run / "eg.jsonl", "--profile", plan.PROFILE)
    if not (run / "eg_test.jsonl").exists():
        plan.sh("-m", "knowledge.eg_lite", "--dataset", new.dataset, "--split", "test",
                "--manifest", plan.TARGETS / new.dataset / "split_manifest.json",
                "--norm-stats", stats, "--out", run / "eg_test.jsonl",
                "--profile", plan.PROFILE)
    plan.build_library(run, new.dataset, new.types, "library_it0.json")

    # Router and P1 rules see neither held-out windows nor D_test.
    kept = {e["sample_id"] for e in json.loads(
        (seen_dir / "split_manifest.json").read_text(encoding="utf-8"))["entries"]}
    with (run / "eg.jsonl").open(encoding="utf-8") as reader:
        lines = [line for line in reader if json.loads(line)["sample_id"] in kept]
    (seen_dir / "eg.jsonl").write_text("".join(lines), encoding="utf-8")
    shutil.copy(run / "library_it0.json", seen_dir / "library_it0.json")
    plan.fit_router(seen_dir)
    if not (seen_dir / "knowledge_rules.json").exists():
        plan.sh("-m", "library.knowledge_rules", "--run-dir", seen_dir,
                "--profile", plan.PROFILE, "--stage", "fit")
    for name in ("router.json", "router_fold0.json", "router_fold1.json",
                 "knowledge_rules.json"):
        shutil.copy(seen_dir / name, run / name)
    plan.sh("-m", "library.open_world_gate", "--stage", "fit", "--run-dir", run,
            "--quantile", QUANTILE, "--tau-norm", TAU_NORM, "--tau-seen", TAU_SEEN,
            "--tau-ent", TAU_ENT, "--tau-ood", TAU_OOD)
    plan.sh("-m", "library.open_world_gate", "--stage", "audit-val", "--run-dir", run,
            "--unseen-types", plan.csv(new.held_out))


def prep(only: str = "") -> None:
    for dataset in sorted({s.dataset for s in NEW.values()}):
        target = OW_TARGETS / dataset
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(plan.TARGETS / dataset / "split_manifest.json",
                    target / "split_manifest.json")
        plan.build_library(target, dataset, plan.TYPES[dataset], "library_full.json")
    for key in ([only] if only else KEYS):
        prep_group(key)
        # Both arms share the gate and every input; only the NORMAL filter differs.
        balanced = NEW[key + "_bal"].run_dir
        balanced.mkdir(parents=True, exist_ok=True)
        for name in SHARED:
            shutil.copy(NEW[key].run_dir / name, balanced / name)
        for arm in (key, key + "_bal"):
            plan.sh(*s4_command(arm), "--stage", "blind", "--dry-run")


def s4_command(key: str) -> List[object]:
    source = NEW[key]
    skip = [] if key.endswith("_bal") else ["--skip-guard-normals"]
    return [
        *plan.s4_command(source, "ours"), *skip, "--guard-p-thr", TAU_NORM,
        "--open-world-gate", source.run_dir / "open_world_gate.json",
        "--max-normal-ratio", "1.0",
    ]


def run_s4(key: str) -> None:
    run = NEW[key].run_dir
    if (run / "sft_stats.json").exists():
        print(f"[ow] S4 {key} already done")
        return
    stage = "targets" if (run / "blind_rollouts.jsonl").exists() else "all"
    plan.sh(*s4_command(key), "--stage", stage)


def check(key: str) -> int:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "checks"))
    import check_xfer

    plan.SOURCES.update(NEW)
    check_xfer.check_s4(key, "ours")
    stats = json.loads((NEW[key].run_dir / "sft_stats.json").read_text(encoding="utf-8"))
    kept = stats["s4_normal_filter"]
    check_xfer.check(kept["kept_normals"] <= kept["kept_anomalies"], f"balance {kept}")
    return 1 if check_xfer.FAILURES else 0


def eval_command(key: str, epoch: int, card: str) -> List[object]:
    source = NEW[key]
    with_card = card == "withcard"
    seen, unseen = plan.seen_unseen(source, source.dataset)
    return plan.eval_command(plan.Eval(
        key, source.dataset, source.run_dir / f"{card}_ep{epoch}", f"ow_{card}_ep{epoch}",
        key, "tuned",
        full_library(source.dataset) if with_card else source.run_dir / "library_it0.json",
        plan.TYPES[source.dataset] if with_card else source.types,
        seen, unseen, source.run_dir / "metric_norm_stats.json",
    ))


def run_eval(key: str, epoch: int, card: str) -> None:
    marker = plan.CKPT / f"ow_{key}" / f"MERGED_ep{epoch}"
    plan.sh(*eval_command(key, epoch, card),
            "--model", marker.read_text(encoding="utf-8").strip())


def run_zfix(key: str) -> None:
    source, target = plan.SOURCES[key], ZFIX[key]
    item = next(i for i in plan.evaluations()
                if i.src == key and i.target == target and i.system == "ours_ep2")
    item = item._replace(out_dir=plan.RESULTS / f"ow_zfix_{source.key}_to_{target}" / "ours_ep2")
    marker = plan.CKPT / f"xfer_{key}_ours" / "MERGED_ep2"
    plan.sh(*plan.eval_command(item), "--model", marker.read_text(encoding="utf-8").strip())


def report() -> None:
    from knowledge.eg_lite import EvidenceGraph
    from library.metrics import evaluate_seen_unseen, load_preds
    from library.open_world_gate import (
        OpenWorldGate, branch_summary, combine_open_world_predictions, decide_graphs,
        discriminative_rules,
    )
    from library.router import Router

    table: List[Dict[str, Any]] = []
    for key in KEYS:
        old, new = OLD[key], NEW[key]
        seen, unseen = plan.seen_unseen(new, new.dataset)
        with (new.run_dir / "eg_test.jsonl").open(encoding="utf-8") as handle:
            graphs = [EvidenceGraph.from_dict(json.loads(line)) for line in handle]
        router = Router.load(new.run_dir / "router.json")
        rules = discriminative_rules(new.run_dir / "knowledge_rules.json")
        gates = {}
        for name in ("full", "router_only"):
            gate = OpenWorldGate.load(new.run_dir / "open_world_gate.json")
            if name == "router_only":
                gate.tau_ood = float("inf")
            gates[name] = decide_graphs(gate, graphs, router, rules)
        base = plan.RESULTS / f"lofo_base_{new.dataset}"
        systems = {
            "b0": old.run_dir / "b0", "b1_base_single": base / "b1", "b2_base_lib": base / "b2",
            "b3_sft_single": old.run_dir / "b3",
            **{f"prev_{c}_ep{e}": old.run_dir / f"{c}_ep{e}"
               for e in (1, 2) for c in ("nocard", "withcard")},
            **{f"{arm}_{c}_ep{e}": NEW[key + suffix].run_dir / f"{c}_ep{e}"
               for arm, suffix in (("ow", ""), ("ow_bal", "_bal"))
               for e in (1, 2) for c in ("nocard", "withcard")},
        }
        for system, directory in systems.items():
            path = directory / "preds_test_self.jsonl"
            if not path.exists():
                continue
            preds = load_preds(path)
            offered = new.types if "nocard" in system else plan.TYPES[new.dataset]
            table.append({"group": key, "system": system, "gate": "none",
                          "seen_confident": "-", "llm_calls_saved_rate": 0.0,
                          **evaluate_seen_unseen(preds, seen, unseen, offered)})
            if system == "b0":
                continue
            by_id = {p.sample_id: p for p in preds}
            for gate_name, decisions in gates.items():
                for source in ("llm", "router"):
                    row = combine_open_world_predictions(
                        decisions, by_id, seen, unseen, offered, source)
                    row["branches"] = branch_summary(decisions, graphs, unseen)
                    table.append({"group": key, "system": system, "gate": gate_name,
                                  "seen_confident": source, **row})
    out = plan.RESULTS / "ow_report.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    keys = ("ad_f1", "ati_acc", "seen_ati_acc", "unseen_ad_recall", "unseen_ati_acc",
            "llm_calls_saved_rate")
    print("| group | system | gate | seen_confident | " + " | ".join(keys) + " |")
    print("|" + "---|" * (4 + len(keys)))
    for row in table:
        print(f"| {row['group']} | {row['system']} | {row['gate']} | {row['seen_confident']} | "
              + " | ".join("-" if row[k] is None else f"{100 * row[k]:.1f}" for k in keys) + " |")
    print(f"[ow] wrote {out} ({len(table)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prep").add_argument("only", nargs="?", default="", choices=("", *KEYS))
    sub.add_parser("report")
    for name in ("s4", "check", "dir", "eval"):
        stage = sub.add_parser(name)
        stage.add_argument("source", choices=sorted(NEW))
        if name == "eval":
            stage.add_argument("epoch", type=int, choices=(1, 2))
            stage.add_argument("card", choices=("nocard", "withcard"))
    zfix = sub.add_parser("zfix")
    zfix.add_argument("source", choices=sorted(ZFIX))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "prep":
        prep(args.only)
    elif args.stage == "dir":
        print(NEW[args.source].run_dir)
    elif args.stage == "s4":
        run_s4(args.source)
    elif args.stage == "check":
        return check(args.source)
    elif args.stage == "eval":
        run_eval(args.source, args.epoch, args.card)
    elif args.stage == "zfix":
        run_zfix(args.source)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
