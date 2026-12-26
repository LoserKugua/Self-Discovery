"""Cross-dataset transfer and leave-one-fault-out (LOFO) experiments.

One file defines the source models, the evaluations and their directories:

    python scripts/pipeline/xfer_plan.py prep          # CPU: run dirs, libraries, routers,
                                                       # B0, prompt checks of every eval
    python scripts/pipeline/xfer_plan.py s4 SRC VAR    # GPU: SFT targets (VAR: ours | b3)
    python scripts/pipeline/xfer_plan.py eval GROUP    # GPU: the evaluations of one group
    python scripts/pipeline/xfer_plan.py groups        # list groups and their evaluations
    python scripts/pipeline/xfer_plan.py report        # seen / unseen summary table

Every stage skips outputs that already exist. All prompts run without router
information, without the P1 rule card and without calendar dates.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

ENV = {
    "LIB_P1_MODE": "1",
    "LIB_NO_P1_CARD": "1",
    "LIB_STRIP_DATES": "1",
    "LIB_HIDE_ROUTER_INFO": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
os.environ.update(ENV)

from library.prompts import ALLOWED_ANOMALY_TYPES_BY_DATASET as TYPES  # noqa: E402

PROFILE = "2gpu"
BASE_MODEL = "LLMs/Qwen3.5-9B"
RESULTS = pathlib.Path("results/lib")
TARGETS = RESULTS / "xfer_targets"
CKPT = pathlib.Path("checkpoints/Qwen3.5-9B-swift")
SHORT = {"aiops2021": "21", "aiops2022": "22", "aiops2025": "25", "nezha": "nezha"}


class Source(NamedTuple):
    key: str
    dataset: str
    run_dir: pathlib.Path
    held_out: Tuple[str, ...]
    targets: Tuple[str, ...]

    @property
    def lofo(self) -> bool:
        return bool(self.held_out)

    @property
    def types(self) -> Tuple[str, ...]:
        return tuple(t for t in TYPES[self.dataset] if t not in self.held_out)


SOURCES: Dict[str, Source] = {
    s.key: s
    for s in (
        Source("src25", "aiops2025", RESULTS / "xfer_src_aiops2025", (),
               ("aiops2021", "aiops2022", "nezha")),
        Source("srcnz", "nezha", RESULTS / "xfer_src_nezha", (),
               ("aiops2022", "aiops2021", "aiops2025")),
        Source("src22", "aiops2022", RESULTS / "xfer_src_aiops2022", (),
               ("aiops2021", "nezha", "aiops2025")),
        Source("lofoa", "aiops2025", RESULTS / "lofo_a_25_port_code",
               ("PORT_MISCONFIG", "CODE_ERROR"), ("aiops2025",)),
        Source("lofob", "aiops2025", RESULTS / "lofo_b_25_jvm_disk",
               ("JVM", "DISK"), ("aiops2025",)),
        Source("lofoc", "aiops2021", RESULTS / "lofo_c_21_jvm",
               ("JVM",), ("aiops2021",)),
    )
}


class Eval(NamedTuple):
    group: str
    target: str
    out_dir: pathlib.Path
    system: str
    src: str                    # source key or "base"
    model: str                  # "base" or "<src>:<variant>:<epoch>"
    library: pathlib.Path
    allowed: Tuple[str, ...]
    seen: Tuple[str, ...]
    unseen: Tuple[str, ...]
    norm_stats: Optional[pathlib.Path]


def pair_dir(source: Source, target: str) -> pathlib.Path:
    if source.lofo:
        return source.run_dir
    tag = {"src25": "25", "srcnz": "nezha", "src22": "22"}[source.key]
    return RESULTS / f"xfer_{tag}_to_{SHORT[target]}"


def seen_unseen(source: Source, target: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    seen = tuple(t for t in TYPES[target] if t in source.types)
    return seen, tuple(t for t in TYPES[target] if t not in source.types)


def target_library(target: str, single: bool = False) -> pathlib.Path:
    return TARGETS / target / ("library_single.json" if single else "library_full.json")


def lofo_norm_stats(target: str) -> pathlib.Path:
    """D_tr NORMAL scale of the dataset; holding out fault types leaves it unchanged."""
    source = next(s for s in SOURCES.values() if s.lofo and s.dataset == target)
    return source.run_dir / "metric_norm_stats.json"


def evaluations() -> List[Eval]:
    rows: List[Eval] = []
    # Base-model baselines depend on the target and its rendering only, so they run
    # once; the report applies each comparison's seen/unseen split to their preds.
    for target in TYPES:
        for system, single in (("b1", True), ("b2", False)):
            rows.append(Eval(
                f"base_{SHORT[target]}", target,
                RESULTS / f"xfer_base_to_{SHORT[target]}" / system, system, "base", "base",
                target_library(target, single), TYPES[target], TYPES[target], (), None,
            ))
    for target in ("aiops2025", "aiops2021"):
        for system, single in (("b1", True), ("b2", False)):
            rows.append(Eval(
                f"lofobase_{SHORT[target]}", target,
                RESULTS / f"lofo_base_{target}" / system, system, "base", "base",
                target_library(target, single), TYPES[target], TYPES[target], (),
                lofo_norm_stats(target),
            ))
    for source in SOURCES.values():
        for target in source.targets:
            seen, unseen = seen_unseen(source, target)
            base = pair_dir(source, target)
            norm = lofo_norm_stats(target) if source.lofo else None
            for epoch in (1, 2):
                group = f"{source.key}_ep{epoch}"
                model = f"{source.key}:ours:{epoch}"
                if source.lofo:
                    rows.append(Eval(
                        group, target, base / f"nocard_ep{epoch}", f"nocard_ep{epoch}",
                        source.key, model, source.run_dir / "library_it0.json",
                        source.types, seen, unseen, norm,
                    ))
                    rows.append(Eval(
                        group, target, base / f"withcard_ep{epoch}", f"withcard_ep{epoch}",
                        source.key, model, target_library(target), TYPES[target],
                        seen, unseen, norm,
                    ))
                else:
                    rows.append(Eval(
                        group, target, base / f"ours_ep{epoch}", f"ours_ep{epoch}",
                        source.key, model, target_library(target), TYPES[target],
                        seen, unseen, norm,
                    ))
            rows.append(Eval(
                f"{source.key}_b3", target, base / "b3", "b3", source.key,
                f"{source.key}:b3:2", target_library(target, single=True),
                TYPES[target], seen, unseen, norm,
            ))
    return rows


def sh(*args: object) -> None:
    command = [sys.executable, *[str(a) for a in args]]
    print("[xfer] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def csv(values: Sequence[str]) -> str:
    return ",".join(values)


def model_path(ref: str) -> str:
    if ref == "base":
        return BASE_MODEL
    source, variant, epoch = ref.split(":")
    # XFER_SMOKE=1 evaluates the weights of a trial training run.
    prefix = "xfer_smoke" if os.environ.get("XFER_SMOKE") else "xfer"
    marker = CKPT / f"{prefix}_{source}_{variant}" / f"MERGED_ep{epoch}"
    return marker.read_text(encoding="utf-8").strip()


def build_library(run_dir: pathlib.Path, dataset: str, types: Sequence[str],
                  name: str, global_only: bool = False) -> None:
    if (run_dir / name).exists():
        return
    extra = ["--global-only"] if global_only else []
    sh("-m", "library.build_initial_library", "--run-dir", run_dir, "--profile", PROFILE,
       "--init-mode", "p1_hypothesis", "--dataset", dataset,
       "--include-types", csv(types), "--out", name, *extra)


def fit_router(run_dir: pathlib.Path) -> None:
    if (run_dir / "router_fold1.json").exists():
        return
    sh("-m", "library.router_fit", "--run-dir", run_dir, "--profile", PROFILE,
       "--route-target", "hypothesis", "--crossfit", "--include-p1",
       "--prior-calibration", "--hgb-weight", "0.65", "--temporal-normal-folds",
       "--no-guard", "--drop-unanchored-trace-dur")


def split_manifest(run_dir: pathlib.Path, dataset: str) -> pathlib.Path:
    path = run_dir / "split_manifest.json"
    if not path.exists():
        sh("-m", "library.split", "--dataset", dataset, "--out", path)
    return path


def prep_source(source: Source) -> None:
    run = source.run_dir
    run.mkdir(parents=True, exist_ok=True)
    manifest = split_manifest(run, source.dataset)
    norm_args: List[object] = []
    if source.lofo:
        stats = run / "metric_norm_stats.json"
        if not stats.exists():
            sh("-m", "knowledge.eg_lite", "--dataset", source.dataset, "--split", "train",
               "--fit-norm-stats", "--manifest", manifest, "--out", stats)
        norm_args = ["--norm-stats", stats]
    if not (run / "eg.jsonl").exists():
        sh("-m", "knowledge.eg_lite", "--dataset", source.dataset, "--split", "train",
           "--manifest", manifest, "--out", run / "eg.jsonl", "--profile", PROFILE,
           *norm_args)
    build_library(run, source.dataset, source.types, "library_it0.json")
    build_library(run, source.dataset, source.types, "library_single.json", global_only=True)

    router_dir = run
    if source.lofo:
        # The router (B0) must not see held-out windows: fit it on filtered copies.
        router_dir = run / "router_seen"
        router_dir.mkdir(exist_ok=True)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        dropped = {
            e["sample_id"] for e in payload["entries"]
            if e["split"] != "test" and e["label_has_anomaly"]
            and str(e["anomaly_type"]).upper() in source.held_out
        }
        payload["entries"] = [e for e in payload["entries"] if e["sample_id"] not in dropped]
        (router_dir / "split_manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with (run / "eg.jsonl").open(encoding="utf-8") as reader:
            kept = [line for line in reader if json.loads(line)["sample_id"] not in dropped]
        (router_dir / "eg.jsonl").write_text("".join(kept), encoding="utf-8")
        shutil.copy(run / "library_it0.json", router_dir / "library_it0.json")
        shutil.copy(run / "metric_norm_stats.json", router_dir / "metric_norm_stats.json")
    fit_router(router_dir)
    routers = ["router.json", "router_fold0.json", "router_fold1.json"]
    if router_dir != run:
        for name in routers:
            shutil.copy(router_dir / name, run / name)

    single = run / "single"
    single.mkdir(exist_ok=True)
    for name in ["split_manifest.json", "eg.jsonl", "metric_norm_stats.json", *routers]:
        if (run / name).exists():
            shutil.copy(run / name, single / name)
    shutil.copy(run / "library_single.json", single / "library_it0.json")


def eval_command(item: Eval) -> List[object]:
    command: List[object] = [
        "-m", "library.eval_transfer", "--dataset", item.target,
        "--manifest", TARGETS / item.target / "split_manifest.json",
        "--library", item.library, "--allowed-types", csv(item.allowed),
        "--seen-types", csv(item.seen), "--unseen-types", csv(item.unseen),
        "--src-model", item.src, "--system", item.system,
        "--out-dir", item.out_dir, "--profile", PROFILE,
        "--exp", "_".join(item.out_dir.parts[2:]),
        "--thinking-mode", "off" if item.model == "base" else "on",
    ]
    if item.norm_stats:
        command += ["--norm-stats", item.norm_stats]
    return command


def run_b0() -> None:
    for source in SOURCES.values():
        for target in source.targets:
            out = pair_dir(source, target) / "b0"
            if (out / "metrics_test_self.json").exists():
                continue
            seen, unseen = seen_unseen(source, target)
            router = (source.run_dir / "router.json")
            extra: List[object] = []
            if source.lofo:
                extra = ["--norm-stats", lofo_norm_stats(target)]
            sh("scripts/analysis/eval_router_transfer.py", "--router", router,
               "--dataset", target, "--manifest", TARGETS / target / "split_manifest.json",
               "--seen-types", csv(seen), "--unseen-types", csv(unseen),
               "--allowed-types", csv(TYPES[target]),
               "--src-model", source.key, "--profile", PROFILE, "--out-dir", out, *extra)


def prep() -> None:
    for dataset in TYPES:
        target = TARGETS / dataset
        target.mkdir(parents=True, exist_ok=True)
        split_manifest(target, dataset)
        build_library(target, dataset, TYPES[dataset], "library_full.json")
        build_library(target, dataset, TYPES[dataset], "library_single.json", global_only=True)
    for source in SOURCES.values():
        prep_source(source)
    run_b0()
    # One render per distinct prompt set; the LOFO card pair is kept in full so the
    # audit can compare it. Every evaluation job re-checks its own prompts anyway.
    rendered = set()
    for item in evaluations():
        key = (item.target, item.library, item.allowed, item.norm_stats)
        paired = item.system in ("nocard_ep1", "withcard_ep1")
        if key in rendered and not paired:
            continue
        rendered.add(key)
        sh(*eval_command(item), "--build-only", "--model", BASE_MODEL)
    for source in SOURCES.values():
        for variant in ("ours", "b3"):
            sh(*s4_command(source, variant), "--stage", "blind", "--dry-run")


def s4_dir(source: Source, variant: str) -> pathlib.Path:
    return source.run_dir if variant == "ours" else source.run_dir / "single"


def s4_command(
    source: Source, variant: str, run: Optional[pathlib.Path] = None
) -> List[object]:
    run = run or s4_dir(source, variant)
    command: List[object] = [
        "-m", "library.build_sft_targets", "--run-dir", run, "--profile", PROFILE,
        "--library", run / "library_it0.json", "--crossfit",
        "--model-path", BASE_MODEL, "--allow-below-floor",
        "--allowed-types", csv(source.types),
    ]
    if source.held_out:
        command += ["--exclude-types", csv(source.held_out)]
    if variant == "ours":
        command.append("--shuffle-library")
    return command


def run_s4(key: str, variant: str, limit: int) -> None:
    source = SOURCES[key]
    run = s4_dir(source, variant)
    extra: List[object] = []
    if limit:
        # A trial run works on a copy: its partial targets must never look finished.
        trial = RESULTS / "_smoke" / f"{key}_{variant}"
        trial.mkdir(parents=True, exist_ok=True)
        for item in run.iterdir():
            if item.is_file() and not item.name.startswith(("sft_", "blind_", "gt_")):
                shutil.copy(item, trial / item.name)
        run, extra = trial, ["--limit", limit]
    elif (run / "sft_stats.json").exists():
        print(f"[xfer] S4 {key}/{variant} already done")
        return
    # The blind solves are written in one piece when their batch ends and never see the
    # label, so a rerun (after a timeout, say) only redoes the targets.
    stage = "targets" if not limit and (run / "blind_rollouts.jsonl").exists() else "all"
    sh(*s4_command(source, variant, run), "--stage", stage, *extra)


def run_eval(group: str, limit: int) -> None:
    items = [item for item in evaluations() if item.group == group]
    if not items:
        raise SystemExit(f"[xfer] unknown group {group!r}; see: xfer_plan.py groups")
    failed = []
    for item in items:
        extra = ["--limit", limit] if limit else []
        if limit:
            trial = RESULTS / "_smoke" / "eval" / item.out_dir.parent.name / item.out_dir.name
            item = item._replace(out_dir=trial)
        try:
            sh(*eval_command(item), "--model", model_path(item.model), *extra)
        except subprocess.CalledProcessError as error:
            failed.append(f"{item.out_dir}: exit {error.returncode}")
    if failed:
        raise SystemExit(f"[xfer] failed evaluations: {failed}")


def report() -> None:
    from library.metrics import evaluate_seen_unseen, load_preds

    keys = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1", "seen_ati_acc",
            "unseen_ad_recall", "unseen_ati_acc", "unseen_to_seen_confusion_rate",
            "unseen_to_normal_fn_rate")
    table = []
    for source in SOURCES.values():
        for target in source.targets:
            seen, unseen = seen_unseen(source, target)
            base = pair_dir(source, target)
            base_root = (RESULTS / f"lofo_base_{target}" if source.lofo
                         else RESULTS / f"xfer_base_to_{SHORT[target]}")
            systems = {"b0": base / "b0", "b1": base_root / "b1", "b2": base_root / "b2",
                       "b3": base / "b3"}
            for epoch in (1, 2):
                for name in (("nocard", "withcard") if source.lofo else ("ours",)):
                    systems[f"{name}_ep{epoch}"] = base / f"{name}_ep{epoch}"
            for system, directory in systems.items():
                preds = directory / "preds_test_self.jsonl"
                if not preds.exists():
                    continue
                offered = source.types if system.startswith("nocard") else TYPES[target]
                metrics = evaluate_seen_unseen(load_preds(preds), seen, unseen, offered)
                table.append({
                    "source": source.key, "target": target, "system": system,
                    **{k: metrics[k] for k in keys},
                    "illegal": metrics["illegal_types"]["count"],
                })
    out = RESULTS / "xfer_report.json"
    out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    def cell(value: object) -> str:
        return "-" if value is None else f"{100 * value:.1f}" if isinstance(value, float) else str(value)

    header = ["source", "target", "system", *keys, "illegal"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in table:
        print("| " + " | ".join(cell(row[k]) for k in header) + " |")
    print(f"[xfer] wrote {out} ({len(table)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prep")
    s4 = sub.add_parser("s4")
    s4.add_argument("source", choices=sorted(SOURCES))
    s4.add_argument("variant", choices=("ours", "b3"))
    s4.add_argument("--limit", type=int, default=0)
    ev = sub.add_parser("eval")
    ev.add_argument("group")
    ev.add_argument("--limit", type=int, default=0)
    sub.add_parser("groups")
    where = sub.add_parser("s4dir")
    where.add_argument("source", choices=sorted(SOURCES))
    where.add_argument("variant", choices=("ours", "b3"))
    sub.add_parser("report")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "prep":
        prep()
    elif args.stage == "s4":
        run_s4(args.source, args.variant, args.limit)
    elif args.stage == "s4dir":
        print(s4_dir(SOURCES[args.source], args.variant))
    elif args.stage == "eval":
        run_eval(args.group, args.limit)
    elif args.stage == "groups":
        for item in evaluations():
            print(item.group, item.target, item.system, item.out_dir)
    else:
        report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
