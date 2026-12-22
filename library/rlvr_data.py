"""Dataset builder and pass@k sampler for P3 RLVR (ms-swift GRPO).

Strictly operates on ``D_tr`` (never ``D_val`` or ``D_test``) and uses cross-fit fold
routers (``router_fold{0,1}.json``) so every ``D_tr`` verification card and guard filter
is out-of-sample.

Stages:
    dry-run  Build a stratified 32-prompt non-guard GRPO jsonl on CPU for P3.0b.
    sample   Run vLLM k=4 (T=1.0) rollouts on non-guard D_tr rows (mindlog env, GPU).
    build    Filter pass@k in (0, 1) + NORMAL FP boundary + 20% anchors -> grpo_train.jsonl.

Examples:
    LIB_P1_MODE=1 OMP_NUM_THREADS=1 python -m library.rlvr_data \
        --stage dry-run --run-dir results/lib/p2_hybrid --out-dir results/lib/p3_rlvr
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _fill_placeholders(text: str, timeseries: Sequence[Any]) -> str:
    if "<ts><ts/>" not in text:
        return text
    from utils.timeseries_prompt import fill_timeseries_placeholders_strict

    return fill_timeseries_placeholders_strict(text, timeseries)


def _necessary_families_by_type(rules: Sequence[Any]) -> Dict[str, List[str]]:
    from library.knowledge_rules import P1_PRIMARY_PREFIXES

    out: Dict[str, set] = {}
    for rule in rules:
        if rule.role != "necessary" or not rule.admitted:
            continue
        atype = str(rule.anomaly_type or "").upper()
        if not atype:
            continue
        fam = str(getattr(rule, "dimension_name", "") or "")
        prefix = ""
        if ".M." in fam or fam.startswith("p1_"):
            prefix = "M"
        elif ".T." in fam or "edge.latency" in fam:
            prefix = "T"
        elif ".L." in fam:
            prefix = "L"
        if prefix:
            out.setdefault(atype, set()).add(prefix)
    for atype, prefixes in P1_PRIMARY_PREFIXES.items():
        if atype in out:
            out[atype].update(prefixes)
    return {k: sorted(v) for k, v in out.items()}


def _build_solution_meta(
    entry: Any,
    graph: Any,
    disc_rules: Sequence[Any],
    nec_families: Mapping[str, Sequence[str]],
    strategy_ids: Sequence[str],
    dataset: str,
    p_norm: float,
    p1_disc_fired: bool,
    require_verify: bool = True,
) -> Dict[str, Any]:
    from library.knowledge_rules import _rule_triggers

    known_ids = sorted(
        set(getattr(graph, "metric_ids", None) or ())
        | set(getattr(graph, "log_ids", None) or ())
        | set(getattr(graph, "span_ids", None) or ())
    )
    fired_types = sorted(
        {
            str(rule.anomaly_type).upper()
            for rule in disc_rules
            if _rule_triggers(rule, graph) and rule.anomaly_type
        }
    )
    p1_feats = getattr(graph, "p1_features", None) or {}
    own_pos = {
        "CPU": round(float(p1_feats.get("p1_cpu_pos_fz", 0.0)), 3),
        "MEMORY": round(float(p1_feats.get("p1_mem_pos_fz", 0.0)), 3),
        "DISK": round(float(p1_feats.get("p1_disk_pos_fz", 0.0)), 3),
        "NETWORK": round(float(p1_feats.get("p1_net_lat_fz", 0.0)), 3),
        "JVM": round(float(p1_feats.get("p1_jvm_pos_fz", 0.0)), 3),
    }
    return {
        "sample_id": entry.sample_id,
        "dataset": dataset,
        "date": entry.date,
        "gt_is_anomaly": bool(entry.label_has_anomaly),
        "gt_type": str(entry.anomaly_type).upper() if entry.label_has_anomaly and entry.anomaly_type else None,
        "known_ids": known_ids,
        "necessary_families": {k: list(v) for k, v in nec_families.items()},
        "p1_disc_fired_types": fired_types,
        "p1_disc_fired": bool(p1_disc_fired),
        "p1_own_pos": own_pos,
        "strategy_ids": list(strategy_ids),
        "p_norm": round(float(p_norm), 4),
        "require_verify": bool(require_verify),
    }


def load_dtr_candidates(
    run_dir: pathlib.Path,
    profile: Any,
    include_guarded: bool = False,
    split_scope: str = "train",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Render deployment-identical ``self`` prompts and metadata on ``D_tr`` (or ``D_probe``)."""
    from knowledge.eg_lite import (
        assert_no_test,
        assert_no_val,
        eg_config_from_profile,
        graph_vector_for_dimensions,
        load_eg_split,
        render_digest_with_p1,
    )
    from library.coverage_runner import build_sample_index
    from library.knowledge_rules import _rule_triggers
    from library.prompts import render_deploy_prompt
    from library.router import Router
    from library.rules import RuleSet
    from library.split import SplitManifest
    from library.strategy import Library

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    dataset = str(getattr(manifest, "dataset", "aiops2022") or "aiops2022")
    lib_candidates = sorted(run_dir.glob("library_it*.json"))
    if not lib_candidates:
        raise FileNotFoundError(f"no library_it*.json found under {run_dir}")
    library = Library.load(lib_candidates[-1])

    fold_routers: Dict[int, Any] = {}
    for fold in (0, 1):
        fp = run_dir / f"router_fold{fold}.json"
        if fp.exists():
            fold_routers[fold] = Router.load(fp)
    full_router = Router.load(run_dir / "router.json")
    if len(fold_routers) != 2:
        raise SystemExit(
            f"[rlvr] crossfit routers router_fold{{0,1}}.json required in {run_dir} "
            "to prevent in-sample leakage on D_tr"
        )

    graphs = {g.sample_id: g for g in load_eg_split(run_dir / "eg.jsonl", manifest)}
    index = build_sample_index(run_dir)
    eg_config = eg_config_from_profile(profile, run_dir)
    rules_path = run_dir / "knowledge_rules.json"
    all_rules = list(RuleSet.load(rules_path).rules) if rules_path.exists() else []
    disc_rules = [r for r in all_rules if r.role == "discriminative" and r.admitted]
    nec_families = _necessary_families_by_type(all_rules)

    if split_scope == "probe":
        entries = list(manifest.probe_entries())
    else:
        entries = list(manifest.by_split("train"))
    entries.sort(key=lambda e: e.sample_id)

    # Hard data discipline: RLVR data builder must never touch D_val or D_test.
    assert_no_val(entries, context="library.rlvr_data")
    assert_no_test(entries, context="library.rlvr_data")

    strategy_ids = [s.strategy_id for s in library.strategies]
    rows: List[Dict[str, Any]] = []
    stats = Counter()

    for entry in entries:
        graph = graphs.get(entry.sample_id)
        record = index.get(entry.sample_id)
        if graph is None or record is None:
            stats["missing_graph_or_record"] += 1
            continue
        fold = manifest.crossfit_fold_of(entry.sample_id)
        active_router = fold_routers.get(fold, full_router)
        vec = graph_vector_for_dimensions(
            graph, getattr(active_router, "dimension_names", None)
        )
        fired = any(_rule_triggers(r, graph) for r in disc_rules)
        decision = active_router.route(entry.sample_id, vec, p1_disc_fired=fired)
        probs = decision.probabilities or active_router.probabilities(vec)
        p_norm = float(probs.get("H_NORM", 0.0))

        stats["total_seen"] += 1
        if decision.branch == "guard":
            stats["guarded_skipped"] += 1
            if not include_guarded:
                continue
        else:
            stats["non_guard"] += 1

        digest = render_digest_with_p1(
            graph, eg_config, all_rules, router_probs=probs
        )
        _, raw_prompt = render_deploy_prompt(
            record, library, digest, select_mode="self", dataset=dataset
        )
        prompt_text = _fill_placeholders(raw_prompt, record.get("timeseries") or [])
        meta = _build_solution_meta(
            entry=entry,
            graph=graph,
            disc_rules=disc_rules,
            nec_families=nec_families,
            strategy_ids=strategy_ids,
            dataset=dataset,
            p_norm=p_norm,
            p1_disc_fired=fired,
            require_verify=True,
        )
        rows.append(
            {
                "sample_id": entry.sample_id,
                "label": meta["gt_type"] or "NORMAL",
                "p_norm": p_norm,
                "branch": decision.branch,
                "messages": [{"role": "user", "content": prompt_text}],
                "solution": json.dumps(meta, ensure_ascii=False),
            }
        )

    summary = {
        "run_dir": str(run_dir),
        "dataset": dataset,
        "split_scope": split_scope,
        "include_guarded": bool(include_guarded),
        "counts": dict(stats),
        "selected_by_label": dict(Counter(r["label"] for r in rows)),
    }
    return rows, summary


def select_stratified_dry_run(
    rows: Sequence[Mapping[str, Any]],
    n_prompts: int = 32,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Pick a balanced ``n_prompts`` subset (50% NORMAL boundary + 50% anomalies)."""
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        by_label.setdefault(str(row["label"]), []).append(dict(row))

    normals = by_label.pop("NORMAL", [])
    # Prioritize hardest non-guard NORMAL rows (lowest p_norm -> highest FP risk).
    normals.sort(key=lambda r: (float(r.get("p_norm", 0.5)), r["sample_id"]))
    n_norm = min(len(normals), n_prompts // 2)
    selected: List[Dict[str, Any]] = normals[:n_norm]

    anom_labels = sorted(by_label.keys())
    remaining = max(0, n_prompts - len(selected))
    if anom_labels and remaining > 0:
        per_cls = max(1, remaining // len(anom_labels))
        leftover: List[Dict[str, Any]] = []
        for lbl in anom_labels:
            bucket = by_label[lbl]
            # Prioritize boundary anomalies (higher p_norm -> harder FN risk).
            bucket.sort(key=lambda r: (-float(r.get("p_norm", 0.0)), r["sample_id"]))
            selected.extend(bucket[:per_cls])
            leftover.extend(bucket[per_cls:])
        if len(selected) < n_prompts and leftover:
            rng.shuffle(leftover)
            selected.extend(leftover[: n_prompts - len(selected)])

    selected = selected[:n_prompts]
    rng.shuffle(selected)
    return selected


def _write_grpo_jsonl(path: pathlib.Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            payload = {
                "messages": row["messages"],
                "solution": row["solution"],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run_dry_run_stage(args: argparse.Namespace) -> int:
    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    out_dir = pathlib.Path(args.out_dir)
    profile = load_profile(args.profile)
    n_prompts = int(args.limit or profile.get("rl.dry_run_prompts") or 32)
    rows, summary = load_dtr_candidates(
        run_dir, profile, include_guarded=False, split_scope=args.split_scope
    )
    picked = select_stratified_dry_run(rows, n_prompts=n_prompts, seed=args.seed)
    out_path = out_dir / "grpo_dry_run.jsonl"
    _write_grpo_jsonl(out_path, picked)

    char_lens = sorted(len(r["messages"][0]["content"]) for r in picked)
    meta_out = {
        **summary,
        "dry_run_prompts": len(picked),
        "dry_run_by_label": dict(Counter(r["label"] for r in picked)),
        "prompt_chars": {
            "min": char_lens[0] if char_lens else 0,
            "p50": char_lens[len(char_lens) // 2] if char_lens else 0,
            "max": char_lens[-1] if char_lens else 0,
        },
        "out_path": str(out_path),
    }
    (out_dir / "rlvr_dry_run_stats.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[rlvr] wrote {out_path} ({len(picked)} prompts, labels={meta_out['dry_run_by_label']}, "
        f"non_guard_pool={len(rows)}/{summary['counts'].get('total_seen', 0)})"
    )
    return 0


def run_sample_stage(args: argparse.Namespace) -> int:
    from library.cli import make_executor
    from library.profile import load_profile
    from library.rlvr_reward import grade_completion, parse_solution_meta

    run_dir = pathlib.Path(args.run_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = load_profile(args.profile)
    profile.require_gpu("rlvr-sample")
    if args.model_path:
        profile.params["dataset_llm_path"] = args.model_path

    k = int(args.k or profile.get("rl.pass_k_samples") or 4)
    temperature = float(
        args.temperature
        if args.temperature is not None
        else (profile.get("rl.pass_k_temperature") or 1.0)
    )
    max_tokens = int(args.max_tokens or profile.get("rl.max_completion_length") or 2048)

    rows, summary = load_dtr_candidates(
        run_dir, profile, include_guarded=False, split_scope=args.split_scope
    )
    if args.limit:
        rows = select_stratified_dry_run(rows, n_prompts=args.limit, seed=args.seed)

    rollout_path = out_dir / f"rlvr_rollouts_{args.split_scope}.jsonl"
    cached: Dict[str, Dict[str, Any]] = {}
    if rollout_path.exists() and not args.force:
        with rollout_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cached[str(rec["sample_id"])] = rec

    pending = [r for r in rows if r["sample_id"] not in cached]
    print(
        f"[rlvr] sample stage ({args.split_scope}): total={len(rows)} cached={len(cached)} "
        f"pending={len(pending)} k={k} T={temperature}"
    )
    if pending:
        executor = make_executor(
            profile, temperature=temperature, max_tokens=max_tokens, thinking=True
        )
        chunk_rows = 64
        try:
            with rollout_path.open("a", encoding="utf-8") as handle:
                for start in range(0, len(pending), chunk_rows):
                    batch = pending[start : start + chunk_rows]
                    prompts: List[str] = []
                    for row in batch:
                        text = row["messages"][0]["content"]
                        prompts.extend([text] * k)
                    outputs = executor.generate(prompts)
                    for idx, row in enumerate(batch):
                        chunk = outputs[idx * k : (idx + 1) * k]
                        meta = parse_solution_meta(row["solution"])
                        grades = [grade_completion(c, meta) for c in chunk]
                        n_correct = sum(1 for g in grades if g["r_ans"] >= 0.99)
                        rec = {
                            "sample_id": row["sample_id"],
                            "label": row["label"],
                            "p_norm": row["p_norm"],
                            "k": k,
                            "n_correct": n_correct,
                            "pass_rate": round(n_correct / max(k, 1), 4),
                            "grades": grades,
                            "messages": row["messages"],
                            "solution": row["solution"],
                        }
                        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        cached[row["sample_id"]] = rec
                    handle.flush()
                    print(
                        f"[rlvr] sampled {min(start + chunk_rows, len(pending))}/{len(pending)} "
                        f"rows ({min(start + chunk_rows, len(pending)) * k} completions)",
                        flush=True,
                    )
        finally:
            executor.close()

    buckets = Counter()
    for r in rows:
        rec = cached.get(r["sample_id"])
        if not rec:
            continue
        pr = float(rec["pass_rate"])
        if pr <= 0.0:
            buckets["pass_0"] += 1
        elif pr >= 1.0:
            buckets["pass_1"] += 1
        else:
            buckets["pass_partial"] += 1
    print(f"[rlvr] rollout pass@{k} buckets: {dict(buckets)} -> {rollout_path}")
    return 0


def run_build_stage(args: argparse.Namespace) -> int:
    from library.profile import load_profile

    out_dir = pathlib.Path(args.out_dir)
    profile = load_profile(args.profile)
    anchor_ratio = float(
        args.anchor_ratio
        if args.anchor_ratio is not None
        else (profile.get("rl.anchor_ratio") or 0.2)
    )
    rollout_path = out_dir / f"rlvr_rollouts_{args.split_scope}.jsonl"
    if not rollout_path.exists():
        raise SystemExit(
            f"[rlvr] missing {rollout_path}\n"
            f"fix: run --stage sample --run-dir {args.run_dir} --out-dir {out_dir}"
        )

    rng = random.Random(args.seed)
    var_rows: List[Dict[str, Any]] = []
    anchors_by_label: Dict[str, List[Dict[str, Any]]] = {}
    zero_var_fail = 0

    with rollout_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            pr = float(rec.get("pass_rate", 0.0))
            lbl = str(rec.get("label") or "NORMAL")
            grades = rec.get("grades") or []
            ans_vals = {round(float(g.get("r_ans", 0.0)), 4) for g in grades}
            if len(ans_vals) > 1 or (0.0 < pr < 1.0):
                var_rows.append(rec)
            elif pr >= 1.0:
                anchors_by_label.setdefault(lbl, []).append(rec)
            else:
                zero_var_fail += 1

    selected: List[Dict[str, Any]] = list(var_rows)

    # Stratified anti-forgetting anchor pool (~anchor_ratio of final training pool).
    target_anchors = (
        int(round(len(var_rows) * anchor_ratio / max(1.0 - anchor_ratio, 1e-6)))
        if var_rows and anchor_ratio > 0.0
        else 0
    )
    anchors: List[Dict[str, Any]] = []
    if target_anchors > 0 and anchors_by_label:
        labels = sorted(anchors_by_label.keys())
        per_cls = max(1, target_anchors // len(labels))
        for lbl in labels:
            bucket = list(anchors_by_label[lbl])
            rng.shuffle(bucket)
            anchors.extend(bucket[:per_cls])
    selected.extend(anchors)

    # Optional quiet-NORMAL anchors from guarded D_tr rows to prevent raw-mode drift.
    guarded_normal_n = int(getattr(args, "guarded_normal_anchors", 0) or 0)
    guarded_added: List[Dict[str, Any]] = []
    if guarded_normal_n > 0:
        all_rows, _ = load_dtr_candidates(
            pathlib.Path(args.run_dir),
            profile,
            include_guarded=True,
            split_scope=args.split_scope,
        )
        seen_ids = {str(r["sample_id"]) for r in selected}
        quiet_normals = [
            r
            for r in all_rows
            if r["branch"] == "guard"
            and r["label"] == "NORMAL"
            and str(r["sample_id"]) not in seen_ids
        ]
        # Prefer borderline-guarded NORMAL rows (lowest p_norm above guard thr) + random mix.
        quiet_normals.sort(key=lambda r: (float(r.get("p_norm", 1.0)), r["sample_id"]))
        half = guarded_normal_n // 2
        guarded_added.extend(quiet_normals[:half])
        rest = quiet_normals[half:]
        rng.shuffle(rest)
        guarded_added.extend(rest[: guarded_normal_n - len(guarded_added)])
        selected.extend(guarded_added)

    rng.shuffle(selected)

    out_name = getattr(args, "out_name", None) or f"grpo_{args.split_scope}.jsonl"
    out_path = out_dir / out_name
    _write_grpo_jsonl(out_path, selected)
    stats = {
        "split_scope": args.split_scope,
        "total_selected": len(selected),
        "r_ans_var_gt0_count": len(var_rows),
        "zero_var_fail_excluded": zero_var_fail,
        "anchor_count": len(anchors),
        "guarded_normal_anchors": len(guarded_added),
        "anchor_share": round((len(anchors) + len(guarded_added)) / max(len(selected), 1), 4),
        "by_label": dict(Counter(str(r["label"]) for r in selected)),
        "var_by_label": dict(Counter(str(r["label"]) for r in var_rows)),
        "out_path": str(out_path),
    }
    stats_name = f"{pathlib.Path(out_name).stem}_stats.json"
    (out_dir / stats_name).write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[rlvr] built {out_path}: {stats}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=("dry-run", "sample", "build"),
    )
    parser.add_argument("--run-dir", default="results/lib/p2_hybrid")
    parser.add_argument("--out-dir", default="results/lib/p3_rlvr")
    parser.add_argument("--profile", default="2gpu")
    parser.add_argument("--split-scope", default="train", choices=("train", "probe"))
    parser.add_argument(
        "--model-path",
        default="checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1b/checkpoint-258-merged",
    )
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--anchor-ratio", type=float, default=None)
    parser.add_argument("--guarded-normal-anchors", type=int, default=0)
    parser.add_argument("--out-name", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage == "dry-run":
        return run_dry_run_stage(args)
    if args.stage == "sample":
        return run_sample_stage(args)
    return run_build_stage(args)


if __name__ == "__main__":
    sys.exit(main())
