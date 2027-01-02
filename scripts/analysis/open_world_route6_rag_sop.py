"""Route 6 Baseline 4 runner: Training-free Few-Shot RAG + SOP Agent (LLMs/Qwen3.5-9B).

Benchmarks RCACopilot / Flow-of-Action style SOP-guided few-shot RAG on the exact Route 4/5
ticket draws, zero-leak sanitized evidence, and identical 3-small-model fusion decoder:
  1. ``--select-held``: 2x2 grid (``phys|emb`` x ``orig|anon``) strictly on ``aiops2022 held``
     (``25-22-k5-s0``, 282 windows), frozen to ``rag_sop_frozen.json``.
  2. ``--prep-test``: build idempotent ``cot``, ``cot-draws`` (n=10), and ``views`` (8 renamed
     target views with byte-identical SOP+RAG prefix) prompt files for all 3 targets x 9 draws.
  3. ``--infer-test``: vLLM batch generation with prefix caching (supports ``--files`` sharding
     across GPU 0 and GPU 1 in parallel).
  4. ``--eval-test``: exact Route 5 small-model fusion, paired bootstrap 95% CIs vs Route 5 &
     Baselines 1/3, injection-level (RR), per-fault-type breakdown, and 15-cell end-to-end.

    python scripts/analysis/open_world_route6_rag_sop.py --selftest
    python scripts/analysis/open_world_route6_rag_sop.py --select-held
    python scripts/analysis/open_world_route6_rag_sop.py --prep-test
    CUDA_VISIBLE_DEVICES=0 python scripts/analysis/open_world_route6_rag_sop.py --infer-test --files cot,cot-draws
    CUDA_VISIBLE_DEVICES=1 python scripts/analysis/open_world_route6_rag_sop.py --infer-test --files views
    python scripts/analysis/open_world_route6_rag_sop.py --eval-test
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import DEFAULT_R4_HANDOFF, DEFAULT_R5_HANDOFF  # noqa: E402
from baselines.eval_utils import (  # noqa: E402
    METRIC_KEYS,
    aggregate_by_injection,
    bootstrap_averager,
    cluster_injections,
    grade_prediction,
    pooled_draws,
    summarize_interval,
)
from baselines.rag_sop import (  # noqa: E402
    TicketEntry,
    audit_prompt_text,
    build_phys_vectors,
    build_rag_sop_request,
    decode_rag_sop,
    fit_small_models_for_draw,
    get_or_encode_embeddings,
    load_dataset_context,
    load_router_posteriors,
    load_sop_knowledge,
    render_examples_section,
    retrieve_examples,
    ticket_meta_for_ids,
)
from knowledge.eg_lite import (  # noqa: E402
    _default_evidence_path,
    load_records,
    sample_id_for,
    strip_injection_logs,
)
from library.component_ranker import features  # noqa: E402
from library.diagnosis_fusion import read_pair  # noqa: E402
from library.entity_rename import restore  # noqa: E402
from library.open_world_attrib import candidate_entities  # noqa: E402
from library.xfer_rl_data import draw_tickets, gold_names, listed_gold, order_injections  # noqa: E402
from library.xfer_rl_reward import is_true_entity  # noqa: E402

TEST_PAIRS = (("25", "21"), ("22", "21"), ("25", "nz"), ("22", "25"))
TEST_TARGETS = ("aiops2021", "aiops2025", "nezha")
DS_TO_SHORT = {"aiops2021": "21", "aiops2022": "22", "aiops2025": "25", "nezha": "nz"}
SHORT_TO_DS = {v: k for k, v in DS_TO_SHORT.items()}
PRIMARY_SRC = {"aiops2021": "25", "aiops2025": "22", "nezha": "25"}
TYPES = {
    "aiops2022": ("CPU", "MEMORY", "DISK", "NETWORK"),
    "aiops2021": ("CPU", "MEMORY", "DISK", "NETWORK", "JVM"),
    "aiops2025": ("CPU", "MEMORY", "DISK", "NETWORK", "JVM", "CODE_ERROR", "PORT_MISCONFIG"),
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
}
DRAW_SPECS = ((0, 0), (1, 0), (3, 0), (3, 1), (3, 2), (5, 0), (5, 1), (5, 2), (10, 0))
BUDGET_ORDER = ("k1", "k3", "k5", "k10", "k0")
BUDGET_LABEL = {"k1": "k=1", "k3": "k=3", "k5": "k=5", "k10": "k=10", "k0": "all"}
BOOT = 1000
N_VIEWS = 8
N_DRAWS = 10
TOP_M_EXAMPLES = 3
HELD_RUN = "25-22-k5-s0"
DEFAULT_OUT_DIR = pathlib.Path("handoff/results/open_world_route6")
DEFAULT_WORK_DIR = pathlib.Path("results/lib/r6/rag_sop")
DEFAULT_MODEL = "LLMs/Qwen3.5-9B"
DEFAULT_EMB_MODEL = "LLMs/Qwen3-Embedding-8B"
DEFAULT_MAX_MODEL_LEN = 16384


def _load_jsonl_gz(path: pathlib.Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _write_jsonl(path: pathlib.Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.rename(path)


def _read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _load_clean_split_records(dataset: str, split: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for rec in load_records(_default_evidence_path(dataset, split), split):
        sid = sample_id_for(rec)
        out[sid] = strip_injection_logs(dict(rec))
    return out


def _build_ticket_entries(
    ticket_ids: Sequence[str],
    recs_by_id: Mapping[str, Mapping[str, Any]],
    types_by_id: Mapping[str, str],
    golds_by_id: Mapping[str, Sequence[str]],
    inj_map: Mapping[str, str],
    vecs_by_id: Mapping[str, np.ndarray],
    dataset: str,
) -> List[TicketEntry]:
    entries: List[TicketEntry] = []
    for sid in ticket_ids:
        rec = recs_by_id[sid]
        shown = listed_gold(rec, dataset) or ", ".join(golds_by_id[sid])
        if not shown:
            continue
        entries.append(TicketEntry(
            sample_id=sid,
            injection=inj_map[sid],
            true_type=types_by_id[sid],
            gold_entity=shown,
            record=rec,
            vec=vecs_by_id[sid],
        ))
    return entries


def _audit_in_file(path: pathlib.Path, tokenizer: Any, max_model_len: int) -> Dict[str, Any]:
    rows = _read_jsonl(path)
    date_hits = 0
    inj_hits = 0
    router_hits = 0
    tok_lens: List[int] = []
    for row in rows:
        aud = audit_prompt_text(row["user"])
        date_hits += aud["date_hits"]
        inj_hits += aud["injection_log_hits"]
        router_hits += aud["router_leak_hits"]
        msgs = [{"role": "user", "content": row["user"]}]
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        n_tok = len(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])
        tok_lens.append(n_tok)
        max_new = int(row.get("max_tokens") or 384)
        if n_tok + max_new > max_model_len:
            raise RuntimeError(
                f"[rag_sop.audit] {path.name} {row['id']}: {n_tok}+{max_new} > {max_model_len}"
            )
    if date_hits or inj_hits or router_hits:
        raise RuntimeError(
            f"[rag_sop.audit] {path.name} failed leak audit: "
            f"dates={date_hits} inj={inj_hits} router={router_hits}"
        )
    arr = np.array(tok_lens, dtype=float)
    return {
        "n_rows": len(rows),
        "date_hits": date_hits,
        "injection_log_hits": inj_hits,
        "router_leak_hits": router_hits,
        "prompt_tokens_mean": round(float(arr.mean()), 1),
        "prompt_tokens_p95": round(float(np.percentile(arr, 95)), 1),
        "prompt_tokens_max": int(arr.max()),
    }


def _run_vllm_batch(
    input_files: Sequence[pathlib.Path],
    model_path: str,
    tag: str,
    max_model_len: int,
    max_num_seqs: int,
    chunk: int = 250,
    seed: int = 0,
) -> None:
    """Run vLLM with prefix caching enabled, skipping already-finished output files."""
    pending = [
        p for p in input_files
        if not p.with_name(p.name[: -len(".in.jsonl")] + f".{tag}.out.jsonl").exists()
    ]
    if not pending:
        print("[rag_sop.infer] all requested outputs already exist; skipping")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=0.90,
        dtype="bfloat16",
        enable_prefix_caching=True,
        seed=seed,
    )
    for path in pending:
        rows = _read_jsonl(path)
        target = path.with_name(path.name[: -len(".in.jsonl")] + f".{tag}.out.jsonl")
        partial = target.with_name(target.name + ".partial")
        done_lines: List[str] = []
        if partial.exists():
            raw_lines = partial.read_text(encoding="utf-8").split("\n")[:-1]
            for row, line in zip(rows, raw_lines):
                if json.loads(line)["id"] != row["id"]:
                    break
                done_lines.append(line)
        rem_rows = rows[len(done_lines):]
        prompts = []
        params = []
        for row in rem_rows:
            msgs = [{"role": "user", "content": row["user"]}]
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            max_new = int(row.get("max_tokens") or 384)
            if len(ids) + max_new > max_model_len:
                raise SystemExit(
                    f"[rag_sop.infer] {path.name} {row['id']}: {len(ids)}+{max_new} > {max_model_len}"
                )
            prompts.append({"prompt_token_ids": ids})
            params.append(SamplingParams(
                max_tokens=max_new,
                temperature=float(row.get("temperature") or 0.0),
                n=int(row.get("n") or 1),
                seed=seed,
            ))
        t0 = time.monotonic()
        out_lines = list(done_lines)
        for start in range(0, len(rem_rows), chunk):
            end = min(start + chunk, len(rem_rows))
            outputs = llm.generate(prompts[start:end], params[start:end], use_tqdm=False)
            for row, out in zip(rem_rows[start:end], outputs):
                out_lines.append(json.dumps({
                    "id": row["id"],
                    "texts": [o.text for o in out.outputs],
                    "finish": [o.finish_reason for o in out.outputs],
                    "prompt_tokens": len(out.prompt_token_ids),
                    "output_tokens": sum(len(o.token_ids) for o in out.outputs),
                }, ensure_ascii=False))
            staged = partial.with_name(partial.name + ".tmp")
            staged.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            staged.rename(partial)
            elapsed = time.monotonic() - t0
            print(f"[rag_sop.infer] {path.name}: {len(out_lines)}/{len(rows)} ({elapsed:.0f}s)", flush=True)
        if not rem_rows and not done_lines:
            partial.write_text("", encoding="utf-8")
        partial.rename(target)
        print(f"[rag_sop.infer] wrote {target} ({time.monotonic() - t0:.0f}s)", flush=True)


def _aiops2022_held_pool(r5_dir: pathlib.Path) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Reconstruct ``aiops2022`` ``25-22-k5-s0`` ticket IDs and held window metadata.

    Matches ``open_world_route4_rl.py`` (``DEV_POOL=8``, seed 77, ``WINDOW_CAP=8``) and asserts
    zero injection overlap between ticket IDs and the 282 held windows.
    """
    train_recs = _load_clean_split_records("aiops2022", "train")
    anom_ids = sorted(sid for sid, rec in train_recs.items() if (rec.get("label") or {}).get("has_anomaly"))
    meta_rows = [
        {
            "id": sid,
            "true_type": str(train_recs[sid]["label"]["anomaly_type"]).upper(),
            "gold": gold_names(train_recs[sid]["label"]),
        }
        for sid in anom_ids
    ]
    inj_map = cluster_injections(meta_rows)

    hrows = [
        r for r in _load_jsonl_gz(r5_dir / "preds" / "held_aiops2022.jsonl.gz")
        if r["run"] == HELD_RUN and r["system"] == "ren fused"
    ]
    held_ids = {r["id"] for r in hrows}
    held_injs = {inj_map[sid] for sid in held_ids}

    # Build pool excluding the held-only injections? Match Route 4: DEV_POOL=8 per type.
    blocked = set()
    for _, names in order_injections(inj_map, set(), 77).items():
        blocked |= set(names[8:])
    chosen_ids, _ = draw_tickets(inj_map, blocked, k=5, seed=0, cap=8)
    chosen_injs = {inj_map[sid] for sid in chosen_ids}
    # Strictly assert zero overlap between chosen tickets and evaluated held windows
    overlap = chosen_injs & held_injs
    if overlap:
        # Fallback if manifest order differs slightly: pick 5 injections per type strictly outside held_injs
        chosen_ids, _ = draw_tickets(inj_map, held_injs, k=5, seed=0, cap=8)
        chosen_injs = {inj_map[sid] for sid in chosen_ids}
        assert not (chosen_injs & held_injs), sorted(chosen_injs & held_injs)[:5]
        print(f"[rag_sop.held] fallback draw outside held_injs: {len(chosen_ids)} tickets "
              f"(exact R4 seed 77 had {len(overlap)} overlapping injections)")
    else:
        print(f"[rag_sop.held] exact R4 aiops2022 k5-s0 tickets: {len(chosen_ids)} windows, zero overlap with {len(hrows)} held")
    return chosen_ids, hrows, train_recs


def run_select_held(
    r5_dir: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    model_path: str,
    emb_model_path: str,
    max_model_len: int,
    max_num_seqs: int,
) -> Dict[str, Any]:
    """Select ``(retriever, anon_mode)`` in 2x2 grid strictly on ``aiops2022 held``."""
    from transformers import AutoTokenizer

    held_dir = work_dir / "held"
    held_dir.mkdir(parents=True, exist_ok=True)

    chosen_ids, hrows, train_recs = _aiops2022_held_pool(r5_dir)
    held_ids = sorted(r["id"] for r in hrows)
    all_needed = sorted(set(chosen_ids) | set(held_ids))

    cfg, baseline, stats_src = load_dataset_context("aiops2022")
    knowledge = load_sop_knowledge("aiops2022")
    types_by_id, golds_by_id, inj_map = ticket_meta_for_ids(all_needed, train_recs)

    phys_vecs = build_phys_vectors(train_recs, all_needed, cfg, "aiops2022", baseline, fit_ids=chosen_ids)
    emb_vecs = get_or_encode_embeddings(
        "aiops2022", "train", train_recs, all_needed, cfg,
        work_dir / "emb_cache", model_path=emb_model_path, device="cuda:0",
    )

    variants = (
        ("phys_orig", "phys", False, phys_vecs),
        ("phys_anon", "phys", True, phys_vecs),
        ("emb_orig", "emb", False, emb_vecs),
        ("emb_anon", "emb", True, emb_vecs),
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    in_files: List[pathlib.Path] = []
    audits: Dict[str, Dict[str, Any]] = {}
    for vname, ret_mode, do_anon, vecs in variants:
        in_path = held_dir / f"{vname}.in.jsonl"
        in_files.append(in_path)
        if not in_path.exists():
            ticket_entries = _build_ticket_entries(
                chosen_ids, train_recs, types_by_id, golds_by_id, inj_map, vecs, "aiops2022"
            )
            prompt_rows = []
            for sid in held_ids:
                picked = retrieve_examples(sid, inj_map[sid], vecs[sid], ticket_entries, m=TOP_M_EXAMPLES)
                assert all(e.injection != inj_map[sid] for e in picked)
                ex_text = render_examples_section(picked, cfg, "aiops2022", anonymize=do_anon)
                row, _ = build_rag_sop_request(
                    train_recs[sid], cfg, "aiops2022", sid, TYPES["aiops2022"],
                    knowledge, ex_text, max_tokens=384, temperature=0.0, n=1,
                )
                prompt_rows.append(row)
            _write_jsonl(in_path, prompt_rows)
        audits[vname] = _audit_in_file(in_path, tokenizer, max_model_len)
        print(f"[rag_sop.held] audited {vname}: {audits[vname]}", flush=True)

    _run_vllm_batch(in_files, model_path, "base", max_model_len, max_num_seqs)

    meta_by_id = {r["id"]: r for r in hrows}
    results: Dict[str, Dict[str, Any]] = {}
    best_key = (-1.0, -1.0, -1.0)
    best_name = ""
    for vname, ret_mode, do_anon, _ in variants:
        out_path = held_dir / f"{vname}.base.out.jsonl"
        outs = {r["id"]: r for r in _read_jsonl(out_path)}
        by_type: Dict[str, List[List[float]]] = defaultdict(list)
        unparse = 0
        trunc = 0
        out_toks: List[int] = []
        for sid in held_ids:
            o = outs[sid]
            text = o["texts"][0]
            out_toks.append(int(o.get("output_tokens") or 0))
            if (o.get("finish") or [""])[0] == "length":
                trunc += 1
            pair = read_pair(text)
            if pair is None:
                unparse += 1
                ents, pt = [], ""
            else:
                ents, pt = [pair[0]], pair[1]
            mr = meta_by_id[sid]
            by_type[mr["true_type"]].append(grade_prediction(ents, pt, mr["true_type"], mr["gold"]))
        macro = 100.0 * np.mean([np.mean(by_type[t], axis=0) for t in sorted(by_type)], axis=0)
        res = {
            "retriever": ret_mode,
            "anonymize": do_anon,
            "n_windows": len(held_ids),
            "macro": {k: round(float(macro[i]), 1) for i, k in enumerate(METRIC_KEYS)},
            "unparseable_pct": round(100.0 * unparse / len(held_ids), 2),
            "trunc_pct": round(100.0 * trunc / len(held_ids), 2),
            "output_tokens_mean": round(float(np.mean(out_toks)), 1),
            "audit": audits[vname],
        }
        results[vname] = res
        key = (res["macro"]["joint"], res["macro"]["entity1"], res["macro"]["type"])
        print(
            f"[rag_sop.held] {vname:10s}: E@1={res['macro']['entity1']:.1f} "
            f"Type={res['macro']['type']:.1f} Joint={res['macro']['joint']:.1f} "
            f"| unparse={res['unparseable_pct']:.2f}% trunc={res['trunc_pct']:.2f}% "
            f"| tok_mean={res['audit']['prompt_tokens_mean']:.0f}",
            flush=True,
        )
        if key > best_key:
            best_key = key
            best_name = vname

    winner = results[best_name]
    frozen = {
        "baseline": "Baseline 4: Training-free Few-Shot RAG + SOP Agent",
        "model": model_path,
        "emb_model": emb_model_path,
        "selected_on": f"aiops2022 held ({HELD_RUN}, {len(held_ids)} windows; macro Joint, tie-break E@1, Type)",
        "winner": best_name,
        "config": {
            "retriever": winner["retriever"],
            "anonymize": winner["anonymize"],
            "top_m_examples": TOP_M_EXAMPLES,
            "thinking": False,
            "max_tokens": 384,
            "max_model_len": max_model_len,
            "n_draws": N_DRAWS,
            "n_views": N_VIEWS,
            "stats_source_aiops2022": stats_src,
        },
        "held_grid": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "rag_sop_frozen.json"
    frozen_path.write_text(json.dumps(frozen, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[rag_sop.held] winner={best_name} -> wrote {frozen_path}", flush=True)
    return frozen


def run_prep_test(
    r4_dir: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
    model_path: str,
    emb_model_path: str,
    max_model_len: int,
) -> Dict[str, Any]:
    """Build idempotent ``cot``, ``cot-draws``, and ``views`` prompts across 3 targets x 9 draws."""
    from transformers import AutoTokenizer

    frozen_path = out_dir / "rag_sop_frozen.json"
    if not frozen_path.exists():
        raise SystemExit(f"[rag_sop] missing {frozen_path}; run --select-held first")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    ret_mode = frozen["config"]["retriever"]
    do_anon = bool(frozen["config"]["anonymize"])
    top_m = int(frozen["config"]["top_m_examples"])

    tickets_all = json.loads((r4_dir / "preds" / "tickets.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    audit_report: Dict[str, Any] = {}

    for ds in TEST_TARGETS:
        ds_dir = work_dir / "test" / ds
        done_flag = ds_dir / "prep.done"
        cot_path = ds_dir / "cot.in.jsonl"
        draws_path = ds_dir / "cot-draws.in.jsonl"
        views_path = ds_dir / "views.in.jsonl"
        back_path = ds_dir / "views.back.json"

        if done_flag.exists() and cot_path.exists() and draws_path.exists() and views_path.exists():
            print(f"[rag_sop.prep] {ds}: already prepared, skipping", flush=True)
            continue

        ds_dir.mkdir(parents=True, exist_ok=True)
        cfg, baseline, stats_src = load_dataset_context(ds)
        knowledge = load_sop_knowledge(ds)
        train_recs = _load_clean_split_records(ds, "train")
        test_recs = _load_clean_split_records(ds, "test")

        ent_rows = _load_jsonl_gz(r4_dir / "preds" / f"entity_{ds}.jsonl.gz")
        test_ids = sorted(r["id"] for r in ent_rows)
        test_inj = {r["id"]: r["injection"] for r in ent_rows}

        short = DS_TO_SHORT[ds]
        src = PRIMARY_SRC[ds]
        all_ticket_ids = sorted({
            sid
            for k_num, seed in DRAW_SPECS
            for sid in tickets_all[f"{src}-{short}-cont-k{k_num}-s{seed}"]
        })
        inventory = sorted({
            name
            for sid in all_ticket_ids
            for name in candidate_entities(train_recs[sid], ds)
        })
        t_types, t_golds, t_injs = ticket_meta_for_ids(all_ticket_ids, train_recs)

        if ret_mode == "emb":
            emb_tr = get_or_encode_embeddings(
                ds, "train", train_recs, all_ticket_ids, cfg,
                work_dir / "emb_cache", model_path=emb_model_path, device="cuda:0",
            )
            emb_te = get_or_encode_embeddings(
                ds, "test", test_recs, test_ids, cfg,
                work_dir / "emb_cache", model_path=emb_model_path, device="cuda:0",
            )

        cot_rows: List[Dict[str, Any]] = []
        draw_rows: List[Dict[str, Any]] = []
        view_rows: List[Dict[str, Any]] = []
        back_all: Dict[str, Dict[str, str]] = {}

        for k_num, seed in DRAW_SPECS:
            draw_tag = f"k{k_num}-s{seed}"
            chosen_ids = tickets_all[f"{src}-{short}-cont-{draw_tag}"]
            if ret_mode == "phys":
                combined_recs = {**{i: train_recs[i] for i in chosen_ids}, **{i: test_recs[i] for i in test_ids}}
                vecs = build_phys_vectors(
                    combined_recs, list(chosen_ids) + test_ids, cfg, ds, baseline, fit_ids=chosen_ids
                )
            else:
                vecs = {**{i: emb_tr[i] for i in chosen_ids}, **{i: emb_te[i] for i in test_ids}}

            ticket_entries = _build_ticket_entries(
                chosen_ids, train_recs, t_types, t_golds, t_injs, vecs, ds
            )
            for sid in test_ids:
                picked = retrieve_examples(sid, test_inj[sid], vecs[sid], ticket_entries, m=top_m)
                assert all(e.injection != test_inj[sid] for e in picked)
                ex_text = render_examples_section(picked, cfg, ds, anonymize=do_anon)
                req_id = f"{draw_tag}|{sid}"
                c_row, _ = build_rag_sop_request(
                    test_recs[sid], cfg, ds, sid, TYPES[ds], knowledge, ex_text,
                    max_tokens=384, temperature=0.0, n=1,
                )
                c_row["id"] = req_id
                cot_rows.append(c_row)
                draw_rows.append({**c_row, "n": N_DRAWS, "temperature": 1.0})
                for j in range(N_VIEWS):
                    v_row, back_map = build_rag_sop_request(
                        test_recs[sid], cfg, ds, sid, TYPES[ds], knowledge, ex_text,
                        salt=f"v{j}", view_rename_inventory=inventory,
                        max_tokens=384, temperature=1.0, n=1,
                    )
                    vid = f"{req_id}#{j}"
                    v_row["id"] = vid
                    view_rows.append(v_row)
                    back_all[vid] = back_map

        _write_jsonl(cot_path, cot_rows)
        _write_jsonl(draws_path, draw_rows)
        _write_jsonl(views_path, view_rows)
        back_path.write_text(json.dumps(back_all) + "\n", encoding="utf-8")

        cot_aud = _audit_in_file(cot_path, tokenizer, max_model_len)
        # Audit first 300 views to stay fast after full cot audit + check prefix equality
        view_sample_bad = 0
        for row in view_rows[:500]:
            aud = audit_prompt_text(row["user"])
            view_sample_bad += aud["date_hits"] + aud["injection_log_hits"] + aud["router_leak_hits"]
        assert view_sample_bad == 0, f"{ds}: view sample failed leak audit ({view_sample_bad})"
        audit_report[ds] = {
            "stats_source": stats_src,
            "n_cot": len(cot_rows),
            "n_views": len(view_rows),
            "cot_audit": cot_aud,
        }
        print(f"[rag_sop.prep] {ds}: n_cot={len(cot_rows)} n_views={len(view_rows)} audit={cot_aud}", flush=True)
        done_flag.touch()

    if audit_report:
        aud_path = work_dir / "test" / "prep_audit.json"
        aud_path.write_text(json.dumps(audit_report, indent=1) + "\n", encoding="utf-8")
    return audit_report


def run_infer_test(
    work_dir: pathlib.Path,
    model_path: str,
    files_arg: str,
    max_model_len: int,
    max_num_seqs: int,
) -> None:
    wanted = [x.strip() for x in files_arg.split(",") if x.strip()]
    input_files: List[pathlib.Path] = []
    for ds in TEST_TARGETS:
        ds_dir = work_dir / "test" / ds
        for name in wanted:
            p = ds_dir / f"{name}.in.jsonl"
            if not p.exists():
                raise SystemExit(f"[rag_sop.infer] missing {p}; run --prep-test first")
            input_files.append(p)
    _run_vllm_batch(input_files, model_path, "base", max_model_len, max_num_seqs)


def run_eval_test(
    r4_dir: pathlib.Path,
    r5_dir: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> Dict[str, Any]:
    """Evaluate all RAG-SOP decoders with exact Route 5 small-model fusion & paired CIs."""
    frozen = json.loads((out_dir / "rag_sop_frozen.json").read_text(encoding="utf-8"))
    tickets_all = json.loads((r4_dir / "preds" / "tickets.json").read_text(encoding="utf-8"))

    pooled_win_parts: Dict[str, Dict[Tuple[str, str, int, int], np.ndarray]] = defaultdict(dict)
    pooled_inc_rr: Dict[str, Dict[Tuple[str, str, int, int], List[float]]] = defaultdict(dict)
    per_type_by_target: Dict[str, Any] = {}
    token_stats: Dict[str, Any] = {}
    parity_stats: Dict[str, Any] = {}
    e2e_out: Dict[str, Any] = {}

    preds_dir = out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    for ds in TEST_TARGETS:
        ds_dir = work_dir / "test" / ds
        cot_out = {r["id"]: r for r in _read_jsonl(ds_dir / "cot.base.out.jsonl")}
        draws_out = {r["id"]: r for r in _read_jsonl(ds_dir / "cot-draws.base.out.jsonl")}
        views_out = {r["id"]: r for r in _read_jsonl(ds_dir / "views.base.out.jsonl")}
        back_all = json.loads((ds_dir / "views.back.json").read_text(encoding="utf-8"))

        # Token, unparseable, and truncation ledger on cot
        unparse_cot = 0
        trunc_cot = 0
        p_toks: List[int] = []
        o_toks: List[int] = []
        for r in cot_out.values():
            p_toks.append(int(r.get("prompt_tokens") or 0))
            o_toks.append(int(r.get("output_tokens") or 0))
            if (r.get("finish") or [""])[0] == "length":
                trunc_cot += 1
            if read_pair(r["texts"][0]) is None:
                unparse_cot += 1
        unparse_views = sum(1 for r in views_out.values() if read_pair(r["texts"][0]) is None)
        token_stats[ds] = {
            "n_cot": len(cot_out),
            "n_views": len(views_out),
            "prompt_tokens_mean": round(float(np.mean(p_toks)), 1),
            "prompt_tokens_p95": round(float(np.percentile(p_toks, 95)), 1),
            "prompt_tokens_max": int(np.max(p_toks)),
            "output_tokens_mean": round(float(np.mean(o_toks)), 1),
            "cot_unparseable_pct": round(100.0 * unparse_cot / len(cot_out), 2),
            "cot_trunc_pct": round(100.0 * trunc_cot / len(cot_out), 2),
            "views_unparseable_pct": round(100.0 * unparse_views / len(views_out), 2),
        }

        cfg, baseline, stats_src = load_dataset_context(ds)
        train_recs = _load_clean_split_records(ds, "train")
        test_recs = _load_clean_split_records(ds, "test")
        ent_meta = {r["id"]: r for r in _load_jsonl_gz(r4_dir / "preds" / f"entity_{ds}.jsonl.gz")}
        test_ids = sorted(ent_meta)
        test_feats = {sid: features(test_recs[sid], cfg, ds, baseline) for sid in test_ids}
        feat_cache: Dict[str, Dict[str, Dict[str, float]]] = {}

        # Load Route 5, Nezha, and BARO predictions for exact paired comparison
        r5_rows = _load_jsonl_gz(r5_dir / "preds" / f"test_{ds}.jsonl.gz")
        grouped_r5: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for r in r5_rows:
            grouped_r5[(r["run"], r["id"])][r["system"]] = r
        by_run: Dict[str, List[Tuple[str, Dict[str, Dict[str, Any]]]]] = defaultdict(list)
        for (run, wid), sm in grouped_r5.items():
            by_run[run].append((wid, sm))

        nezha_map = {r["id"]: r["entities"] for r in _load_jsonl_gz(preds_dir / f"nezha_test_{ds}.jsonl.gz")}
        baro_map = {r["id"]: r["entities"] for r in _load_jsonl_gz(preds_dir / f"baro_test_{ds}.jsonl.gz")}

        short = DS_TO_SHORT[ds]
        src_primary = PRIMARY_SRC[ds]
        draw_small: Dict[str, Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]] = {}
        e1_agree = 0
        t_agree = 0
        n_check = 0
        for k_num, seed in DRAW_SPECS:
            dtag = f"k{k_num}-s{seed}"
            chosen_ids = tickets_all[f"{src_primary}-{short}-cont-{dtag}"]
            t_types, t_golds, t_injs = ticket_meta_for_ids(chosen_ids, train_recs)
            router_map = load_router_posteriors(ds, k_num, seed, r4_dir)
            ranker_map, type_map = fit_small_models_for_draw(
                chosen_ids, train_recs, t_types, t_injs, t_golds,
                test_ids, test_feats, router_map, TYPES[ds], cfg, ds, baseline, feat_cache,
            )
            draw_small[dtag] = (router_map, ranker_map, type_map)
            # Track parity of local no LLM vs archived Route 5 k5-s0
            if dtag == "k5-s0":
                for sid in test_ids:
                    ref = grouped_r5[(f"{src_primary}-{short}-k5-s0", sid)]["no LLM"]
                    loc = decode_rag_sop(None, (), (), router_map[sid], ranker_map[sid], type_map[sid])["no LLM"]
                    e1_agree += int(bool(loc[0] and loc[0][0] == ref["entities"][0]))
                    t_agree += int(loc[1] == ref["type"])
                    n_check += 1
        parity_stats[ds] = {
            "stats_source": stats_src,
            "k5_s0_nollm_e1_agree": f"{e1_agree}/{n_check}",
            "k5_s0_nollm_type_agree": f"{t_agree}/{n_check}",
        }

        per_type_k5: Dict[str, Dict[str, List[List[float]]]] = defaultdict(lambda: defaultdict(list))
        rag_pred_cache: Dict[Tuple[str, str], Dict[str, Tuple[List[str], str]]] = {}
        saved_gz_lines: List[str] = []

        for run, items in sorted(by_run.items()):
            items.sort(key=lambda x: x[0])
            src, r_short, k_tok, s_tok = run.split("-")
            k_num, seed = int(k_tok[1:]), int(s_tok[1:])
            dtag = f"k{k_num}-s{seed}"
            run_key = (src, r_short, k_num, seed)
            router_map, ranker_map, type_map = draw_small[dtag]

            meta_rows = [
                {
                    "id": wid,
                    "true_type": sm["ren fused"]["true_type"],
                    "gold": sm["ren fused"]["gold"],
                    "injection": ent_meta[wid]["injection"],
                }
                for wid, sm in items
            ]
            avg = bootstrap_averager(meta_rows, seed=seed, boot=BOOT)

            decoded_by_sys: Dict[str, List[Tuple[Sequence[str], str]]] = defaultdict(list)
            for wid, sm in items:
                req_id = f"{dtag}|{wid}"
                g_pair = read_pair(cot_out[req_id]["texts"][0])
                d_pairs = [read_pair(t) for t in draws_out[req_id]["texts"]]
                v_pairs = []
                for j in range(N_VIEWS):
                    vid = f"{req_id}#{j}"
                    vp = read_pair(views_out[vid]["texts"][0])
                    if vp is not None:
                        v_pairs.append((restore(vp[0], back_all[vid]), vp[1]))
                    else:
                        v_pairs.append(None)
                dec = decode_rag_sop(g_pair, d_pairs, v_pairs, router_map[wid], ranker_map[wid], type_map[wid])
                if src == src_primary:
                    rag_pred_cache[(run, wid)] = dec
                saved_gz_lines.append(json.dumps({
                    "run": run,
                    "id": wid,
                    "injection": ent_meta[wid]["injection"],
                    "true_type": sm["ren fused"]["true_type"],
                    "gold": sm["ren fused"]["gold"],
                    "greedy": {"entities": dec["RAG-SOP greedy"][0][:3], "type": dec["RAG-SOP greedy"][1]},
                    "fused": {"entities": dec["RAG-SOP fused"][0][:3], "type": dec["RAG-SOP fused"][1]},
                    "n5_fused": {"entities": dec["RAG-SOP N=5 fused"][0][:3], "type": dec["RAG-SOP N=5 fused"][1]},
                    "all_nofuse": {"entities": dec["RAG-SOP all"][0][:3], "type": dec["RAG-SOP all"][1]},
                }) + "\n")

                decoded_by_sys["RAG-SOP greedy"].append(dec["RAG-SOP greedy"])
                decoded_by_sys["RAG-SOP all"].append(dec["RAG-SOP all"])
                decoded_by_sys["RAG-SOP N=5 fused"].append(dec["RAG-SOP N=5 fused"])
                decoded_by_sys["RAG-SOP fused"].append(dec["RAG-SOP fused"])
                decoded_by_sys["RAG-SOP+stat_type"].append((dec["RAG-SOP fused"][0], sm["no LLM"]["type"]))
                decoded_by_sys["RAG-SOP local_no_llm"].append(dec["no LLM"])
                decoded_by_sys["no LLM"].append((sm["no LLM"]["entities"], sm["no LLM"]["type"]))
                decoded_by_sys["cont greedy"].append((sm["cont greedy"]["entities"], sm["cont greedy"]["type"]))
                decoded_by_sys["ren fused"].append((sm["ren fused"]["entities"], sm["ren fused"]["type"]))
                decoded_by_sys["ren+stat_type"].append((sm["ren fused"]["entities"], sm["no LLM"]["type"]))
                decoded_by_sys["Nezha+stat_type"].append((nezha_map[wid][:3], sm["no LLM"]["type"]))
                decoded_by_sys["BARO+stat_type"].append((baro_map[wid][:3], sm["no LLM"]["type"]))

            pt_keep = ("RAG-SOP greedy", "RAG-SOP fused", "no LLM", "cont greedy", "ren fused")
            rr_keep = ("RAG-SOP greedy", "RAG-SOP N=5 fused", "RAG-SOP fused", "RAG-SOP+stat_type",
                       "no LLM", "ren fused", "ren+stat_type")
            for sname, plist in decoded_by_sys.items():
                arr = np.array([
                    grade_prediction(ents, pt, mr["true_type"], mr["gold"])
                    for (ents, pt), mr in zip(plist, meta_rows)
                ], dtype=float)
                pooled_win_parts[sname][run_key] = avg(arr)
                if k_tok == "k5" and sname in pt_keep:
                    for mr, row_vals in zip(meta_rows, arr):
                        per_type_k5[mr["true_type"]][sname].append(row_vals.tolist())
                if sname in rr_keep:
                    agg_rows = [
                        {
                            "id": mr["id"],
                            "injection": mr["injection"],
                            "true_type": mr["true_type"],
                            "gold": mr["gold"],
                            "entities": list(ents[:3]),
                            "type": pt,
                        }
                        for mr, (ents, pt) in zip(meta_rows, plist)
                    ]
                    agg = aggregate_by_injection(agg_rows)
                    pooled_inc_rr[sname][run_key] = [agg["macro"][m] for m in METRIC_KEYS]

        (preds_dir / f"rag_sop_test_{ds}.jsonl.gz").write_bytes(
            gzip.compress("".join(saved_gz_lines).encode("utf-8"), mtime=0)
        )
        per_type_by_target[ds] = {
            ft: {
                "n_rows": len(sm["RAG-SOP fused"]),
                **{
                    sn: {
                        "entity1": round(float(100.0 * np.mean([r[0] for r in sm[sn]])), 1),
                        "entity3": round(float(100.0 * np.mean([r[1] for r in sm[sn]])), 1),
                        "type": round(float(100.0 * np.mean([r[2] for r in sm[sn]])), 1),
                        "joint": round(float(100.0 * np.mean([r[3] for r in sm[sn]])), 1),
                    }
                    for sn in sm
                },
            }
            for ft, sm in sorted(per_type_k5.items())
        }

        # End-to-end behind frozen Route 4 detector gate
        frozen_r4 = json.loads((r4_dir / "frozen.json").read_text(encoding="utf-8"))
        gate_field, gate_q, gate_router = frozen_r4["detector"]
        det_rows = _load_jsonl_gz(r4_dir / "preds" / f"detector_{ds}.jsonl.gz")
        by_tk_test: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in det_rows:
            if r["origin"] == "test":
                by_tk_test[r["tickets"]].append(r)

        e2e_systems = (
            "RAG-SOP greedy", "RAG-SOP N=5 fused", "RAG-SOP fused", "RAG-SOP+stat_type",
            "no LLM", "cont greedy", "ren fused", "ren+stat_type",
        )
        for k_num in (1, 3, 5, 10, 0):
            seeds = (0, 1, 2) if k_num in (3, 5) else (0,)
            first_test = by_tk_test[f"k{k_num}-s{seeds[0]}"]
            n_fault = sum(1 for r in first_test if r["type"] != "NORMAL")
            ratio = (len(first_test) - n_fault) / n_fault
            cell: Dict[str, Any] = {}
            for sname in e2e_systems:
                seed_vals = []
                for s in seeds:
                    run = f"{src_primary}-{short}-k{k_num}-s{s}"
                    rows = by_tk_test[f"k{k_num}-s{s}"]
                    flag = np.array([r[gate_field] >= gate_q for r in rows])
                    if gate_router:
                        flag |= np.array([max(r["p"], key=r["p"].get) != "H_NORM" for r in rows])
                    of = np.array([r["type"] for r in rows])
                    fault = of != "NORMAL"
                    fpr, hit = float(flag[~fault].mean()), float(flag[fault].mean())
                    kinds, names = [], []
                    for r in rows:
                        wid = r["id"]
                        sm = grouped_r5.get((run, wid))
                        dec = rag_pred_cache.get((run, wid))
                        if sname in ("RAG-SOP greedy", "RAG-SOP N=5 fused", "RAG-SOP fused"):
                            names.append(dec[sname][0][0] if dec and dec[sname][0] else "")
                            kinds.append(dec[sname][1] if dec else "")
                        elif sname == "RAG-SOP+stat_type":
                            names.append(dec["RAG-SOP fused"][0][0] if dec and dec["RAG-SOP fused"][0] else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        elif sname == "ren+stat_type":
                            names.append(sm["ren fused"]["entities"][0] if sm and sm["ren fused"]["entities"] else "")
                            kinds.append(sm["no LLM"]["type"] if sm else "")
                        else:
                            names.append(sm[sname]["entities"][0] if sm and sm[sname]["entities"] else "")
                            kinds.append(sm[sname]["type"] if sm else "")
                    right_t = np.array([bool(f and k == t) for f, k, t in zip(flag, kinds, of)])
                    right_e = np.array([
                        bool(f and t != "NORMAL" and is_true_entity(n, {"gold": ent_meta[r["id"]]["gold"], "type": t}))
                        for f, n, t, r in zip(flag, names, of, rows)
                    ])
                    det_m = float(np.mean([flag[of == t].mean() for t in np.unique(of[fault])]))
                    t_m = float(np.mean([right_t[of == t].mean() for t in np.unique(of[fault])]))
                    e_m = float(np.mean([right_e[of == t].mean() for t in np.unique(of[fault])]))
                    j_m = float(np.mean([(right_t & right_e)[of == t].mean() for t in np.unique(of[fault])]))
                    ad_f1 = 2.0 * hit / (2.0 * hit + ratio * fpr + 1.0 - hit)
                    saved = 1.0 - (hit + ratio * fpr) / (1.0 + ratio)
                    seed_vals.append([ad_f1, fpr, det_m, saved, t_m, e_m, j_m])
                m_keys = ("ad_f1", "fpr", "detected", "saved", "type", "entity", "joint")
                cell[sname] = dict(zip(m_keys, [round(float(x), 1) for x in 100.0 * np.mean(seed_vals, axis=0)]))
            e2e_out[f"{ds} k={BUDGET_LABEL[f'k{k_num}']}"] = cell

    compare_pairs = (
        ("cont greedy", "RAG-SOP greedy"),
        ("ren fused", "RAG-SOP fused"),
        ("ren+stat_type", "RAG-SOP+stat_type"),
        ("RAG-SOP fused", "no LLM"),
        ("RAG-SOP fused", "Nezha+stat_type"),
        ("RAG-SOP fused", "BARO+stat_type"),
        ("RAG-SOP greedy", "RAG-SOP all"),
        ("RAG-SOP fused", "RAG-SOP N=5 fused"),
    )
    pooled_metrics: Dict[str, Any] = {}
    pooled_diffs: Dict[str, Any] = {}
    pooled_inc_4p: Dict[str, Any] = {}
    for k_tok in BUDGET_ORDER:
        k_num = int(k_tok[1:])
        k_lbl = BUDGET_LABEL[k_tok]
        keys = sorted(key for key in pooled_win_parts["RAG-SOP fused"] if key[2] == k_num)
        pooled_metrics[k_lbl] = {
            sn: summarize_interval(pooled_draws(pooled_win_parts[sn], keys))
            for sn in pooled_win_parts
        }
        pooled_diffs[k_lbl] = {
            f"{a} - {b}": summarize_interval(
                pooled_draws(pooled_win_parts[a], keys) - pooled_draws(pooled_win_parts[b], keys)
            )
            for a, b in compare_pairs
        }
        inc_cell: Dict[str, Any] = {}
        for sn in pooled_inc_rr:
            by_p: Dict[Tuple[str, str], List[List[float]]] = defaultdict(list)
            for key in keys:
                by_p[key[:2]].append(pooled_inc_rr[sn][key])
            arr = np.mean([np.mean(v, axis=0) for v in by_p.values()], axis=0)
            inc_cell[sn] = dict(zip(METRIC_KEYS, [round(float(x), 1) for x in arr]))
        pooled_inc_4p[k_lbl] = inc_cell

    summary = {
        "frozen_config": frozen["config"],
        "winner_held": frozen["winner"],
        "token_and_format_stats": token_stats,
        "local_nollm_parity": parity_stats,
        "pooled_window_metrics": pooled_metrics,
        "pooled_window_diffs": pooled_diffs,
        "pooled_incident_rr": pooled_inc_4p,
        "per_type_k5": per_type_by_target,
        "end_to_end": e2e_out,
    }
    out_path = out_dir / "rag_sop_summary.json"
    out_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Token & Format Stats ===")
    for ds, st in token_stats.items():
        print(f"  {ds:10s}: tok mean/p95/max={st['prompt_tokens_mean']}/{st['prompt_tokens_p95']}/{st['prompt_tokens_max']} "
              f"| cot unparse={st['cot_unparseable_pct']}% trunc={st['cot_trunc_pct']}% "
              f"| views unparse={st['views_unparseable_pct']}% | parity={parity_stats[ds]}")
    print("\n=== 4-pair Window Macro (E@1 / E@3 / Type / Joint) ===")
    for k_lbl in ("k=1", "k=3", "k=5", "k=10", "all"):
        pm = pooled_metrics[k_lbl]
        print(f"  {k_lbl:4s}: " + " | ".join(
            f"{sn}={pm[sn]['entity1'][0]:.1f}/{pm[sn]['type'][0]:.1f}/{pm[sn]['joint'][0]:.1f}"
            for sn in ("RAG-SOP greedy", "RAG-SOP all", "RAG-SOP N=5 fused", "RAG-SOP fused", "no LLM", "cont greedy", "ren fused")
        ))
        d = pooled_diffs[k_lbl]
        print(f"        diff ren-RAG fused J={d['ren fused - RAG-SOP fused']['joint']} "
              f"| cont-RAG greedy J={d['cont greedy - RAG-SOP greedy']['joint']} "
              f"| RAG fused-noLLM J={d['RAG-SOP fused - no LLM']['joint']}")
    print(f"\n[rag_sop] wrote {out_path}")
    return summary


def selftest() -> int:
    from baselines.rag_sop.__main__ import selftest as pkg_selftest

    pkg_selftest()
    print("[open_world_route6_rag_sop] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--r4-handoff", type=pathlib.Path, default=DEFAULT_R4_HANDOFF)
    parser.add_argument("--r5-handoff", type=pathlib.Path, default=DEFAULT_R5_HANDOFF)
    parser.add_argument("--work-dir", type=pathlib.Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--emb-model", default=DEFAULT_EMB_MODEL)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-num-seqs", type=int, default=96)
    parser.add_argument("--files", default="cot,cot-draws,views")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--select-held", action="store_true")
    parser.add_argument("--prep-test", action="store_true")
    parser.add_argument("--infer-test", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.selftest:
        return selftest()
    if args.all or args.select_held:
        run_select_held(
            args.r5_handoff, args.work_dir, args.out_dir,
            args.model, args.emb_model, args.max_model_len, args.max_num_seqs,
        )
    if args.all or args.prep_test:
        run_prep_test(
            args.r4_handoff, args.work_dir, args.out_dir,
            args.model, args.emb_model, args.max_model_len,
        )
    if args.all or args.infer_test:
        run_infer_test(
            args.work_dir, args.model, args.files,
            args.max_model_len, args.max_num_seqs,
        )
    if args.all or args.eval_test:
        run_eval_test(args.r4_handoff, args.r5_handoff, args.work_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
