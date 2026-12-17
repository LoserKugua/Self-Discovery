"""T2 prompt ablation: two-call select-then-solve, and the variant summary.

The single-call deployment shape asks the model to select a strategy and to solve the
window in one generation. Two-call splits that into:

1. the unchanged ``self`` prompt, from which the model's own ``[Select]`` line is read;
2. the unchanged ``forced`` prompt, prefilled with that selection instead of the
   router's.

Stage 2 never reads labels. The two calls share the same library, digest and evidence;
the only difference from ``forced`` is who chose the strategy. The summary stage reads
the metrics files of the single-call variants (``baseline`` / ``system`` / ``top2`` /
``top4``) and writes one table, so the ablation is compared on the same split and
decoding configuration.

    python -m library.eval_variants --stage two-call --split val --model <merged>
    python -m library.eval_variants --stage summarize --split val
    python -m library.eval_variants --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

QUAD_KEYS = ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
VARIANTS = ("baseline", "system", "top2", "top4")


def _json(path: pathlib.Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_overrides(
    dataset_rows: Sequence[Mapping[str, Any]],
    generated: Any,
    valid_ids: Sequence[str],
) -> Tuple[Dict[str, Tuple[str, Optional[str]]], List[Dict[str, Any]]]:
    """Selections from stage 1, validated against the library.

    Invalid or missing ids fall back to the frozen router's primary, which is recorded
    per row. A guard row has no selection and is not overridden.
    """
    from library.coverage import parse_selection
    from library.eval_final import _generated_row

    allowed = {str(strategy_id) for strategy_id in valid_ids}
    overrides: Dict[str, Tuple[str, Optional[str]]] = {}
    rows: List[Dict[str, Any]] = []
    for index, row in enumerate(dataset_rows):
        branch = str(row.get("branch") or "")
        sample_id = str(row.get("sample_id") or index)
        if branch == "guard" or not row.get("route_primary"):
            rows.append(
                {
                    "sample_id": sample_id,
                    "selected": None,
                    "used": None,
                    "source": "guard",
                }
            )
            continue
        generated_row = _generated_row(generated, index)
        text = str(
            generated_row.get("raw_response") or generated_row.get("response") or ""
        )
        selected, fallback = parse_selection(text)
        if selected in allowed:
            used = selected
            source = "model"
        else:
            used = str(row.get("route_primary"))
            source = "router_fallback"
        used_fallback = fallback if fallback in allowed else row.get("route_fallback")
        overrides[sample_id] = (used, used_fallback)
        rows.append(
            {
                "sample_id": sample_id,
                "selected": selected,
                "used": used,
                "source": source,
            }
        )
    return overrides, rows


def run_two_call(
    run_dir: pathlib.Path,
    profile: Any,
    split: str,
    model: str,
    exp_prefix: str,
    class_prob: bool = False,
    limit: int = 0,
) -> Dict[str, Any]:
    from library.eval_final import run_split
    from library.strategy import Library
    from library.build_sft_targets import latest_library

    library = Library.load(latest_library(run_dir))
    stage1 = run_split(
        run_dir,
        profile,
        split,
        "self",
        model,
        exp_prefix,
        limit=limit,
        variant="baseline",
        class_prob=class_prob,
        artifact_suffix="_two_call_stage1",
    )
    dataset_rows = _jsonl(pathlib.Path(str(stage1["dataset"])))
    exp = str(stage1.get("exp") or "")
    generated = _json(
        pathlib.Path("results") / "zero-shot" / exp / "generated_answer.json", {}
    )
    overrides, selection_rows = build_overrides(
        dataset_rows, generated, library.ids()
    )
    selection_path = run_dir / f"two_call_selections_{split}.jsonl"
    with selection_path.open("w", encoding="utf-8") as handle:
        for row in selection_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    stage2 = run_split(
        run_dir,
        profile,
        split,
        "forced",
        model,
        exp_prefix,
        limit=limit,
        variant="baseline",
        class_prob=class_prob,
        selections=overrides,
        artifact_suffix="_two_call",
    )

    router_primary = {
        str(row.get("sample_id")): row.get("route_primary") for row in dataset_rows
    }
    considered = [row for row in selection_rows if row["source"] != "guard"]
    agree = sum(
        1
        for row in considered
        if row["selected"] is not None
        and row["selected"] == router_primary.get(str(row["sample_id"]))
    )
    payload = {
        "split": split,
        "model": model,
        "policy": "stage 1 self [Select] -> stage 2 forced with the model's choice",
        "stage1": stage1.get("primary"),
        "stage2": stage2.get("primary"),
        "delta_stage2_minus_stage1": {
            key: stage2["primary"][key] - stage1["primary"][key] for key in QUAD_KEYS
        },
        "selection": {
            "n": len(considered),
            "model": sum(1 for row in considered if row["source"] == "model"),
            "router_fallback": sum(
                1 for row in considered if row["source"] == "router_fallback"
            ),
            "agreement_with_router": round(agree / len(considered), 4)
            if considered
            else None,
        },
        "class_prob_recorded": stage2.get("class_prob"),
        "artifacts": {
            "stage1_metrics": f"metrics_{split}_self_two_call_stage1.json",
            "stage2_metrics": f"metrics_{split}_forced_two_call.json",
            "selections": str(selection_path),
        },
    }
    (run_dir / f"two_call_{split}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[two-call] {split}: stage1={payload['stage1']['ad_f1'] * 100:.2f}pp "
        f"stage2={payload['stage2']['ad_f1'] * 100:.2f}pp "
        f"model_selections={payload['selection']['model']}/"
        f"{payload['selection']['n']}"
    )
    return payload


def summarize(run_dir: pathlib.Path, split: str) -> Dict[str, Any]:
    """One table over the single-call variants plus the two-call result."""
    variants: Dict[str, Any] = {}
    for variant in VARIANTS:
        for mode in ("self", "forced"):
            suffix = "" if variant == "baseline" else f"_{variant}"
            path = run_dir / f"metrics_{split}_{mode}{suffix}.json"
            payload = _json(path)
            if not payload:
                continue
            variants.setdefault(variant, {})[mode] = {
                "primary": payload.get("primary"),
                "precision": payload.get("precision"),
                "recall": payload.get("recall"),
                "illegal_types": payload.get("illegal_types") or {},
                "normal_false_positives": payload.get("normal_false_positives"),
                "select_agreement": payload.get("select_agreement"),
                "prompt_tokens_mean_estimate": payload.get(
                    "prompt_tokens_mean_estimate"
                ),
                "source": str(path),
            }
    from library.bootstrap import paired_bootstrap
    from library.metrics import load_preds, resolve_normal_weight

    # The delta distribution follows the gate convention: NORMAL rows scaled to the
    # D_test class prior, taken from the run's split manifest.
    normal_weight = resolve_normal_weight(run_dir / "split_manifest.json")

    def _bootstrap(old_suffix: str, new_suffix: str) -> Optional[Dict[str, Any]]:
        old_path = run_dir / f"preds_{split}_self{old_suffix}.jsonl"
        new_path = run_dir / f"preds_{split}_self{new_suffix}.jsonl"
        if not old_path.exists() or not new_path.exists():
            return None
        try:
            return paired_bootstrap(
                load_preds(old_path), load_preds(new_path), draws=1000,
                target_neg_pos_ratio=normal_weight,
            ).to_dict()
        except ValueError:
            return None

    for variant, modes in variants.items():
        if variant == "baseline":
            continue
        for mode in modes:
            suffix = f"_{variant}"
            old = run_dir / f"preds_{split}_{mode}.jsonl"
            new = run_dir / f"preds_{split}_{mode}{suffix}.jsonl"
            if not old.exists() or not new.exists():
                continue
            try:
                modes[mode]["bootstrap_vs_baseline"] = paired_bootstrap(
                    load_preds(old), load_preds(new), draws=1000,
                    target_neg_pos_ratio=normal_weight,
                ).to_dict()
            except ValueError:
                pass
    two_call = _json(run_dir / f"two_call_{split}.json")
    if two_call:
        two_call_boot = _bootstrap("_forced", "_forced_two_call")
        if two_call_boot:
            two_call["bootstrap_vs_forced_baseline"] = two_call_boot
    payload = {
        "split": split,
        "variants": variants,
        "two_call": two_call,
        "note": "labels are used only to compute these numbers; the threshold and "
        "variant choice are not fitted here",
    }
    (run_dir / f"t2_ablation_{split}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [f"# T2 library-block ablation ({split})", ""]
    lines.append(
        "| variant | mode | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP | "
        "illegal_type | prompt tokens | select agree |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for variant in VARIANTS:
        for mode in ("self", "forced"):
            item = (variants.get(variant) or {}).get(mode)
            if not item:
                continue
            primary = item["primary"]
            agreement = (item.get("select_agreement") or {}).get("rate")
            lines.append(
                f"| {variant} | {mode} | "
                + " | ".join(
                    f"{primary[key] * 100:.2f}pp" for key in QUAD_KEYS
                )
                + f" | {item['precision']:.3f} | {item['normal_false_positives']} | "
                f"{(item.get('illegal_types') or {}).get('count', 0)} | "
                f"{item['prompt_tokens_mean_estimate']} | "
                f"{agreement if agreement is not None else 'n/a'} |"
            )
    if two_call:
        lines.append("")
        lines.append(
            "Two-call: "
            f"stage1 self {two_call['stage1']['ad_f1'] * 100:.2f}pp -> stage2 forced "
            f"{two_call['stage2']['ad_f1'] * 100:.2f}pp; "
            f"model selections {two_call['selection']['model']}/"
            f"{two_call['selection']['n']}, agreement with router "
            f"{two_call['selection']['agreement_with_router']}"
        )
    lines.append("")
    (run_dir / f"t2_ablation_{split}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[t2] wrote {run_dir / f't2_ablation_{split}.json'} "
          f"({len(variants)} variants)")
    return payload


def selftest() -> int:
    from library.coverage import parse_selection

    primary, fallback = parse_selection(
        "[Select] primary S3 (why: cpu rises); fallback G\n..."
    )
    assert primary == "S3" and fallback == "G"
    assert parse_selection("no select line") == (None, None)
    assert parse_selection("[Select] primary S1") == ("S1", None)

    dataset = [
        {
            "sample_id": "a",
            "branch": "routed",
            "route_primary": "S1",
            "route_fallback": "G",
        },
        {
            "sample_id": "b",
            "branch": "routed",
            "route_primary": "S2",
            "route_fallback": "S1",
        },
        {"sample_id": "c", "branch": "guard", "route_primary": None},
    ]
    generated = [
        {"raw_response": "[Select] primary S2; fallback S1"},
        {"raw_response": "[Select] primary S9; fallback G"},
        {"raw_response": "normal"},
    ]
    overrides, rows = build_overrides(dataset, generated, ["S1", "S2", "G"])
    assert overrides["a"] == ("S2", "S1")
    # S9 does not exist -> the frozen route is used, and the row says so.
    assert overrides["b"] == ("S2", "G")
    assert "c" not in overrides
    assert rows[1]["source"] == "router_fallback" and rows[2]["source"] == "guard"
    print("library.eval_variants selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--stage", choices=("two-call", "summarize"), default="summarize")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--exp-prefix", default=None)
    parser.add_argument("--class-prob", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    run_dir = pathlib.Path(args.run_dir)
    if args.stage == "summarize":
        summarize(run_dir, args.split)
        return 0
    if not args.model:
        parser.error("--model is required for --stage two-call")
    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_two_call(
        run_dir,
        profile,
        args.split,
        args.model,
        args.exp_prefix or f"lib_{run_dir.name}",
        class_prob=args.class_prob,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
