"""Audit transfer / LOFO artifacts for mistakes that would not raise on their own.

    python scripts/checks/check_xfer.py prep              # manifests, libraries, routers,
                                                          # paired eval prompts
    python scripts/checks/check_xfer.py s4 SRC VARIANT    # SFT training text of one run

Exit code 1 lists every violated property.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import xfer_plan as plan  # noqa: E402  (sets the experiment environment)

CARD_PATTERN = re.compile(r"^- (G|H_[A-Z]+) \(.*?(?=^- (?:G|H_[A-Z]+) \(|^Use only the)", re.M | re.S)
RENDER_SAMPLES = 100
FAILURES: List[str] = []


def check(ok: bool, message: str) -> None:
    print(("  ok   " if ok else "  FAIL ") + message)
    if not ok:
        FAILURES.append(message)


def read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def canonical(prompt: str) -> str:
    """The prompt with its strategy cards sorted, so shuffled order compares equal."""
    cards = sorted(m.group(0).rstrip() for m in CARD_PATTERN.finditer(prompt))
    return CARD_PATTERN.sub("", prompt) + "\n".join(cards)


def check_prep() -> None:
    from library.split import SplitManifest

    targets = {
        d: SplitManifest.load(plan.TARGETS / d / "split_manifest.json") for d in plan.TYPES
    }
    for key, source in plan.SOURCES.items():
        print(f"[prep] {key}")
        manifest = SplitManifest.load(source.run_dir / "split_manifest.json")
        check(manifest.dataset == source.dataset, f"{key}: manifest dataset {manifest.dataset}")
        has_stats = (source.run_dir / "metric_norm_stats.json").exists()
        check(has_stats == source.lofo, f"{key}: norm stats present={has_stats}, LOFO={source.lofo}")
        library = json.loads((source.run_dir / "library_it0.json").read_text())
        offered = {s.get("target_type") for s in library["strategies"]} - {None, "NORMAL"}
        check(offered == set(source.types), f"{key}: library types {sorted(offered)}")
        router = json.loads((source.run_dir / "router.json").read_text())
        routed = {v for v in router["target_by_strategy"].values() if v} - {"NORMAL"}
        check(routed <= set(source.types), f"{key}: router classes {sorted(routed)}")
        if source.lofo:
            # Same dataset for train and test: the two manifests must split identically.
            test = {e.sample_id for e in targets[source.dataset].by_split("test")}
            train = {e.sample_id for e in manifest.by_split("train")}
            check(not test & train, f"{key}: {len(test & train)} test ids inside D_tr")
            check(test == {e.sample_id for e in manifest.by_split("test")},
                  f"{key}: D_test equals the target D_test")
            fitted = SplitManifest.load(source.run_dir / "router_seen" / "split_manifest.json")
            held = [e for e in fitted.entries if e.split != "test" and e.label_has_anomaly
                    and e.anomaly_type in source.held_out]
            check(not held, f"{key}: {len(held)} held-out rows reach the router fit")
    lofo25 = [s for s in plan.SOURCES.values() if s.lofo and s.dataset == "aiops2025"]
    texts = {(s.run_dir / "metric_norm_stats.json").read_text() for s in lofo25}
    check(len(texts) == 1, "LOFO aiops2025 runs share one norm-stats scale")

    print("[prep] eval prompts")
    groups: Dict[pathlib.Path, plan.Eval] = {item.out_dir: item for item in plan.evaluations()}
    for out_dir, item in groups.items():
        if item.system != "nocard_ep1":
            continue
        partner = out_dir.parent / item.system.replace("nocard", "withcard")
        name = f"eval_data/{item.target}_lib_test_self.jsonl"
        without, with_card = read_jsonl(out_dir / name), read_jsonl(partner / name)
        same_ids = [r["sample_id"] for r in without] == [r["sample_id"] for r in with_card]
        check(same_ids, f"{out_dir.parent.name}: No-Card / With-Card use the same windows")
        evidence_same = all(
            a["input"].split("### Signal Summary")[-1].split("### Candidate")[0]
            == b["input"].split("### Signal Summary")[-1].split("### Candidate")[0]
            and a["input"].split("### Input Evidence")[-1]
            == b["input"].split("### Input Evidence")[-1]
            for a, b in zip(without, with_card)
        )
        check(evidence_same, f"{out_dir.parent.name}: paired prompts share digest and evidence")


def check_s4(key: str, variant: str) -> None:
    from knowledge.eg_lite import (
        build_eg,
        eg_config_from_profile,
        render_digest_with_p1,
        sample_id_for,
    )
    from knowledge.signals import load_metric_norm_stats
    from library.coverage_runner import build_sample_index
    from library.profile import load_profile
    from library.prompts import (
        LABEL_MENTION_PATTERN,
        P1_CARD_REFERENCE_PATTERN,
        P1_RULE_ID_PATTERN,
        render_deploy_prompt,
    )
    from library.split import SplitManifest
    from library.strategy import Library

    source = plan.SOURCES[key]
    run = plan.s4_dir(source, variant)
    if os.environ.get("XFER_SMOKE"):
        run = plan.RESULTS / "_smoke" / f"{key}_{variant}"
    print(f"[s4] {key}/{variant} in {run}")
    manifest = SplitManifest.load(run / "split_manifest.json")
    entries = {e.sample_id: e for e in manifest.entries}
    library = Library.load(run / "library_it0.json")
    rows = read_jsonl(run / "sft_train.jsonl")
    texts = read_jsonl(run / "sft_train_messages_text.jsonl")
    stats = json.loads((run / "sft_stats.json").read_text())
    check(len(rows) == len(texts) > 0, f"{len(rows)} targets / {len(texts)} training texts")
    check(len({r["sample_id"] for r in rows}) == len(rows), "one target per window")

    wrong_split = [r for r in rows if entries[r["sample_id"]].split != "train"]
    check(not wrong_split, f"{len(wrong_split)} targets outside D_tr")
    held = [r for r in rows if entries[r["sample_id"]].label_has_anomaly
            and entries[r["sample_id"]].anomaly_type in source.held_out]
    check(not held, f"{len(held)} held-out windows in the training data")

    wrong_label = []
    bad_select = []
    for row, text in zip(rows, texts):
        entry = entries[row["sample_id"]]
        answer = text["messages"][-1]["content"]
        classes = re.findall(r"<class>\s*([AB])\.", answer)
        kinds = [k.strip().upper() for k in re.findall(r"<type>\s*([^<>\n]+?)\s*</type>", answer)]
        want_class = "A" if entry.label_has_anomaly else "B"
        want_type = entry.anomaly_type.upper() if entry.label_has_anomaly else "NONE"
        if classes != [want_class] or kinds != [want_type]:
            wrong_label.append((row["sample_id"], classes, kinds, want_type))
        selected = re.findall(r"\[Select\]\s*primary\s+([A-Za-z0-9_]+)", answer)
        if len(selected) != 1 or selected[0] not in library.ids() or "[Verify]" in answer:
            bad_select.append((row["sample_id"], selected))
    check(not wrong_label, f"{len(wrong_label)} targets disagree with ground truth {wrong_label[:3]}")
    check(not bad_select, f"{len(bad_select)} targets with a bad [Select]/[Verify] {bad_select[:3]}")

    leaks = collections.Counter()
    listed = f"allowed categories {'/'.join(source.types)}."
    for text in texts:
        prompt = text["messages"][0]["content"]
        leaks["label block"] += "Reference label" in prompt
        leaks["forced prefill"] += "Forced strategy assignment" in prompt
        leaks["p1-router"] += "p1-router" in prompt
        leaks["DIS_ rule"] += bool(P1_RULE_ID_PATTERN.search(prompt))
        leaks["answer mentions the label"] += bool(
            LABEL_MENTION_PATTERN.search(text["messages"][-1]["content"])
        )
        leaks["P1 card reference"] += bool(P1_CARD_REFERENCE_PATTERN.search(prompt))
        leaks["calendar date"] += bool(re.search(r"\b20\d\d-\d\d-\d\d", prompt))
        leaks["unfilled placeholder"] += bool(re.search(r"<ts(_\d+)?>|\{[a-z_]+_block\}", prompt))
        leaks["allowed list"] += listed not in prompt
        cards = re.findall(r"^- (G|H_[A-Z]+) \(", prompt, re.M)
        leaks["card set"] += sorted(cards) != sorted(library.ids())
        guidance = re.findall(r"^- ([A-Z_]+): ", prompt.split("### Signal Summary")[0], re.M)
        leaks["K1 entries"] += tuple(guidance) != source.types
    check(not +leaks, f"prompt content: {dict(+leaks) or 'clean'}")

    # Train / test rendering: the evaluation path must produce the same user message.
    profile = load_profile(plan.PROFILE)
    config = eg_config_from_profile(profile, None, dataset=source.dataset)
    if source.lofo:
        config = dataclasses.replace(config, norm_stats=load_metric_norm_stats(
            plan.lofo_norm_stats(source.dataset)))
    index = build_sample_index(run)
    step = max(1, len(rows) // RENDER_SAMPLES)
    sampled = list(zip(rows, texts))[::step]
    different = []
    for row, text in sampled:
        record = index[row["sample_id"]]
        assert sample_id_for(record) == row["sample_id"]
        graph = build_eg(record, config, split="test")
        _, rebuilt = render_deploy_prompt(
            record, library, render_digest_with_p1(graph, config, None),
            select_mode="self", dataset=source.dataset, allowed_types=source.types,
        )
        if canonical(rebuilt) != canonical(text["messages"][0]["content"]):
            different.append(row["sample_id"])
    check(not different,
          f"{len(different)}/{len(sampled)} training prompts differ from the eval rendering "
          f"{different[:3]}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(plan.BASE_MODEL)
    lengths = [
        len(tokenizer(
            tokenizer.apply_chat_template(t["messages"], tokenize=False, enable_thinking=True),
            add_special_tokens=False,
        )["input_ids"])
        for t in texts
    ]
    check(min(lengths) > 200, f"shortest training row has {min(lengths)} tokens (sane count)")
    # swift drops longer rows without failing, so the training limit must cover them all.
    limit = int(os.environ.get("MAX_LENGTH", "49152"))
    over = sum(n > limit for n in lengths)
    check(over == 0, f"{over} rows exceed max_length {limit} (longest {max(lengths)} tokens)")

    kinds = collections.Counter(
        entries[r["sample_id"]].anomaly_type if entries[r["sample_id"]].label_has_anomaly
        else "NORMAL" for r in rows
    )
    available = collections.Counter(
        e.anomaly_type if e.label_has_anomaly else "NORMAL"
        for e in manifest.by_split("train")
        if not (e.label_has_anomaly and e.anomaly_type in source.held_out)
    )
    kept_normals = (stats.get("s4_normal_filter") or {}).get("kept_normals")
    if kept_normals is not None:
        available["NORMAL"] = kept_normals     # Route 1 trains on hard NORMALs only
    print(f"  targets per class {dict(kinds)} of D_tr {dict(available)}")
    print(f"  sources {stats.get('source_counts')} excluded={stats.get('excluded_count')}")
    if not os.environ.get("XFER_SMOKE"):
        short = {k: (kinds[k], n) for k, n in available.items() if kinds[k] < 0.6 * n}
        check(not short, f"classes losing over 40% of their windows: {short or 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("prep")
    s4 = sub.add_parser("s4")
    s4.add_argument("source", choices=sorted(plan.SOURCES))
    s4.add_argument("variant", choices=("ours", "b3"))
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    if args.stage == "prep":
        check_prep()
    else:
        check_s4(args.source, args.variant)
    if FAILURES:
        print(f"[check_xfer] {len(FAILURES)} failures")
        return 1
    print("[check_xfer] all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
