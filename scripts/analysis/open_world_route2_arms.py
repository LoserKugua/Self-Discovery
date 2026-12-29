"""Compare slow-path arms on the fault windows of one split (CPU, saved answers only).

    python scripts/analysis/open_world_route2_arms.py [--split val]

Type accuracy is averaged over fault types, then over datasets. Entity accuracy counts a
pod and its service as the same component. ``max-z`` answers the entity of the most
deviating series and ``slowest-span`` the pod with the largest self time, without a model.
``cites``: share of written analyses that cite an evidence line naming the labelled entity,
among those that cite any line. Writes results/lib/r2/arms_<split>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from collections import Counter, defaultdict

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "pipeline"))

import open_world_route2 as r2  # noqa: E402  (sets the experiment environment)


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def deploy_answer(text):
    from evaluation.evaluate_qwen_models import (
        extract_ad_prediction, extract_anomaly_type_prediction,
    )
    from library.metrics import normalize_type

    flagged = extract_ad_prediction(text)
    return flagged, normalize_type(extract_anomaly_type_prediction(text)) if flagged else None


EVIDENCE_ID = re.compile(r"\[([MLT]\d+)\]")


def cites_entity(answer, prompt, gold):
    """Whether a cited evidence line names the gold entity; None without a citation."""
    from library.open_world_attrib import service_of

    cited = set(EVIDENCE_ID.findall(answer))
    if not cited:
        return None
    needles = {str(gold).lower(), service_of(str(gold)).lower()}
    lines = [line.lower() for line in prompt.splitlines()
             if (m := EVIDENCE_ID.match(line)) and m.group(1) in cited]
    return any(n in line for n in needles for line in lines)


def heuristic_entities(record, config, dataset):
    from library.open_world_attrib import ranked_series

    ranked = [i for _, _, i in ranked_series(record, config, dataset) if i.entity]
    from knowledge.signals import parse_spans
    spans = parse_spans(record)
    child = defaultdict(float)
    for span in spans:
        if span.parent_id != span.span_id:
            child[span.parent_id] += span.duration_ms
    slow = max(spans, key=lambda s: s.duration_ms - child[s.span_id], default=None)
    return {"max-z": ranked[0].entity if ranked else None, "slowest-span": slow and slow.pod}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    from library.open_world_attrib import entity_match, gold_entity, parse_answer

    table = defaultdict(dict)
    for dataset in r2.TYPES:
        config, pairs = r2.load_split(dataset, args.split)
        faults = {g.sample_id: (r, g) for r, g in pairs if g.gt_is_anomaly}
        gold = {i: gold_entity(r["label"])[0] for i, (r, _) in faults.items()}
        kinds = {i: g.gt_type for i, (_, g) in faults.items()}

        def summarise(types, entities, extra):
            by_type = defaultdict(list)
            for i, predicted in types.items():
                by_type[kinds[i]].append(predicted == kinds[i])
            row = dict(extra)
            if types:
                row["type_acc"] = float(np.mean([np.mean(v) for v in by_type.values()]))
                row["per_type"] = {k: round(float(np.mean(v)), 3) for k, v in by_type.items()}
            if entities:
                hit = [entity_match(e, gold[i]) for i, e in entities.items()]
                row["entity_acc"] = float(np.mean(hit))
                if types:
                    row["both_acc"] = float(np.mean(
                        [h and types[i] == kinds[i] for h, i in zip(hit, entities)]))
            return row

        guesses = {i: heuristic_entities(r, config, dataset) for i, (r, _) in faults.items()}
        for name in ("max-z", "slowest-span"):
            table[name][dataset] = summarise({}, {i: g[name] for i, g in guesses.items()}, {})
        for path in sorted((r2.ROOT / "arms" / args.split / dataset).glob("*.out.jsonl")):
            arm, tag = path.name[: -len(".out.jsonl")].rsplit(".", 1)
            asked = {r["id"]: r for r in read(path.with_name(f"{arm}.in.jsonl"))}
            types, entities, normal_flags, invalid, tokens = {}, {}, [], 0, []
            cited = []
            votes = defaultdict(list)       # repeats of one window: "<id>#<k>"
            for out in read(path):
                tokens.append(out["prompt_tokens"])
                if arm == "deploy":
                    flagged, kind = deploy_answer(out["texts"][0])
                    invalid += flagged is None
                    if out["id"] in faults:
                        types[out["id"]] = kind
                    else:
                        normal_flags.append(bool(flagged))
                elif "#" in out["id"]:
                    parsed = parse_answer(out["texts"][0], asked[out["id"]]["names"])
                    votes[out["id"].rsplit("#", 1)[0]].append(parsed)
                    invalid += parsed["type"] is None
                elif out["id"] in faults:
                    parsed = parse_answer(out["texts"][0], asked[out["id"]]["names"])
                    types[out["id"]], entities[out["id"]] = parsed["type"], parsed["entity"]
                    cited.append(cites_entity(out["texts"][0], asked[out["id"]]["user"],
                                              gold[out["id"]]))
                    invalid += parsed["type"] is None
            for i, answers in votes.items():
                # Majority; a tie keeps the type that was named first.
                for target, key in ((types, "type"), (entities, "entity")):
                    target[i] = Counter(a[key] for a in answers).most_common(1)[0][0]
            extra = {"n": len(types), "invalid": invalid, "prompt_tokens": float(np.mean(tokens)),
                     "predicted": dict(Counter(str(t) for t in types.values()).most_common())}
            with_citation = [c for c in cited if c is not None]
            if len(with_citation) >= 20:
                extra["cites"] = float(np.mean(with_citation))
            if normal_flags:
                extra["normal_flagged"] = float(np.mean(normal_flags))
            table[f"{arm} [{tag}]"][dataset] = summarise(types, entities, extra)

    names = list(r2.TYPES)
    print(f"{'arm':44s} type acc: mean " + " ".join(f"{d[-5:]:>6s}" for d in names)
          + " | entity mean | both | invalid")
    def mean(rows, key):
        values = [r[key] for r in rows.values() if key in r]
        return float(np.mean(values)) if values else float("nan")
    order = sorted(table, key=lambda a: -np.nan_to_num(mean(table[a], "type_acc")))
    for arm in order:
        rows = table[arm]
        cells = " ".join(f"{100 * rows[d]['type_acc']:6.1f}" if d in rows and "type_acc" in rows[d]
                         else "     -" for d in names)
        flagged = [f"{100 * r['normal_flagged']:.0f}" for r in rows.values()
                   if "normal_flagged" in r]
        print(f"{arm:44s} {100 * mean(rows, 'type_acc'):14.1f} {cells} | "
              f"{100 * mean(rows, 'entity_acc'):11.1f} | {100 * mean(rows, 'both_acc'):4.1f} | "
              f"{sum(r.get('invalid', 0) for r in rows.values())}"
              + (f" | cites {100 * mean(rows, 'cites'):.0f}"
                 if any("cites" in r for r in rows.values()) else "")
              + (f" | normal flagged {'/'.join(flagged)}" if flagged else ""))
    out = r2.ROOT / f"arms_{args.split}.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
