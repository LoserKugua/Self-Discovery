#!/usr/bin/env python
"""Reproduce the post-hoc analysis of the aiops2022 4-class run.

Inputs (already kept after cleanup):
  base/diagnosis/error_cases.jsonl
  merged/diagnosis/error_cases.jsonl
  dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/*.jsonl

Outputs:
  metrics.json
  tables.md
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
TYPES = ("CPU", "MEMORY", "DISK", "NETWORK")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def auc(pos: Iterable[float], neg: Iterable[float]) -> float | None:
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    values = sorted(pos + neg)
    rank: dict[float, float] = {}
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        rank[values[i]] = (i + 1 + j + 1) / 2
        i = j + 1
    rpos = sum(rank[v] for v in pos)
    u = rpos - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def det_metrics(rows: list[dict[str, Any]], pred_key: str = "pred_has_anomaly") -> dict[str, Any]:
    tp = sum(1 for r in rows if r["gt_has_anomaly"] and r[pred_key])
    fp = sum(1 for r in rows if not r["gt_has_anomaly"] and r[pred_key])
    fn = sum(1 for r in rows if r["gt_has_anomaly"] and not r[pred_key])
    tn = sum(1 for r in rows if not r["gt_has_anomaly"] and not r[pred_key])
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=p, recall=rec, f1=f1,
                accuracy=(tp + tn) / len(rows))


def end_to_end_type_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for t in TYPES:
        tp = sum(1 for r in rows if r["gt_type"] == t and r["pred_type"] == t)
        fp = sum(1 for r in rows if r["gt_type"] != t and r["pred_type"] == t)
        fn = sum(1 for r in rows if r["gt_type"] == t and r["pred_type"] != t)
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
        out[t] = dict(tp=tp, fp=fp, fn=fn, precision=p, recall=rec, f1=f1)
    return out


def positive_conditioned_type_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    pos = [r for r in rows if r["gt_has_anomaly"]]
    correct = sum(1 for r in pos if r["pred_type"] == r["gt_type"])
    return {
        "n": len(pos),
        "correct": correct,
        "accuracy": correct / len(pos) if pos else 0.0,
    }


def argmax_type(r: dict[str, Any], field: str) -> str | None:
    signals = r.get("signals") or {}
    if not signals:
        return None
    return max(signals.items(), key=lambda kv: kv[1].get(field, 0.0))[0]


def main() -> int:
    base = load_jsonl(ROOT / "base/diagnosis/error_cases.jsonl")
    merged = load_jsonl(ROOT / "merged/diagnosis/error_cases.jsonl")
    b = {r["idx"]: r for r in base}
    m = {r["idx"]: r for r in merged}
    if set(b) != set(m):
        raise SystemExit("base and merged rows differ")

    pos = [r for r in merged if r["gt_has_anomaly"]]
    neg = [r for r in merged if not r["gt_has_anomaly"]]

    metrics: dict[str, Any] = {}
    metrics["detection"] = det_metrics(merged)
    metrics["base_detection"] = det_metrics(base)
    metrics["type_end_to_end"] = end_to_end_type_metrics(merged)
    metrics["base_type_end_to_end"] = end_to_end_type_metrics(base)
    metrics["type_positive_conditioned"] = positive_conditioned_type_metrics(merged)
    metrics["base_type_positive_conditioned"] = positive_conditioned_type_metrics(base)

    metrics["transitions"] = {
        f"{a}->{c}": n
        for (a, c), n in Counter((b[i]["detection"], m[i]["detection"]) for i in b).items()
    }

    by_date: dict[str, Any] = {}
    for date in sorted({r["date"] for r in merged}):
        rows = [r for r in merged if r["date"] == date]
        by_date[date] = det_metrics(rows)
    metrics["by_date"] = by_date

    metrics["auc"] = {
        field: auc([r[field] for r in pos], [r[field] for r in neg])
        for field in ("signal_max", "rel_max", "trace_peak_ms", "trace_bad_status_ratio", "num_tokens")
    }
    metrics["argmax"] = {}
    for field in ("z", "rel"):
        per_type: dict[str, str] = {}
        for t in TYPES:
            rows = [r for r in pos if r["gt_type"] == t]
            hit = sum(1 for r in rows if argmax_type(r, field) == t)
            per_type[t] = f"{hit}/{len(rows)}"
        metrics["argmax"][field] = per_type

    metrics["signal_buckets"] = {}
    for det in ("TP", "FP", "FN", "TN"):
        rows = [r for r in merged if r["detection"] == det]
        metrics["signal_buckets"][det] = {
            "n": len(rows),
            "z_gt_50": sum(r["signal_max"] > 50 for r in rows),
            "z_gt_100": sum(r["signal_max"] > 100 for r in rows),
            "rel_gt_5": sum(r["rel_max"] > 5 for r in rows),
        }

    fp = [r for r in merged if r["detection"] == "FP"]
    fn = [r for r in merged if r["detection"] == "FN"]
    metrics["fp"] = {
        "n": len(fp),
        "by_pred_type": dict(Counter(r["pred_type"] for r in fp)),
        "by_date": dict(Counter(r["date"] for r in fp)),
        "high_signal_50": sum(r["signal_max"] > 50 for r in fp),
        "by_max_type": dict(Counter(r["signal_max_type"] for r in fp)),
    }
    metrics["fn"] = {
        "n": len(fn),
        "by_gt_type": dict(Counter(r["gt_type"] for r in fn)),
        "high_signal_50": sum(r["signal_max"] > 50 for r in fn),
    }

    # Post-hoc evidence gate. Threshold is chosen on the test set here, so this is
    # an upper-bound diagnostic, not a deployable rule.
    gate = {}
    for field in ("rel_max", "signal_max"):
        rows = []
        for t in (0, 0.25, 0.5, 1, 2, 5, 10, 20, 50):
            pred = [r["pred_has_anomaly"] and r[field] >= t for r in merged]
            copy = [dict(r, gated=bool(p)) for r, p in zip(merged, pred)]
            rows.append(dict(threshold=t, **det_metrics(copy, "gated")))
        gate[field] = rows
    metrics["evidence_gate"] = gate

    # token lengths
    tokens = {}
    for det in ("TP", "FP", "FN", "TN"):
        vals = [r["num_tokens"] for r in merged if r["detection"] == det]
        if vals:
            vals.sort()
            tokens[det] = dict(n=len(vals), p50=vals[len(vals) // 2], min=vals[0], max=vals[-1])
    metrics["tokens"] = tokens

    # data distribution
    for split in ("train", "test"):
        path = REPO / f"dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_{'2000_train' if split == 'train' else '1000_test'}.jsonl"
        rows = load_jsonl(path)
        dates: Counter = Counter()
        pos_dates: Counter = Counter()
        neg_dates: Counter = Counter()
        types: Counter = Counter()
        for r in rows:
            lab = r.get("label") or {}
            start = str(lab.get("anomaly_start") or r.get("window_start") or "")[:10]
            dates[start] += 1
            if lab.get("has_anomaly"):
                pos_dates[start] += 1
                types[str(lab.get("anomaly_type"))] += 1
            else:
                neg_dates[start] += 1
        metrics[split] = dict(total=len(rows), dates=dict(dates), positives=dict(pos_dates),
                              negatives=dict(neg_dates), types=dict(types))

    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown tables
    lines = ["# aiops2022 4-class metrics", ""]
    d = metrics["detection"]
    lines += ["## Detection", "",
              "| | TP | FP | FN | TN | P | R | F1 | Acc |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
              f"| merged | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['accuracy']:.4f} |"]
    d = metrics["base_detection"]
    lines += [f"| base | {d['tp']} | {d['fp']} | {d['fn']} | {d['tn']} | {d['precision']:.4f} | {d['recall']:.4f} | {d['f1']:.4f} | {d['accuracy']:.4f} |", ""]
    lines += ["## End-to-end type metrics (FP included)", "",
              "| type | TP | FP | FN | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for t in TYPES:
        x = metrics["type_end_to_end"][t]
        lines.append(f"| {t} | {x['tp']} | {x['fp']} | {x['fn']} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} |")
    lines += ["", "## Positive-conditioned type accuracy", "",
              f"- merged: {metrics['type_positive_conditioned']['correct']}/{metrics['type_positive_conditioned']['n']} = {metrics['type_positive_conditioned']['accuracy']:.4f}",
              f"- base:   {metrics['base_type_positive_conditioned']['correct']}/{metrics['base_type_positive_conditioned']['n']} = {metrics['base_type_positive_conditioned']['accuracy']:.4f}", ""]
    lines += ["## Detection by date", "", "| date | n | TP | FP | FN | TN | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for date, x in metrics["by_date"].items():
        n = x["tp"] + x["fp"] + x["fn"] + x["tn"]
        lines.append(f"| {date} | {n} | {x['tp']} | {x['fp']} | {x['fn']} | {x['tn']} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} |")
    lines += ["", "## Evidence AUC", "", "| field | AUC |", "|---|---:|"]
    for k, v in metrics["auc"].items():
        lines.append(f"| {k} | {v:.3f} |" if v is not None else f"| {k} | n/a |")
    lines += ["", "## Argmax type hit rate", "", "| field | CPU | MEMORY | DISK | NETWORK |", "|---|---:|---:|---:|---:|"]
    for field, x in metrics["argmax"].items():
        lines.append(f"| {field} | {x['CPU']} | {x['MEMORY']} | {x['DISK']} | {x['NETWORK']} |")
    lines += ["", "## Signal buckets", "", "| det | n | z>50 | z>100 | rel>5 |", "|---|---:|---:|---:|---:|"]
    for det, x in metrics["signal_buckets"].items():
        lines.append(f"| {det} | {x['n']} | {x['z_gt_50']} | {x['z_gt_100']} | {x['rel_gt_5']} |")
    lines += ["", "## FP details", "", f"- n={metrics['fp']['n']}, predicted types={metrics['fp']['by_pred_type']}, date={metrics['fp']['by_date']}, z>50={metrics['fp']['high_signal_50']}, max type={metrics['fp']['by_max_type']}",
              "", "## FN details", "", f"- n={metrics['fn']['n']}, gt types={metrics['fn']['by_gt_type']}, z>50={metrics['fn']['high_signal_50']}", ""]
    lines += ["## Evidence gate (threshold chosen on test; diagnostic only)", "", "| field | threshold | TP | FP | FN | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for field, rows in metrics["evidence_gate"].items():
        for x in rows:
            lines.append(f"| {field} | {x['threshold']} | {x['tp']} | {x['fp']} | {x['fn']} | {x['precision']:.3f} | {x['recall']:.3f} | {x['f1']:.3f} |")
    lines += ["", "## Train / test distribution", "", "```json", json.dumps({k: metrics[k] for k in ('train','test')}, indent=2, ensure_ascii=False), "```", ""]
    (ROOT / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print((ROOT / "tables.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
