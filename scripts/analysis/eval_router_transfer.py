"""B0: a source (or seen-class) GBDT+LR router predicting a target D_test directly.

CPU only. Features are aligned by ``dimension_names``: a dimension the target graph does
not produce is 0.0 and extra target dimensions are dropped.

    python scripts/analysis/eval_router_transfer.py \\
        --router <source-run>/router.json --dataset nezha \\
        --manifest <target>/split_manifest.json \\
        --seen-types CPU,NETWORK --unseen-types CODE_ERROR \\
        --src-model aiops2022 --out-dir results/lib/xfer_22_to_nezha/b0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", required=True, help="router.json of the source run")
    parser.add_argument("--dataset", required=True, help="target dataset")
    parser.add_argument("--manifest", required=True, help="target split_manifest.json")
    parser.add_argument("--seen-types", required=True)
    parser.add_argument("--unseen-types", default="")
    parser.add_argument("--allowed-types", default="",
                        help="the target's labels: other router classes are not predicted")
    parser.add_argument("--src-model", default="source")
    parser.add_argument("--norm-stats", default=None, help="metric_norm_stats.json (LOFO)")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    from knowledge.eg_lite import (
        build_eg,
        eg_config_from_profile,
        graph_vector_for_dimensions,
        sample_id_for,
    )
    from knowledge.signals import load_metric_norm_stats
    from library.eval_final import _records_for_split
    from library.metrics import SamplePrediction, evaluate_seen_unseen, save_preds
    from library.profile import load_profile
    from library.router import Router
    from library.split import SplitManifest

    split_csv = lambda value: [t.strip().upper() for t in value.split(",") if t.strip()]
    profile = load_profile(args.profile)
    router = Router.load(pathlib.Path(args.router))
    manifest = SplitManifest.load(pathlib.Path(args.manifest))
    config = eg_config_from_profile(profile, None, dataset=args.dataset)
    if args.norm_stats:
        config = dataclasses.replace(
            config, norm_stats=load_metric_norm_stats(pathlib.Path(args.norm_stats))
        )
    records = {
        sample_id_for(record): record
        for record in _records_for_split("test", dataset=args.dataset)
    }

    preds = []
    produced = set()
    for entry in sorted(manifest.by_split("test"), key=lambda e: e.sample_id):
        graph = build_eg(records[entry.sample_id], config, split="test")
        produced.update(graph.dimension_names)
        produced.update((graph.p1_features or {}).keys())
        route = router.route(
            entry.sample_id,
            graph_vector_for_dimensions(graph, router.dimension_names),
        )
        ranked = sorted(route.probabilities.items(), key=lambda item: (-item[1], item[0]))
        if args.allowed_types:
            # The language models are told the target's type space; so is the router.
            allowed = set(split_csv(args.allowed_types)) | {"NORMAL"}
            ranked = [
                item for item in ranked
                if str(router.target_by_strategy.get(item[0]) or "").upper() in allowed
            ]
        target = next(
            (
                router.target_by_strategy[sid]
                for sid, _ in ranked
                if router.target_by_strategy.get(sid)
            ),
            "NORMAL",
        )
        target = "NORMAL" if route.branch == "guard" else str(target).upper()
        preds.append(
            SamplePrediction(
                sample_id=entry.sample_id,
                pred_is_anomaly=target != "NORMAL",
                pred_type=None if target == "NORMAL" else target,
                gt_is_anomaly=entry.label_has_anomaly,
                gt_type=entry.anomaly_type if entry.label_has_anomaly else None,
                date=entry.date,
                source="b0_gbdt",
            )
        )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_preds(out_dir / "preds_test_self.jsonl", preds)
    metrics = evaluate_seen_unseen(
        preds, split_csv(args.seen_types), split_csv(args.unseen_types)
    )
    dims = list(router.dimension_names)
    metrics.update(
        {
            "target_dataset": args.dataset,
            "src_model": args.src_model,
            "system": "b0",
            "router": args.router,
            "router_dims": len(dims),
            "router_dims_in_target": sum(d in produced for d in dims),
            "router_dims_missing_in_target": [d for d in dims if d not in produced],
        }
    )
    (out_dir / "metrics_test_self.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[b0] {args.src_model}->{args.dataset}: "
        + json.dumps(
            {
                k: metrics[k]
                for k in (
                    "n", "tp", "fp", "fn", "tn", "ad_f1", "ati_acc",
                    "unseen_ad_recall", "unseen_ati_acc",
                    "router_dims", "router_dims_in_target",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
