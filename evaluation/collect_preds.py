"""Convert ``generated_answer.json`` into per-sample predictions and metrics.

The evaluator writes one JSON object keyed by dataset row index. This entry point maps
those rows back to ``SamplePrediction`` and scores them with the same
:mod:`library.metrics` implementation every gate uses. It is a thin wrapper over
:mod:`library.eval_final`; the parser and the metric convention are not duplicated.

    python -m evaluation.collect_preds \
        --dataset results/lib/r0/eval_data/aiops2022_lib_val_self_ab12cd34.jsonl \
        --exp lib_2gpu_val_self --split val --mode self
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _read_jsonl(path: pathlib.Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--generated", default=None,
                        help="generated_answer.json; derived from --exp when omitted")
    parser.add_argument("--exp", default=None,
                        help="results/zero-shot/<exp>/generated_answer.json")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--mode", default="self", choices=("forced", "self"))
    parser.add_argument("--source", default="")
    parser.add_argument("--normal-weight", type=float, default=None)
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    from library.eval_final import collect_generated, select_agreement, write_metrics
    from library.split import SplitManifest

    dataset = pathlib.Path(args.dataset)
    if args.generated:
        generated_path = pathlib.Path(args.generated)
    elif args.exp:
        generated_path = pathlib.Path("results") / "zero-shot" / args.exp / "generated_answer.json"
    else:
        parser.error("give --generated or --exp")
    if not dataset.exists():
        raise SystemExit(f"[collect] missing dataset {dataset}")
    if not generated_path.exists():
        raise SystemExit(
            f"[collect] missing {generated_path}\n"
            "[collect] fix: run the evaluator first, or pass --generated"
        )

    rows = _read_jsonl(dataset)
    generated = json.loads(generated_path.read_text(encoding="utf-8"))
    run_dir = pathlib.Path(args.run_dir)
    manifest_path = run_dir / "split_manifest.json"
    if manifest_path.exists():
        manifest = SplitManifest.load(manifest_path)
    else:
        manifest = SimpleNamespace(normal_weight=args.normal_weight)
    preds = collect_generated(
        rows, generated, args.split, args.mode,
        source=args.source or f"eval_{args.mode}",
    )
    agreement = select_agreement(rows, preds, generated)
    result_path = generated_path.parent / "result.json"
    evaluator_result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.exists()
        else {}
    )
    payload = write_metrics(
        run_dir,
        args.split,
        args.mode,
        preds,
        manifest,
        evaluator_result=evaluator_result,
        agreement=agreement,
        model=args.model,
    )
    print(json.dumps(payload["primary"], ensure_ascii=False))
    # The historical convention, printed beside it so a number can be traced to its
    # weight without opening the JSON.
    print(json.dumps(payload.get("unweighted") or {}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
