"""Independent S4 CLI for the library pipeline (blind -> GT fallback -> validation).

The implementation lives in :mod:`library.build_sft_targets`; this module only exposes
the stages as a standalone entry point with the same names as the pipeline. Use
``--stage plan`` on a CPU box to render the prompt counts without generating.

    python -m models.build_ad_llm_library_dataset --stage plan --limit 5
    python -m models.build_ad_llm_library_dataset --stage blind --model-path LLMs/Qwen3.5-9B
    python -m models.build_ad_llm_library_dataset --stage targets --model-path LLMs/Qwen3.5-9B
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--library", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument(
        "--stage",
        default="plan",
        choices=("plan", "blind", "targets", "rollouts"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--input-mode",
        default="self",
        choices=("self", "forced"),
        help="form of the SFT input; self is the deployed form and the default",
    )
    parser.add_argument(
        "--offline-cache",
        action="store_true",
        help="rebuild targets from gt_rollouts.jsonl / blind_repairs.jsonl only",
    )
    parser.add_argument("--include-probe", action="store_true")
    parser.add_argument("--allow-below-floor", action="store_true")
    args = parser.parse_args()

    from library.build_sft_targets import run_blind, run_rollouts, run_targets

    namespace = argparse.Namespace(
        run_dir=args.run_dir,
        profile=args.profile,
        library=args.library,
        model_path=args.model_path,
        limit=args.limit,
        dry_run=args.stage == "plan",
        include_probe=args.include_probe,
        allow_below_floor=args.allow_below_floor,
        max_tokens=args.max_tokens,
        top_k=args.top_k,
        input_mode=args.input_mode,
        offline_cache=args.offline_cache,
    )
    if args.stage in ("plan", "blind"):
        return run_blind(namespace)
    if args.stage == "rollouts":
        return run_rollouts(namespace)
    return run_targets(namespace)


if __name__ == "__main__":
    sys.exit(main())
