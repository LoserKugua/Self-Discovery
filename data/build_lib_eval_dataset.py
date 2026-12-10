"""Build the library-shaped validation/test JSONL used by ``evaluate_qwen_models``.

This is a thin CLI over :mod:`library.eval_final`: the prompt assembly, the
``library_hash`` in the filename and the ``timeseries`` convention live there and are
not reimplemented here. It needs no GPU and can run before Gate A for the validation
split; the test split is only evaluated in stage 9.

    python -m data.build_lib_eval_dataset --split val --mode both
    python -m data.build_lib_eval_dataset --split test --mode self --limit 20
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
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--mode", default="self", choices=("forced", "self", "both"))
    parser.add_argument("--library", default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    from library.eval_final import build_rows, write_rows
    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_dir = pathlib.Path(args.run_dir)
    library_path = pathlib.Path(args.library) if args.library else None
    modes = ("forced", "self") if args.mode == "both" else (args.mode,)
    outputs = []
    for mode in modes:
        rows, stats = build_rows(
            run_dir,
            profile,
            args.split,
            mode,
            library_path=library_path,
            limit=args.limit,
        )
        outputs.append(write_rows(run_dir, rows, stats))
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
