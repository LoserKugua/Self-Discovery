#!/usr/bin/env python
"""Pipeline preflight: required packages, torch/CUDA/GPU capability, key directories.

    python scripts/checks/check_env.py

Exits non-zero with an actionable hint on failure.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

REQUIRED = ["torch", "transformers", "yaml", "numpy", "loguru", "tqdm"]
# Needed only by stage 3 (CoT clustering) or the aiops2025 parquet inputs.
OPTIONAL = {
    "sklearn": "stage 3 CoT clustering",
    "pyarrow": "aiops2025 parquet inputs",
    "vllm": "stages 5/7 evaluation and stage 3 generation",
}
REQUIRED_PATHS = ["config/datagen_config.yaml", "LLMs", "dataset"]


def main() -> int:
    missing = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if missing:
        print(f"missing python packages: {missing}")
        print("  fix: bash scripts/setup/install_deps.sh")
        return 1

    for name, reason in OPTIONAL.items():
        if importlib.util.find_spec(name) is None:
            print(f"optional package missing: {name} ({reason})")

    import torch

    print(
        f"torch {torch.__version__}  cuda {torch.version.cuda}  "
        f"gpus {torch.cuda.device_count()}"
    )
    if not torch.cuda.is_available():
        print("torch.cuda.is_available() is False: driver or container does not expose GPUs")
        return 1
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        print(
            f"  gpu{idx}: {props.name}  {props.total_memory / 2**30:.0f}GiB  "
            f"sm_{props.major}{props.minor}"
        )
        if props.major >= 12 and not any(
            tag in str(torch.version.cuda) for tag in ("12.8", "12.9", "13.")
        ):
            print(f"  WARN: Blackwell needs a torch wheel built with CUDA >= 12.8, current {torch.version.cuda}")

    missing_paths = [rel for rel in REQUIRED_PATHS if not pathlib.Path(rel).exists()]
    if missing_paths:
        print(f"missing paths: {missing_paths} (must exist under {os.getcwd()})")
        print("  fix: bash scripts/setup/autodl_setup.sh")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
