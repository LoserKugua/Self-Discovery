#!/usr/bin/env bash
# =============================================================================
# Smoke test. Run before the real pipeline; every step reports the actual cause.
#
#   bash scripts/checks/smoke_test.sh
#   GPU_IDS=0,1 bash scripts/checks/smoke_test.sh
#   WITH_SFT=1 bash scripts/checks/smoke_test.sh        # also run 5 SFT steps
#
# Every step can also be run manually:
#   python scripts/checks/check_llm.py --all --gpus 0,1
#   python scripts/checks/check_dataset.py --dataset aiops2021
#   MAX_STEPS=5 bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_IDS="${GPU_IDS:-0,1}"
export GPU_IDS

echo "############ 1/3  model self-check (torch / context budget / vLLM / embedding) ############"
python scripts/checks/check_llm.py --all --gpus "$GPU_IDS"

echo
echo "############ 2/3  dataset layout check (missing data is not fatal) ############"
python scripts/checks/check_dataset.py --dataset "${DATASET_TAG:-aiops2021}" || \
    echo ">>> dataset not ready yet, follow the hints above before --mode full"

if [ "${WITH_SFT:-0}" = "1" ]; then
    echo
    echo "############ 3/3  SFT, 5 steps ############"
    CUDA_VISIBLE_DEVICES="$GPU_IDS" bash -lc \
        "source '${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}' && \
         conda activate '${SWIFT_ENV:-/root/autodl-tmp/conda/swift}' && \
         cd '$REPO_ROOT' && MAX_STEPS=5 bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh"
else
    echo
    echo "############ 3/3  SFT skipped (set WITH_SFT=1 to enable) ############"
fi

echo
echo "smoke test finished."
