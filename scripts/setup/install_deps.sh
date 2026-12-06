#!/usr/bin/env bash
# =============================================================================
# Install the inference-side dependencies into the mindlog env, in the right order.
#
#   bash scripts/setup/install_deps.sh
#   SKIP_FLASH_ATTN=1 bash scripts/setup/install_deps.sh
#   FORCE_TORCH=1 bash scripts/setup/install_deps.sh
#
# Why a script: flash-attn / cut_cross_entropy / ring_flash_attn run `import torch`
# inside setup.py while pip builds their metadata, and pip uses an *isolated* build
# environment for source distributions listed in requirements.txt. That environment
# has no torch, so the build fails with "No module named 'torch'". The flag
# --no-build-isolation only applies to the command it is passed to, not to a
# requirements file. Correct order: torch -> wheel packages -> flash-attn alone.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -f scripts/env.sh ]; then
    # shellcheck disable=SC1091
    source scripts/env.sh
fi

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
MINDLOG_ENV="${MINDLOG_ENV:-/root/autodl-tmp/conda/mindlog}"

if [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$MINDLOG_ENV"
fi

echo "python: $(command -v python)  ($(python -V 2>&1))"
echo "env:    ${CONDA_PREFIX:-<none>}"
echo

echo "== [1/4] torch =="
if python -c "import torch" 2>/dev/null && [ "${FORCE_TORCH:-0}" != "1" ]; then
    python - <<'PY'
import torch
print(f"   already installed: torch {torch.__version__} (cuda {torch.version.cuda})")
PY
else
    # PyPI torch wheels ship CUDA 12.8 since 2.7, which covers Blackwell / sm_120.
    pip install --only-binary=:all: torch torchvision
fi

python - <<'PY'
import sys, torch
print(f"   torch {torch.__version__} / cuda {torch.version.cuda} / gpus {torch.cuda.device_count()}")
if torch.cuda.is_available() and torch.cuda.device_count():
    major, minor = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    print(f"   gpu0: {props.name} sm_{major}{minor} {props.total_memory/2**30:.0f}GiB")
    if major >= 12 and "12.8" not in str(torch.version.cuda) and "13." not in str(torch.version.cuda):
        print("   WARN: Blackwell needs a torch wheel built with CUDA >= 12.8, current is "
              f"{torch.version.cuda}. If you later see 'no kernel image is available':")
        print("         pip install --only-binary=:all: --force-reinstall torch torchvision \\")
        print("             --index-url https://download.pytorch.org/whl/cu128")
PY
echo

echo "== [2/4] vllm / transformers (prebuilt wheels only, never build from source) =="
pip install --only-binary=:all: "vllm>=0.10" "transformers>=4.57"
echo

echo "== [3/4] remaining requirements =="
pip install --only-binary=:all: -r requirements.txt
echo

echo "== [4/4] flash-attn (optional) =="
if [ "${SKIP_FLASH_ATTN:-0}" = "1" ]; then
    echo "   SKIP_FLASH_ATTN=1, skipped. Use ATTN_IMPL=sdpa for SFT (5-15% slower, same result)."
elif python -c "import flash_attn" 2>/dev/null; then
    python -c "import flash_attn; print('   already installed:', flash_attn.__version__)"
else
    pip install ninja packaging wheel "setuptools>=70"
    echo "   installing with --no-build-isolation (torch is present in this env)..."
    if pip install flash-attn --no-build-isolation; then
        python -c "import flash_attn; print('   OK flash_attn', flash_attn.__version__)"
    else
        cat <<'EOF'
   flash-attn failed to build. This does not block anything:
     * SFT:       ATTN_IMPL=sdpa bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh
     * inference: vLLM ships its own attention backend
   If you still want it (only affects SFT speed):
     a) check for a prebuilt wheel (cu12 + torch2.x + cp311):
        https://github.com/Dao-AILab/flash-attention/releases
     b) or build from source (needs nvcc, MAX_JOBS<=16, 40-60 min, TMPDIR is on the data disk):
        MAX_JOBS=16 pip install flash-attn --no-build-isolation --no-cache-dir
EOF
    fi
fi

echo
echo "== done; run the smoke test =="
echo "  bash scripts/checks/smoke_test.sh"
