#!/usr/bin/env bash
# =============================================================================
# Bring the swift env into a state where SFT runs.
#
#   bash scripts/setup/install_swift_env.sh
#   WITH_FLASH_ATTN=1 bash scripts/setup/install_swift_env.sh
#   ATTN_SDPA_ONLY=1  bash scripts/setup/install_swift_env.sh
#
# Why: Qwen3.5 is a VL architecture, so ms-swift loads a processor via
#   swift/model/models/qwen.py -> qwen_vl_utils -> import torchvision
# Text-only training still needs torchvision, otherwise it fails before loading weights.
# Also: --use_liger_kernel true requires liger-kernel, asserted during argument parsing.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if [ -f scripts/env.sh ]; then
    # shellcheck disable=SC1091
    source scripts/env.sh
fi
CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
SWIFT_ENV="${SWIFT_ENV:-/root/autodl-tmp/conda/swift}"

if [ -f "$CONDA_SH" ]; then
    # shellcheck disable=SC1090
    source "$CONDA_SH"
    conda activate "$SWIFT_ENV"
fi

echo "python: $(command -v python)  ($(python -V 2>&1))"
echo "env:    ${CONDA_PREFIX:-<none>}"
echo

echo "== [1/5] torch + torchvision (versions must match, otherwise ABI breaks) =="
if python -c "import torch, torchvision" 2>/dev/null; then
    python -c "import torch, torchvision; print(f'  installed torch {torch.__version__} / torchvision {torchvision.__version__}')"
else
    # Installing both together lets pip pick a matching pair; torchvision alone may
    # force pip to downgrade torch.
    pip install --only-binary=:all: torch torchvision || pip install torchvision
    python -c "import torch, torchvision; print(f'  torch {torch.__version__} / torchvision {torchvision.__version__}')"
fi
echo

echo "== [2/5] ms-swift + liger-kernel + qwen_vl_utils + msgspec =="
pip install --only-binary=:all: "ms-swift==4.5.0" liger-kernel "qwen_vl_utils>=0.0.14" msgspec || \
    pip install "ms-swift==4.5.0" liger-kernel "qwen_vl_utils>=0.0.14" msgspec
pip install --only-binary=:all: decord 2>/dev/null || echo "  (decord skipped, video only)"
echo

echo "== [3/5] GDN fast path (required for Qwen3.5) =="
# Qwen3.5 is a hybrid architecture; GDN layers only use the Triton fast path when both
# fla and causal_conv1d are importable. Without them it falls back to a pure-PyTorch
# loop: 110 s/it vs 19 s/it measured, a 6x difference.
pip install -U fla-core || echo "  WARN: fla-core install failed"
pip install --only-binary=:all: causal-conv1d \
    || MAX_JOBS="${MAX_JOBS:-16}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
       pip install causal-conv1d --no-build-isolation \
    || echo "  WARN: causal-conv1d build failed; see docs/setup.md for the fallback"
python scripts/checks/check_fast_path.py || true
echo

echo "== [4/5] dependency self-check =="
python - <<'PY'
import importlib.util
mods = {
    "torch": True,
    "torchvision": True,
    "swift": True,
    "liger_kernel": True,
    "qwen_vl_utils": True,
    "flash_attn": False,
    "deepspeed": False,
}
missing_required = []
for name, required in mods.items():
    found = importlib.util.find_spec(name) is not None
    tag = "OK  " if found else ("MISS" if required else "opt ")
    print(f"  [{tag}] {name}")
    if required and not found:
        missing_required.append(name)
if missing_required:
    raise SystemExit(f"required dependencies still missing: {missing_required}")
PY
echo

echo "== [5/5] flash-attn (optional, affects SFT speed only) =="
if [ "${ATTN_SDPA_ONLY:-0}" = "1" ]; then
    echo "  ATTN_SDPA_ONLY=1, skipped. Use ATTN_IMPL=sdpa for SFT."
elif python -c "import flash_attn" 2>/dev/null; then
    python -c "import flash_attn; print('  installed flash_attn', flash_attn.__version__)"
elif [ "${WITH_FLASH_ATTN:-0}" = "1" ]; then
    pip install ninja packaging wheel "setuptools>=70"
    if pip install flash-attn --no-build-isolation; then
        python -c "import flash_attn; print('  flash_attn', flash_attn.__version__)"
    else
        echo "  build failed; use ATTN_IMPL=sdpa (same result)"
    fi
else
    echo "  not installed. Default advice: run with sdpa first:"
    echo "      ATTN_IMPL=sdpa bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh"
    echo "  to build it: WITH_FLASH_ATTN=1 bash scripts/setup/install_swift_env.sh"
fi

echo
echo "== done. Next =="
echo "  MAX_STEPS=5 bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh    # smoke test"
echo "  bash scripts/pipeline/aiops2021_pipeline.sh                 # full run"
