#!/usr/bin/env bash
# =============================================================================
# Self-Discovery / aiops202203 pipeline (single node)
#
#   Default data mode: free   (override with MODE=...)
#
#   bash scripts/pipeline/aiops202203_pipeline.sh
#   MODE=free bash scripts/pipeline/aiops202203_pipeline.sh
#   MODE=full SFT_NAME=myexp bash scripts/pipeline/aiops202203_pipeline.sh
#
# MODE selects both the data builder and the dataset filename:
#   self_disc  models.build_ad_llm_self_discovery_dataset   (self-discovery)
#   free       models.build_ad_llm_dataset --prompt-mode free
#   full       models.build_ad_llm_dataset --prompt-mode full
#   ad         models.build_ad_llm_dataset --prompt-mode ad   (detection only)
#
# Stage switches (1 = skip):
#   SKIP_FULL SKIP_SAMPLED SKIP_BUILD SKIP_ZEROSHOT(default 1) SKIP_SFT SKIP_EVAL
#   FORCE_EXTRACT=1 / FORCE_BUILD=1  re-run even when outputs already exist
#
# Forwarded to scripts/lora/*.sh:
#   GPU_IDS PER_DEVICE_BS GRAD_ACCUM ATTN_IMPL LIGER GROUP_BY_LENGTH PACKING
#   MODE SFT_NAME SFT_CHECKPOINT MAX_STEPS RESUME_FROM
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GPU_IDS="${GPU_IDS:-0,1}"
MODE="${MODE:-free}"
export MODE
TEST_POSITIVE="${TEST_POSITIVE:-1}"
TEST_NEGATIVE="${TEST_NEGATIVE:-6}"
VARIANT="pos${TEST_POSITIVE}_neg${TEST_NEGATIVE}"

case "$MODE" in
    self_disc|free|full|ad) ;;
    *) echo "unknown MODE=$MODE (expected self_disc|free|full|ad)" >&2; exit 1 ;;
esac

DATA_DIR="dataset/data/aiops_align/aiops202203/${VARIANT}"
TRAIN_DATA="${DATA_DIR}/aiops202203_${MODE}_llm_Qwen3.5-9B_2000_no_train.jsonl"
TEST_DATA="${DATA_DIR}/aiops202203_${MODE}_llm_Qwen3.5-9B_1000_no_test.jsonl"
TEXT_DATA="${TRAIN_DATA%.jsonl}_messages_text.jsonl"

# One checkpoint directory per mode so ablations never overwrite each other.
SFT_NAME="${SFT_NAME:-aiops202203_ad_ati_${MODE}}"
SFT_CHECKPOINT="${SFT_CHECKPOINT:-checkpoint-375}"

# Rationalization assistant format: fixed 5 steps -> full, variable steps -> free.
case "$MODE" in
    ad|full) RAT_MODE="${RAT_MODE:-full}" ;;
    *)       RAT_MODE="${RAT_MODE:-free}" ;;
esac

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
MINDLOG_ENV="${MINDLOG_ENV:-/root/autodl-tmp/conda/mindlog}"
SWIFT_ENV="${SWIFT_ENV:-/root/autodl-tmp/conda/swift}"
if [ ! -d "$SWIFT_ENV" ] && [ -f "$CONDA_SH" ]; then
    echo "[pipeline] warning: swift env '$SWIFT_ENV' not found; SFT stage will fail" >&2
fi

# Sampled evidence (input for stage 3). Present means stages 1-2 already ran.
CTX_DIR="dataset/data/context_evidence/aiops202203_sampled/${VARIANT}"
TRAIN_CTX="${CTX_DIR}/aiops202203_trace_evidence_sample_2000_train.jsonl"
TEST_CTX="${CTX_DIR}/aiops202203_trace_evidence_sample_1000_test.jsonl"

SKIP_FULL="${SKIP_FULL:-0}"
SKIP_SAMPLED="${SKIP_SAMPLED:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_ZEROSHOT="${SKIP_ZEROSHOT:-1}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
FORCE_EXTRACT="${FORCE_EXTRACT:-0}"
FORCE_BUILD="${FORCE_BUILD:-0}"

if [ "$FORCE_EXTRACT" != "1" ] && [ -f "$TRAIN_CTX" ] && [ -f "$TEST_CTX" ]; then
    if [ "$SKIP_FULL" = "0" ] || [ "$SKIP_SAMPLED" = "0" ]; then
        echo "[pipeline] sampled evidence found, skipping stages 1-2 (FORCE_EXTRACT=1 to force)"
    fi
    SKIP_FULL=1
    SKIP_SAMPLED=1
fi

if [ "$FORCE_BUILD" != "1" ] && [ -f "$TRAIN_DATA" ] && [ -f "$TEST_DATA" ]; then
    if [ "$SKIP_BUILD" = "0" ]; then
        echo "[pipeline] ${MODE} dataset found, skipping stage 3 (FORCE_BUILD=1 to force)"
    fi
    SKIP_BUILD=1
fi

build_dataset() {
    # Set here rather than as a `VAR=x func` prefix: that form differs between shells.
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
    case "$MODE" in
        self_disc)
            python -m models.build_ad_llm_self_discovery_dataset --dataset aiops202203 \
                --test-positive "$TEST_POSITIVE" --test-negative "$TEST_NEGATIVE"
            ;;
        ad|full|free)
            python -m models.build_ad_llm_dataset --dataset aiops202203 --prompt-mode "$MODE" \
                --test-positive "$TEST_POSITIVE" --test-negative "$TEST_NEGATIVE"
            ;;
    esac
}

mkdir -p logs checkpoints results
LOG_FILE="logs/aiops202203_${MODE}_pipeline_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[pipeline] repo=$REPO_ROOT log=$LOG_FILE gpus=$GPU_IDS mode=$MODE variant=$VARIANT"
echo "[pipeline] train=$TRAIN_DATA"
echo "[pipeline] sft_name=$SFT_NAME rat_mode=$RAT_MODE"

# ----------------------------------------------------------------- preflight ---
echo "== [0/7] preflight =="
timeout 180 python scripts/checks/check_prepared.py --dataset aiops202203 --variant "$VARIANT" --mode "$MODE" || true
if [ -f scripts/checks/check_env.py ]; then
    python scripts/checks/check_env.py || {
        echo "environment check failed; run: bash scripts/setup/install_deps.sh" >&2
        exit 1
    }
else
    echo "[pipeline] warning: scripts/checks/check_env.py missing, env check skipped"
fi

# ------------------------------------------------ 1. full context evidence ---
if [ "$SKIP_FULL" = "0" ]; then
    echo "== [1/7] full context evidence extraction (CPU only, slowest stage) =="
    python -m preprocessing.aiops202203_extract_context_evidence --mode full
else
    echo "== [1/7] skipped =="
fi

# -------------------------------------- 2. consistency validation + sampling ---
if [ "$SKIP_SAMPLED" = "0" ]; then
    echo "== [2/7] consistency validation + sampling (validator on GPU $GPU_IDS) =="
    CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m preprocessing.aiops202203_extract_context_evidence \
        --mode sampled --test-positive "$TEST_POSITIVE" --test-negative "$TEST_NEGATIVE"
else
    echo "== [2/7] skipped =="
fi

# ------------------------------------------------------ 3. data synthesis ---
if [ "$SKIP_BUILD" = "0" ]; then
    echo "== [3/7] data synthesis mode=$MODE (generator on GPU $GPU_IDS) =="
    build_dataset
else
    echo "== [3/7] skipped =="
fi

# ------------------------------------------------ 4. rationalization (CPU) ---
if [ -f "$TEXT_DATA" ]; then
    echo "== [4/7] rationalization: exists, skipped =="
else
    echo "== [4/7] rationalization (CPU only, prompt-mode=$RAT_MODE) =="
    python -m models.rationalization_assemble --prompt-mode "$RAT_MODE" \
        --input "$TRAIN_DATA" \
        --messages-output "${TRAIN_DATA%.jsonl}_messages.jsonl" \
        --text-output "$TEXT_DATA"
fi

# ---------------------------------------------------- 5. zero-shot baseline ---
if [ "$SKIP_ZEROSHOT" = "0" ]; then
    echo "== [5/7] zero-shot baseline evaluation (GPU $GPU_IDS) =="
    for model in LLMs/Qwen3.5-9B LLMs/Qwen3.5-27B LLMs/Qwen3.5-35B-A3B; do
        if [ -d "$model" ]; then
            CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m evaluation.evaluate_qwen_models \
                --dataset "$TEST_DATA" --model "$model"
        else
            echo "   skip $model (not found)"
        fi
    done
else
    echo "== [5/7] skipped (SKIP_ZEROSHOT=1) =="
fi

# ------------------------------------------------------------- 6. LoRA SFT ---
if [ "$SKIP_SFT" = "0" ]; then
    echo "== [6/7] LoRA SFT (swift env: $SWIFT_ENV, mode=$MODE) =="
    if [ ! -f "$TEXT_DATA" ]; then
        echo "ERROR: $TEXT_DATA missing, run stage 3/4 first" >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$GPU_IDS" bash -lc \
        "source '$CONDA_SH' && conda activate '$SWIFT_ENV' && cd '$REPO_ROOT' && \
         bash scripts/lora/Qwen3.5-9B-swift-aiops2203.sh '$VARIANT' '$SFT_NAME'"

    MERGED_DIR="checkpoints/Qwen3.5-9B-swift/${SFT_NAME}/${SFT_CHECKPOINT}-merged"
    if [ ! -d "$MERGED_DIR" ]; then
        CUDA_VISIBLE_DEVICES="$GPU_IDS" bash -lc \
            "source '$CONDA_SH' && conda activate '$SWIFT_ENV' && cd '$REPO_ROOT' && \
             swift export --use-hf true \
               --adapters 'checkpoints/Qwen3.5-9B-swift/${SFT_NAME}/${SFT_CHECKPOINT}' \
               --merge_lora true"
    fi
else
    echo "== [6/7] skipped =="
fi

# ------------------------------------------------------------ 7. evaluation ---
if [ "$SKIP_EVAL" = "0" ]; then
    echo "== [7/7] evaluate merged checkpoint =="
    MERGED_DIR="checkpoints/Qwen3.5-9B-swift/${SFT_NAME}/${SFT_CHECKPOINT}-merged"
    if [ -d "$MERGED_DIR" ]; then
        CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m evaluation.evaluate_qwen_models \
            --dataset "$TEST_DATA" \
            --model "$MERGED_DIR" \
            --thinking-mode on \
            --exp "merged-Qwen3.5-9B-swift-${SFT_NAME}-${SFT_CHECKPOINT}_aiops202203_${MODE}_1000_no_test_${VARIANT}"
    else
        echo "ERROR: $MERGED_DIR not found" >&2
        exit 1
    fi
else
    echo "== [7/7] skipped =="
fi

echo "== done; log: $LOG_FILE =="
