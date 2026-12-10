#!/usr/bin/env bash
# LoRA SFT for Self-Discovery / aiops2022   (default mode: free)
#
# Tuned for 2 x 96 GiB cards. Run from the repository root.
#
#   bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh [VARIANT] [SFT_NAME]
#   MODE=free bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh
#   RESUME_FROM=checkpoint-125 bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh
#
# Overrides (all optional):
#   MODE=self_disc|free|full|ad|lib   selects the dataset filename
#   MODEL_PATH=LLMs/Qwen3.5-9B
#   ATTN_IMPL=flash_attn|sdpa     auto-detected, falls back to sdpa
#   MAX_STEPS=5                   smoke test
#   SAVE_STEPS=5                  checkpoint interval for a smoke test
#   NUM_TRAIN_EPOCHS=3
#   PER_DEVICE_BS=1 GRAD_ACCUM=8  recommended (removes padding)
#   MAX_LENGTH=32768
#   LIGER=false                   disable liger kernel
#   GROUP_BY_LENGTH=true          batch samples of similar length
#   PACKING=true                  requires flash-attn
#   RESUME_FROM=checkpoint-125    resume training
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

VARIANT="${1:-pos1_neg6}"
# Data mode: self_disc / free / full / ad / lib
MODE="${MODE:-free}"
# SFT_NAME derives from TAG + MODE so ablations never share a checkpoint dir.
SFT_NAME="${2:-${SFT_NAME:-aiops2022_ad_ati_${MODE}}}"
export MODE

# Resolve the training file by glob, never by a hard-coded sample count. The builder
# names its output after the ACTUAL number of rows (`..._<count>_no_train.jsonl`), so a
# hard-coded 2000 silently picks up a stale 5-class file (2000 rows) after the
# POD_FAILURE rows are dropped (the 4-class split is 1800 rows).
#
# The assembled messages_text.jsonl carries no label, so it cannot be checked by
# anomaly type. Pick the file whose row count matches the 4-class training set instead.
DATA_DIR="dataset/data/aiops_align/aiops2022/${VARIANT}"
ALLOWED_TYPES="${ALLOWED_TYPES:-CPU,MEMORY,NETWORK,DISK}"

# 1) which dataset file is the 4-class one? (label-aware)
# MODE=lib reads the stage-4 artifacts directly. The library pipeline writes them
# under results/lib/r0, not under the dataset directory, so the default glob is tried
# first and LIB_RUN_DIR is the fallback.
LIB_RUN_DIR="${LIB_RUN_DIR:-results/lib/r0}"
TRAIN_DATA="${TRAIN_DATA:-}"
if [ -z "$TRAIN_DATA" ]; then
    TRAIN_DATA=$(python "$REPO_ROOT/scripts/data/pick_dataset_file.py" \
        --glob "$DATA_DIR/aiops2022_${MODE}_llm_*_no_train.jsonl" \
        --types "$ALLOWED_TYPES" --quiet) || {
        if [ "$MODE" = "lib" ] && [ -f "$LIB_RUN_DIR/sft_train.jsonl" ]; then
            TRAIN_DATA="$LIB_RUN_DIR/sft_train.jsonl"
        else
            echo "[lora] ERROR: no 4-class training set under $DATA_DIR" >&2
            echo "[lora]        run stage 3+4 of the pipeline first" >&2
            exit 1
        fi
    }
fi
EXPECTED_ROWS=$(wc -l < "$TRAIN_DATA")
echo "[lora] 4-class training set: $TRAIN_DATA ($EXPECTED_ROWS rows)"

# 2) pick the messages_text.jsonl with the same row count
TEXT_DATA="${TEXT_DATA:-}"
if [ -z "$TEXT_DATA" ]; then
    derived="${TRAIN_DATA%.jsonl}_messages_text.jsonl"
    if [ -f "$derived" ]; then
        TEXT_DATA="$derived"
    else
        shopt -s nullglob
        candidates=( "$DATA_DIR"/aiops2022_"${MODE}"_llm_*_no_train_messages_text.jsonl )
        shopt -u nullglob
        matched=()
        for candidate in "${candidates[@]}"; do
            if [ "$(wc -l < "$candidate")" = "$EXPECTED_ROWS" ]; then
                matched+=( "$candidate" )
            else
                echo "[lora] skipping $candidate: $(wc -l < "$candidate") rows, want $EXPECTED_ROWS" >&2
            fi
        done
        if [ "${#matched[@]}" -eq 0 ]; then
            if [ "$MODE" = "lib" ] && [ -f "$LIB_RUN_DIR/sft_train_messages_text.jsonl" ]; then
                TEXT_DATA="$LIB_RUN_DIR/sft_train_messages_text.jsonl"
            else
                echo "[lora] ERROR: no messages_text.jsonl with $EXPECTED_ROWS rows under $DATA_DIR" >&2
                echo "[lora]        rerun stage 4 (rationalization) for the 4-class dataset" >&2
                exit 1
            fi
        fi
        if [ "${#matched[@]}" -gt 1 ]; then
            printf '[lora] ERROR: multiple candidates, set TEXT_DATA explicitly:\n' >&2
            printf '  %s\n' "${matched[@]}" >&2
            exit 1
        fi
        TEXT_DATA="${matched[0]}"
    fi
fi
echo "[lora] resolved TEXT_DATA=$TEXT_DATA ($(wc -l < "$TEXT_DATA") rows)"

MODEL_PATH="${MODEL_PATH:-LLMs/Qwen3.5-9B}"
# Fall back to sdpa when flash-attn is unavailable, otherwise swift raises
#   ImportError: FlashAttention2 has been toggled on, but ... not installed
if [ -z "${ATTN_IMPL:-}" ]; then
    if python -c "import flash_attn" 2>/dev/null; then
        ATTN_IMPL="flash_attn"
    else
        ATTN_IMPL="sdpa"
        echo "[lora] flash-attn not installed, using sdpa (same result, slightly slower)"
    fi
fi
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
SAVE_STEPS="${SAVE_STEPS:-125}"
PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
LIGER="${LIGER:-true}"
GROUP_BY_LENGTH="${GROUP_BY_LENGTH:-false}"
PACKING="${PACKING:-false}"

EXTRA_ARGS=()
if [ -n "${MAX_STEPS:-}" ]; then
    EXTRA_ARGS+=(--max_steps "${MAX_STEPS}")
fi
# Resume: RESUME_FROM=checkpoint-125 (or an absolute path).
# Requires optimizer.states.pt / scheduler.pt / trainer_state.json in that checkpoint;
# `archive_and_shrink.sh --strip-optimizer` removes them.
if [ -n "${RESUME_FROM:-}" ]; then
    case "$RESUME_FROM" in
        */*) RESUME_PATH="$RESUME_FROM" ;;
        *)   RESUME_PATH="checkpoints/Qwen3.5-9B-swift/${SFT_NAME}/${RESUME_FROM}" ;;
    esac
    if [ ! -d "$RESUME_PATH" ]; then
        echo "[lora] ERROR: resume directory not found: $RESUME_PATH" >&2
        exit 1
    fi
    EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_PATH")
    echo "[lora] resuming from $RESUME_PATH"
fi
if [ "${GROUP_BY_LENGTH}" = "true" ]; then
    EXTRA_ARGS+=(--group_by_length true)
    echo "[lora] group_by_length enabled"
fi
if [ "${PACKING}" = "true" ]; then
    if [ "${ATTN_IMPL}" != "flash_attn" ]; then
        echo "[lora] ERROR: PACKING=true requires flash-attn, ATTN_IMPL=${ATTN_IMPL}" >&2
        echo "        install: WITH_FLASH_ATTN=1 bash scripts/setup/install_swift_env.sh" >&2
        echo "        or use PER_DEVICE_BS=1 GRAD_ACCUM=8 instead" >&2
        exit 1
    fi
    EXTRA_ARGS+=(--packing true)
    echo "[lora] packing enabled (binpack to max_length)"
fi

echo "[lora] mode=${MODE}"
echo "[lora] dataset=${TEXT_DATA}"
echo "[lora] out=checkpoints/Qwen3.5-9B-swift/${SFT_NAME}  attn=${ATTN_IMPL} bs=${PER_DEVICE_BS} ga=${GRAD_ACCUM}"

if [ "${SFT_DRY_RUN:-0}" = "1" ]; then
    echo "[lora] dry run: no training executed"
    exit 0
fi

# MASTER_PORT: a fixed port hits EADDRINUSE after an interrupted run, so pick a free one.
# The block below is one line-continued command; do not insert comments inside it.
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
MASTER_PORT="${MASTER_PORT:-$(python "$REPO_ROOT/scripts/free_port.py")}" \
NPROC_PER_NODE="${NPROC_PER_NODE:-2}" \
swift sft \
    --use-hf true \
    --model "${MODEL_PATH}" \
    --tuner_type lora \
    --dataset "${TEXT_DATA}" \
    --load_from_cache_file true \
    --torch_dtype bfloat16 \
    --attn_impl "${ATTN_IMPL}" \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --per_device_train_batch_size "${PER_DEVICE_BS}" \
    --learning_rate 1e-4 \
    --weight_decay 0.0 \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0.0 \
    --target_modules q_proj k_proj v_proj o_proj down_proj gate_proj up_proj \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --output_dir "checkpoints/Qwen3.5-9B-swift/${SFT_NAME}" \
    --add_version false \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 3 \
    --logging_steps 5 \
    --max_length "${MAX_LENGTH}" \
    --warmup_ratio 0.15 \
    --dataset_num_proc 4 \
    --dataloader_num_workers 4 \
    --ddp_find_unused_parameters false \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --use_liger_kernel "${LIGER}" \
    "${EXTRA_ARGS[@]}"
