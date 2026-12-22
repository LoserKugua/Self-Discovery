#!/usr/bin/env bash
# P3 RLVR (2-GPU GRPO via ms-swift 4.5.0) for Self-Discovery.
#
# Defaults come from config/lib_2gpu.yaml: rl. Run from repository root inside the
# swift conda environment (or prepend /root/autodl-tmp/conda/swift/bin to PATH).
#
#   bash scripts/lora/Qwen3.5-9B-swift-grpo.sh [RLVR_NAME]
#   DRY_RUN=1 bash scripts/lora/Qwen3.5-9B-swift-grpo.sh
#   LAMBDA_FP=2.0 MAX_STEPS=200 bash scripts/lora/Qwen3.5-9B-swift-grpo.sh aiops2022_rlvr_lam2
#
# Overrides (all optional):
#   MODEL_PATH      starting merged checkpoint (default: p1b checkpoint-258-merged)
#   GRPO_DATA       GRPO jsonl with messages + solution metadata
#   RLVR_LAMBDA_FP  NORMAL false-positive penalty (default: 1.0)
#   GROUP_SIZE      GRPO num_generations G (default: 4)
#   BETA            KL penalty beta (default: 0.02)
#   LEARNING_RATE   LoRA learning rate (default: 1e-5)
#   MAX_STEPS       optimizer steps (default: 200; DRY_RUN=1 forces 10)
#   SAVE_STEPS      checkpoint interval (default: 50; DRY_RUN=1 forces 5)
#   PER_DEVICE_BS   micro-batch completions per GPU (default: 1)
#   GRAD_ACCUM      gradient accumulation steps (default: 4 -> 2 GPUs * 1 * 4 = 8 = 2 prompts x G=4)
#   MAX_COMPLETION  max completion tokens (default: 2048)
#   MAX_LENGTH      max total sequence length (default: 20480)
#   USE_VLLM        false (default, zero extra deps) | true
#   RESUME_FROM     checkpoint-50 or absolute path to resume training
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DRY_RUN="${DRY_RUN:-0}"
DEFAULT_NAME="aiops2022_rlvr_p3"
if [ "$DRY_RUN" = "1" ]; then
    DEFAULT_NAME="aiops2022_rlvr_p3_dryrun"
fi
RLVR_NAME="${1:-${RLVR_NAME:-$DEFAULT_NAME}}"

MODEL_PATH="${MODEL_PATH:-checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1b/checkpoint-258-merged}"
if [ "$DRY_RUN" = "1" ]; then
    GRPO_DATA="${GRPO_DATA:-results/lib/p3_rlvr/grpo_dry_run.jsonl}"
    MAX_STEPS="${MAX_STEPS:-10}"
    SAVE_STEPS="${SAVE_STEPS:-5}"
else
    GRPO_DATA="${GRPO_DATA:-results/lib/p3_rlvr/grpo_train.jsonl}"
    MAX_STEPS="${MAX_STEPS:-200}"
    SAVE_STEPS="${SAVE_STEPS:-50}"
fi

if [ ! -d "$MODEL_PATH" ]; then
    echo "[rlvr] ERROR: starting model not found: $MODEL_PATH" >&2
    exit 1
fi
if [ ! -f "$GRPO_DATA" ]; then
    echo "[rlvr] ERROR: GRPO dataset not found: $GRPO_DATA" >&2
    echo "[rlvr] fix: LIB_P1_MODE=1 OMP_NUM_THREADS=1 python -m library.rlvr_data --stage dry-run --run-dir results/lib/p2_hybrid --out-dir results/lib/p3_rlvr" >&2
    exit 1
fi

if [ -z "${ATTN_IMPL:-}" ]; then
    if python -c "import flash_attn" 2>/dev/null; then
        ATTN_IMPL="flash_attn"
    else
        ATTN_IMPL="sdpa"
        echo "[rlvr] flash-attn not installed, using sdpa"
    fi
fi

export RLVR_LAMBDA_FP="${RLVR_LAMBDA_FP:-${LAMBDA_FP:-1.0}}"
export RLVR_WRONG_ATI_REWARD="${RLVR_WRONG_ATI_REWARD:-0.2}"
export RLVR_FN_PENALTY="${RLVR_FN_PENALTY:-0.0}"
GROUP_SIZE="${GROUP_SIZE:-4}"
BETA="${BETA:-0.02}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
LORA_RANK="${LORA_RANK:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
MAX_COMPLETION="${MAX_COMPLETION:-2048}"
MAX_LENGTH="${MAX_LENGTH:-20480}"
TEMPERATURE="${TEMPERATURE:-1.0}"
USE_VLLM="${USE_VLLM:-false}"
LIGER="${LIGER:-true}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

OUT_DIR="checkpoints/Qwen3.5-9B-swift/${RLVR_NAME}"
EXTRA_ARGS=()
if [ -n "${RESUME_FROM:-}" ]; then
    case "$RESUME_FROM" in
        */*) RESUME_PATH="$RESUME_FROM" ;;
        *)   RESUME_PATH="${OUT_DIR}/${RESUME_FROM}" ;;
    esac
    if [ ! -d "$RESUME_PATH" ]; then
        echo "[rlvr] ERROR: resume directory not found: $RESUME_PATH" >&2
        exit 1
    fi
    EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_PATH")
    echo "[rlvr] resuming from $RESUME_PATH"
fi

if [ "$USE_VLLM" = "true" ]; then
    VLLM_MODE="${VLLM_MODE:-colocate}"
    EXTRA_ARGS+=(--use_vllm true --vllm_mode "$VLLM_MODE")
else
    EXTRA_ARGS+=(--use_vllm false)
fi

echo "[rlvr] model=${MODEL_PATH}"
echo "[rlvr] dataset=${GRPO_DATA} ($(wc -l < "$GRPO_DATA") rows)"
echo "[rlvr] out=${OUT_DIR}  G=${GROUP_SIZE} beta=${BETA} lr=${LEARNING_RATE} lambda_fp=${RLVR_LAMBDA_FP} wrong_ati=${RLVR_WRONG_ATI_REWARD} fn_pen=${RLVR_FN_PENALTY}"
echo "[rlvr] bs=${PER_DEVICE_BS} ga=${GRAD_ACCUM} max_steps=${MAX_STEPS} max_completion=${MAX_COMPLETION} use_vllm=${USE_VLLM}"

if [ "${GRPO_PRINT_ONLY:-0}" = "1" ]; then
    echo "[rlvr] GRPO_PRINT_ONLY=1: skipping execution"
    exit 0
fi

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
MASTER_PORT="${MASTER_PORT:-$(python "$REPO_ROOT/scripts/free_port.py")}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift rlhf \
    --rlhf_type grpo \
    --use-hf true \
    --model "${MODEL_PATH}" \
    --tuner_type lora \
    --enable_thinking true \
    --no_add_non_thinking_prefix \
    --dataset "${GRPO_DATA}" \
    --split_dataset_ratio 0.0 \
    --external_plugins "${REPO_ROOT}/library/rlvr_reward.py" \
    --reward_funcs rlvr_ans rlvr_fmt rlvr_faith \
    --reward_weights 1.0 0.1 0.2 \
    --num_generations "${GROUP_SIZE}" \
    --beta "${BETA}" \
    --temperature "${TEMPERATURE}" \
    --top_p 1.0 \
    --max_completion_length "${MAX_COMPLETION}" \
    --max_length "${MAX_LENGTH}" \
    --torch_dtype bfloat16 \
    --attn_impl "${ATTN_IMPL}" \
    --per_device_train_batch_size "${PER_DEVICE_BS}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate "${LEARNING_RATE}" \
    --weight_decay 0.0 \
    --warmup_ratio 0.1 \
    --lora_rank "${LORA_RANK}" \
    --lora_alpha "${LORA_ALPHA}" \
    --lora_dropout 0.0 \
    --target_modules q_proj k_proj v_proj o_proj down_proj gate_proj up_proj \
    --freeze_vit true \
    --freeze_aligner true \
    --output_dir "${OUT_DIR}" \
    --add_version false \
    --max_steps "${MAX_STEPS}" \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 3 \
    --logging_steps 1 \
    --eval_strategy no \
    --log_completions true \
    --dataset_num_proc 4 \
    --dataloader_num_workers 2 \
    --ddp_find_unused_parameters false \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --use_liger_kernel "${LIGER}" \
    "${EXTRA_ARGS[@]}"
