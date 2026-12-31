#!/usr/bin/env bash
# Few-shot GRPO on a new system (Route 4). Run from the repository root in the swift environment.
#
#   MODEL_PATH=<merged source model> GRPO_DATA=<train.jsonl> \
#     bash scripts/lora/Qwen3.5-9B-swift-xfer-grpo.sh RUN_NAME
#
# Overrides (default): MAX_STEPS (60), GROUP_SIZE (8), PER_DEVICE_BS (4), GRAD_ACCUM (8),
#   BETA (0.02), LEARNING_RATE (1e-5), MAX_COMPLETION (384), MAX_LENGTH (12288),
#   USE_VLLM (true: colocated engine), VLLM_MEMORY (0.4), NPROC_PER_NODE (1), SEED (42)
#   XFER_CALLER_PENALTY (0.2), XFER_TYPE_REWARD (0.5): see library/xfer_rl_reward.py
# One step uses PER_DEVICE_BS * GRAD_ACCUM * NPROC_PER_NODE / GROUP_SIZE prompts.
set -euo pipefail

NAME="${1:?usage: Qwen3.5-9B-swift-xfer-grpo.sh RUN_NAME}"
: "${MODEL_PATH:?merged source model}" "${GRPO_DATA:?training rows}"
test -d "$MODEL_PATH" || { echo "[xfer-grpo] ERROR: no model at $MODEL_PATH" >&2; exit 1; }
test -s "$GRPO_DATA" || {
    echo "[xfer-grpo] ERROR: no rows at $GRPO_DATA" >&2
    echo "[xfer-grpo] fix: python scripts/pipeline/open_world_route4_rl.py adapt $NAME" >&2
    exit 1
}
export XFER_CALLER_PENALTY="${XFER_CALLER_PENALTY:-0.2}" XFER_TYPE_REWARD="${XFER_TYPE_REWARD:-0.5}"
OUT_DIR="checkpoints/Qwen3.5-9B-swift/${NAME}"
ENGINE=(--use_vllm false)
if [ "${USE_VLLM:-true}" = "true" ]; then
    ENGINE=(--use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_MEMORY:-0.4}"
            --vllm_max_model_len "${MAX_LENGTH:-12288}" --sleep_level 1)
fi

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
MASTER_PORT="${MASTER_PORT:-$(python scripts/free_port.py)}" \
NPROC_PER_NODE="${NPROC_PER_NODE:-1}" \
swift rlhf \
    --rlhf_type grpo \
    --use-hf true \
    --model "$MODEL_PATH" \
    --tuner_type lora \
    --enable_thinking false \
    --dataset "$GRPO_DATA" \
    --load_from_cache_file false \
    --split_dataset_ratio 0.0 \
    --external_plugins library/xfer_rl_reward.py \
    --reward_funcs xfer_entity xfer_type xfer_faith xfer_fmt \
    --reward_weights 1 1 1 1 \
    --num_generations "${GROUP_SIZE:-8}" \
    --beta "${BETA:-0.02}" \
    --temperature 1.0 --top_p 1.0 \
    --max_completion_length "${MAX_COMPLETION:-384}" \
    --max_length "${MAX_LENGTH:-12288}" \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --per_device_train_batch_size "${PER_DEVICE_BS:-4}" \
    --gradient_accumulation_steps "${GRAD_ACCUM:-8}" \
    --learning_rate "${LEARNING_RATE:-1e-5}" \
    --weight_decay 0.0 --warmup_ratio 0.1 --seed "${SEED:-42}" \
    --lora_rank 8 --lora_alpha 16 --lora_dropout 0.0 \
    --target_modules q_proj k_proj v_proj o_proj down_proj gate_proj up_proj \
    --freeze_vit true --freeze_aligner true \
    --output_dir "$OUT_DIR" --add_version false \
    --max_steps "${MAX_STEPS:-60}" --save_steps "${MAX_STEPS:-60}" --save_only_model true \
    --logging_steps 1 --eval_strategy no --log_completions true \
    --dataset_num_proc 4 --dataloader_num_workers 2 \
    --gradient_checkpointing true \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
    --use_liger_kernel false \
    "${ENGINE[@]}"
