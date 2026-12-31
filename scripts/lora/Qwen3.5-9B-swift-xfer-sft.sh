#!/usr/bin/env bash
# Few-shot SFT or DPO baselines of Route 4. Run from the repository root in the swift environment.
#
#   MODEL_PATH=<start model> DATA=<train.jsonl> bash scripts/lora/Qwen3.5-9B-swift-xfer-sft.sh NAME
#
# Overrides (default): KIND (sft; dpo needs rejected_response rows), EPOCHS (4),
#   LEARNING_RATE (1e-4), MAX_LENGTH (12288), BATCH (8 rows per optimizer step), SEED (42)
set -euo pipefail

NAME="${1:?usage: Qwen3.5-9B-swift-xfer-sft.sh NAME}"
: "${MODEL_PATH:?start model}" "${DATA:?training rows}"
test -s "$DATA" || { echo "[xfer-sft] ERROR: no rows at $DATA" >&2; exit 1; }
COMMAND=(sft)
[ "${KIND:-sft}" != dpo ] || COMMAND=(rlhf --rlhf_type dpo --beta 0.1)

PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
MASTER_PORT="${MASTER_PORT:-$(python scripts/free_port.py)}" \
NPROC_PER_NODE=1 \
swift "${COMMAND[@]}" \
    --use-hf true \
    --model "$MODEL_PATH" \
    --tuner_type lora \
    --enable_thinking false \
    --dataset "$DATA" \
    --load_from_cache_file false \
    --split_dataset_ratio 0.0 \
    --torch_dtype bfloat16 --attn_impl sdpa \
    --num_train_epochs "${EPOCHS:-4}" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "${BATCH:-8}" \
    --learning_rate "${LEARNING_RATE:-1e-4}" \
    --weight_decay 0.0 --warmup_ratio 0.1 --seed "${SEED:-42}" \
    --lora_rank 8 --lora_alpha 16 --lora_dropout 0.0 \
    --target_modules q_proj k_proj v_proj o_proj down_proj gate_proj up_proj \
    --freeze_vit true --freeze_aligner true \
    --output_dir "checkpoints/Qwen3.5-9B-swift/${NAME}" --add_version false \
    --save_strategy epoch --save_total_limit 1 --save_only_model true \
    --logging_steps 1 --eval_strategy no \
    --max_length "${MAX_LENGTH:-12288}" \
    --dataset_num_proc 4 --dataloader_num_workers 2 \
    --gradient_checkpointing_kwargs '{"use_reentrant": false}'
