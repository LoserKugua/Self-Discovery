#!/bin/bash --login
#SBATCH --job-name=sd-nezha-sft
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code
#SBATCH --partition=h24gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
source bq_workspace/lib_env.sh
module load apptainer/1.4.0
export MODE=lib LIB_TRAIN_DATA="$RUN_DIR/sft_train_messages_text.jsonl"
export PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=3 MAX_LENGTH=32768 LIGER=true
sd_run swift python scripts/checks/check_fast_path.py || true
sd_run swift bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 "$SFT_NAME"
out="checkpoints/Qwen3.5-9B-swift/$SFT_NAME"
last=$(ls -d "$out"/checkpoint-* | grep -v merged | sort -V | tail -1)
sd_run swift swift export --use-hf true --adapters "$last" --merge_lora true
echo "$last-merged" > "$out/MERGED_PATH"
