#!/bin/bash --login
#SBATCH --job-name=sd-r4-dry
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r4
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# GRPO dry run: 10 steps. MODEL, DATA, NAME from the environment; other variables reach the script.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1
module load apptainer/1.4.0
rm -rf "checkpoints/Qwen3.5-9B-swift/${NAME:?}"
(while sleep 15; do nvidia-smi --query-gpu=memory.used --format=csv,noheader; done > "bq_workspace/logs/$NAME.mem") &
MODEL_PATH=$MODEL GRPO_DATA=$DATA MAX_STEPS=${MAX_STEPS:-10} \
  sd_run swift bash scripts/lora/Qwen3.5-9B-swift-xfer-grpo.sh "$NAME"
kill %1
