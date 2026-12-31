#!/bin/bash --login
#SBATCH --job-name=sd-r4-src
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r4
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# SRC=25|22: source model from sampled chains and labels, merged for all later stages.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1
module load apptainer/1.4.0
name=r4_src${SRC:?}; out=checkpoints/Qwen3.5-9B-swift/$name
if [ ! -s "$out/MERGED" ]; then
  rm -rf "$out"
  MAX_LENGTH=12288 MODE=lib LIB_TRAIN_DATA=results/lib/r4/sft/src$SRC/train.jsonl PER_DEVICE_BS=1 \
    GRAD_ACCUM=4 NUM_TRAIN_EPOCHS=2 SAVE_STRATEGY=epoch \
    sd_run swift bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 "$name"
  ckpt=$(ls -d "$out"/checkpoint-* | grep -v merged | sort -V | tail -1)
  sd_run swift swift export --use-hf true --adapters "$ckpt" --merge_lora true
  test -s "$ckpt-merged/config.json"; echo "$ckpt-merged" > "$out/MERGED"
fi
