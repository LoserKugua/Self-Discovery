#!/bin/bash --login
#SBATCH --job-name=sd-r2-sfttest
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r2
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:55:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# Usage: sbatch infer_sft.slurm GROUP   (named model, frozen entity arm, D_test)
set -eo pipefail
name="r2_${1//+/-}_named"
exec bash bq_workspace/r2/infer.slurm --stall-seconds 400 --tag "sft_${1//+/-}_named" \
  --model "$(cat checkpoints/Qwen3.5-9B-swift/$name/MERGED)" \
  results/lib/r2/arms/test/{aiops2021,aiops2022,aiops2025,nezha}/compact-card-direct.in.jsonl
