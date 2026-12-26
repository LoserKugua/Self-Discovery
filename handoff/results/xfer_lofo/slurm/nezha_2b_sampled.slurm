#!/bin/bash --login
#SBATCH --job-name=sd-nezha-sampled
#SBATCH --chdir=/scratch3/<user>/self_discovery/code
#SBATCH --partition=h24gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=24:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
module load apptainer/1.4.0
export VALIDATION_LLM_PATH=LLMs/Qwen3.5-9B
sd_run mindlog python bq_workspace/run_sampled_parallel.py
