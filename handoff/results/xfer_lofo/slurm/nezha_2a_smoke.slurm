#!/bin/bash --login
#SBATCH --job-name=sd-nezha-smoke
#SBATCH --chdir=/scratch3/<user>/self_discovery/code
#SBATCH --partition=h2gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=1:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
module load apptainer/1.4.0
export VALIDATION_LLM_PATH=LLMs/Qwen3.5-9B
sd_run mindlog python bq_workspace/smoke_validator.py
