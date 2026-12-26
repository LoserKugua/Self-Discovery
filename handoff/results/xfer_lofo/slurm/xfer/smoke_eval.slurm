#!/bin/bash --login
#SBATCH --job-name=sd-xfer-smoke-eval
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_xfer
#SBATCH --partition=h2gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

# Small pass through both eval groups on one GPU.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
plan() { sd_run mindlog python scripts/pipeline/xfer_plan.py "$@"; }
# base model: both systems, enough rows to time one GPU
plan eval base_nezha --limit 128
plan eval lofobase_25 --limit 8
# fine-tuned model from the training smoke test
export XFER_SMOKE=1
plan eval lofoa_ep1 --limit 128
