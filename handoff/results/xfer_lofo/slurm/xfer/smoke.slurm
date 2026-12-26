#!/bin/bash --login
#SBATCH --job-name=sd-xfer-smoke
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_xfer
#SBATCH --partition=h2gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:45:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

# Small pass: S4 (both variants) -> audit -> 2-epoch training + merge.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
plan() { sd_run mindlog python scripts/pipeline/xfer_plan.py "$@"; }
plan s4 lofoa ours --limit 48
XFER_SMOKE=1 sd_run mindlog python scripts/checks/check_xfer.py s4 lofoa ours
plan s4 src25 b3 --limit 16
XFER_SMOKE=1 sd_run mindlog python scripts/checks/check_xfer.py s4 src25 b3
SMOKE=1 SRC=lofoa VAR=ours bash bq_workspace/xfer/train.slurm
