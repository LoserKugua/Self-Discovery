#!/bin/bash --login
#SBATCH --job-name=sd-xfer-s4
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_xfer
#SBATCH --partition=h2gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
plan() { sd_run mindlog python scripts/pipeline/xfer_plan.py "$@"; }
# usage: sbatch --export=ALL,SRC=<source>,VAR=<ours|b3> s4.slurm
plan s4 "${SRC:?}" "${VAR:?}"
