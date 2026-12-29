#!/bin/bash --login
#SBATCH --job-name=sd-ow-eval
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_ow
#SBATCH --partition=h2gpu,h24gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:45:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
ow() { sd_run mindlog python scripts/pipeline/open_world_plan.py "$@"; }
ow eval "${SRC:?}" "${EP:?}" "${CARD:?}"
