#!/bin/bash --login
#SBATCH --job-name=sd-r3-crossday
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r3
#SBATCH --partition=h2,h24,defq
#SBATCH --account=<account>
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=01:59:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
set -eo pipefail
source bq_workspace/env_virga.sh
export LIB_OW_ROOT=r3 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
sd_run mindlog python scripts/analysis/open_world_route2_crossday.py "$@"
