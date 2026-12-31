#!/bin/bash --login
#SBATCH --job-name=sd-r4-cpu
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r4
#SBATCH --partition=h2,h24,defq
#SBATCH --account=<account>
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=bq_workspace/logs/%x-%A_%a.out
#SBATCH --error=bq_workspace/logs/%x-%A_%a.err
# Usage: sbatch cpu.slurm ARGS...   ("@" is replaced by line SLURM_ARRAY_TASK_ID of $LIST)
set -eo pipefail
source bq_workspace/env_virga.sh
export LIB_OW_ROOT=${LIB_OW_ROOT:-r4} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
args=("$@")
if [ -n "${LIST:-}" ]; then
  item=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST"); args=("${args[@]/#@/$item}")
fi
sd_run mindlog python "${SCRIPT:-scripts/pipeline/open_world_route4_rl.py}" "${args[@]}"
