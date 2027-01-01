#!/bin/bash --login
#SBATCH --job-name=sd-r5-infer
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r5
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# Usage: sbatch infer.slurm [options of library.open_world_infer] SOURCES...
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
args=("$@")
for i in "${!args[@]}"; do   # "@src25" stands for the merged source model
  [[ "${args[$i]}" == @src* ]] && args[$i]=$(cat "checkpoints/Qwen3.5-9B-swift/r4_${args[$i]#@}/MERGED")
done
for attempt in 1 2 3 4 5 6; do
  code=0; sd_run mindlog python -m library.open_world_infer "${args[@]}" || code=$?
  [ $code = 75 ] || break
  sleep 10
done
exit $code
