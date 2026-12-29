#!/bin/bash --login
#SBATCH --job-name=sd-ow2-zfix
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_ow2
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
marker="checkpoints/Qwen3.5-9B-swift/xfer_${SRC:?}_ours/MERGED_ep2"
merged=$(cat "$marker")
[ -s "$merged/config.json" ] || \
  sd_run swift swift export --use-hf true --adapters "${merged%-merged}" --merge_lora true
ow zfix_v2 "$SRC"
case "$merged" in checkpoints/Qwen3.5-9B-swift/xfer_*-merged) rm -rf "$merged" ;; esac
