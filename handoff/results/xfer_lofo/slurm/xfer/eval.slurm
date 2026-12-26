#!/bin/bash --login
#SBATCH --job-name=sd-xfer-eval
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_xfer
#SBATCH --partition=h2gpu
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
plan() { sd_run mindlog python scripts/pipeline/xfer_plan.py "$@"; }
# usage: sbatch --export=ALL,EVAL_GROUP=<group> eval.slurm   (groups: xfer_plan.py groups)
plan eval "${EVAL_GROUP:?}"
# The merged weights (18 GB) belong to this group only; the LoRA adapters are kept.
case "$EVAL_GROUP" in
  base_*|lofobase_*) ;;
  *_ep1|*_ep2|*_b3)
    src="${EVAL_GROUP%_*}"; tag="${EVAL_GROUP##*_}"
    if [ "$tag" = b3 ]; then marker="checkpoints/Qwen3.5-9B-swift/xfer_${src}_b3/MERGED_ep2"
    else marker="checkpoints/Qwen3.5-9B-swift/xfer_${src}_ours/MERGED_${tag}"; fi
    merged=$(cat "$marker")
    case "$merged" in checkpoints/Qwen3.5-9B-swift/xfer_*-merged) rm -rf "$merged" ;; esac
    ;;
esac
