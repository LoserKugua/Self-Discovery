#!/bin/bash --login
#SBATCH --job-name=sd-xfer-train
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
# usage: sbatch --export=ALL,SRC=<source>,VAR=<ours|b3> train.slurm
run=$(plan s4dir "${SRC:?}" "${VAR:?}" | tail -1)
name="xfer_${SRC}_${VAR}"
# SMOKE=1 trains on the trial targets under results/lib/_smoke into its own checkpoints.
if [ -n "${SMOKE:-}" ]; then
  export XFER_SMOKE=1
  run="results/lib/_smoke/${SRC}_${VAR}"
  name="xfer_smoke_${SRC}_${VAR}"
fi
# The longest evidence windows run past the pipeline default of 32768 (about 1% of rows).
export MAX_LENGTH=49152
test -s "$run/sft_stats.json"
# Stop before training when the data leaks labels or differs from the eval rendering.
sd_run mindlog python scripts/checks/check_xfer.py s4 "$SRC" "$VAR"
export MODE=lib LIB_TRAIN_DATA="$run/sft_train_messages_text.jsonl"
export PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=2 LIGER=true SAVE_STRATEGY=epoch
out="checkpoints/Qwen3.5-9B-swift/$name"
rm -rf "$out"      # a resubmitted job must not pick up checkpoints of a failed one
sd_run swift bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 "$name"
mapfile -t ckpts < <(ls -d "$out"/checkpoint-* | grep -v merged | sort -V)
if [ "${#ckpts[@]}" -ne 2 ]; then
  echo "expected one checkpoint per epoch, got: ${ckpts[*]}" >&2
  exit 1
fi
epochs="2"; [ "$VAR" = ours ] && epochs="1 2"
for epoch in $epochs; do
  ckpt="${ckpts[$((epoch - 1))]}"
  sd_run swift swift export --use-hf true --adapters "$ckpt" --merge_lora true
  test -s "$ckpt-merged/config.json"
  echo "$ckpt-merged" > "$out/MERGED_ep$epoch"
done
