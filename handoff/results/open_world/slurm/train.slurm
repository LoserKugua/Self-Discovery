#!/bin/bash --login
#SBATCH --job-name=sd-ow-train
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_ow
#SBATCH --partition=h2gpu,h24gpu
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
ow() { sd_run mindlog python scripts/pipeline/open_world_plan.py "$@"; }
run=$(ow dir "${SRC:?}" | tail -1)
export MAX_LENGTH=49152
test -s "$run/sft_stats.json"
export MODE=lib LIB_TRAIN_DATA="$run/sft_train_messages_text.jsonl"
export PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=2 LIGER=true SAVE_STRATEGY=epoch
name="ow_${SRC:?}"
out="checkpoints/Qwen3.5-9B-swift/$name"
rm -rf "$out"      # a resubmitted job must not pick up checkpoints of a failed one
sd_run swift bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 "$name"
mapfile -t ckpts < <(ls -d "$out"/checkpoint-* | grep -v merged | sort -V)
[ "${#ckpts[@]}" -eq 2 ] || { echo "expected 2 checkpoints: ${ckpts[*]}" >&2; exit 1; }
for epoch in 1 2; do
  ckpt="${ckpts[$((epoch - 1))]}"
  sd_run swift swift export --use-hf true --adapters "$ckpt" --merge_lora true
  test -s "$ckpt-merged/config.json"
  echo "$ckpt-merged" > "$out/MERGED_ep$epoch"
done
