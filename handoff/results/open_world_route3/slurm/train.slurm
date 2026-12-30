#!/bin/bash --login
#SBATCH --job-name=sd-r3-train
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r3
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# RUN=<group>_<mode>: one epoch of entity-only rows, merge, then answer the val prompts.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
data=results/lib/r3/sft/${RUN:?}/train.jsonl; test -s "$data"
name="r3_entity_${RUN//+/-}"; out="checkpoints/Qwen3.5-9B-swift/$name"
if [ ! -s "$out/MERGED" ]; then
  rm -rf "$out"
  MAX_LENGTH=16384 MODE=lib LIB_TRAIN_DATA="$data" PER_DEVICE_BS=1 GRAD_ACCUM=8 \
    NUM_TRAIN_EPOCHS=1 LIGER=true SAVE_STRATEGY=epoch \
    sd_run swift bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 "$name"
  ckpt=$(ls -d "$out"/checkpoint-* | grep -v merged | sort -V | tail -1)
  sd_run swift swift export --use-hf true --adapters "$ckpt" --merge_lora true
  test -s "$ckpt-merged/config.json"; echo "$ckpt-merged" > "$out/MERGED"
  rm -f "$ckpt"/optimizer.pt
fi
mode="${RUN##*_}"
files=()
for d in aiops2021 aiops2022 aiops2025 nezha; do
  files+=("results/lib/r3/entity/val/$d/$mode.in.jsonl" "results/lib/r3/entity/val/$d/$mode-draws.in.jsonl")
done
for attempt in 1 2 3 4; do
  code=0
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} sd_run mindlog python -m library.open_world_infer \
    --stall-seconds 400 --model "$(cat "$out/MERGED")" --tag "sft_${RUN//+/-}" "${files[@]}" || code=$?
  [ $code = 75 ] || break
done
exit $code
