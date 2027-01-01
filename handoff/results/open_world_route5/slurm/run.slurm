#!/bin/bash --login
#SBATCH --job-name=sd-r5-run
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r5
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:55:00
#SBATCH --output=bq_workspace/logs/%x-%A_%a.out
#SBATCH --error=bq_workspace/logs/%x-%A_%a.err
# One line of $LIST per array task, each line a run: rows, training, merge, answers on $PART.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1
module load apptainer/1.4.0
RUN=${RUN:-$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")}
PART=${PART:-held}
py=scripts/pipeline/open_world_route5.py
settings=$TMPDIR/s_$SLURM_JOB_ID
sd_run mindlog python $py settings "$RUN" > "$settings"
source "$settings"
mark=results/lib/r5/adapt/$RUN/$PART$SUFFIX.done   # the inputs are part of the name
[ -e "$mark" ] && exit 0
out=checkpoints/Qwen3.5-9B-swift/r5_$RUN
if [ "$TRAIN" = 0 ]; then
  first=checkpoints/Qwen3.5-9B-swift/r4_$RUN        # the Route 4 adapter of the same tickets
elif ls -d "$out"/checkpoint-* > /dev/null 2>&1 && [ -e "$out/trained" ]; then
  first=$out
else
  sd_run mindlog python $py adapt "$RUN"
  rm -rf "$out"; started=$SECONDS
  MODEL_PATH=$START DATA=results/lib/r5/adapt/$RUN/train.jsonl EPOCHS=$EPOCHS LEARNING_RATE=$LR \
    sd_run swift bash scripts/lora/Qwen3.5-9B-swift-xfer-sft.sh "r5_$RUN"
  echo "[run] training seconds $((SECONDS - started))"
  touch "$out/trained"; first=$out
fi
adapter=$(ls -d "$first"/checkpoint-* | grep -v merged | sort -V | tail -1)
model=checkpoints/Qwen3.5-9B-swift/r5_tmp_${RUN}_$SLURM_JOB_ID
trap 'set +u; rm -rf "$model"' EXIT
sd_run swift swift export --use-hf true --adapters "$adapter" --merge_lora true --output_dir "$model"
test -s "$model/config.json"
P=results/lib/r5/prompts/$TARGET/$PART$SUFFIX
files=()
for m in ${MODES:-cot cot-draws views}; do files+=("$P/$m.in.jsonl"); done
for attempt in 1 2 3 4 5; do
  code=0
  sd_run mindlog python -m library.open_world_infer --stall-seconds 400 --chunk 100 \
    --model "$model" --tag "$RUN" "${files[@]}" || code=$?
  [ $code = 75 ] || break
done
[ $code = 0 ]
mkdir -p "$(dirname "$mark")"; touch "$mark"
