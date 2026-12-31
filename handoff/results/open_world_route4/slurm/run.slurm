#!/bin/bash --login
#SBATCH --job-name=sd-r4-run
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r4
#SBATCH --partition=h2gpu,h24gpu,gpu
#SBATCH --account=<account>
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=01:55:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# RUN=<source>-<target>-<method>-k<k>-s<seed>[-<variant>]: rows, training, merge, answers.
# With --array, RUN is the line of $LIST given by the task id; a line may hold several runs.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1
module load apptainer/1.4.0
[ -z "${LIST:-}" ] || RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")
py=scripts/pipeline/open_world_route4_rl.py
# The colocated engine sometimes hangs. Restart a training that logs no step for 10 minutes.
watched() (
  set +e
  log=$1; shift
  for attempt in 1 2 3 4; do
    rm -f "$log"
    export -f sd_run
    setsid bash -c 'sd_run swift bash "$@"' _ "$@" & pid=$!
    touch "$TMPDIR/beat_$SLURM_JOB_ID"
    while kill -0 $pid 2>/dev/null; do
      sleep 15
      [ -e "$log" ] && [ "$log" -nt "$TMPDIR/beat_$SLURM_JOB_ID" ] && touch -r "$log" "$TMPDIR/beat_$SLURM_JOB_ID"
      if [ $(($(date +%s) - $(stat -c %Y "$TMPDIR/beat_$SLURM_JOB_ID"))) -gt 600 ]; then
        echo "[run] no training step for 10 minutes, attempt $attempt"
        kill -TERM -- -$pid; sleep 20; kill -KILL -- -$pid; wait $pid; sleep 10
        continue 2
      fi
    done
    wait $pid; exit $?
  done
  exit 1
)
one_run() (
set -eo pipefail
RUN=$1
name=r4_${RUN:?}; out=checkpoints/Qwen3.5-9B-swift/$name
done_mark=results/lib/r4/adapt/$RUN/done
[ -e "$done_mark" ] && exit 0
sd_run mindlog python $py adapt "$RUN"
sd_run mindlog python $py settings "$RUN" > "$TMPDIR/s_$SLURM_JOB_ID"
source "$TMPDIR/s_$SLURM_JOB_ID"
rows=results/lib/r4/adapt/$RUN/train.jsonl
started=$SECONDS
rm -rf "$out"
if [ "$METHOD" = both ]; then
  first=checkpoints/Qwen3.5-9B-swift/r4_$(sed -E 's/-both-(k[0-9]+-s[0-9]+).*/-cont-\1/' <<< "$RUN")
  adapter=$(ls -d "$first"/checkpoint-* | grep -v merged | sort -V | tail -1)
  sd_run swift swift export --use-hf true --adapters "$adapter" --merge_lora true --output_dir "$out/start"
  test -s "$out/start/config.json"
  START=$out/start
fi
if [ "$METHOD" = grpo ] || [ "$METHOD" = both ]; then
  MODEL_PATH=$START GRPO_DATA=$rows MAX_STEPS=$STEPS BETA=$BETA_KL LEARNING_RATE=$LR \
    XFER_CALLER_PENALTY=$CALLER watched "$out/logging.jsonl" scripts/lora/Qwen3.5-9B-swift-xfer-grpo.sh "$name"
else
  MODEL_PATH=$START DATA=$rows EPOCHS=$EPOCHS LEARNING_RATE=$LR KIND=$METHOD \
    sd_run swift bash scripts/lora/Qwen3.5-9B-swift-xfer-sft.sh "$name"
fi
echo "[run] training seconds $((SECONDS - started))"
ckpt=$(ls -d "$out"/checkpoint-* | grep -v merged | sort -V | tail -1)
sd_run swift swift export --use-hf true --adapters "$ckpt" --merge_lora true
test -s "$ckpt-merged/config.json"
prompts=results/lib/r4/prompts/$TARGET/$PART
files=()
case "$RUN" in
  *-ent) modes=cot-entity ;;
  *-scratch-*) modes=direct ;;
  *-cont-*|*-mix-*) modes="direct cot" ;;   # does the chain survive?
  *) modes=cot ;;
esac
for m in $modes; do files+=("$prompts/$m.in.jsonl" "$prompts/$m-draws.in.jsonl"); done
code=75
for attempt in 1 2 3 4 5; do
  code=0
  sd_run mindlog python -m library.open_world_infer --stall-seconds 400 --chunk 100 \
    --model "$ckpt-merged" --tag "$RUN" "${files[@]}" || code=$?
  [ $code = 75 ] || break
done
[ $code = 0 ]
rm -rf "$ckpt-merged" "$out/start"
touch "$done_mark"
)
for item in $RUN; do one_run "$item"; done
