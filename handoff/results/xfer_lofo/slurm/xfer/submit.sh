#!/usr/bin/env bash
# Submit the transfer / LOFO jobs. Run on the login node from the frozen code copy after
# `bash bq_workspace/sync_code.sh code_xfer` and `xfer_plan.py prep` there.
#   submit.sh train   S4 -> training for every source and variant
#   submit.sh eval    base-model evaluations, plus one job per trained group (afterok)
set -euo pipefail
phase="${1:?usage: submit.sh train|eval}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ids="$here/../logs/xfer_jobs.tsv"
touch "$ids"
lookup() { awk -F'\t' -v l="$1" '$2==l{id=$1} END{print id}' "$ids"; }
submit() {  # submit <label> <sbatch args...>
  local label="$1"; shift
  if [ -n "$(lookup "$label")" ]; then
    echo "already submitted: $label ($(lookup "$label")); remove its line in $ids to redo" >&2
    return 1
  fi
  local id
  id=$(sbatch --parsable "$@")
  printf '%s\t%s\n' "$id" "$label" >> "$ids"
  echo "$id"
}
sources="src25 srcnz src22 lofoa lofob lofoc"
case "$phase" in
  train)
    for src in $sources; do
      for var in ours b3; do
        s4=$(submit "s4 $src $var" --job-name="sd-s4-$src-$var" --export=ALL,SRC="$src",VAR="$var" "$here/s4.slurm")
        submit "train $src $var" --dependency=afterok:"$s4" --job-name="sd-train-$src-$var" \
          --export=ALL,SRC="$src",VAR="$var" "$here/train.slurm" >/dev/null
      done
    done
    ;;
  eval)
    for group in base_21 base_22 base_25 base_nezha lofobase_25 lofobase_21; do
      submit "eval $group" --job-name="sd-eval-$group" --export=ALL,EVAL_GROUP="$group" "$here/eval.slurm" >/dev/null
    done
    for src in $sources; do
      for var in ours b3; do
        train=$(lookup "train $src $var")
        test -n "$train" || { echo "no training job for $src $var; run: submit.sh train" >&2; exit 1; }
        groups="${src}_b3"; [ "$var" = ours ] && groups="${src}_ep1 ${src}_ep2"
        for group in $groups; do
          submit "eval $group" --dependency=afterok:"$train" --job-name="sd-eval-$group" \
            --export=ALL,EVAL_GROUP="$group" "$here/eval.slurm" >/dev/null
        done
      done
    done
    ;;
  *) echo "unknown phase $phase" >&2; exit 1 ;;
esac
echo "$(wc -l < "$ids") jobs recorded in $ids"
