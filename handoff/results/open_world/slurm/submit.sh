#!/usr/bin/env bash
# Submit all Route 1 jobs from the frozen copy code_ow (login node).
set -euo pipefail
cd "/scratch3/$USER/self_discovery/code_ow"
J=bq_workspace/ow; ids=bq_workspace/logs/ow_jobs.tsv
[ ! -s "$ids" ] || { echo "already submitted, see $ids" >&2; exit 1; }
rec() { printf '%s\t%s\n' "$1" "$2" | tee -a "$ids"; }
for arm in "" _bal; do for k in lofoa lofob lofoc; do
  SRC=$k$arm
  s4=$(sbatch --parsable --job-name="sd-ow-s4-$SRC" --export=ALL,SRC=$SRC $J/s4.slurm); rec "$s4" "s4 $SRC"
  tr=$(sbatch --parsable --dependency=afterok:$s4 --job-name="sd-ow-train-$SRC" --export=ALL,SRC=$SRC $J/train.slurm); rec "$tr" "train $SRC"
  for EP in 2 1; do for CARD in withcard nocard; do
    ev=$(sbatch --parsable --dependency=afterok:$tr --job-name="sd-ow-eval-$SRC-ep$EP-$CARD" --export=ALL,SRC=$SRC,EP=$EP,CARD=$CARD $J/eval.slurm); rec "$ev" "eval $SRC ep$EP $CARD"
  done; done
done; done
for SRC in src25 src22; do
  z=$(sbatch --parsable --job-name="sd-ow-zfix-$SRC" --export=ALL,SRC=$SRC $J/zfix.slurm); rec "$z" "zfix $SRC"
done
