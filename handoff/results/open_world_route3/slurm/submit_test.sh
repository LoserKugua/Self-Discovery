#!/usr/bin/env bash
# D_test and the unused days, once, after results/lib/r3/frozen.json is written.
# Usage: submit_test.sh MODE   (entity prompt chosen on D_val: plain or hint)
set -euo pipefail
mode=$1
cd /scratch3/<user>/self_discovery/code_r3
test -s results/lib/r3/frozen.json
C=bq_workspace/r3/cpu.slurm; I=bq_workspace/r3/infer.slurm; T=results/lib/r3
L=bq_workspace/r3/fold_tags.txt; n=$(wc -l < $L)
LIST=$L SCRIPT=scripts/pipeline/open_world_route2.py sbatch --job-name=sd-r3-tscores --array=1-$n $C scores test @
LIST=$L sbatch --job-name=sd-r3-tfresh --array=1-$n $C fresh @
LIST=$L LIB_OW_ROOT=r2 sbatch --job-name=sd-r3-tfresh-old --array=1-$n $C fresh @
ent=afterok
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  c=$(sbatch --parsable --job-name=sd-r3-tcards-$ds $C cards-eval test $ds)
  sbatch --job-name=sd-r3-tcinf-$ds --dependency=afterok:$c $I --stall-seconds 400 $T/cards/test/$ds
  e=$(sbatch --parsable --job-name=sd-r3-tent-$ds $C entity test $ds)
  ent=$ent:$e
done
files=""
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  files="$files $T/entity/test/$ds/$mode.in.jsonl $T/entity/test/$ds/$mode-draws.in.jsonl"
done
sbatch --job-name=sd-r3-tentbase --dependency=$ent $I --stall-seconds 700 $files
for g in CPU MEMORY NETWORK CODE_ERROR-PORT_MISCONFIG DISK-JVM; do
  model=$(cat checkpoints/Qwen3.5-9B-swift/r3_entity_${g}_$mode/MERGED)
  sbatch --job-name=sd-r3-tsft-$g --dependency=$ent $I --stall-seconds 700 \
    --tag sft_${g}_$mode --model $model $files
done
