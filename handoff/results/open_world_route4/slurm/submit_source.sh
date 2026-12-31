#!/usr/bin/env bash
# submit_source.sh SRC [DEPENDENCY]: source model SRC (25|22) and its samples on the targets.
# The base samples come first: infer.slurm on prompts/<source>/pool/base-*.in.jsonl.
# SRC=25 also submits the first round on the dev target.
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r4
src=$1; after=${2:+--dependency=afterok:$2}
C=bq_workspace/r4/cpu.slurm; I=bq_workspace/r4/infer.slurm; P=results/lib/r4/prompts
s=$(sbatch --parsable --job-name=sd-r4-srcrows-$src $after $C source aiops20$src)
t=$(sbatch --parsable --job-name=sd-r4-src-$src --dependency=afterok:$s --export=ALL,SRC=$src bq_workspace/r4/source.slurm)
[ $src = 25 ] && targets="aiops2022 aiops2021 nezha" || targets="aiops2021 aiops2025"
for tgt in $targets; do
  ids=""
  for i in 0 1 2 3; do
    ids=$ids:$(sbatch --parsable --time=00:40:00 --job-name=sd-r4-pool-src$src-$tgt-$i --dependency=afterok:$t \
      $I --stall-seconds 600 --chunk 40 --model @src$src --tag src$src $P/$tgt/pool/tickets-$i.in.jsonl)
  done
  [ $tgt = aiops2022 ] && dev=$ids
done
if [ $src = 25 ]; then
  sbatch --job-name=sd-r4-zero --dependency=afterok:$t $I --stall-seconds 600 --model @src25 --tag src25 $P/aiops2022/dev
  n=$(wc -l < bq_workspace/r4/dev1.txt)
  sbatch --job-name=sd-r4-dev1 --array=1-$n%36 --dependency=afterok$dev \
    --export=ALL,LIST=bq_workspace/r4/dev1.txt bq_workspace/r4/run.slurm
fi
