#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
J=bq_workspace/r2/cpu.slurm; I=bq_workspace/r2/infer.slurm; T=results/lib/r2
LIST=bq_workspace/r2/fold_tags.txt sbatch --job-name=sd-r2-tscores --array=1-$(wc -l < bq_workspace/r2/fold_tags.txt) $J scores test @
all=afterok
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  p=$(sbatch --parsable --job-name=sd-r2-tarms-$ds $J arms test $ds --arms compact-card-cot,compact-card-direct); all=$all:$p
  sbatch --job-name=sd-r2-tinf-$ds --dependency=afterok:$p $I --stall-seconds 400 $T/arms/test/$ds/compact-card-cot.in.jsonl $T/arms/test/$ds/compact-card-direct.in.jsonl
  c=$(sbatch --parsable --job-name=sd-r2-tcards-$ds $J cards-eval test $ds)
  sbatch --job-name=sd-r2-tcinf-$ds --dependency=afterok:$c $I --stall-seconds 400 $T/cards/test/$ds
done
for g in CPU MEMORY NETWORK CODE_ERROR+PORT_MISCONFIG DISK+JVM; do
  sbatch --job-name=sd-r2-tsft-$g --dependency=$all bq_workspace/r2/infer_sft.slurm $g
done
