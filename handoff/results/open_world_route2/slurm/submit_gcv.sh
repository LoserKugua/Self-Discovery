#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
J=bq_workspace/r2/cpu.slurm
LIST=bq_workspace/r2/tags.txt sbatch --job-name=sd-r2-gcv --array=1-61 $J gcv @
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  p=$(sbatch --parsable --job-name=sd-r2-armstr-$ds $J arms train $ds --arms compact-card-cot,compact-guide-cot,compact-name-cot,compact-card-direct)
  sbatch --job-name=sd-r2-inftr-$ds --dependency=afterok:$p bq_workspace/r2/infer.slurm results/lib/r2/arms/train/$ds
done
