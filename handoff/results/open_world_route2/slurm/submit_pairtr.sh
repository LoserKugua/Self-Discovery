#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  p=$(sbatch --parsable --job-name=sd-r2-2ndtr-$ds bq_workspace/r2/cpu.slurm second train $ds)
  sbatch --job-name=sd-r2-inf2tr-$ds --dependency=afterok:$p bq_workspace/r2/infer.slurm results/lib/r2/arms/train/$ds/pair.in.jsonl
done
