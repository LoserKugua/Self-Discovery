#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
for ds in nezha aiops2021 aiops2022 aiops2025; do
  p=$(sbatch --parsable --job-name=sd-r2-2nd-$ds bq_workspace/r2/cpu.slurm second val $ds)
  sbatch --job-name=sd-r2-inf2-$ds --dependency=afterok:$p bq_workspace/r2/infer.slurm results/lib/r2/arms/val/$ds/pair.in.jsonl results/lib/r2/arms/val/$ds/vote.in.jsonl
done
