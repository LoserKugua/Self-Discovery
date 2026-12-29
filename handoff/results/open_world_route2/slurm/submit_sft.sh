#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
for g in CPU MEMORY NETWORK CODE_ERROR+PORT_MISCONFIG DISK+JVM; do for m in anon named; do
  s=$(sbatch --parsable --job-name=sd-r2-sft-$g-$m bq_workspace/r2/cpu.slurm sft $g $m)
  sbatch --parsable --job-name=sd-r2-train-$g-$m --dependency=afterok:$s --export=ALL,RUN=${g}_$m bq_workspace/r2/train.slurm
done; done
