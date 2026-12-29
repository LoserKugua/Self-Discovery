#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
J=bq_workspace/r2/crossday.slurm
for ds in aiops2021 aiops2025; do
  dep=afterany
  if [ $ds = aiops2021 ]; then root=dataset/AIOps_Challenge_2021/data; days="2021-03-04 2021-03-05 2021-03-06 2021-03-09 2021-03-10 2021-03-23 2021-03-25"
  else root=dataset/AIOps_Challenge_2025; days="2025-06-06 2025-06-07 2025-06-08 2025-06-10 2025-06-14 2025-06-18 2025-06-21 2025-06-28"; fi
  for d in $days; do test -d $root/$d; dep=$dep:$(sbatch --parsable --job-name=sd-r2-xday-$d $J extract $ds $d); done
  sbatch --job-name=sd-r2-xday-score-$ds --dependency=$dep $J score $ds
done
