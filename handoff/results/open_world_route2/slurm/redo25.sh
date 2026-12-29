#!/usr/bin/env bash
# Rebuild aiops2025 after the injector filter changed, then prompts and gate scores.
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
J=bq_workspace/r2/cpu.slurm; T=bq_workspace/logs/r2_tags.txt
rm -r results/lib/r2/data/aiops2025 results/lib/r2/routers/aiops2025__*
grep '^aiops2025' $T > bq_workspace/logs/r2_tags25.txt
n25=$(wc -l < bq_workspace/logs/r2_tags25.txt)
grep -v '^aiops2025' $T > bq_workspace/logs/r2_tags_other.txt
no=$(wc -l < bq_workspace/logs/r2_tags_other.txt)
d=$(sbatch --parsable --job-name=sd-r2-data25 $J data aiops2025)
r=$(LIST=bq_workspace/logs/r2_tags25.txt sbatch --parsable --job-name=sd-r2-router25 --array=1-$n25 --dependency=afterok:$d $J router @)
sbatch --job-name=sd-r2-audit --dependency=afterok:$r $J audit
LIST=bq_workspace/logs/r2_tags25.txt sbatch --job-name=sd-r2-scores25 --array=1-$n25 --dependency=afterok:$r $J scores val @
LIST=bq_workspace/logs/r2_tags_other.txt sbatch --job-name=sd-r2-scores --array=1-$no $J scores val @
for ds in aiops2021 aiops2022 nezha aiops2025; do
  dep=(); [ $ds = aiops2025 ] && dep=(--dependency=afterok:$d)
  a=$(sbatch --parsable --job-name=sd-r2-arms-$ds ${dep[@]+"${dep[@]}"} $J arms val $ds)
  t=$(sbatch --parsable --job-name=sd-r2-armst-$ds ${dep[@]+"${dep[@]}"} $J arms test $ds --arms deploy)
  sbatch --job-name=sd-r2-inf-$ds --dependency=afterok:$a:$t bq_workspace/r2/infer.slurm results/lib/r2/arms/val/$ds results/lib/r2/arms/test/$ds
done
