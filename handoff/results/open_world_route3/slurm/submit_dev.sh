#!/usr/bin/env bash
# Everything that runs before the choice is frozen: D_tr and D_val only.
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r3
C=bq_workspace/r3/cpu.slurm; I=bq_workspace/r3/infer.slurm; T=results/lib/r3
n=$(wc -l < bq_workspace/r2/tags.txt)
export LIST=bq_workspace/r2/tags.txt SCRIPT=scripts/pipeline/open_world_route2.py
r=$(sbatch --parsable --job-name=sd-r3-router --array=1-$n $C router @)
sbatch --job-name=sd-r3-gcv --array=1-$n --dependency=aftercorr:$r $C gcv @
unset LIST SCRIPT
ent=afterok
for ds in aiops2021 aiops2022 aiops2025 nezha; do
  for sp in train val; do
    c=$(sbatch --parsable --job-name=sd-r3-cards-$sp-$ds $C cards-eval $sp $ds)
    sbatch --job-name=sd-r3-cinf-$sp-$ds --dependency=afterok:$c $I --stall-seconds 400 $T/cards/$sp/$ds
  done
  e=$(sbatch --parsable --job-name=sd-r3-ent-$ds $C entity val $ds)
  ent=$ent:$e
done
sbatch --job-name=sd-r3-entbase --dependency=$ent $I --stall-seconds 400 $T/entity/val
for g in CPU MEMORY NETWORK CODE_ERROR+PORT_MISCONFIG DISK+JVM; do
  for m in plain hint; do
    s=$(sbatch --parsable --job-name=sd-r3-sft-$g-$m $C entity-sft $g $m)
    sbatch --job-name=sd-r3-train-$g-$m --dependency=$ent:$s --export=ALL,RUN=${g}_$m bq_workspace/r3/train.slurm
  done
done
