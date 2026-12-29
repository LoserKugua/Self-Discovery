#!/usr/bin/env bash
set -euo pipefail
cd /scratch3/<user>/self_discovery/code_r2
J=bq_workspace/r2/cpu.slurm
g=$(sbatch --parsable --job-name=sd-r2-cardsgen $J cards-gen)
i=$(sbatch --parsable --job-name=sd-r2-cardsgpu --dependency=afterok:$g bq_workspace/r2/infer.slurm results/lib/r2/cards/gen.in.jsonl)
# The first evaluation job also validates the cards, so the others wait for it.
prev=$i
for ds in nezha aiops2022 aiops2021 aiops2025; do
  e=$(sbatch --parsable --job-name=sd-r2-cardsprep-$ds --dependency=afterok:$prev $J cards-eval val $ds)
  [ $ds = nezha ] && prev=$e
  sbatch --job-name=sd-r2-cardseval-$ds --dependency=afterok:$e bq_workspace/r2/infer.slurm results/lib/r2/cards/val/$ds
done
