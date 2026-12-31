#!/usr/bin/env bash
# Final measurements, after results/lib/r4/frozen.json exists. Run inside the frozen code copy.
set -euo pipefail
B=bq_workspace/r4
C=$B/cpu.slurm
test -s results/lib/r4/frozen.json
# prompts of the three targets
ids=()
for d in aiops2021 nezha aiops2025; do
  ids+=("$(sbatch --parsable --job-name=sd-r4-tprompt $C prompts $d test)")
done
after=afterok:$(IFS=:; echo "${ids[*]}")
# models without any ticket
P=results/lib/r4/prompts
zero() { # model tag dataset...
  local model=$1 tag=$2; shift 2
  for d in "$@"; do
    sbatch --job-name=sd-r4-test --time=01:55:00 --dependency=$after $B/infer.slurm \
      --stall-seconds 400 --chunk 100 --model "$model" --tag "$tag" \
      $P/$d/test/cot.in.jsonl $P/$d/test/cot-draws.in.jsonl \
      $P/$d/test/direct.in.jsonl $P/$d/test/direct-draws.in.jsonl
  done
}
zero LLMs/Qwen3.5-9B base aiops2021 nezha aiops2025
zero @src25 src25 aiops2021 nezha
zero @src22 src22 aiops2021 aiops2025
# adaptations
long="--partition=h24gpu,gpu --time=07:00:00"
n() { wc -l < $B/$1.txt; }
s=$(sbatch --parsable --job-name=sd-r4-test --dependency=$after --partition=h24gpu,gpu --time=04:00:00 \
  --array=1-$(n test_short) --export=ALL,LIST=$B/test_short.txt $B/run.slurm)
l=$(sbatch --parsable --job-name=sd-r4-test --dependency=$after $long \
  --array=1-$(n test_long) --export=ALL,LIST=$B/test_long.txt $B/run.slurm)
echo "short $s long $l"
# detectors built from the same tickets
LIST=$B/detect_test.txt
rm -f $LIST
for d in aiops2021 nezha aiops2025; do
  for t in "1 0" "3 0" "3 1" "3 2" "5 0" "5 1" "5 2" "10 0" "0 0"; do
    sbatch --job-name=sd-r4-tdetect --time=01:55:00 $C detect $d $t test
  done
done
# Route 3 folds under the refitted metric scale
F=bq_workspace/r3/fold_tags.txt
export LIST=$F
SCRIPT=scripts/pipeline/open_world_route2.py sbatch --job-name=sd-r4-tscores \
  --array=1-$(wc -l < $F) $C scores test @
SCRIPT=scripts/pipeline/open_world_route3.py sbatch --job-name=sd-r4-tfresh \
  --array=1-$(wc -l < $F) $C fresh @
# GRPO on top of the cont adapters
unset LIST
grep -v -e '-k10-' -e '-k0-' $B/test_both.txt > $B/test_both_short.txt
grep -e '-k10-' -e '-k0-' $B/test_both.txt > $B/test_both_long.txt
sbatch --job-name=sd-r4-test --dependency=afterany:$s --partition=h24gpu,gpu --time=04:00:00 \
  --array=1-$(n test_both_short) --export=ALL,LIST=$B/test_both_short.txt $B/run.slurm
sbatch --job-name=sd-r4-test --dependency=afterany:$l $long \
  --array=1-$(n test_both_long) --export=ALL,LIST=$B/test_both_long.txt $B/run.slurm
