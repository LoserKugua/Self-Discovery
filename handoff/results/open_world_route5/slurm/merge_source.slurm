#!/bin/bash --login
#SBATCH --job-name=sd-r5-merge
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_r5
#SBATCH --partition=h2,h24,defq
#SBATCH --account=<account>
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:40:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err
# SRC=25|22: rebuild the merged source model from its Route 4 adapter, on the CPU.
set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=8
module load apptainer/1.4.0
model=$(cat "checkpoints/Qwen3.5-9B-swift/r4_src${SRC:?}/MERGED")
[ -s "$model/config.json" ] && [ -s "$model/model.safetensors.index.json" ] && exit 0
sd_run swift swift export --use-hf true --adapters "${model%-merged}" --merge_lora true
test -s "$model/config.json"; ls -la "$model"
