#!/bin/bash --login
#SBATCH --job-name=sd-nezha-eval
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code
#SBATCH --partition=h24gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=24:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
source bq_workspace/lib_env.sh
module load apptainer/1.4.0
py() { sd_run mindlog python "$@"; }
MODEL=$(cat "checkpoints/Qwen3.5-9B-swift/$SFT_NAME/MERGED_PATH")
ev() { py -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --mode self "$@"; }
ev --split val --model "$MODEL"
ev --split val --apply-guard-from "$RUN_DIR/preds_val_self.jsonl"
export FINAL_TEST=1
ev --split test --model "$MODEL" --allow-no-gate
ev --split test --apply-guard-from "$RUN_DIR/preds_test_self.jsonl"
