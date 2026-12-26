#!/bin/bash --login
#SBATCH --job-name=sd-nezha-library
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
M="$RUN_DIR/split_manifest.json"
# stages 0-3 (CPU)
py -m library.split --dataset nezha --out "$M"
py scripts/checks/check_split_manifest.py --manifest "$M"
py -m knowledge.eg_lite --dataset nezha --split train --fit-norm-stats --manifest "$M" --out "$RUN_DIR/metric_norm_stats.json"
py -m knowledge.eg_lite --dataset nezha --split train --manifest "$M" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg.jsonl"
py -m knowledge.eg_lite --dataset nezha --split test --manifest "$M" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg_test.jsonl"
py -m library.knowledge_rules --run-dir "$RUN_DIR" --stage fit
py -m library.knowledge_rules --run-dir "$RUN_DIR" --stage audit
py -m library.build_initial_library --run-dir "$RUN_DIR" --profile 2gpu --init-mode p1_hypothesis --dataset nezha
py -m library.router_fit --run-dir "$RUN_DIR" --profile 2gpu --route-target hypothesis \
  --crossfit --include-p1 --prior-calibration --hgb-weight 0.65 \
  --temporal-normal-folds --multivariate-guard --drop-unanchored-trace-dur
# stage 4 (GPU): SFT targets
py -m library.build_sft_targets --stage all --run-dir "$RUN_DIR" --profile 2gpu --crossfit --model-path LLMs/Qwen3.5-9B
py scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR"
