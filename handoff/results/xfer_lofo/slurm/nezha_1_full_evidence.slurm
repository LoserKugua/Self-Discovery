#!/bin/bash --login
#SBATCH --job-name=sd-nezha-evidence
#SBATCH --chdir=/scratch3/<user>/self_discovery/code
#SBATCH --partition=h24
#SBATCH --account=OD-XXXXXX
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
module load apptainer/1.4.0

sd_run mindlog python -m preprocessing.nezha_extract_context_evidence --mode full
