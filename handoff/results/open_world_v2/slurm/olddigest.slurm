#!/bin/bash --login
#SBATCH --job-name=sd-ow2-olddigest
#SBATCH --kill-on-invalid-dep=yes
#SBATCH --chdir=/scratch3/<user>/self_discovery/code_ow
#SBATCH --partition=h2gpu,h24gpu
#SBATCH --account=OD-XXXXXX
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:45:00
#SBATCH --output=bq_workspace/logs/%x-%j.out
#SBATCH --error=bq_workspace/logs/%x-%j.err

set -eo pipefail
source bq_workspace/env_virga.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load apptainer/1.4.0
# LOFO-A and LOFO-B share this run: same norm stats, library and type space.
sd_run mindlog env PYTHONPATH=.:scripts/pipeline python -c '
import open_world_plan as ow
p = ow.plan; s = ow.NEW["lofoa"]; seen, unseen = p.seen_unseen(s, s.dataset)
p.sh(*p.eval_command(p.Eval("lofoa", s.dataset, p.RESULTS / "ow_v2_olddigest_aiops2025" / "base_withcard",
     "b2_base_olddigest_newcard", "base", "base", ow.full_library(s.dataset), p.TYPES[s.dataset],
     seen, unseen, s.run_dir / "metric_norm_stats.json")))
'
