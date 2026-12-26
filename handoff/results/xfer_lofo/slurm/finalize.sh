#!/bin/bash
# Upload the remaining files, rebuild the report and push.
#   bash bq_workspace/finalize.sh            do it now
#   bash bq_workspace/finalize.sh --watch    unattended fallback: wait for all jobs, give the
#                                            session 45 minutes, then do it unless it already has
source /etc/profile
module load apptainer/1.4.0

REPO=/home/<user>/exp/Self-Discovery
SCRATCH=/scratch3/<user>/self_discovery
STAGE=$SCRATCH/drive_export
MARK=$STAGE/finalized
cd "$REPO" || exit 1

if [ "${1:-}" = "--watch" ]; then
    ids=$(cut -f1 "$SCRATCH/code_xfer/bq_workspace/logs/xfer_jobs.tsv" | paste -sd,)
    while true; do
        state=$(squeue -h -j "$ids" -o '%i %r' 2>/dev/null)
        # Jobs waiting on a failed dependency never start; do not wait for them.
        left=$(printf '%s\n' "$state" | grep -v DependencyNeverSatisfied | grep -c .)
        [ "$left" -eq 0 ] && break
        sleep 300
    done
    echo "[finalize] jobs finished $(date)"
    sleep 2700
    [ -e "$MARK" ] && { echo "[finalize] already done by the session"; exit 0; }
    echo "[finalize] running unattended $(date)"
fi

exec 9> "$STAGE/finalize.lock"
flock -n 9 || { echo "[finalize] another run holds the lock"; exit 0; }
set -e

(
    cd "$SCRATCH/code_xfer"
    source bq_workspace/env_virga.sh
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    sd_run mindlog python scripts/pipeline/xfer_plan.py report > "$STAGE/report_table.md"
)
python3 scripts/analysis/report_transfer.py
bash bq_workspace/drive_upload.sh results
python3 bq_workspace/export_results.py
# The repository is public: stop if anything identifying or raw telemetry slipped in.
leaks=$(grep -rIlE 'hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|<user>|OD-XXXXXX|service_name=|pod_name=|span_id=' \
    handoff/results/xfer_lofo handoff/logs/xfer_lofo docs/analysis/cross_domain_and_lofo.md \
    --exclude=export_results.py --exclude=finalize.sh || true)
[ -z "$leaks" ] || { echo "[finalize] not committing, check: $leaks"; exit 1; }
git add docs handoff scripts library
git diff --cached --quiet || git commit -q -m "docs: final transfer/LOFO results, report and data links" \
    -m "Co-Authored-By: Claude Sonnet 5.6 <<email>>"
git fetch -q origin
git rebase -q origin/main
git push -q origin main
touch "$MARK"
echo "[finalize] pushed $(git rev-parse --short HEAD) $(date)"
