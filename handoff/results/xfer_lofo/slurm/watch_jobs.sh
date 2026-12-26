#!/usr/bin/env bash
# Exit when the given Slurm jobs have all left the queue, or one of them has failed.
#   bash bq_workspace/watch_jobs.sh <jobid> [<jobid> ...]
ids=$(IFS=,; echo "$*")
while true; do
  states=$(sacct -X -n -j "$ids" -o JobID,JobName%24,State,Elapsed 2>/dev/null)
  if [[ -n "$states" ]]; then
    grep -qE 'FAILED|CANCELLED|TIMEOUT|OUT_OF_ME|NODE_FAIL' <<<"$states" && break
    grep -qE 'PENDING|RUNNING|REQUEUED|COMPLETING' <<<"$states" || break
  fi
  sleep 300
done
echo "$states"
