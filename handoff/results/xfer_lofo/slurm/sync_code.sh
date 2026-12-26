#!/usr/bin/env bash
# Copy the working tree to /scratch3 and recreate the data links there.
# Run on the login node after any code or job-script change.
set -euo pipefail
src="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P="/scratch3/$USER/self_discovery"
# Optional argument: a second copy (e.g. code_xfer) keeps a queued job batch frozen.
C="$P/${1:-code}"
mkdir -p "$C/bq_workspace/logs"
rsync -a --delete --exclude=/dataset --exclude=/LLMs --exclude=/results --exclude=/checkpoints \
  --exclude=/logs --exclude=/bq_workspace/logs --exclude=__pycache__ "$src/" "$C/"
ln -sfn "/scratch3/$USER/dataset/self_discovery" "$C/dataset"
for d in LLMs results checkpoints logs; do ln -sfn "$P/$d" "$C/$d"; done
echo "synced to $C"
