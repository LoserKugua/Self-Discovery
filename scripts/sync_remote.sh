#!/usr/bin/env bash
# =============================================================================
# Sync a remote AutoDL working tree to this machine, then push to GitHub.
#
# Run this on the LOCAL machine (the remote instance has no outbound network).
# The local machine SSHs into the remote and pulls, so no proxy is needed on
# either side.
#
#   bash scripts/sync_remote.sh check            # dry run: show what would change
#   bash scripts/sync_remote.sh pull             # code only (no weights, no data)
#   bash scripts/sync_remote.sh pull-results     # results/ + logs/ + run metadata
#   bash scripts/sync_remote.sh pull-all         # code + results (still no weights)
#   bash scripts/sync_remote.sh push "message"   # git add -A && commit && push
#
# Overrides:
#   REMOTE=root@host   PORT=20907   REMOTE_REPO=/root/autodl-tmp/proj/Self-Discovery
#   LOCAL_REPO=/path/to/Self-Discovery   BRANCH=main
# =============================================================================
set -euo pipefail

REMOTE="${REMOTE:-root@connect.westd.seetacloud.com}"
PORT="${PORT:-20907}"
REMOTE_REPO="${REMOTE_REPO:-/root/autodl-tmp/proj/Self-Discovery}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BRANCH="${BRANCH:-main}"

ACTION="${1:-}"
COMMIT_MSG="${2:-}"
if [ -z "$ACTION" ]; then
    sed -n "2,18p" "${BASH_SOURCE[0]}"
    exit 0
fi

# Heavy or machine-specific paths. Weight files never belong in git.
COMMON_EXCLUDES=(
    --exclude='.git/'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='*.safetensors'
    --exclude='*.pt'
    --exclude='*.bin'
    --exclude='*.tar'
    --exclude='*.tar.gz'
    --exclude='*.zip'
    --exclude='nul'
)
# Pulled for `pull-results` only.
RESULT_EXCLUDES=(
    --exclude='*.safetensors'
    --exclude='optimizer.states.pt'
    --exclude='*-merged/'
    --exclude='images/'
)

usage() {
    sed -n '2,22p' "${BASH_SOURCE[0]}"
    exit 1
}

require_rsync() {
    if ! command -v rsync >/dev/null 2>&1; then
        echo "error: rsync not found on this machine" >&2
        echo "  Windows: use WSL or Git Bash (rsync ships with Git Bash only via pacman)," >&2
        echo "           or install cwRsync, or run this script inside WSL." >&2
        echo "  Debian/Ubuntu: sudo apt-get install -y rsync" >&2
        echo "  macOS:         brew install rsync" >&2
        echo "  fallback: use scp for a single directory, e.g." >&2
        echo "    scp -P $PORT -r $REMOTE:$REMOTE_REPO/results ./results" >&2
        exit 1
    fi
}

require_local_repo() {
    if [ ! -d "$LOCAL_REPO/.git" ]; then
        echo "error: $LOCAL_REPO is not a git repository" >&2
        exit 1
    fi
}

# rsync over SSH. $1 = extra rsync args, $2 = remote subpath, $3 = local subpath
do_sync() {
    local dry="$1"
    local remote_sub="$2"
    local local_sub="$3"
    local args=(-a --info=stats1 --human-readable -e "ssh -p $PORT")
    [ "$dry" = "1" ] && args+=(--dry-run --itemize-changes)

    local verb="syncing"
    [ "$dry" = "1" ] && verb="would sync"
    echo "== $verb $REMOTE:$REMOTE_REPO/$remote_sub -> $LOCAL_REPO/$local_sub"
    rsync "${args[@]}" "${COMMON_EXCLUDES[@]}" "${RESULT_EXCLUDES[@]}" \
        "$REMOTE:$REMOTE_REPO/$remote_sub" "$LOCAL_REPO/$local_sub"
}

summarize() {
    echo
    echo "== local changes =="
    git -C "$LOCAL_REPO" status --short | head -40
    local n
    n=$(git -C "$LOCAL_REPO" status --porcelain | wc -l)
    echo "   ($n path(s) changed)"
    if [ "$n" -gt 40 ]; then
        echo "   (truncated, run 'git status' for the full list)"
    fi
}

do_push() {
    require_local_repo
    if [ -z "$COMMIT_MSG" ]; then
        echo "error: commit message required, e.g. bash $0 push \"sync from remote\"" >&2
        exit 1
    fi
    git -C "$LOCAL_REPO" add -A
    if git -C "$LOCAL_REPO" diff --cached --quiet; then
        echo "nothing to commit"
        return 0
    fi
    git -C "$LOCAL_REPO" commit -m "$COMMIT_MSG"
    git -C "$LOCAL_REPO" push origin "$BRANCH"
}

case "$ACTION" in
    check)
        require_local_repo
        require_rsync
        echo "dry run against $REMOTE (port $PORT)"
        do_sync 1 "/" "/"
        do_sync 1 "/results/" "results/"
        summarize
        echo
        echo "nothing was written. Run 'bash $0 pull' or 'pull-results' next."
        ;;
    pull)
        require_local_repo
        require_rsync
        # Note: dataset/, LLMs/, checkpoints/ are symlinks or many GB locally and
        # are excluded by .gitignore; syncing code only keeps the diff reviewable.
        do_sync 0 "/" "/"
        summarize
        ;;
    pull-results)
        require_local_repo
        require_rsync
        do_sync 0 "/results/" "results/"
        do_sync 0 "/logs/" "logs/"
        do_sync 0 "/checkpoints/" "checkpoints/"
        summarize
        echo
        echo "note: /results/ and /logs/ are ignored by .gitignore."
        echo "      to publish them: git add -f results logs"
        ;;
    pull-all)
        require_local_repo
        require_rsync
        do_sync 0 "/" "/"
        do_sync 0 "/results/" "results/"
        do_sync 0 "/logs/" "logs/"
        summarize
        ;;
    push)
        do_push
        ;;
    *)
        usage
        ;;
esac
