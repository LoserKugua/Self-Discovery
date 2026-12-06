#!/usr/bin/env bash
# =============================================================================
# Archive / shrink helper.
#
#   bash scripts/maintenance/archive_and_shrink.sh                 # report only, deletes nothing
#   bash scripts/maintenance/archive_and_shrink.sh --apply         # pack + optional cleanup
#   bash scripts/maintenance/archive_and_shrink.sh --apply --purge-merged --strip-optimizer
#
# Options:
#   --apply             actually pack and delete (default is dry report)
#   --strip-optimizer   delete optimizer.states.pt / scheduler.pt / random_states.pth
#   --purge-merged      delete *-merged directories (rebuildable via swift export)
#   --purge-full-evidence   delete the full context evidence (re-run --mode full)
#   --purge-models      delete LLMs/ (re-download from ModelScope)
#
# Principle: only delete things that are large and rebuildable; always keep the
# small but expensive artifacts (validation cache, discovery candidates, LoRA weights).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp}"
DATASET_TAG="${DATASET_TAG:-aiops2021}"
APPLY=0
PURGE_MODELS=0
PURGE_FULL=0
PURGE_MERGED=0
STRIP_OPTIMIZER=0

usage() { sed -n '2,20p' "$0"; }

for arg in "$@"; do
    case "$arg" in
        --apply) APPLY=1 ;;
        --purge-models) PURGE_MODELS=1 ;;
        --purge-full-evidence) PURGE_FULL=1 ;;
        --purge-merged) PURGE_MERGED=1 ;;
        --strip-optimizer) STRIP_OPTIMIZER=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $arg" >&2; usage; exit 1 ;;
    esac
done

size_mb() {
    local out=0
    if [ -e "$1" ]; then
        out=$( { du -sm -- "$1" 2>/dev/null || true; } | cut -f1 )
    fi
    echo "${out:-0}"
}

human() {
    local mb="$1"
    if [ "$mb" -ge 1024 ]; then echo "$((mb / 1024))G"; else echo "${mb}M"; fi
}

FULL_EVIDENCE="dataset/data/context_evidence/${DATASET_TAG}"
SAMPLED_EVIDENCE="dataset/data/context_evidence/${DATASET_TAG}_sampled"
ALIGN_DIR="dataset/data/aiops_align"
MODELS_DIR="LLMs"
CKPT_DIR="checkpoints"

echo "=================================================================="
echo " AutoDL asset inventory   repo=$REPO_ROOT"
echo "=================================================================="
printf "%-52s %10s\n" "path" "size"
for p in "$MODELS_DIR" "$FULL_EVIDENCE" "$SAMPLED_EVIDENCE" "$ALIGN_DIR" \
         "$CKPT_DIR" "results" "logs" "dataset"; do
    printf "%-52s %10s\n" "$p" "$(human "$(size_mb "$p")")"
done
echo

MERGED_MB=$( { du -sm -- "$CKPT_DIR"/*/*/*-merged 2>/dev/null || true; } | awk '{s+=$1} END {print s+0}' )
LORA_MB=$(size_mb "$CKPT_DIR")
OPTIMIZER_MB=$( { find "$CKPT_DIR" -type f \( -name 'optimizer.states.pt' -o -name 'scheduler.pt' -o -name 'random_states.pth' \) -printf '%s\n' 2>/dev/null || true; } | awk '{s+=$1} END {printf "%d", s/1048576}')
echo "of which *-merged: $(human "${MERGED_MB:-0}")   whole checkpoints/: $(human "${LORA_MB:-0}")"
echo "of which optimizer/scheduler state: $(human "${OPTIMIZER_MB:-0}")  (--strip-optimizer removes)"
echo

cat <<EOF
------------------------------------------------------------------
 Classification (what to delete when shrinking)
------------------------------------------------------------------
 [keep forever] small (<1G) but expensive to regenerate (hours of GPU)
   * ${SAMPLED_EVIDENCE}/           validation cache + sampled evidence
   * ${ALIGN_DIR}/                  final train/test + discovery candidates
   * ${CKPT_DIR}/**/checkpoint-*/   LoRA adapters (excluding *-merged)
   * results/ logs/ config/ scripts/

 [rebuildable] large, but only needs CPU (can run in no-GPU mode)
   * ${FULL_EVIDENCE}/              full extraction, 2-8h CPU

 [rebuildable] large, but only a few minutes of GPU (base model must exist)
   * ${CKPT_DIR}/**/*-merged/       swift export --merge_lora true

 [re-downloadable] largest; re-download from ModelScope (no-GPU mode)
   * ${MODELS_DIR}/
EOF
echo

RELEASABLE=0
[ "$PURGE_FULL" = "1" ] && RELEASABLE=$((RELEASABLE + $(size_mb "$FULL_EVIDENCE")))
[ "$PURGE_MERGED" = "1" ] && RELEASABLE=$((RELEASABLE + ${MERGED_MB:-0}))
[ "$PURGE_MODELS" = "1" ] && RELEASABLE=$((RELEASABLE + $(size_mb "$MODELS_DIR")))
[ "$STRIP_OPTIMIZER" = "1" ] && RELEASABLE=$((RELEASABLE + ${OPTIMIZER_MB:-0}))

TOTAL_MB=$(size_mb "$DATA_ROOT")
echo "current data disk usage: $(human "$TOTAL_MB") ($DATA_ROOT)"
echo "planned release: $(human "$RELEASABLE")"
echo

if [ "$APPLY" = "0" ]; then
    cat <<EOF
(report mode: nothing was deleted)

Pick one of these:

  # conservative: only drop merged weights
  bash scripts/maintenance/archive_and_shrink.sh --apply --purge-merged

  # usual cleanup: also drop the full evidence
  bash scripts/maintenance/archive_and_shrink.sh --apply --purge-merged --purge-full-evidence

  # long idle (>2 weeks): drop models too, shrink to the free 50G
  bash scripts/maintenance/archive_and_shrink.sh --apply --purge-merged --purge-full-evidence --purge-models

See docs/operations.md for the decision table and billing rules.
EOF
    exit 0
fi

# ------------------------------------------------------------------ packing ---
KEEP_DIR="$DATA_ROOT/keep"
mkdir -p "$KEEP_DIR"
KEEP_TAR="$KEEP_DIR/selfdiscovery_keep_$(date +%Y%m%d_%H%M%S).tar.gz"

echo "== generating RESTORE.md =="
RESTORE_MD="$REPO_ROOT/docs/RESTORE.md"
cat > "$RESTORE_MD" <<EOF
# Restore notes (generated $(date '+%Y-%m-%d %H:%M:%S'))

This archive contains only the artifacts that cannot be regenerated cheaply.
Base model, merged weights and full evidence are rebuildable and are not included.

## Contents

\`\`\`
dataset/data/context_evidence/${DATASET_TAG}_sampled/   validation cache + sampled evidence (4-8h GPU)
dataset/data/aiops_align/                               final SFT data + discovery candidates (3-6h GPU)
checkpoints/**/checkpoint-*/                            LoRA adapters (no *-merged, no optimizer state)
results/  logs/  config/  scripts/                      metrics, logs, configs, scripts
args.json  logging.jsonl                                training hyper-parameters and loss curve
\`\`\`

## Restore on another machine

1) Install
   \`\`\`bash
   tar -xzf <archive> -C /path/to/Self-Discovery
   bash scripts/setup/autodl_setup.sh
   conda activate /root/autodl-tmp/conda/mindlog && bash scripts/setup/install_deps.sh
   bash scripts/setup/install_swift_env.sh
   \`\`\`

2) Re-download the base model (merged is rebuildable, do not download it)
   \`\`\`bash
   modelscope download --model <Qwen/Qwen3.5-9B> --local_dir /root/autodl-tmp/LLMs/Qwen3.5-9B
   \`\`\`

3) Rebuild merged and evaluate
   \`\`\`bash
   cd /path/to/Self-Discovery
   conda activate /root/autodl-tmp/conda/swift
   # adapter_config.json stores an absolute base-model path; pass --model explicitly
   swift export --use-hf true \
     --model LLMs/Qwen3.5-9B --template qwen3_5 --torch_dtype bfloat16 \
     --adapters checkpoints/Qwen3.5-9B-swift/<SFT_NAME>/checkpoint-375 \
     --merge_lora true

   conda activate /root/autodl-tmp/conda/mindlog
   python -m evaluation.evaluate_qwen_models \
     --dataset dataset/data/aiops_align/${DATASET_TAG}/pos1_neg6/${DATASET_TAG}_self_disc_llm_Qwen3.5-9B_1000_no_test.jsonl \
     --model checkpoints/Qwen3.5-9B-swift/<SFT_NAME>/checkpoint-375-merged \
     --thinking-mode on --exp reproduce
   \`\`\`

## Why keep the LoRA triple

\`adapter_model.safetensors\` is the training artifact; re-training with the same seed is
not guaranteed to be bit-identical (kernel ordering differs across GPUs/drivers).
\`adapter_config.json\` provides r / alpha / target_modules / base model and
\`args.json\` provides the full hyper-parameters. All three are required to merge again.
EOF

echo "== packing valuable artifacts -> $KEEP_TAR =="
TAR_TARGETS=()
shopt -s nullglob
for p in "$SAMPLED_EVIDENCE" "$ALIGN_DIR" "$CKPT_DIR" "results" "logs" "config" "scripts"; do
    [ -e "$p" ] && TAR_TARGETS+=("$p")
done
for f in README.md RESTORE.md requirements.txt .gitattributes; do
    [ -e "$f" ] && TAR_TARGETS+=("$f")
done

if [ ${#TAR_TARGETS[@]} -eq 0 ]; then
    echo "   nothing to pack, skipped"
else
    # Excluded: *-merged (tens of GB, rebuildable) and optimizer state (resume-only).
    # *.tmp is intentionally kept: discovery_work.jsonl.tmp is a resumable artifact.
    tar -czf "$KEEP_TAR" \
        --exclude='*-merged' \
        --exclude='optimizer.states.pt' \
        --exclude='scheduler.pt' \
        --exclude='random_states.pth' \
        --exclude='trainer_state.json' \
        "${TAR_TARGETS[@]}"
    echo "   done: $(human "$(size_mb "$KEEP_TAR")")"
    echo "   >>> download it now: $KEEP_TAR"
fi
echo

# ---------------------------------------------------------------- cleaning ---
if [ "$STRIP_OPTIMIZER" = "1" ]; then
    echo "== removing optimizer / scheduler state (LoRA triple kept) =="
    find "$CKPT_DIR" -type f \( -name 'optimizer.states.pt' -o -name 'scheduler.pt' -o -name 'random_states.pth' \) \
        -print -delete 2>/dev/null | sed 's/^/   rm /'
    echo "   note: --resume_from_checkpoint no longer works; merge and evaluation are unaffected"
fi

if [ "$PURGE_MERGED" = "1" ]; then
    echo "== removing merged weights (rebuildable with swift export) =="
    find "$CKPT_DIR" -maxdepth 3 -type d -name '*-merged' -print -exec rm -rf {} + 2>/dev/null || true
fi

if [ "$PURGE_FULL" = "1" ]; then
    echo "== removing full context evidence (re-run --mode full) =="
    if [ -d "$FULL_EVIDENCE" ]; then
        rm -rf -- "$FULL_EVIDENCE"
        echo "   removed $FULL_EVIDENCE"
    else
        echo "   $FULL_EVIDENCE not present, skipped"
    fi
fi

if [ "$PURGE_MODELS" = "1" ]; then
    echo "== removing local models (re-download from ModelScope) =="
    if [ -L "$MODELS_DIR" ]; then
        rm -rf -- "$DATA_ROOT/LLMs"
        mkdir -p "$DATA_ROOT/LLMs"
        echo "   cleared $DATA_ROOT/LLMs"
    elif [ -d "$MODELS_DIR" ]; then
        echo "   WARN: $MODELS_DIR is a real directory, skipped for safety; remove manually"
    fi
fi

# ------------------------------------------------------- suggested capacity ---
AFTER_MB=$(( $(size_mb "$DATA_ROOT") + 1024 ))
FREE_BASE=50
NEED_PAID=$(( (AFTER_MB - FREE_BASE * 1024) / 1024 ))
[ "$NEED_PAID" -lt 0 ] && NEED_PAID=0
RECOMMEND=$(( (NEED_PAID / 50 + 1) * 50 ))
[ "$RECOMMEND" -lt 50 ] && RECOMMEND=50

echo
echo "=================================================================="
echo " usage after cleanup: $(human "$(size_mb "$DATA_ROOT")")"
echo " suggested data disk: ${RECOMMEND}GB  (paid part $((RECOMMEND - 50))GB, about $(awk -v g=$((RECOMMEND - 50)) 'BEGIN{printf "%.2f", g*0.0066}') CNY/day)"
echo "=================================================================="
cat <<EOF

Next steps (in the console):
  1. power off
  2. instance -> more actions -> shrink data disk -> ${RECOMMEND}GB
  3. power on and verify: df -h /root/autodl-tmp

Notes:
  * the data disk is billed at the highest capacity used during the day, settled at 24:00;
    shrinking takes effect the next day and same-day shrink does not refund
  * shrinking is irreversible and requires the data to fit the target size first
  * an instance powered off for 15 consecutive days is released and all data is lost;
    download $KEEP_TAR, or save an image / copy the data disk beforehand

To resume work later:
  bash scripts/setup/autodl_setup.sh
  source scripts/env.sh
  # re-download models (no-GPU mode is enough)
  # restore caches:
  tar -xzf $KEEP_TAR -C .
  # rebuild full evidence only if it was purged (CPU only):
  python -m preprocessing.${DATASET_TAG}_extract_context_evidence --mode full
EOF
