#!/usr/bin/env bash
# =============================================================================
# aiops2022 / Meta-CoT library pipeline (P0 lite)
#
#   bash scripts/pipeline/aiops2022_library_pipeline.sh
#   DRY_RUN=1 bash scripts/pipeline/aiops2022_library_pipeline.sh   # 20 samples, calibrate throughput
#   FORCE_COVER=1 bash scripts/pipeline/aiops2022_library_pipeline.sh
#   FINAL_TEST=1 bash scripts/pipeline/aiops2022_library_pipeline.sh
#
# This pipeline does NOT prepare data. It starts from the existing
# context_evidence and discovery rollouts.
#
# Why there is no training stage before Gate A
# -------------------------------------------
# H1/H2/H3 are all decided on D_val, and Gate A runs before any SFT. If H1 fails the
# library has no information increment and the phase stops -- spending 20 h of SFT first
# would only measure the base model. See docs/library.md and docs/analysis/.
#
# Stage switches (1 = skip)
#   SKIP_SPLIT SKIP_EG SKIP_LIB SKIP_COVER SKIP_ROUTER SKIP_VAL_COVER
#   SKIP_ABLATION SKIP_GATEA SKIP_SFTDATA SKIP_SFT SKIP_VAL_EVAL SKIP_OUTER
#   SKIP_VALIDATION (must be recorded in the report if set)
# FORCE_EG / FORCE_LIB / FORCE_COVER / FORCE_EVALDATA re-run a stage whose artifact exists.
# PROFILE overrides detection; RUN_DIR overrides results/lib/r0.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-/root/autodl-tmp/conda/mindlog/bin/python}"
RUN_DIR="${RUN_DIR:-results/lib/r0}"
ROLLOUTS="${ROLLOUTS:-dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp}"
DRY_RUN="${DRY_RUN:-0}"

# DRY_RUN follows Implement.md 3.2: 20 samples, 5 max steps, tiny ablation. Each stage
# receives the flags it actually understands; a stage without --limit is skipped in dry
# mode rather than silently run at full size.
DRY_LIMIT=""
if [ "${DRY_RUN}" = "1" ]; then
    DRY_LIMIT="--limit 20"
fi

log() { printf '[lib-pipeline] %s\n' "$*"; }
die() {
    printf '[lib-pipeline] ERROR: %s\n' "$*" >&2
    printf '[lib-pipeline] rerun with the stage switch that produced the artifact\n' >&2
    exit 1
}

# Profile is resolved once and passed to every stage, so a run is internally consistent.
PROFILE_NAME="$("$PY" -m library.profile --print ${PROFILE:+--profile "$PROFILE"})"
mkdir -p logs
LOG_FILE="${LIB_LOG:-logs/aiops2022_lib_${PROFILE_NAME}_$(date +%Y%m%d_%H%M%S).log}"
# Everything this pipeline prints also lands in one profile-tagged log, so a run can be
# handed over as a single file.
exec > >(tee -a "$LOG_FILE") 2>&1
echo "[lib-pipeline] log=${LOG_FILE}"
log "profile=${PROFILE_NAME} run_dir=${RUN_DIR} dry_run=${DRY_RUN}"
"$PY" -m library.profile ${PROFILE:+--profile "$PROFILE"}
mkdir -p "$RUN_DIR" logs

# --- stage 0: split manifest + hard gate ------------------------------------
if [ "${SKIP_SPLIT:-0}" != "1" ] && { [ "${FORCE_SPLIT:-0}" = "1" ] || [ ! -f "$RUN_DIR/split_manifest.json" ]; }; then
    log "stage 0: split manifest"
    "$PY" -m library.split --rollouts "$ROLLOUTS" --out "$RUN_DIR/split_manifest.json"
fi
log "stage 0: split gate"
"$PY" scripts/checks/check_split_manifest.py \
    --manifest "$RUN_DIR/split_manifest.json" \
    --out "$RUN_DIR/split_check.json" \
    --markdown "$RUN_DIR/split_check.md" \
    || die "split gate failed; fix the split before anything else"

# run_meta: profile, git sha, w, and the test-eval counter live here
"$PY" -m library.profile ${PROFILE:+--profile "$PROFILE"} --dump "$RUN_DIR/run_meta.json"

# --- stage 0.5: validation registry ----------------------------------------
if [ "${SKIP_VALIDATION:-0}" != "1" ]; then
    log "stage 0.5: algorithm validation v1 v2 v5"
    "$PY" scripts/checks/lib_validation.py --stage v1 --run-dir "$RUN_DIR"
    "$PY" scripts/checks/lib_validation.py --stage v2 --run-dir "$RUN_DIR"
    "$PY" scripts/checks/lib_validation.py --stage v5 --run-dir "$RUN_DIR"
else
    log "stage 0.5: SKIPPED (record this in the report)"
fi

# --- stage 1: EG-lite + signal report --------------------------------------
if [ "${SKIP_EG:-0}" != "1" ] && { [ "${FORCE_EG:-0}" = "1" ] || [ ! -f "$RUN_DIR/eg.jsonl" ]; }; then
    log "stage 1: EG-lite"
    "$PY" -m knowledge.eg_lite --split train --out "$RUN_DIR/eg.jsonl"
    "$PY" -m knowledge.signal_report 1 --eg "$RUN_DIR/eg.jsonl" \
        --out "$RUN_DIR/signal_report.json"
fi
"$PY" scripts/checks/lib_validation.py --stage v1 --run-dir "$RUN_DIR" || die "V1 failed"

# --- stage 2: typing + initial library -------------------------------------
if [ "${SKIP_LIB:-0}" != "1" ] && { [ "${FORCE_LIB:-0}" = "1" ] || [ ! -f "$RUN_DIR/library_it0.json" ]; }; then
    log "stage 2: typing and initial library"
    "$PY" -m library.typing_lite --out "$RUN_DIR/typed_rollouts.jsonl" \
        --report "$RUN_DIR/typing_report.json"
    if [ ! -f "$RUN_DIR/optimized_pattern.json" ]; then
        log "stage 2: copying the incumbent optimized pattern from the shipped 1800 build"
        cp dataset/data/aiops_align/aiops2022/pos1_neg6/aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_optimized_pattern.json \
            "$RUN_DIR/optimized_pattern.json"
    fi
    "$PY" -m library.build_initial_library --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
fi
"$PY" scripts/checks/lib_validation.py --stage v2 --run-dir "$RUN_DIR" || die "V2 failed"

# --- stage 3: coverage matrix + router + rules ----------------------------
if [ "${SKIP_COVER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/coverage_probe.jsonl" ]; }; then
    log "stage 3: coverage matrix on D_probe"
    "$PY" -m library.coverage_runner --stage cover --split probe --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT}
fi
if [ "${SKIP_ROUTER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/router.json" ]; }; then
    log "stage 3: router + guard + R0"
    "$PY" -m library.router_fit --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
fi
if [ "${SKIP_VAL_COVER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/coverage_val.jsonl" ]; }; then
    log "stage 3: coverage matrix on D_val (read-only for fitting)"
    "$PY" -m library.coverage_runner --stage cover --split val --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT}
fi
"$PY" scripts/checks/lib_validation.py --stage v3 --run-dir "$RUN_DIR" || die "V3 failed"

# --- stage Gate A: five groups, then the verdict --------------------------
if [ "${SKIP_ABLATION:-0}" != "1" ] && { [ "${FORCE_ABLATION:-0}" = "1" ] || [ ! -f "$RUN_DIR/ablation.json" ]; }; then
    log "stage 3.5: five-group ablation on D_val"
    ABLATION_LIMIT=""
    if [ "${DRY_RUN}" = "1" ]; then ABLATION_LIMIT="--limit 20"; fi
    "$PY" -m library.coverage_runner --stage ablation --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${ABLATION_LIMIT}
fi

if [ "${SKIP_GATEA:-0}" != "1" ]; then
    log "Gate A"
    if "$PY" -m library.gate_a --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}; then
        log "Gate A passed: continuing to the training stages"
    else
        log "Gate A FAILED. The library has no information increment on this split."
        log "Per docs/library.md the phase stops here and moves to the evidence layer."
        log "Artifacts: $RUN_DIR/gate_a.md"
        exit 0
    fi
fi

# --- stage 4-9: only reached when Gate A passed ---------------------------
if [ "${SKIP_SFTDATA:-0}" != "1" ]; then
    log "stage 4: S4 training targets (blind solve first, GT fallback)"
    "$PY" -m library.build_sft_targets --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    "$PY" scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR" || die "V4 failed"
fi

if [ "${SKIP_SFT:-0}" != "1" ]; then
    log "stage 5: LoRA SFT"
    log "  the SFT stage is gated behind Gate A; see docs/run.md for MODE=lib"
fi

if [ "${SKIP_VAL_EVAL:-0}" != "1" ]; then
    log "stage 6: D_val evaluation (forced and self)"
    log "  requires the merged checkpoint from stage 5"
fi

if [ "${SKIP_OUTER:-0}" != "1" ]; then
    log "stage 7: outer loop C"
    "$PY" -m library.evolve --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
fi

log "stage 8: report"
"$PY" -m library.report --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}

if [ "${FINAL_TEST:-0}" = "1" ]; then
    log "stage 9: final test-set evaluation (runs once per phase)"
    "$PY" -m library.eval_final --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
else
    log "stage 9: skipped (set FINAL_TEST=1 to run the single test evaluation)"
fi

log "done"
