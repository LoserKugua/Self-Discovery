#!/usr/bin/env bash
# =============================================================================
# aiops2022 / Meta-CoT library pipeline (P0 lite)
#
#   bash scripts/pipeline/aiops2022_library_pipeline.sh
#   DRY_RUN=1 bash scripts/pipeline/aiops2022_library_pipeline.sh   # tiny end-to-end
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
#   SKIP_ABLATION SKIP_GATEA SKIP_SFTDATA SKIP_SFT SKIP_EVALDATA SKIP_VAL_EVAL
#   SKIP_BASELINE SKIP_OUTER SKIP_REPORT SKIP_VALIDATION (must be recorded in the report if set)
# CASCADE_GATE=1 runs the new E->D cascade gate when the original Gate A fails; the
# cascade gate is a separate verdict and does not modify gate_a_verdict.json.
# FORCE_EG / FORCE_LIB / FORCE_COVER / FORCE_SFTDATA / FORCE_EVALDATA / FORCE_REPORT
# re-run a stage whose artifact exists. ROUNDS overrides outer.max_rounds.
# SFT_NAME / SFT_CHECKPOINT override the checkpoint directory and step.
# PROFILE overrides detection; RUN_DIR overrides results/lib/r0.
# INIT_MODE=hypothesis|mined picks the stage-2 library (default hypothesis: fixed
# orthogonal plans; mined is the older GVM path over typed_rollouts and needs a GPU).
# USE_EXPLORE_IT1=1 inserts library.explore (explore then add, separate processes)
# between stage 2 and stage 3, so the gate judges library_it1 with S0/A1 included.
# NULL_CONTROL=1 measures the step-permutation null on D_val and makes Gate A require it.
# T1/T2: SKIP_PROBE_EVAL / SKIP_CALIB skip D_probe scoring and threshold calibration;
# T1_STAGE1=1 fits the evidence stage-1 classifier; PROMPT_ABLATION=1 runs
# system/top2/top4 on D_val; TWO_CALL=1 runs select-then-solve.
# EVAL_SEEDS=20261207,20261208 adds a decoding-variance pass to stage 6: every extra
# seed writes metrics_val_*_seed<id>.json and all D_val metrics carry seed_deltas. The
# test set is never multi-seeded -- stage 9 reads it once.
# SKIP_BASELINE_DIGEST=1 skips the I8 control (baseline_1440 + digest). Keep it on for
# Gate B: the library only has a contribution if it beats that row, not baseline_1440.
# METRIC_NORMS=0 turns off the per-metric D_tr NORMAL scale (I7): stage 1 then skips
# metric_norm_stats.json and the digest stays on unfloored percentages.
# CROSSFIT=0 turns off the two-fold router fit (I6): stage 3 writes no
# router_fold{0,1}.json and stage 4 only uses D_tr \ D_probe (960 rows) instead of 1440.
# FALLBACK_POLICY=reject restores the old S4 rule that drops a window whose primary
# failed but a fallback solved it (default gt_rationalize).
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-/root/autodl-tmp/conda/mindlog/bin/python}"
RUN_DIR="${RUN_DIR:-results/lib/r0}"
ROLLOUTS="${ROLLOUTS:-dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp}"
DRY_RUN="${DRY_RUN:-0}"
CASCADE_GATE="${CASCADE_GATE:-0}"

# DRY_RUN follows Implement.md 3.2: 20 samples, 5 max steps, tiny ablation. Each stage
# receives the flags it actually understands; a stage without --limit is skipped in dry
# mode rather than silently run at full size.
DRY_LIMIT=""
if [ "${DRY_RUN}" = "1" ]; then
    DRY_LIMIT="--limit 20"
fi

# Optional D_val decoding-variance run (I9). Greedy eval is the gate default, so this
# is empty unless the caller asks for it.
EVAL_SEEDS_ARG=""
if [ -n "${EVAL_SEEDS:-}" ]; then
    EVAL_SEEDS_ARG="--seeds ${EVAL_SEEDS}"
fi

log() { printf '[lib-pipeline] %s\n' "$*"; }
die() {
    printf '[lib-pipeline] ERROR: %s\n' "$*" >&2
    printf '[lib-pipeline] rerun with the stage switch that produced the artifact\n' >&2
    exit 1
}

profile_get() {
    # Print an empty string for a missing key. Printing "None" made the
    # ``REFERENCE_MODEL`` fallback a truthy string that was then used as a model path.
    "$PY" -c 'import sys; from library.profile import load_profile; value = load_profile(sys.argv[1] or None).get(sys.argv[2]); print("" if value is None else value)' \
        "${PROFILE:-}" "$1"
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
    # V2's typing check needs library_stats.json; on a fresh run dir the library does
    # not exist yet, and the hypothesis init mode never writes typed_rollouts. Stage 2
    # runs V2 again once the library exists.
    if [ -f "$RUN_DIR/library_stats.json" ]; then
        "$PY" scripts/checks/lib_validation.py --stage v2 --run-dir "$RUN_DIR"
    else
        log "stage 0.5: V2 deferred until stage 2 writes library_stats.json"
    fi
    "$PY" scripts/checks/lib_validation.py --stage v5 --run-dir "$RUN_DIR"
else
    log "stage 0.5: SKIPPED (record this in the report)"
fi

# --- stage 1: EG-lite + signal report --------------------------------------
if [ "${METRIC_NORMS:-1}" = "1" ] && [ "${SKIP_EG:-0}" != "1" ] && \
   { [ "${FORCE_EG:-0}" = "1" ] || [ ! -f "$RUN_DIR/metric_norm_stats.json" ]; }; then
    log "stage 1: per-metric D_tr NORMAL scale (I7)"
    "$PY" -m knowledge.eg_lite --fit-norm-stats \
        --manifest "$RUN_DIR/split_manifest.json" \
        --out "$RUN_DIR/metric_norm_stats.json"
fi
if [ "${SKIP_EG:-0}" != "1" ] && { [ "${FORCE_EG:-0}" = "1" ] || [ ! -f "$RUN_DIR/eg.jsonl" ]; }; then
    log "stage 1: EG-lite"
    NORM_FLAG=""
    if [ "${METRIC_NORMS:-1}" = "1" ] && [ -f "$RUN_DIR/metric_norm_stats.json" ]; then
        NORM_FLAG="--norm-stats $RUN_DIR/metric_norm_stats.json"
    fi
    "$PY" -m knowledge.eg_lite --split train --out "$RUN_DIR/eg.jsonl" $NORM_FLAG
    "$PY" -m knowledge.signal_report 1 --eg "$RUN_DIR/eg.jsonl" \
        --manifest "$RUN_DIR/split_manifest.json" \
        --out "$RUN_DIR/signal_report.json"
fi
"$PY" scripts/checks/lib_validation.py --stage v1 --run-dir "$RUN_DIR" || die "V1 failed"

# --- stage 2: typing + initial library -------------------------------------
if [ "${SKIP_LIB:-0}" != "1" ] && { [ "${FORCE_LIB:-0}" = "1" ] || [ ! -f "$RUN_DIR/library_it0.json" ]; }; then
    log "stage 2: typing and initial library (init-mode ${INIT_MODE:-hypothesis})"
    if [ "${INIT_MODE:-hypothesis}" = "mined" ]; then
        "$PY" -m library.typing_lite --out "$RUN_DIR/typed_rollouts.jsonl" \
            --report "$RUN_DIR/typing_report.json"
    fi
    if [ ! -f "$RUN_DIR/optimized_pattern.json" ]; then
        log "stage 2: copying the incumbent optimized pattern from the shipped 1800 build"
        cp dataset/data/aiops_align/aiops2022/pos1_neg6/aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_optimized_pattern.json \
            "$RUN_DIR/optimized_pattern.json"
    fi
    "$PY" -m library.build_initial_library --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} --init-mode "${INIT_MODE:-hypothesis}"
fi

# Optional: the explore step that produces library_it1 (S0 exclusion plan + A1). It is
# skipped by default; INIT_MODE=hypothesis already yields orthogonal entries, and the
# step costs two probe matrices plus a generation pass. The gap definition reads the
# library_it0 matrix, so the probe matrix is measured on it0 first and re-measured on it1
# before stage 3 -- existing cells are reused from the cache, only S0/A1 are generated.
if [ "${USE_EXPLORE_IT1:-0}" = "1" ] && { [ "${FORCE_LIB:-0}" = "1" ] || [ ! -f "$RUN_DIR/library_it1.json" ]; }; then
    log "stage 2b: probe matrix on library_it0 (gap definition)"
    "$PY" -m library.coverage_runner --stage cover --split probe --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --library "$RUN_DIR/library_it0.json"
    log "stage 2b: library.explore (S0 + ADD) -> library_it1"
    "$PY" -m library.explore --stage explore --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    "$PY" -m library.explore --stage add --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    log "stage 2b: probe matrix on library_it1 (cached cells reused)"
    "$PY" -m library.coverage_runner --stage cover --split probe --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --library "$RUN_DIR/library_it1.json"
fi
"$PY" scripts/checks/lib_validation.py --stage v2 --run-dir "$RUN_DIR" || die "V2 failed"
# The library that Gate A judges is the newest one on disk. After an ADD/explore step
# that is library_it1; on a fresh run it is library_it0.
LIB_PATH="${LIB_PATH:-$(ls -d "$RUN_DIR"/library_it[0-9]*.json 2>/dev/null | sort -V | tail -1)}"
LIB_PATH="${LIB_PATH:-$RUN_DIR/library_it0.json}"
log "library=${LIB_PATH}"

# --- stage 3: coverage matrix + router + rules ----------------------------
if [ "${SKIP_COVER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/coverage_probe.jsonl" ]; }; then
    log "stage 3: coverage matrix on D_probe"
    "$PY" -m library.coverage_runner --stage cover --split probe --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --library "$LIB_PATH"
fi
if [ "${SKIP_ROUTER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/router.json" ]; }; then
    log "stage 3: router + guard + R0"
    CROSSFIT_FLAG=""
    if [ "${CROSSFIT:-1}" = "1" ]; then CROSSFIT_FLAG="--crossfit"; fi
    "$PY" -m library.router_fit --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"} \
        --library "$LIB_PATH" $CROSSFIT_FLAG
fi
if [ "${SKIP_VAL_COVER:-0}" != "1" ] && { [ "${FORCE_COVER:-0}" = "1" ] || [ ! -f "$RUN_DIR/coverage_val.jsonl" ]; }; then
    log "stage 3: coverage matrix on D_val (read-only for fitting)"
    "$PY" -m library.coverage_runner --stage cover --split val --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --library "$LIB_PATH"
fi
"$PY" scripts/checks/lib_validation.py --stage v3 --run-dir "$RUN_DIR" || die "V3 failed"
"$PY" scripts/checks/lib_validation.py --stage v5 --run-dir "$RUN_DIR" || die "V5 failed"

# --- stage Gate A: five groups, then the verdict --------------------------
if [ "${SKIP_ABLATION:-0}" != "1" ] && { [ "${FORCE_ABLATION:-0}" = "1" ] || [ ! -f "$RUN_DIR/ablation.json" ]; }; then
    log "stage 3.5: five-group ablation on D_val"
    ABLATION_LIMIT=""
    if [ "${DRY_RUN}" = "1" ]; then ABLATION_LIMIT="--limit 20"; fi
    "$PY" -m library.coverage_runner --stage ablation --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${ABLATION_LIMIT} --library "$LIB_PATH"
fi

NULL_COVER=""
if [ "${NULL_CONTROL:-0}" = "1" ] && [ "${SKIP_VAL_COVER:-0}" != "1" ]; then
    log "stage 3.2: permutation null on D_val (for H1_vs_null)"
    "$PY" -m library.coverage_runner --stage null-cover --split val --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --library "$LIB_PATH"
    NULL_COVER="--require-null-control"
fi

if [ "${SKIP_GATEA:-0}" != "1" ]; then
    log "Gate A"
    if "$PY" -m library.gate_a --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"} \
        --library "$LIB_PATH" $NULL_COVER; then
        log "Gate A passed: continuing to the training stages"
    else
        log "Gate A FAILED. The library has no information increment on this split."
        if [ "${CASCADE_GATE}" = "1" ]; then
            log "Gate A-cascade (E->D): trying the pre-registered cascade gate"
            if "$PY" -m library.gate_cascade --run-dir "$RUN_DIR" \
                ${PROFILE:+--profile "$PROFILE"}; then
                log "Gate A-cascade passed: continuing to the training stages"
            else
                log "Gate A-cascade FAILED; stopping at lite."
                log "Artifacts: $RUN_DIR/gate_a.md, $RUN_DIR/gate_a_cascade.md"
                exit 0
            fi
        else
            log "Per docs/library.md the phase stops here and moves to the evidence layer."
            log "Set CASCADE_GATE=1 to run the new E->D cascade gate."
            log "Artifacts: $RUN_DIR/gate_a.md"
            exit 0
        fi
    fi
fi

# --- stage 4-9: only reached when Gate A passed ---------------------------
# The reference model for S4 is the current executor. Stage 5 trains pi_0 from the
# base model; later rounds train pi_{r+1} inside library.evolve --stage evaluate.
REFERENCE_MODEL="${REFERENCE_MODEL:-$(profile_get dataset_llm_path)}"
REFERENCE_MODEL="${REFERENCE_MODEL:-LLMs/Qwen3.5-9B}"
SFT_NAME="${SFT_NAME:-aiops2022_ad_ati_lib_${PROFILE_NAME}_r0}"

if [ "${SKIP_SFTDATA:-0}" != "1" ] && { [ "${FORCE_SFTDATA:-0}" = "1" ] || [ ! -f "$RUN_DIR/sft_stats.json" ]; }; then
    log "stage 4: S4 targets (blind first, GT fallback, A-class validation)"
    S4_FLAGS=""
    if [ "${CROSSFIT:-1}" = "1" ] && [ -f "$RUN_DIR/router_fold0.json" ]; then
        S4_FLAGS="--crossfit"
    fi
    "$PY" -m library.build_sft_targets --stage blind --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --model-path "$REFERENCE_MODEL" \
        $S4_FLAGS
    "$PY" -m library.build_sft_targets --stage targets --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT} --model-path "$REFERENCE_MODEL" \
        $S4_FLAGS --fallback-policy "${FALLBACK_POLICY:-gt_rationalize}"
fi
"$PY" scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR" || die "V4 failed"

if [ "${SKIP_SFT:-0}" != "1" ]; then
    log "stage 5: LoRA SFT (MODE=lib, from the base model)"
    if [ ! -f "$RUN_DIR/sft_train_messages_text.jsonl" ]; then
        die "missing $RUN_DIR/sft_train_messages_text.jsonl; stage 4 did not finish"
    fi
    SFT_LIMIT=""
    if [ "${DRY_RUN}" = "1" ]; then SFT_LIMIT="5"; fi
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
    TRAIN_DATA="$RUN_DIR/sft_train.jsonl" \
    TEXT_DATA="$RUN_DIR/sft_train_messages_text.jsonl" \
    MODE=lib SFT_NAME="$SFT_NAME" \
    NUM_TRAIN_EPOCHS="$(profile_get sft.epochs)" \
    PER_DEVICE_BS="$(profile_get sft.per_device_bs)" \
    GRAD_ACCUM="$(profile_get sft.grad_accum)" \
    MAX_LENGTH="$(profile_get sft.max_length)" \
    NPROC_PER_NODE="$("$PY" -c 'import sys; from library.profile import load_profile; print(load_profile(sys.argv[1] or None).gpu_count or 1)' "${PROFILE:-}")" \
    MAX_STEPS="$SFT_LIMIT" \
    SAVE_STEPS="${SAVE_STEPS:-$([ "${DRY_RUN}" = "1" ] && echo 5 || echo 125)}" \
    bash -lc "source '${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}' && conda activate '${SWIFT_ENV:-/root/autodl-tmp/conda/swift}' && cd '$REPO_ROOT' && bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh pos1_neg6 '$SFT_NAME'"
    SFT_CHECKPOINT="${SFT_CHECKPOINT:-$(ls -d checkpoints/Qwen3.5-9B-swift/"$SFT_NAME"/checkpoint-* 2>/dev/null | grep -v -- '-merged$' | sort -V | tail -1)}"
    [ -n "$SFT_CHECKPOINT" ] || die "no checkpoint under checkpoints/Qwen3.5-9B-swift/$SFT_NAME"
    MERGED_DIR="${SFT_CHECKPOINT}-merged"
    if [ ! -d "$MERGED_DIR" ]; then
        log "stage 5: merge $SFT_CHECKPOINT"
        bash -lc "source '${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}' && conda activate '${SWIFT_ENV:-/root/autodl-tmp/conda/swift}' && cd '$REPO_ROOT' && swift export --use-hf true --adapters '$SFT_CHECKPOINT' --merge_lora true"
    fi
    [ -d "$MERGED_DIR" ] || die "merge produced no $MERGED_DIR"
    "$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; d.update({"final_checkpoint":sys.argv[2],"sft_name":sys.argv[3]}); p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")' \
        "$RUN_DIR/run_meta.json" "$MERGED_DIR" "$SFT_NAME"
    "$PY" scripts/checks/lib_validation.py --stage v5 --run-dir "$RUN_DIR" || die "V5 review failed"
else
    log "stage 5: skipped"
    MERGED_DIR="$("$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; print(d.get("final_checkpoint") or "")' "$RUN_DIR/run_meta.json")"
fi

if [ "${SKIP_EVALDATA:-0}" != "1" ] && { [ "${FORCE_EVALDATA:-0}" = "1" ] || [ ! -d "$RUN_DIR/eval_data" ]; }; then
    log "stage 5.5: library-shaped eval sets"
    "$PY" -m library.eval_final --build-only --split val --mode both --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} ${DRY_LIMIT}
fi

if [ "${SKIP_VAL_EVAL:-0}" != "1" ]; then
    log "stage 6: D_val evaluation (forced + self)"
    # class_prob is recorded on every D_val row so stage 6.5 can apply the D_probe
    # threshold without a second inference pass. It does not change the argmax metrics.
    "$PY" -m library.eval_final --split val --mode both --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} --model "$MERGED_DIR" --class-prob \
        ${EVAL_SEEDS_ARG} ${DRY_LIMIT}
else
    log "stage 6: skipped"
fi

# --- stage 6.1/6.5: T1 calibrated decision, T2 prompt ablation -------------
# T1 reads P(class A|A or B) from the evaluator and picks tau on D_probe with a
# precision floor; D_val only receives the frozen threshold.
if [ "${SKIP_PROBE_EVAL:-0}" != "1" ] && [ "${SKIP_VAL_EVAL:-0}" != "1" ]; then
    log "stage 6.1: D_probe evaluation with class probability"
    "$PY" -m library.eval_final --split probe --mode self --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} --model "$MERGED_DIR" --class-prob ${DRY_LIMIT}
    if [ "${SKIP_CALIB:-0}" != "1" ]; then
        log "stage 6.5: T1 threshold calibration on D_probe"
        "$PY" -m library.calibrate --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"} \
            --probe "$RUN_DIR/preds_probe_self.jsonl" \
            --target "val_self:$RUN_DIR/preds_val_self.jsonl" \
            --target "val_forced:$RUN_DIR/preds_val_forced.jsonl"
    fi
fi

if [ "${T1_STAGE1:-0}" = "1" ] && [ -f "$RUN_DIR/preds_probe_self.jsonl" ]; then
    log "stage 6.6: T1 stage-1 evidence classifier"
    "$PY" -m library.stage1 --stage fit --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    "$PY" -m library.stage1 --stage apply --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"} \
        --target "val_self:$RUN_DIR/preds_val_self.jsonl" \
        --target "val_forced:$RUN_DIR/preds_val_forced.jsonl"
fi

if [ "${PROMPT_ABLATION:-0}" = "1" ]; then
    log "stage 6.2: T2 library-block ablation on D_val"
    for T2_VARIANT in system top2 top4; do
        "$PY" -m library.eval_final --split val --mode both --run-dir "$RUN_DIR" \
            ${PROFILE:+--profile "$PROFILE"} --model "$MERGED_DIR" \
            --prompt-variant "$T2_VARIANT" --class-prob ${DRY_LIMIT}
    done
    "$PY" -m library.eval_variants --stage summarize --split val --run-dir "$RUN_DIR"
fi

if [ "${TWO_CALL:-0}" = "1" ]; then
    log "stage 6.3: T2 select-then-solve (two calls)"
    "$PY" -m library.eval_variants --stage two-call --split val --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} --model "$MERGED_DIR" --class-prob ${DRY_LIMIT}
    "$PY" -m library.eval_variants --stage summarize --split val --run-dir "$RUN_DIR"
fi

# --- stage 5b: same-budget baseline and the I8 digest control ---------------
# Both variants train the same 1440 self_disc targets with the same budget; the digest
# variant only inserts the digest block at the deployed position. Gate B's library
# claim is measured against the digest variant, so the two share one code path.
run_baseline_variant() {
    local root="$1" sft_name="$2" with_digest="$3" label="$4"
    local data_flag="" merged ckpt limit
    if [ "$with_digest" = "1" ]; then
        data_flag="--with-digest"
    fi
    log "stage 5b: $label data"
    "$PY" -m library.baseline_1440 --stage data --run-dir "$RUN_DIR" ${data_flag} \
        ${PROFILE:+--profile "$PROFILE"}
    merged="$(ls -d checkpoints/Qwen3.5-9B-swift/"$sft_name"/*-merged 2>/dev/null | sort -V | tail -1 || true)"
    if [ -z "$merged" ] || [ ! -d "$merged" ]; then
        log "stage 5b: $label SFT $sft_name"
        limit=""
        if [ "${DRY_RUN}" = "1" ]; then limit="5"; fi
        CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
        TRAIN_DATA="$root/train_1440.jsonl" \
        TEXT_DATA="$root/train_1440_messages_text.jsonl" \
        MODE=self_disc SFT_NAME="$sft_name" \
        NUM_TRAIN_EPOCHS="$(profile_get sft.epochs)" \
        PER_DEVICE_BS="$(profile_get sft.per_device_bs)" \
        GRAD_ACCUM="$(profile_get sft.grad_accum)" \
        MAX_LENGTH="$(profile_get sft.max_length)" \
        NPROC_PER_NODE="$("$PY" -c 'import sys; from library.profile import load_profile; print(load_profile(sys.argv[1] or None).gpu_count or 1)' "${PROFILE:-}")" \
        MAX_STEPS="$limit" \
        bash -lc "source '${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}' && conda activate '${SWIFT_ENV:-/root/autodl-tmp/conda/swift}' && cd '$REPO_ROOT' && bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh pos1_neg6 '$sft_name'"
        ckpt="$(ls -d checkpoints/Qwen3.5-9B-swift/"$sft_name"/checkpoint-* 2>/dev/null | grep -v -- '-merged$' | sort -V | tail -1 || true)"
        [ -n "$ckpt" ] || die "no $label checkpoint under checkpoints/Qwen3.5-9B-swift/$sft_name"
        merged="${ckpt}-merged"
        if [ ! -d "$merged" ]; then
            bash -lc "source '${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}' && conda activate '${SWIFT_ENV:-/root/autodl-tmp/conda/swift}' && cd '$REPO_ROOT' && swift export --use-hf true --adapters '$ckpt' --merge_lora true"
        fi
    fi
    [ -d "$merged" ] || die "$label merge produced no $merged"
    log "stage 5b: $label D_val"
    "$PY" -m library.baseline_1440 --stage eval --split val --run-dir "$RUN_DIR" \
        --model "$merged" --exp "$(basename "$root")_val_${PROFILE_NAME}" \
        ${PROFILE:+--profile "$PROFILE"}
    log "stage 5b: $label test (frozen comparison)"
    "$PY" -m library.baseline_1440 --stage eval --split test --run-dir "$RUN_DIR" \
        --model "$merged" --exp "$(basename "$root")_test_${PROFILE_NAME}" \
        ${PROFILE:+--profile "$PROFILE"}
}

if [ "${SKIP_BASELINE:-0}" != "1" ]; then
    BASELINE_SFT_NAME="${BASELINE_SFT_NAME:-aiops2022_ad_ati_self_disc_1440_${PROFILE_NAME}}"
    run_baseline_variant "$RUN_DIR/baseline_1440" "$BASELINE_SFT_NAME" "0" "baseline_1440"
    # I8: same data and budget, digest block added. This is the row Gate B must beat
    # before any part of the gap can be attributed to the library.
    if [ "${SKIP_BASELINE_DIGEST:-0}" != "1" ]; then
        BASELINE_DIGEST_SFT_NAME="${BASELINE_DIGEST_SFT_NAME:-aiops2022_ad_ati_self_disc_1440_digest_${PROFILE_NAME}}"
        run_baseline_variant "$RUN_DIR/baseline_1440_digest" "$BASELINE_DIGEST_SFT_NAME" "1" "baseline_1440+digest"
    fi
else
    log "stage 5b: skipped"
fi

if [ "${SKIP_OUTER:-0}" != "1" ]; then
    log "stage 7: outer loop C"
    ROUNDS="${ROUNDS:-$(profile_get outer.max_rounds)}"
    for ((ROUND=1; ROUND<=ROUNDS; ROUND++)); do
        STATE_STOPPED="$("$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; print("1" if d.get("stopped") else "0")' "$RUN_DIR/rounds/state.json")"
        if [ "$STATE_STOPPED" = "1" ]; then
            log "stage 7: state is stopped; not starting another round"
            break
        fi
        DONE_ROUNDS="$("$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; print(int(d.get("round_index") or 0))' "$RUN_DIR/rounds/state.json")"
        if [ "$DONE_ROUNDS" -ge "$ROUND" ]; then
            log "stage 7: round ${ROUND} already decided; resuming"
            continue
        fi
        log "stage 7: round ${ROUND}/${ROUNDS}"
        "$PY" -m library.build_sft_targets --stage rollouts --run-dir "$RUN_DIR" \
            ${PROFILE:+--profile "$PROFILE"} --model-path "$MERGED_DIR" ${DRY_LIMIT}
        "$PY" -m library.evolve --stage audit --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
        "$PY" -m library.evolve --stage propose --run-dir "$RUN_DIR" \
            ${PROFILE:+--profile "$PROFILE"} \
            --rollouts "$RUN_DIR/rollouts.jsonl" --allow-merge-llm \
            --max-candidates "${EVOLVE_MAX_CANDIDATES:-1}"
        "$PY" -m library.evolve --stage evaluate --run-dir "$RUN_DIR" \
            ${PROFILE:+--profile "$PROFILE"} \
            --model-path "$MERGED_DIR" --exp-prefix "lib_${PROFILE_NAME}_r${ROUND}" ${DRY_LIMIT}
        "$PY" -m library.evolve --stage select --run-dir "$RUN_DIR" \
            ${PROFILE:+--profile "$PROFILE"} \
            --baseline-preds "$RUN_DIR/preds_val_self.jsonl"
        MERGED_DIR="$("$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; print(d.get("current_checkpoint") or sys.argv[2])' "$RUN_DIR/rounds/state.json" "$MERGED_DIR")"
        STOPPED="$("$PY" -c 'import json,sys,pathlib; p=pathlib.Path(sys.argv[1]); d=json.loads(p.read_text()) if p.exists() else {}; print("1" if d.get("stopped") else "0")' "$RUN_DIR/rounds/state.json")"
        if [ "$STOPPED" = "1" ]; then
            log "stage 7: stop condition reached; see $RUN_DIR/rounds/state.json"
            break
        fi
    done
    "$PY" scripts/checks/lib_validation.py --stage v6 --run-dir "$RUN_DIR" || die "V6 failed"
else
    log "stage 7: skipped"
fi

if [ "${SKIP_REPORT:-0}" != "1" ]; then
    log "stage 8: report and Gate B"
    "$PY" -m library.report --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    "$PY" scripts/checks/lib_validation.py --stage v6 --run-dir "$RUN_DIR" || die "V6 failed"
else
    log "stage 8: skipped"
fi

if [ "${FINAL_TEST:-0}" = "1" ]; then
    log "stage 9: final test-set evaluation (runs once per phase)"
    TEST_CLASS_PROB=""
    if [ -f "$RUN_DIR/calibration.json" ]; then
        TEST_CLASS_PROB="--class-prob"
    fi
    "$PY" -m library.eval_final --split test --mode self --run-dir "$RUN_DIR" \
        ${PROFILE:+--profile "$PROFILE"} --model "$MERGED_DIR" ${DRY_LIMIT} ${TEST_CLASS_PROB}
    if [ -f "$RUN_DIR/calibration.json" ] && [ "${SKIP_CALIB:-0}" != "1" ]; then
        log "stage 9.1: apply the frozen T1 threshold to the test predictions"
        T1_TAU="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selection"]["tau"])' \
            "$RUN_DIR/calibration.json")"
        "$PY" -m library.calibrate --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"} --append --tau "$T1_TAU" \
            --probe "$RUN_DIR/preds_probe_self.jsonl" \
            --target "test_self:$RUN_DIR/preds_test_self.jsonl"
    fi
    if [ "${SKIP_REPORT:-0}" != "1" ]; then
        log "stage 9: final report after the single test evaluation"
        "$PY" -m library.report --run-dir "$RUN_DIR" ${PROFILE:+--profile "$PROFILE"}
    fi
else
    log "stage 9: skipped (set FINAL_TEST=1 to run the single test evaluation)"
fi

log "done"
