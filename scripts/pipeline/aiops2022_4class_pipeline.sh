#!/usr/bin/env bash
# =============================================================================
# aiops2022 / 4-class self-discovery pipeline (POD_FAILURE removed)
#
#   bash scripts/pipeline/aiops2022_4class_pipeline.sh
#   SFT_NAME=myexp bash scripts/pipeline/aiops2022_4class_pipeline.sh
#   FORCE_DROP=1 DROP_DRY_RUN=1 bash scripts/pipeline/aiops2022_4class_pipeline.sh
#
# Why this exists
# ---------------
# POD_FAILURE ("Kubernetes Container Process Termination") is not learnable or
# measurable on the shipped 2022 split:
#   * 167/200 training windows carry a service-level label and no metric row names
#     that service - up to 15 sibling replicas are shown, so the failed pod cannot be
#     attributed to any series;
#   * of the 33 windows whose own pod does have a series, only 16 move, and all 16
#     move UP while a termination must show activity collapsing;
#   * those 16 come from a single injection on 2022-05-01;
#   * no log line in the dataset carries a lifecycle signal (0/200 + 0/28).
# Measured by scripts/data/dryrun_pod_failure_evidence.py; see docs/analysis/.
#
# This pipeline keeps the shipped sampled evidence (stage 1 and the stage-2 sampler
# already ran elsewhere and the full evidence pool is no longer available), drops the
# POD_FAILURE rows from it, then rebuilds the SFT data, trains, and evaluates.
#
# Stage switches (1 = skip)
#   SKIP_DROP(default 0) SKIP_BUILD SKIP_SFT SKIP_EVAL SKIP_BASELINE(default 0)
# FORCE_DROP=1 re-runs the row filter even if it already looks applied.
# =============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

# A repo zipped or checked out on Windows carries CRLF, and bash then reads
# `set -euo pipefail\r` as an option named `pipefail\r`:
#   `set: pipefail: invalid option name`
# Repair the .sh files we are about to call before doing anything else. Note that
# `grep $'\r'` cannot be used to detect this: Git Bash's grep strips the CR before
# matching, so it reports nothing on a CRLF file. `tr -d '\n'` keeps the byte.
if command -v tr >/dev/null 2>&1; then
    crlf_scripts=()
    while IFS= read -r candidate; do
        # Count CR bytes directly. Do NOT use `grep -c`: it exits 1 when the count
        # is zero, and `set -e` then kills the whole pipeline after the CRLF fixup
        # block, before a single log line is written ("ran but no response").
        cr_count=$(tr -cd '\r' < "$candidate" 2>/dev/null | wc -c)
        cr_count=${cr_count//[!0-9]/}
        cr_count=${cr_count:-0}
        if [ "$cr_count" -gt 0 ]; then
            crlf_scripts+=( "$candidate" )
        fi
    done < <(find scripts -name '*.sh' -type f 2>/dev/null)
    if [ "${#crlf_scripts[@]}" -gt 0 ]; then
        echo "[4class] stripping CRLF from ${#crlf_scripts[@]} script(s)"
        for crlf_file in "${crlf_scripts[@]}"; do
            sed -i 's/\r$//' "$crlf_file"
            echo "[4class]   fixed $crlf_file"
        done
    fi
fi

MODE="self_disc"
export MODE
GPU_IDS="${GPU_IDS:-0,1}"
TEST_POSITIVE="${TEST_POSITIVE:-1}"
TEST_NEGATIVE="${TEST_NEGATIVE:-6}"
VARIANT="pos${TEST_POSITIVE}_neg${TEST_NEGATIVE}"

# Distinct names per class set so the 5-class artifacts are never overwritten.
SFT_NAME="${SFT_NAME:-aiops2022_ad_ati_self_disc_4class}"
SFT_CHECKPOINT="${SFT_CHECKPOINT:-checkpoint-375}"
EXP_TAG="${EXP_TAG:-aiops2022_self_disc_4class}"

RAT_MODE="free"

# Stage 3/4 CoT representative-path selection (IMP-001, docs/improvements.md).
# "legacy" reproduces the single-best-cluster selection from before IMP-001.
export CLUSTER_SELECTION_MODE="${CLUSTER_SELECTION_MODE:-multi}"
export CLUSTER_TOTAL_PATHS="${CLUSTER_TOTAL_PATHS:-20}"
export CLUSTER_QUOTA_BETA="${CLUSTER_QUOTA_BETA:-2.0}"

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
MINDLOG_ENV="${MINDLOG_ENV:-/root/autodl-tmp/conda/mindlog}"
SWIFT_ENV="${SWIFT_ENV:-/root/autodl-tmp/conda/swift}"

CTX_DIR="dataset/data/context_evidence/aiops2022_sampled/${VARIANT}"
TRAIN_CTX="${CTX_DIR}/aiops2022_trace_evidence_sample_2000_train.jsonl"
TEST_CTX="${CTX_DIR}/aiops2022_trace_evidence_sample_1000_test.jsonl"

DATA_DIR="dataset/data/aiops_align/aiops2022/${VARIANT}"
# The builder names its output after the ACTUAL row count, so after dropping POD_FAILURE
# the files are ..._1800_no_train.jsonl and ..._972_no_test.jsonl, not 2000/1000.
# scripts/data/pick_dataset_file.py chooses the newest file whose labels are all 4-class, so a
# stale 5-class dataset sitting in the same directory is skipped instead of trained on.
ALLOWED_TYPES="CPU,MEMORY,NETWORK,DISK"
pick_file() {
    # $1 = glob, $2 = label for messages
    local picked
    picked=$(python scripts/data/pick_dataset_file.py --glob "$1" --types "$ALLOWED_TYPES" --quiet 2>/dev/null) || {
        echo "[4class] ERROR: no 4-class $2 under $DATA_DIR" >&2
        python scripts/data/pick_dataset_file.py --glob "$1" --types "$ALLOWED_TYPES" --quiet >/dev/null 2>&1
        shopt -s nullglob; local all=( $1 ); shopt -u nullglob
        if [ "${#all[@]}" -gt 0 ]; then
            echo "[4class]        candidates present but none is 4-class:" >&2
            printf '[4class]          %s\n' "${all[@]}" >&2
        fi
        return 1
    }
    printf '%s' "$picked"
}

TRAIN_DATA="${TRAIN_DATA_OVERRIDE:-}"
TEST_DATA="${TEST_DATA_OVERRIDE:-}"
if [ -z "$TRAIN_DATA" ]; then
    TRAIN_DATA=$(pick_file "$DATA_DIR"/aiops2022_"${MODE}"_llm_*_no_train.jsonl "training set") || exit 1
fi
if [ -z "$TEST_DATA" ]; then
    TEST_DATA=$(pick_file "$DATA_DIR"/aiops2022_"${MODE}"_llm_*_no_test.jsonl "test set") || exit 1
fi
TEXT_DATA="${TRAIN_DATA%.jsonl}_messages_text.jsonl"

CKPT_ROOT="checkpoints/Qwen3.5-9B-swift/${SFT_NAME}"
MERGED_DIR="${CKPT_ROOT}/${SFT_CHECKPOINT}-merged"

# 1800 training rows at global batch 16 is ~339 optimizer steps, not 375. If the
# requested checkpoint does not exist, use the newest one that does. This keeps the
# 4-class pipeline working with its row count instead of failing after an 11h SFT.
resolve_checkpoint() {
    if [ -d "${CKPT_ROOT}/${SFT_CHECKPOINT}" ]; then
        MERGED_DIR="${CKPT_ROOT}/${SFT_CHECKPOINT}-merged"
        return 0
    fi
    local latest
    latest=$(find "$CKPT_ROOT" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' 2>/dev/null \
        | sort -t- -k2,2n | tail -n 1)
    if [ -n "$latest" ]; then
        echo "[4class] SFT checkpoint ${SFT_CHECKPOINT} not found; using ${latest}" >&2
        SFT_CHECKPOINT="$latest"
        MERGED_DIR="${CKPT_ROOT}/${SFT_CHECKPOINT}-merged"
        return 0
    fi
    return 1
}

SKIP_DROP="${SKIP_DROP:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_BASELINE="${SKIP_BASELINE:-0}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
FORCE_DROP="${FORCE_DROP:-0}"
FORCE_BUILD="${FORCE_BUILD:-0}"
DROP_DRY_RUN="${DROP_DRY_RUN:-0}"

mkdir -p logs checkpoints results docs/analysis
LOG_FILE="logs/aiops2022_4class_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[4class] repo=$REPO_ROOT log=$LOG_FILE gpus=$GPU_IDS"
echo "[4class] ctx_dir=$CTX_DIR"
echo "[4class] train_data=$TRAIN_DATA"
echo "[4class] test_data=$TEST_DATA"
echo "[4class] force_build=$FORCE_BUILD"
echo "[4class] sft_name=$SFT_NAME exp_tag=$EXP_TAG"

# --------------------------------------------------------------- preflight ---
echo "== [0/7] preflight =="
for f in "$TRAIN_CTX" "$TEST_CTX"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: missing sampled evidence $f" >&2
        echo "       stage 1/2 artifacts are required; this pipeline cannot regenerate them." >&2
        exit 1
    fi
done

# Verify the code-level class set is 4 before spending GPU time.
python - <<'PY'
import sys, warnings
warnings.simplefilter("ignore")
import helper.aiops2022_io as io
import helper.aiops2022_sampling as sampling
from helper import prompt
import preprocessing.aiops2022_extract_context_evidence as pre
import models.build_ad_llm_self_discovery_dataset as builder

problems = []
if "POD_FAILURE" in io.AIOPS2022_ANOMALY_TYPES:
    problems.append("helper/aiops2022_io.py still lists POD_FAILURE")
if "POD_FAILURE" in sampling.AIOPS2022_ANOMALY_TYPES:
    problems.append("helper/aiops2022_sampling.py still lists POD_FAILURE")
if len(prompt.AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS) != 4:
    problems.append("AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS is not 4 classes")
if pre.SAMPLE_CONSISTENCY_OVERSAMPLE_FACTORS:
    problems.append("POD_FAILURE oversample override is still set")
# The March subset must keep 5 classes; it shares prompt.py.
import helper.aiops202203_io as io203
if "POD_FAILURE" not in io203.AIOPS202203_ANOMALY_TYPES:
    problems.append("aiops202203 lost POD_FAILURE (shared-module regression)")

# The builder must expose every module-level knob run_pipeline() reads. A missing one
# only fails 5 stages later, after the GPU has already been busy for hours.
for name in (
    "DISCOVERY_COT_MAX_WORDS",
    "DISCOVERY_ON_FAIL",
    "DISCOVERY_MAX_FAILED_RATIO",
    "MAX_GENERATION_ATTEMPTS",
    "DISCOVERY_MAX_NEW_TOKENS",
    "FINAL_RATIONALE_MAX_NEW_TOKENS",
    "PATTERN_MINING_MAX_NEW_TOKENS",
    "DISCOVERY_GENERATION_BATCH_SIZE",
    "RATIONALE_CANDIDATE_COUNT",
):
    if not hasattr(builder, name):
        problems.append(f"models/build_ad_llm_self_discovery_dataset.py lacks {name}")

builder.configure_dataset("aiops2022")
if builder.ALLOWED_ANOMALY_TYPES != ("CPU", "MEMORY", "NETWORK", "DISK"):
    problems.append(
        f"builder saw {builder.ALLOWED_ANOMALY_TYPES}, expected 4 classes"
    )

print("  2022 class set      :", io.AIOPS2022_ANOMALY_TYPES)
print("  202203 class set    :", io203.AIOPS202203_ANOMALY_TYPES)
print("  discovery knobs     :",
      f"cot_max_words={getattr(builder, 'DISCOVERY_COT_MAX_WORDS', '?')}",
      f"on_fail={getattr(builder, 'DISCOVERY_ON_FAIL', '?')}",
      f"attempts={getattr(builder, 'MAX_GENERATION_ATTEMPTS', '?')}")
if problems:
    print("  FAILED:", file=sys.stderr)
    for problem in problems:
        print("   -", problem, file=sys.stderr)
    sys.exit(1)
print("  class-set check: OK")
PY

if [ -f scripts/checks/check_env.py ]; then
    python scripts/checks/check_env.py || {
        echo "environment check failed; run: bash scripts/setup/install_deps.sh" >&2
        exit 1
    }
fi

# ------------------------------------------------------- 1. drop POD_FAILURE ---
if [ "$SKIP_DROP" = "0" ]; then
    echo "== [1/7] drop POD_FAILURE rows from the sampled split =="
    # Idempotent: a second run drops nothing. Peek at the counts first.
    python - "$TRAIN_CTX" "$TEST_CTX" <<'PY'
import json, sys
for path in sys.argv[1:]:
    total = positives = pod = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            total += 1
            label = record.get("label") or {}
            if label.get("has_anomaly"):
                positives += 1
                if str(label.get("anomaly_type") or "").upper() == "POD_FAILURE":
                    pod += 1
    print(f"  {path.split('/')[-1]}: {total} windows, {positives} positive, {pod} POD_FAILURE")
PY

    DROP_ARGS=(--train "$TRAIN_CTX" --test "$TEST_CTX"
               --expect-train-pos 800 --expect-test-pos 115
               --report "docs/analysis/drop_pod_failure_${VARIANT}.md")
    if [ "$DROP_DRY_RUN" = "1" ]; then
        DROP_ARGS+=(--dry-run)
    fi
    if [ "$FORCE_DROP" = "1" ]; then
        python scripts/data/drop_pod_failure.py "${DROP_ARGS[@]}"
    else
        # Skip when already applied: 2000 -> 1800 train, 1000 -> 972 test.
        TRAIN_ROWS=$(wc -l < "$TRAIN_CTX")
        TEST_ROWS=$(wc -l < "$TEST_CTX")
        if [ "$TRAIN_ROWS" = "1800" ] && [ "$TEST_ROWS" = "972" ]; then
            echo "  already applied (1800/972 rows), skipping (FORCE_DROP=1 to rerun)"
        else
            python scripts/data/drop_pod_failure.py "${DROP_ARGS[@]}"
        fi
    fi

    # Hard gate: the set must contain exactly the 4 expected types.
    python - "$TRAIN_CTX" "$TEST_CTX" <<'PY'
import json, sys
from collections import Counter
allowed = {"CPU", "MEMORY", "NETWORK", "DISK"}
ok = True
for path in sys.argv[1:]:
    counts, total, positives = Counter(), 0, 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            total += 1
            label = record.get("label") or {}
            if label.get("has_anomaly"):
                positives += 1
                counts[str(label.get("anomaly_type"))] += 1
    extra = set(counts) - allowed
    print(f"  {path.split('/')[-1]}: {total} windows, {positives} positive, {dict(sorted(counts.items()))}")
    if extra or not counts:
        print(f"  FAILED: unexpected types {sorted(extra)}", file=sys.stderr)
        ok = False
if not ok:
    sys.exit(1)
PY
else
    echo "== [1/7] skipped =="
fi

# ------------------------------------------------- 2. distribution report ---
echo "== [2/7] distribution + evidence reports (CPU, no GPU) =="
python scripts/data/analyze_dataset_distribution.py \
    --train "$TRAIN_CTX" --test "$TEST_CTX" \
    --out "docs/analysis/distribution_4class_${VARIANT}.md"
python scripts/data/dryrun_pod_failure_evidence.py \
    --glob "$CTX_DIR/aiops2022_trace_evidence_sample_*.jsonl" \
    --out "docs/analysis/dryrun_4class_${VARIANT}.md" || true
echo "  reports under docs/analysis/"

# ------------------------------------------------------ 3. data synthesis ---
if [ "$SKIP_BUILD" = "0" ]; then
    if [ "$FORCE_BUILD" = "1" ]; then
        echo "== [3/7] data synthesis mode=$MODE (forcing rebuild) =="
        rm -f "$TRAIN_DATA" "$TEST_DATA" "$TEXT_DATA"
        rm -f "${DATA_DIR}"/*cluster_selection.json "${DATA_DIR}"/*optimized_pattern.json || true
    fi
    export CUDA_VISIBLE_DEVICES="$GPU_IDS"
    python -m models.build_ad_llm_self_discovery_dataset --dataset aiops2022 \
        --test-positive "$TEST_POSITIVE" --test-negative "$TEST_NEGATIVE" \
        --cluster-selection-mode "$CLUSTER_SELECTION_MODE" \
        --cluster-total-paths "$CLUSTER_TOTAL_PATHS" \
        --cluster-quota-beta "$CLUSTER_QUOTA_BETA"
else
    echo "== [3/7] skipped =="
fi

# ------------------------------------------------ 4. rationalization (CPU) ---
if [ -f "$TEXT_DATA" ]; then
    echo "== [4/7] rationalization: exists, skipped =="
else
    echo "== [4/7] rationalization (prompt-mode=$RAT_MODE) =="
    python -m models.rationalization_assemble --prompt-mode "$RAT_MODE" \
        --input "$TRAIN_DATA" \
        --messages-output "${TRAIN_DATA%.jsonl}_messages.jsonl" \
        --text-output "$TEXT_DATA"
fi

# ---------------------------------------- 5. baseline on the 4-class subset ---
if [ "$SKIP_BASELINE" = "0" ]; then
    echo "== [5/7] zero-shot baseline on the 4-class test set =="
    for model in LLMs/Qwen3.5-9B; do
        if [ -d "$model" ]; then
            CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m evaluation.evaluate_qwen_models \
                --dataset "$TEST_DATA" --model "$model" \
                --thinking-mode on --exp "base-Qwen3.5-9B_${EXP_TAG}"
        fi
    done
else
    echo "== [5/7] skipped =="
fi

# ------------------------------------------------------------- 6. LoRA SFT ---
if [ "$SKIP_SFT" = "0" ]; then
    echo "== [6/7] LoRA SFT (swift env: $SWIFT_ENV) =="
    if [ ! -f "$TEXT_DATA" ]; then
        echo "ERROR: $TEXT_DATA missing, stage 3/4 must run first" >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$GPU_IDS" bash -lc \
        "source '$CONDA_SH' && conda activate '$SWIFT_ENV' && cd '$REPO_ROOT' && \
         bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh '$VARIANT' '$SFT_NAME'"

    resolve_checkpoint || {
        echo "ERROR: no checkpoint-* under $CKPT_ROOT after SFT" >&2
        exit 1
    }

    if [ ! -d "$MERGED_DIR" ]; then
        CUDA_VISIBLE_DEVICES="$GPU_IDS" bash -lc \
            "source '$CONDA_SH' && conda activate '$SWIFT_ENV' && cd '$REPO_ROOT' && \
             swift export --use_hf true \
               --adapters 'checkpoints/Qwen3.5-9B-swift/${SFT_NAME}/${SFT_CHECKPOINT}' \
               --merge_lora true"
    fi
else
    echo "== [6/7] skipped =="
fi

# ------------------------------------------------------------ 7. evaluation ---
if [ "$SKIP_EVAL" = "0" ]; then
    echo "== [7/7] evaluate merged 4-class checkpoint =="
    resolve_checkpoint || true
    if [ ! -d "$MERGED_DIR" ]; then
        echo "ERROR: $MERGED_DIR not found" >&2
        exit 1
    fi
    CUDA_VISIBLE_DEVICES="$GPU_IDS" python -m evaluation.evaluate_qwen_models \
        --dataset "$TEST_DATA" --model "$MERGED_DIR" \
        --thinking-mode on \
        --exp "merged-Qwen3.5-9B-swift-${SFT_NAME}-${SFT_CHECKPOINT}_${EXP_TAG}"

    echo "== diagnosis =="
    python scripts/analysis/diagnose_self_disc_eval.py \
        --run "results/zero-shot/merged-Qwen3.5-9B-swift-${SFT_NAME}-${SFT_CHECKPOINT}_${EXP_TAG}" \
        --out "docs/analysis/eval_${EXP_TAG}" || true
else
    echo "== [7/7] skipped =="
fi

echo "== done; log: $LOG_FILE =="
echo "== reports: docs/analysis/distribution_4class_${VARIANT}.md"
echo "            docs/analysis/eval_${EXP_TAG}/summary.md"
