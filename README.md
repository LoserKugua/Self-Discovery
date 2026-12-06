**Read only the [Self-Discovery](#self-discovery) section.**

# MindLog v1.0

MindLog is an LLM-based AIOps project for anomaly detection and anomaly type identification from metrics, logs, and traces.

It supports Nezha and AIOps Challenge 2021, 2022, 2022-03, and 2025 datasets. The project includes data preparation, supervised fine-tuning (SFT), GRPO/PPO, LoRA merging, and evaluation.

The datasets are available on [Google Drive](https://drive.google.com/drive/folders/1yEe1TiwuTZRm0g8UE4GdRfR8hCWzVnJy?usp=drive_link) and should be placed in the repository root.

## Setup

Reference dependency versions are listed in [`requirements.txt`](requirements.txt).

### MindLog_1

```bash
conda activate MindLog_1
MAX_JOBS=8 pip install flash-attn --no-build-isolation
pip install "cut-cross-entropy[transformers] @ git+https://github.com/axolotl-ai-cloud/ml-cross-entropy.git"
```

### swift

```bash
conda activate swift
pip install ms-swift -U
```

## Structure

```text
preprocessing/      Dataset context and evidence extraction
models/             Dataset construction, rationalization, and reward models
config/             Dataset and model configurations
evaluation/         Model evaluation scripts
scripts/lora/       SFT scripts
scripts/ppo/        GRPO and PPO scripts
scripts/pipeline/   Main experiment pipelines
checkpoints/        Training checkpoints and merged models
results/            Evaluation results
```

## Pipelines

Main training pipelines are located in:

```text
/home/hehui/projects/MindLog/scripts/pipeline
```

Available pipelines include:

```text
scripts/pipeline/aiops2021_pipeline.sh
scripts/pipeline/aiops202203_pipeline.sh
scripts/pipeline/aiops2022_pipeline.sh
scripts/pipeline/aiops2025_pipeline.sh
scripts/pipeline/nezha_pipeline.sh
```

Run a pipeline from the repository root:

```bash
cd /home/hehui/projects/MindLog
bash scripts/pipeline/aiops2021_pipeline.sh
```

Some stages may be commented out. Check GPU IDs, paths, environments, and checkpoint names before running.

## Supervised Fine-Tuning

MindLog supports both Axolotl and MS-SWIFT for LoRA SFT. Currently, training and evaluation are primarily conducted using the MS-SWIFT framework.

### Axolotl

```bash
rm -rf -- /home/hehui/projects/MindLog/last_run_prepared
bash /home/hehui/projects/MindLog/scripts/lora/Qwen3.5-9B-aiops21.sh
```

### MS-SWIFT

```bash
source /home/hehui/anaconda3/etc/profile.d/conda.sh
conda activate swift

CUDA_VISIBLE_DEVICES=0,1 bash /home/hehui/projects/MindLog/scripts/lora/Qwen3.5-9B-swift-aiops21.sh
```

## Evaluation

### Axolotl

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate_qwen_models --dataset dataset/data/aiops_align/aiops2021/aiops2021_full_llm_Qwen3.5-9B_1000_no_test_pos1_neg6.jsonl --model LLMs/Qwen3.5-9B-merged-sft-"$MERGED_NAME" --thinking-mode on
```
### MS-SWIFT

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate_qwen_models --dataset dataset/data/aiops_align/aiops2021/aiops2021_full_llm_Qwen3.5-9B_1000_no_test_pos1_neg6.jsonl --model checkpoints/Qwen3.5-9B-swift/"$SFT_NAME"/"${SFT_CHECKPOINT}-merged" --thinking-mode on --exp merged-Qwen3.5-9B-swift-"$SFT_NAME"-"${SFT_CHECKPOINT}"_aiops2021_full_1000_no_test_pos1_neg6
```

Evaluation results are saved under:

```text
results/zero-shot/<experiment>/
```

## Notes

- Run commands from the repository root.
- Check GPU IDs, paths, environments, and checkpoint names before running.
- Keep `--thinking-mode` consistent with the SFT target format.



# MindLog v2.0

MindLog v2.0 adds structured skill learning and retrieval to the anomaly detection and anomaly type identification workflow.

## Pipelines

The standard workflows are in [`scripts/pipeline/`](scripts/pipeline/). The latest method is [`aiops2022_skill_learn_pipeline.sh`](scripts/pipeline/aiops2022_skill_learn_pipeline.sh). It builds a skill library, creates SFT and test data, trains a LoRA model, merges the selected checkpoint, and evaluates the merged model with the frozen skill library.

```bash
bash scripts/pipeline/aiops2022_skill_learn_pipeline.sh 
```

Other pipelines

```bash
bash scripts/pipeline/aiops2021_skill_learn_pipeline.sh
bash scripts/pipeline/nezha_skill_learn_pipeline.sh
bash scripts/pipeline/aiops2025_skill_learn_pipeline.sh
```

## Skill Library

The original `models.skill_learn` works with `helper.prompt`, `models.skill_retrieve`, and `models.skill_static`. The newer `models.skill_learn1` works with the corresponding `prompt1`, `skill_retrieve1`, and `skill_static1` modules. The key distinction is that `skill_learn` learns from one sample at a time, while `skill_learn1` is the mini-batch version. Current skill-library debugging focuses on `skill_learn1`.

## Supervised Fine-Tuning

`models.build_ad_llm_skill_learn_dataset` uses `helper.prompt` and `models.skill_retrieve`. The newer `models.build_ad_llm_skill_learn_dataset2` uses `helper.prompt2` and `models.skill_retrieve2`. Both versions use the verified label to generate SFT targets. Version 1 disables thinking and may expose the label in the answer; version 2 enables thinking to avoid explicit label leakage, but needs more retries. Current debugging focuses on `build_ad_llm_skill_learn_dataset2` and `prompt2`.

The pipeline trains with MS-SWIFT LoRA, masks retrieved skill observations from the SFT loss, and merges the selected checkpoint.

## Evaluation

The merged model is evaluated on the generated test set with the frozen skill library. Base-model evaluation is also available in the pipeline.


# Self-Discovery

Self-Discovery uses LLMs to identify anomalies and anomaly types from metrics, logs, and traces. It supports Nezha and AIOps Challenge 2021, 2022, 2022-03, and 2025 datasets.

The datasets are available on [Google Drive](https://drive.google.com/drive/u/0/folders/1xIipS5emTStK8WYgG9cGZGrBYhZxKdaM) and should be placed in the repository root.

## Setup

Without Axolotl, the remaining dependencies should be compatible within a single Conda environment.

Reference dependency versions are listed in [`requirements.txt`](requirements.txt). Prepare the Conda environments and local models required by the pipeline. 

```bash
conda activate swift
pip install ms-swift -U
```

## Pipelines

The main pipeline is [`scripts/pipeline/aiops2021_pipeline.sh`](scripts/pipeline/aiops2021_pipeline.sh). Run it from the repository root:

```bash
bash scripts/pipeline/aiops2021_pipeline.sh
```

For other datasets, adapt their pipelines following the AIOps 2021 pipeline.

```bash
bash scripts/pipeline/aiops2022_pipeline.sh
bash scripts/pipeline/aiops2025_pipeline.sh
bash scripts/pipeline/nezha_pipeline.sh
```

## Supervised Fine-Tuning

The pipeline uses MS-SWIFT for LoRA training and merging. The training script is [`scripts/lora/Qwen3.5-9B-swift-aiops21.sh`](scripts/lora/Qwen3.5-9B-swift-aiops21.sh).

## Evaluation

The pipeline evaluates base models and the merged model on the Self-Discovery test set. Results are saved under `results/zero-shot/<experiment>/`.

## Notes

- Run commands from the repository root. Check GPU IDs, paths, environments, and checkpoint names before running.
- Keep `--thinking-mode` consistent with the SFT target format.

## Automation Scripts

Helper scripts for setup, data validation, training and evaluation. All of them are run from the
repository root, and every script prints its next-step hints on failure.

### Environment setup

| Script | Purpose |
|---|---|
| `scripts/autodl_setup.sh` | One-shot bootstrap: data-disk layout, CRLF fix, `scripts/env.sh` generation, conda envs, directory symlinks, GPU/`/dev/shm`/disk checks |
| `scripts/install_deps.sh` | Installs the inference environment (`mindlog`) in the correct order. Torch first, then wheel-only packages, then `flash-attn` with `--no-build-isolation`, because source builds listed in `requirements.txt` cannot import torch inside pip's isolated build env |
| `scripts/install_swift_env.sh` | Prepares the `swift` env for SFT: `torch`+`torchvision` (Qwen3.5 is a VL architecture), `ms-swift`, `liger-kernel`, `qwen_vl_utils`, and the GDN fast-path packages (`fla-core`, `causal-conv1d`) |
| `scripts/archive_and_shrink.sh` | Asset inventory and cleanup helper: packs the non-regenerable artifacts into a tarball with `RESTORE.md`, optionally strips optimizer state, merged weights, full evidence or local models, then prints the suggested data-disk size |

### Environment and model checks

| Script | Purpose |
|---|---|
| `scripts/check_env.py` | Preflight for every pipeline: required packages, torch/CUDA/GPU capability, key directories |
| `scripts/check_llm.py` | Loads a model with vLLM and generates one reply. Verifies the per-model context budget, tensor-parallel startup and embedding encoding. `--all` checks 9B, 122B and the embedder, skipping model directories that do not exist |
| `scripts/check_fast_path.py` | Reports whether Qwen3.5 GDN layers use the `fla` Triton kernels or the pure-PyTorch fallback. This is the difference between ~19 s/it and ~110 s/it during SFT |
| `scripts/check_flash_attn.py` | Runs a real causal-attention forward and backward, because `import flash_attn` succeeds even when the `sm_120` kernels were never compiled |

### Data checks

| Script | Purpose |
|---|---|
| `scripts/check_dataset.py` | Validates the raw dataset layout (`groundtruth.csv` plus `data/<date>/{metric,log,trace}`) and detects misplaced directories automatically |
| `scripts/check_prepared.py` | Reports which prepared artifacts exist (`context_evidence/<tag>_sampled/<variant>/`, `aiops_align/<tag>/<variant>/`), which pipeline stage can start, and the exact command needed to fill a gap. Supports `--mode` |
| `scripts/measure_prompt_tokens.py` | Measures real prompt length percentiles. `--source evidence` renders prompts from the sampled evidence with the same template as stage 3, so it works before data synthesis. Used to size `max_model_len` and `--max-length` |
| `scripts/inspect_discovery_failures.py` | Dumps the raw outputs of samples that failed the discovery-stage parser, with a failure-reason histogram, a label distribution (to detect class bias) and a stop-token check |

### Training and evaluation

| Script | Purpose |
|---|---|
| `scripts/free_port.py` | Prints a free TCP port for `MASTER_PORT`; a fixed port collides with stale rank processes after an interrupted run |
| `scripts/run_eval.sh` | Generic evaluation entry point. Maps `<tag> <mode>` to the dataset, merged model and output directory, then runs `evaluation.evaluate_qwen_models`. `MODEL=LLMs/Qwen3.5-9B` evaluates the base model; `--dry-run` prints the command only |
| `scripts/smoke_test.sh` | Runs the model self-check and the dataset check in sequence, optionally followed by five SFT steps (`WITH_SFT=1`) |
| `scripts/pipeline/*.sh` | End-to-end pipelines for `aiops2021`, `aiops2022`, `aiops202203`, `aiops2025` and `nezha`. Stages 1-7 with automatic skipping of finished stages; `MODE=self_disc\|free\|full\|ad` selects the data mode |
| `scripts/lora/Qwen3.5-9B-swift-*.sh` | LoRA SFT per dataset. `MODE` selects the dataset file, `SFT_NAME` defaults to `<tag>_ad_ati_<mode>`, and `RESUME_FROM=checkpoint-125` resumes training |

### Common invocations

```bash
# environment
bash scripts/autodl_setup.sh
conda activate /root/autodl-tmp/conda/mindlog && bash scripts/install_deps.sh
bash scripts/install_swift_env.sh
source scripts/env.sh

# checks
python scripts/check_env.py
python scripts/check_prepared.py --dataset aiops2021 --mode self_disc
python scripts/measure_prompt_tokens.py --dataset aiops2022 --source evidence
bash scripts/smoke_test.sh

# run
PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh
MODE=free bash scripts/pipeline/aiops2022_pipeline.sh

# evaluate and archive
GPU_IDS=0 bash scripts/run_eval.sh aiops2022 free
bash scripts/archive_and_shrink.sh --apply --strip-optimizer
```

### Pipeline stages

Every pipeline runs the same seven stages and skips the ones whose outputs already exist.

| Stage | What it does | Resources | Skipped when |
|---|---|---|---|
| 1 | Full context evidence extraction | CPU only, 2-8 h | `dataset/data/context_evidence/<tag>_sampled/<variant>/` exists |
| 2 | Consistency validation and sampling | GPU, 4-8 h | same as above |
| 3 | Data synthesis (`MODE` selects the builder) | GPU, 1-6 h | `*_no_train.jsonl` and `*_no_test.jsonl` exist |
| 4 | Rationalization assembly | CPU, minutes | `*_messages_text.jsonl` exists |
| 5 | Zero-shot baseline evaluation | GPU, 1-3 h per model | `SKIP_ZEROSHOT=1` (default) |
| 6 | LoRA SFT and merge | GPU, ~2 h | `SKIP_SFT=1` |
| 7 | Evaluate the merged model | GPU, ~12 min | `SKIP_EVAL=1` |

```bash
bash scripts/pipeline/aiops2021_pipeline.sh                    # MODE defaults to self_disc
MODE=free bash scripts/pipeline/aiops2022_pipeline.sh          # ablation
SKIP_SFT=1 bash scripts/pipeline/aiops2022_pipeline.sh         # re-evaluate only
FORCE_BUILD=1 bash scripts/pipeline/aiops2022_pipeline.sh      # rebuild the dataset
```

### Pipeline parameters

| Variable | Default | Notes |
|---|---|---|
| `GPU_IDS` | `0,1` | Physical GPU ids used by every GPU stage |
| `MODE` | per pipeline (`self_disc` / `free` / `full`) | Selects builder, dataset filename and checkpoint directory |
| `TEST_POSITIVE` / `TEST_NEGATIVE` | `1` / `6` | Test split ratio, also forms `VARIANT=pos1_neg6` |
| `SFT_NAME` | `<tag>_ad_ati_<MODE>` | Checkpoint directory name |
| `SFT_CHECKPOINT` | `checkpoint-375` | Which checkpoint to merge and evaluate |
| `SKIP_FULL` `SKIP_SAMPLED` `SKIP_BUILD` `SKIP_SFT` `SKIP_EVAL` | `0` | Set to `1` to skip a stage |
| `SKIP_ZEROSHOT` | `1` | Stage 5 is off by default |
| `FORCE_EXTRACT` / `FORCE_BUILD` | `0` | Re-run stages 1-2 / stage 3 even when outputs exist |
| `MINDLOG_ENV` / `SWIFT_ENV` / `CONDA_SH` | `/root/autodl-tmp/conda/...` | Conda env prefixes and `conda.sh` path |

### LoRA training parameters

`scripts/lora/Qwen3.5-9B-swift-<dataset>.sh [VARIANT] [SFT_NAME]`

| Variable | Default | Notes |
|---|---|---|
| `MODE` | per script | Selects `<tag>_<mode>_llm_..._messages_text.jsonl` |
| `SFT_NAME` | `<tag>_ad_ati_<MODE>` | Precedence: `$2` > env `SFT_NAME` > derived |
| `MODEL_PATH` | `LLMs/Qwen3.5-9B` | Base checkpoint |
| `PER_DEVICE_BS` / `GRAD_ACCUM` | `4` / `2` | Global batch is `PER_DEVICE_BS x 2 GPUs x GRAD_ACCUM`, keep it at 16 |
| `MAX_LENGTH` | `32768` | Must cover prompt plus target, otherwise samples are dropped |
| `NUM_TRAIN_EPOCHS` | `3` | 2000 samples at global batch 16 gives 375 steps |
| `ATTN_IMPL` | auto (`flash_attn` if importable, else `sdpa`) | `sdpa` is roughly 5-15% slower, same result |
| `LIGER` | `true` | Fused cross-entropy, saves tens of GB of VRAM |
| `GROUP_BY_LENGTH` / `PACKING` | `false` | `PACKING` requires flash-attn |
| `MAX_STEPS` | unset | Smoke test, e.g. `MAX_STEPS=5` |
| `RESUME_FROM` | unset | e.g. `checkpoint-125`; needs optimizer and scheduler state |

### Discovery-stage parameters

Only used by `MODE=self_disc`, read by `models/build_ad_llm_self_discovery_dataset.py`.

| Variable | Default | Notes |
|---|---|---|
| `DISCOVERY_MAX_NEW_TOKENS` | `16384` | 8192 truncates long reasoning before `</think>` and looks like a format error |
| `FINAL_RATIONALE_MAX_NEW_TOKENS` | `8192` | Stage 6 output budget |
| `PATTERN_MINING_MAX_NEW_TOKENS` | `4096` | Stage 5 output budget |
| `DISCOVERY_GENERATION_BATCH_SIZE` | `48` | Prompts per vLLM call; with `n=4` this is 192 sequences |
| `MAX_GENERATION_ATTEMPTS` | `10` | Retry cap per stage |
| `DISCOVERY_ON_FAIL` | `auto` | `auto` / `abort` / `partial` |
| `DISCOVERY_MAX_FAILED_RATIO` | `0.02` | With `auto`, continue while failing samples stay under this share of the whole dataset |
| `DISCOVERY_COT_MAX_WORDS` | `8` | CoT Path words per step; entity names in some datasets need `12` |

### Evaluation parameters

```bash
GPU_IDS=0 bash scripts/run_eval.sh <tag> <mode> [evaluate_qwen_models flags...]
```

| Variable / flag | Default | Notes |
|---|---|---|
| `MODEL` | merged checkpoint | `LLMs/Qwen3.5-9B` evaluates the base model |
| `SFT_CHECKPOINT` | `checkpoint-375` | Compare intermediate steps |
| `EXP` | auto | Output directory name under `results/zero-shot/` |
| `--thinking-mode` | `on` | Keep it consistent with the SFT target format |
| `--batch-size` | `128` | Also sets `max_num_seqs` |
| `--max-model-len` / `--max-tokens` | from `config/llm_context_limits.yaml` | Merged checkpoints fall back to `defaults` |
| `--gpu-memory-utilization` | `0.92` | Lower it when another process shares the GPU |
| `--max-rounds` | `6` | Regeneration rounds before an invalid format is reported |

The input limit is `max_model_len - max_tokens` (65536 - 16000 = 49536 by default). Oversized
prompts raise instead of being truncated, so measure them first with `scripts/measure_prompt_tokens.py`.

### Choosing the batch size

Padding dominates when prompt lengths vary, so the best setting depends on the length distribution.

| Distribution | Measured on | Recommended |
|---|---|---|
| Wide, p99/p50 > 2 | aiops2021 (8847 / 26763) | `PER_DEVICE_BS=1 GRAD_ACCUM=8`, removes padding: 19 s/it |
| Narrow, p99/p50 ~ 1 | aiops2022 (11404 / 12602) | `PER_DEVICE_BS=4 GRAD_ACCUM=2`, default: larger matmuls |

`scripts/measure_prompt_tokens.py --dataset <tag> --source evidence` prints the percentiles and the
implied `max_model_len` and `MAX_LENGTH` before any GPU time is spent.

### Typical workflows

```bash
# smoke test, then a full run
bash scripts/smoke_test.sh
PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh

# ablation on an existing dataset
MODE=free bash scripts/pipeline/aiops2021_pipeline.sh
MODE=free SFT_NAME=aiops2021_free_seed2 bash scripts/pipeline/aiops2021_pipeline.sh

# resume SFT after an interruption (checkpoint-125 must keep optimizer state)
RESUME_FROM=checkpoint-125 bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh

# evaluate the base model, then the trained model, on a single GPU
MODEL=LLMs/Qwen3.5-9B GPU_IDS=0 bash scripts/run_eval.sh aiops2022 free
GPU_IDS=0 bash scripts/run_eval.sh aiops2022 free

# archive non-regenerable artifacts and drop optimizer state
bash scripts/archive_and_shrink.sh --apply --strip-optimizer
```

Exit codes are non-zero on failure, so the stages can be chained with `&&`. Every script prints the
command it would run (`run_eval.sh --dry-run`) or the reason it stopped.

### Syncing changes from a remote instance

Instances without outbound network access cannot reach GitHub, so pull from the instance
locally instead of pushing from it. `scripts/sync_remote.sh` runs on the local machine and
SSHs into the remote.

```bash
# review what would change (dry run, nothing written)
bash scripts/sync_remote.sh check

# pull code only, then review and push from the local machine
bash scripts/sync_remote.sh pull
git status && git diff
bash scripts/sync_remote.sh push "fix: parser retry budget"

# also pull results/ and logs/ (ignored by .gitignore; use git add -f to publish)
bash scripts/sync_remote.sh pull-results
```

| Action | Syncs | Notes |
|---|---|---|
| `check` | nothing | Dry run with `--itemize-changes`, then prints `git status` |
| `pull` | repository root | Weights, archives and `__pycache__` are excluded by rsync filters |
| `pull-results` | `results/` `logs/` `checkpoints/` | Merged weights and optimizer state are excluded |
| `pull-all` | root + results + logs | Never includes weights |
| `push "<message>"` | — | `git add -A && git commit && git push` on the local clone |

Override `REMOTE`, `PORT`, `REMOTE_REPO`, `LOCAL_REPO` or `BRANCH` via environment
variables when the instance address or port changes. `rsync` is required locally; the script
prints an `scp` fallback if it is missing.
