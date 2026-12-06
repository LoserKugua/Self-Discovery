# Self-Discovery

Use an LLM to detect anomalies and identify anomaly types from metrics, logs and traces.
The same model first samples several reasoning chains per sample; candidates are scored,
deduplicated and clustered, one global reasoning path is mined from the winning cluster,
and that path is then used to rewrite the LoRA SFT targets. Supported datasets: Nezha and
AIOps Challenge 2021, 2022, 2022-03 and 2025.

## Layout

```
config/         model context budgets, dataset tags, prompt-independent settings
helper/         dataset IO, evidence rendering, prompt templates, sampling
models/         dataset builders (ad/full/free/self-discovery) + rationalization
preprocessing/  context-evidence extraction and consistency sampling per dataset
evaluation/     vLLM evaluation for Qwen / Llama / Mistral checkpoints
scripts/
  pipeline/     end-to-end pipelines, one per dataset (+ a 4-class aiops2022 variant)
  lora/         LoRA SFT scripts, one per dataset
  setup/        environment bootstrap and dependency installation
  checks/       environment, model, dataset and prompt-length validation
  data/         dataset inspection and splitting utilities
  eval/         generic evaluation entry point
  analysis/     post-hoc diagnostics for discovery failures and eval runs
  maintenance/  archiving and disk shrink helper
```

## Quick start

```bash
cd /root/autodl-tmp/proj/Self-Discovery
bash scripts/setup/autodl_setup.sh
source scripts/env.sh

conda activate "$MINDLOG_ENV" && bash scripts/setup/install_deps.sh
conda activate "$SWIFT_ENV"   && bash scripts/setup/install_swift_env.sh

python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2021
bash scripts/checks/smoke_test.sh

PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh
```

All commands run from the repository root. Datasets, models, checkpoints and results live on
the data disk (`/root/autodl-tmp`) and are symlinked in, so the 30 GiB system disk only holds code.

## Pipelines

Each pipeline runs seven stages and skips any stage whose outputs already exist.

| Stage | Work | Resources | Auto-skipped when |
|---|---|---|---|
| 1 | Full context evidence extraction | CPU, 2-8 h | `dataset/data/context_evidence/<tag>_sampled/<variant>/` exists |
| 2 | Consistency validation and sampling | GPU, 4-8 h | same as above |
| 3 | Data synthesis (`MODE`) | GPU, 1-6 h | `*_no_train.jsonl` and `*_no_test.jsonl` exist |
| 4 | Rationalization assembly | CPU, minutes | `*_messages_text.jsonl` exists |
| 5 | Zero-shot baseline evaluation | GPU, 1-3 h per model | `SKIP_ZEROSHOT=1` (default) |
| 6 | LoRA SFT and merge | GPU, ~2 h | `SKIP_SFT=1` |
| 7 | Evaluate the merged model | GPU, ~12 min | `SKIP_EVAL=1` |

```bash
bash scripts/pipeline/aiops2021_pipeline.sh                 # default mode
MODE=free bash scripts/pipeline/aiops2022_pipeline.sh       # ablation
SKIP_SFT=1 bash scripts/pipeline/aiops2022_pipeline.sh      # re-evaluate only
FORCE_BUILD=1 bash scripts/pipeline/aiops2022_pipeline.sh   # rebuild the dataset
```

`MODE` selects the builder, the dataset filename and the checkpoint directory:
`self_disc` (self-discovery), `free`, `full`, or `ad` (detection only, no type identification).

### Pipeline parameters

| Variable | Default | Notes |
|---|---|---|
| `GPU_IDS` | `0,1` | Physical GPU ids for every GPU stage |
| `MODE` | per pipeline | `self_disc` / `free` / `full` / `ad` |
| `TEST_POSITIVE` / `TEST_NEGATIVE` | `1` / `6` | Test ratio, also forms `VARIANT=pos1_neg6` |
| `SFT_NAME` | `<tag>_ad_ati_<MODE>` | Checkpoint directory name |
| `SFT_CHECKPOINT` | `checkpoint-375` | Checkpoint to merge and evaluate |
| `SKIP_FULL` `SKIP_SAMPLED` `SKIP_BUILD` `SKIP_SFT` `SKIP_EVAL` | `0` | Set to `1` to skip a stage |
| `SKIP_ZEROSHOT` | `1` | Stage 5 is off by default |
| `FORCE_EXTRACT` / `FORCE_BUILD` | `0` | Re-run stages 1-2 / stage 3 anyway |
| `MINDLOG_ENV` / `SWIFT_ENV` / `CONDA_SH` | `/root/autodl-tmp/conda/...` | Conda env prefixes |

## LoRA training

`scripts/lora/Qwen3.5-9B-swift-<dataset>.sh [VARIANT] [SFT_NAME]`

| Variable | Default | Notes |
|---|---|---|
| `MODE` | per script | Selects `<tag>_<mode>_llm_..._messages_text.jsonl` |
| `SFT_NAME` | `<tag>_ad_ati_<MODE>` | Precedence: `$2` > env > derived |
| `MODEL_PATH` | `LLMs/Qwen3.5-9B` | Base checkpoint |
| `PER_DEVICE_BS` / `GRAD_ACCUM` | `4` / `2` | Global batch is `PER_DEVICE_BS x 2 GPUs x GRAD_ACCUM`, keep it at 16 |
| `MAX_LENGTH` | `32768` | Must cover prompt plus target, otherwise samples are dropped |
| `NUM_TRAIN_EPOCHS` | `3` | 2000 samples at global batch 16 gives 375 steps |
| `ATTN_IMPL` | auto | `flash_attn` when importable, else `sdpa` (5-15% slower, same result) |
| `LIGER` | `true` | Fused cross-entropy, saves tens of GB of VRAM |
| `GROUP_BY_LENGTH` / `PACKING` | `false` | `PACKING` requires flash-attn |
| `MAX_STEPS` | unset | Smoke test, e.g. `MAX_STEPS=5` |
| `RESUME_FROM` | unset | e.g. `checkpoint-125`; needs optimizer and scheduler state |

Pick the batch size from the prompt-length distribution: when p99/p50 > 2 use
`PER_DEVICE_BS=1 GRAD_ACCUM=8` (padding removal), otherwise keep the default.
`scripts/checks/measure_prompt_tokens.py --source evidence` prints the percentiles and the
implied `max_model_len` / `MAX_LENGTH` before any GPU time is spent.

## Discovery-stage parameters

Used by `MODE=self_disc`; read by `models/build_ad_llm_self_discovery_dataset.py`.

| Variable | Default | Notes |
|---|---|---|
| `DISCOVERY_MAX_NEW_TOKENS` | `16384` | 8192 truncates long reasoning before `</think>` and looks like a format error |
| `FINAL_RATIONALE_MAX_NEW_TOKENS` | `8192` | Stage 6 output budget |
| `PATTERN_MINING_MAX_NEW_TOKENS` | `4096` | Stage 5 output budget |
| `DISCOVERY_GENERATION_BATCH_SIZE` | `48` | Prompts per vLLM call; with `n=4` this is 192 sequences |
| `MAX_GENERATION_ATTEMPTS` | `10` | Retry cap per stage |
| `DISCOVERY_ON_FAIL` | `auto` | `auto` / `abort` / `partial` |
| `DISCOVERY_MAX_FAILED_RATIO` | `0.02` | With `auto`, continue while failing samples stay under this share of the whole dataset |
| `DISCOVERY_COT_MAX_WORDS` | `8` | CoT Path words per step; long entity names need `12` |

## Evaluation

```bash
GPU_IDS=0 bash scripts/eval/run_eval.sh <tag> <mode> [evaluate_qwen_models flags...]
MODEL=LLMs/Qwen3.5-9B GPU_IDS=0 bash scripts/eval/run_eval.sh aiops2022 free   # base model
```

| Variable / flag | Default | Notes |
|---|---|---|
| `MODEL` | merged checkpoint | Path to any local model |
| `SFT_CHECKPOINT` | `checkpoint-375` | Compare intermediate steps |
| `EXP` | auto | Output directory under `results/zero-shot/` |
| `--thinking-mode` | `on` | Keep consistent with the SFT target format |
| `--batch-size` | `128` | Also sets `max_num_seqs` |
| `--max-model-len` / `--max-tokens` | from `config/llm_context_limits.yaml` | Merged checkpoints fall back to `defaults` |
| `--gpu-memory-utilization` | `0.92` | Lower it when another process shares the GPU |
| `--max-rounds` | `6` | Regeneration rounds before an invalid format is reported |

The input limit is `max_model_len - max_tokens` (65536 - 16000 = 49536 by default). Oversized
prompts raise instead of being truncated.

## Syncing changes from a remote instance

Instances without outbound network cannot push to GitHub, so pull locally instead.

```bash
bash scripts/sync_remote.sh check          # dry run
bash scripts/sync_remote.sh pull           # code only
bash scripts/sync_remote.sh push "message" # commit and push from the local clone
```

Override `REMOTE`, `PORT`, `REMOTE_REPO`, `LOCAL_REPO` or `BRANCH` when the instance address
changes. `rsync` is required locally; the script prints an `scp` fallback when it is missing.

## Notes

- Data, models, checkpoints and results are not tracked by git.
- Run commands from the repository root; `config/` is read through relative paths.
- `scripts/env.sh` is generated by `scripts/setup/autodl_setup.sh` and must be sourced,
  never executed.
