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
