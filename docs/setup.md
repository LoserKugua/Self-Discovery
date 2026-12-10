# 环境与资源准备

本文覆盖从一台空的 AutoDL 实例到“可以跑 pipeline”的全部准备步骤。目标机器：2 × RTX PRO 6000 Blackwell 96 GB、44 核、220 GB 内存、30 GB 系统盘 + 可扩数据盘。

---

## 1. 硬件与磁盘

### 1.1 资源判断

| 资源 | 配置 | 结论 |
|---|---|---|
| GPU | 2 × 96 GB Blackwell（sm_120） | 够，9B LoRA 只用到约 26 GB |
| CPU | 44 核 | 够，预处理最多 10 个 worker |
| 内存 | 220 GB | 够 |
| `/dev/shm` | 110 GB | 够，无需调整 |
| 系统盘 | 30 GB，**不可扩** | 唯一的硬约束 |
| 数据盘 | 可扩 | 必须扩，50 GB 免费额度不够 |

### 1.2 磁盘预算

| 内容 | 大小 |
|---|---|
| conda 双环境（torch / vllm / ms-swift / fla） | ~25 GB |
| 缓存（pip / conda / triton / torch_ext） | 10–20 GB |
| `Qwen3.5-9B` | 18 GB |
| `Qwen3.5-122B-A10B-FP8`（仅第 ② 阶段，可跳过） | 122 GB |
| `Qwen3-Embedding-8B`（仅第 ③ 阶段去重聚类） | 16 GB |
| 原始数据集 | 30–60 GB / 个 |
| 中间产物（evidence + 对齐数据） | 20–80 GB |
| checkpoints（LoRA + merged + optimizer states） | 40–60 GB |

| 方案 | 数据盘 |
|---|---|
| 最低可跑（单数据集、跳过 ①②③、不下 122B） | **300 GB** |
| 推荐 | **700 GB** |
| 5 个数据集 + 全评测 | 1.5–2 TB |

控制台 → 关机 → 数据盘扩容 → 开机。计费与缩容见 [operations.md](operations.md)。

### 1.3 系统盘只有 30 GB

所有大件走 `/root/autodl-tmp`。`scripts/setup/autodl_setup.sh` 会把缓存变量写进 `scripts/env.sh`：

```
PIP_CACHE_DIR / CONDA_PKGS_DIRS / TMPDIR / HF_HOME /
MODELSCOPE_CACHE / TRITON_CACHE_DIR / TORCH_EXTENSIONS_DIR
```

**每个新 shell 先 `source scripts/env.sh`**，否则 `pip install`、`flash-attn` 编译、ModelScope 缓存会写系统盘。

---

## 2. 系统镜像与初始化

### 2.1 镜像要求

- 只支持 Linux；Windows 不行（vLLM / flash-attn / ms-swift 都不支持）
- AutoDL 镜像必须 **PyTorch ≥ 2.7 且 CUDA ≥ 12.8**（sm_120 的起点）
- 开机验证：

```bash
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
# 期望: 2.x / 12.8+ / (12, 0)
```

### 2.2 一次性初始化

```bash
bash scripts/setup/autodl_setup.sh
```

做 6 件事：

1. 在数据盘建目录
2. 把仓库里的 CRLF 转成 LF（Windows 打包上传后必做）
3. 生成 `scripts/env.sh`
4. 建两个路径式 conda 环境
5. 软链 `LLMs/ dataset/ checkpoints/ results/`
6. 检查 GPU、`/dev/shm`、剩余空间

脚本幂等，重启或扩容后可以再跑一次。

---

## 3. 两个 conda 环境

| 环境 | 用途 | 安装命令 |
|---|---|---|
| `mindlog` | 预处理、数据合成、评测（vLLM） | `bash scripts/setup/install_deps.sh` |
| `swift` | 只做 LoRA SFT | `bash scripts/setup/install_swift_env.sh` |

两者**必须隔离**：`ms-swift` 和 `vLLM` 会抢 torch / transformers 版本。

```bash
source scripts/env.sh
conda activate "$MINDLOG_ENV" && bash scripts/setup/install_deps.sh
conda activate "$SWIFT_ENV"   && bash scripts/setup/install_swift_env.sh
```

不要手动逐条 `pip install`：`requirements.txt` 里的源码包在 pip 的隔离构建环境里 `import torch` 会失败，脚本按 torch → wheel 包 → `flash-attn --no-build-isolation` 的顺序安装。

### 3.1 GDN 快路径（必装，约 6 倍差距）

Qwen3.5 是“GDN 线性注意力 + 全注意力”的 hybrid 架构。`transformers` 里 GDN 有两套实现：

```
快：fla 的 Triton chunk_gated_delta_rule + causal_conv1d
慢：torch_chunk_gated_delta_rule —— 纯 PyTorch 逐 chunk 循环
```

快路径的门控要求四个符号全部存在，缺一个就整体回落：

```bash
conda activate "$SWIFT_ENV"
pip install -U fla-core
pip install causal-conv1d              # 需要 nvcc，源码编译 10–30 分钟
python scripts/checks/check_fast_path.py   # 必须 is_fast_path_available = True
```

实测（2 × RTX PRO 6000，9B LoRA，32k，每个 optimizer step 16 样本）：

| 配置 | 稳态 s/it | 375 步 |
|---|---|---|
| bs4/ga2，无 fla | 160 | 16.7 h |
| bs1/ga8，无 fla | 110 | 11.5 h |
| **bs1/ga8 + fla 快路径** | **19** | **~2 h** |

训练慢的时候**先查 `check_fast_path.py`**。

### 3.2 flash-attn 不是必需的

当前 torch 版本下源码编译可能失败，且收益有限：`packing` 的唯一作用（消除 batch 内 padding）已经由 `PER_DEVICE_BS=1` 拿到。flash-attn 只能再省 19 → 14–16 s/it。

`scripts/lora/*.sh` 会自动探测：装了就用 `flash_attn`，没装就用 `sdpa`，无需手工指定。

---

## 4. 模型准备

目录名必须逐字匹配 `config/llm_context_limits.yaml` 的 key：

```bash
conda activate "$MINDLOG_ENV"
pip install modelscope

modelscope download --model Qwen/Qwen3.5-9B         --local_dir /root/autodl-tmp/LLMs/Qwen3.5-9B
modelscope download --model Qwen/Qwen3-Embedding-8B --local_dir /root/autodl-tmp/LLMs/Qwen3-Embedding-8B
# 只有重跑第 ② 阶段（122B 一致性校验）才需要：
# modelscope download --model Qwen/Qwen3.5-122B-A10B-FP8 --local_dir /root/autodl-tmp/LLMs/Qwen3.5-122B-A10B-FP8
```

| 模型 | 用途 | 必需？ |
|---|---|---|
| `Qwen3.5-9B` | 数据合成 + SFT 基座 + 评测基座 | **必需** |
| `Qwen3-Embedding-8B` | 第 ③ 步 CoT 去重聚类 | 跑第 ③ 步才要 |
| `Qwen3.5-122B-A10B-FP8` | 第 ② 步证据一致性校验 | 有现成产物就不需要 |

磁盘不足时可以用 `VALIDATION_LLM_PATH` 把校验模型换成 27B。

---

## 5. 数据准备

### 5.1 来源 A：原始数据集（要从第 ① 步开始）

```text
/root/autodl-tmp/dataset/AIOps_Challenge_2021/
├── groundtruth.csv
└── data/2021-06-01/{metric,log,trace}/*.csv
```

日期文件夹名必须等于 `groundtruth.csv` 中 `st_time` 的前 10 位。检查：

```bash
python scripts/checks/check_dataset.py --dataset aiops2021
```

### 5.2 来源 B：现成的中间产物（推荐）

有些分享里直接给 `dataset/context_evidence/` 和 `dataset/aiops_align/`，这是预处理产物。仓库需要的是 `dataset/data/` 这两层，并且 `<tag>_sampled/` 下面还要有 `pos1_neg6/`：

```text
/root/autodl-tmp/dataset/data/
├── context_evidence/
│   └── aiops2021_sampled/pos1_neg6/
│       ├── aiops2021_trace_evidence_sample_2000_train.jsonl
│       ├── aiops2021_trace_evidence_sample_1000_test.jsonl
│       └── aiops2021_trace_evidence_consistency_candidates.jsonl
└── aiops_align/aiops2021/pos1_neg6/
    ├── aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_train.jsonl
    ├── aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_train_messages_text.jsonl
    └── aiops2021_self_disc_llm_Qwen3.5-9B_1000_no_test.jsonl
```

检查：

```bash
python scripts/checks/check_prepared.py --dataset aiops2021
```

它会告诉你能从第几步开始、缺哪个文件、以及补齐用的命令。数据格式与命名见 [data.md](data.md)。

### 5.3 目录契约

```text
Self-Discovery/            ← 所有命令在这里执行
├── dataset/      → /root/autodl-tmp/dataset
├── LLMs/         → /root/autodl-tmp/LLMs
├── checkpoints/  → /root/autodl-tmp/checkpoints
├── results/      → /root/autodl-tmp/results
└── logs/
```

`dataset/` 在仓库里**必须是软链**，不要建真实目录：否则打包上传时会覆盖服务器上的软链，看起来像数据“消失”。

---

## 6. 准备完成后的自检

```bash
source scripts/env.sh

python scripts/checks/check_env.py                  # 包 / torch / sm_120 / 目录
python scripts/checks/check_llm.py --all            # 9B / 122B / Embedding，缺的会 SKIP
python scripts/checks/check_dataset.py --dataset aiops2021
python scripts/checks/check_prepared.py --dataset aiops2021
python scripts/checks/measure_prompt_tokens.py --dataset aiops2021 --source evidence
bash scripts/checks/smoke_test.sh                   # 串行冒烟
```

全部通过后进入 [run.md](run.md)。
