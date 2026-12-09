# Self-Discovery 文档

Self-Discovery 用同一个 LLM 完成三件事：从遥测证据中**自己采样推理链**、从采样结果中**挖出一条全局推理路径**、再用这条路径**重写 SFT 训练目标**。数据规模为 2000 条训练样本 + 1000 条测试样本，训练方式是 LoRA SFT，评测使用 vLLM。

文档按“先跑起来，再理解，再维护”拆开：

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [setup.md](setup.md) | 机器、磁盘、环境、模型、数据准备 | 新机器 / 重装环境 |
| [run.md](run.md) | 7 阶段 pipeline、参数、训练、评测 | 每次做实验 |
| [method.md](method.md) | 方法原理、每一步的代码位置、扩展方式 | 改方法 / 写论文 |
| [data.md](data.md) | 数据目录、文件格式、模式矩阵、预处理 | 找文件 / 加数据集 |
| [operations.md](operations.md) | 排错、资产保留、缩容、恢复、案例分析 | 出问题 / 收尾 |
| [library.md](library.md) | Meta-CoT 库（P0 lite）：profile、划分、指标、消融、产物、验证边界 | 跑库版流水线 / 改库方法 |
| [analysis/](analysis/) | 2022 四分类、POD_FAILURE 与 P0 lite Gate A 的实测报告 | 想复现分析结论 |

进度与待办（做到哪个阶段、还缺什么）在仓库根的 [`Implement.md`](../Implement.md) §0；本目录只放已完成部分的细节。

---

## 最短路径

```bash
# 0) 仓库根目录，所有命令都在这里执行
cd /root/autodl-tmp/proj/Self-Discovery

# 1) 一次性初始化：目录、软链、缓存、conda 环境
bash scripts/setup/autodl_setup.sh
source scripts/env.sh

# 2) 两套隔离环境
conda activate "$MINDLOG_ENV"
bash scripts/setup/install_deps.sh

conda activate "$SWIFT_ENV"
bash scripts/setup/install_swift_env.sh

# 3) 放好模型和数据集后自检
python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2021
bash scripts/checks/smoke_test.sh

# 4) 跑主实验
conda activate "$MINDLOG_ENV"
PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh
```

时间量级：SFT ≈ 2 h，合并 ≈ 10 min，评测 1.5–3 h。数据合成与 122B 校验取决于是否已有缓存。

---

## 仓库布局

```text
Self-Discovery/
├── docs/                 文档（本目录）
├── config/               数据生成与模型上下文配置
├── preprocessing/        ① 证据抽取 + ② 一致性校验与采样
├── models/               ③ 数据合成 + ④ rationalization
├── helper/               数据集适配、prompt、采样、渲染
├── evaluation/           评测入口
├── utils/                LLM / 日志 / 指标 / 时序工具
├── scripts/
│   ├── env.sh            由 autodl_setup.sh 生成，每个 shell 都要 source
│   ├── free_port.py      torch.distributed 的空闲端口
│   ├── setup/            安装与初始化
│   ├── checks/           环境 / 模型 / 数据 / prompt 长度检查
│   ├── data/             采样数据筛选与统计
│   ├── analysis/         评测结果与失败样本诊断
│   ├── eval/             通用评测入口
│   ├── maintenance/      打包、清理、缩容
│   ├── lora/             每个数据集的 LoRA SFT
│   └── pipeline/         端到端 7 阶段流水线
├── dataset/   → /root/autodl-tmp/dataset       软链
├── LLMs/      → /root/autodl-tmp/LLMs          软链
├── checkpoints/ → /root/autodl-tmp/checkpoints 软链
├── results/   → /root/autodl-tmp/results       软链
├── logs/                 运行日志
└── keep/                 手工保留的备份（例如 backup_5class）
```

代码只认**仓库根下的相对路径**，所以命令必须在仓库根执行。大文件一律放数据盘，软链由 `scripts/setup/autodl_setup.sh` 创建。

---

## 脚本速查

### 安装与初始化

| 脚本 | 用途 |
|---|---|
| `scripts/setup/autodl_setup.sh` | 建目录、转 LF、写 `scripts/env.sh`、建 conda 环境、建软链、检查 GPU/共享内存/磁盘 |
| `scripts/setup/install_deps.sh` | 按正确顺序装 `mindlog` 环境：torch → 纯 wheel 包 → `flash-attn --no-build-isolation` |
| `scripts/setup/install_swift_env.sh` | 装 `swift` 环境：torch + torchvision、ms-swift、liger-kernel、GDN 快路径依赖 |

### 检查

| 脚本 | 用途 |
|---|---|
| `scripts/checks/check_env.py` | 包、torch/CUDA/sm_120、关键目录 |
| `scripts/checks/check_llm.py` | vLLM 能否起、模型上下文预算、embedding 编码；`--all` 检查 9B/122B/Embedding |
| `scripts/checks/check_fast_path.py` | GDN 是否走 `fla` Triton 快路径（19 s/it vs 110 s/it） |
| `scripts/checks/check_flash_attn.py` | 跑真实前向 + 反向，确认 flash-attn kernel 真的能执行 |
| `scripts/checks/check_dataset.py` | 原始数据集目录结构和日期文件夹 |
| `scripts/checks/check_prepared.py` | 中间产物齐不齐、该从第几步开始、缺文件怎么补 |
| `scripts/checks/measure_prompt_tokens.py` | 真实 prompt 长度分位数，定 `max_model_len` / `MAX_LENGTH` |
| `scripts/checks/smoke_test.sh` | 模型自检 + 数据检查，可选 5 步 SFT |

### 数据与诊断

| 脚本 | 用途 |
|---|---|
| `scripts/data/analyze_dataset_distribution.py` | 类别、日期、独立故障注入数、train/test 泄漏检查 |
| `scripts/data/dryrun_pod_failure_evidence.py` | 统计 POD_FAILURE 窗口是否有可用证据 |
| `scripts/data/drop_pod_failure.py` | 从已采样 split 中删除 POD_FAILURE，生成 4 分类数据 |
| `scripts/data/pick_dataset_file.py` | 按标签集合挑选正确的 dataset 文件，避免误用旧 5 分类文件 |
| `scripts/analysis/inspect_discovery_failures.py` | 查看 discovery 失败样本的原始输出、失败原因直方图 |
| `scripts/analysis/diagnose_self_disc_eval.py` | 从 `generated_answer.json` 分层诊断格式、预测、证据问题 |
| `scripts/checks/check_split_manifest.py` | 库版阶段 0 硬门：四个集合的互斥/包含、每层数量、rollouts 归位、`w` 唯一 |
| `scripts/checks/check_lib_smoke.py` | 库版冒烟：禁标量目标的 AST 检查、五组受控 prompt、划分守卫、测试集守卫 |
| `scripts/checks/lib_validation.py` | 算法级验收 V1–V6 |

### 运行与收尾

| 脚本 | 用途 |
|---|---|
| `scripts/pipeline/*.sh` | 端到端流水线，7 阶段自动跳过已完成产物 |
| `scripts/pipeline/aiops2022_library_pipeline.sh` | 库版流水线（阶段 0–9，Gate A 之前不训练） |
| `scripts/lora/Qwen3.5-9B-swift-*.sh` | 单数据集 LoRA SFT |
| `scripts/eval/run_eval.sh` | `<tag> <mode>` → 测试集/模型/输出目录 |
| `scripts/maintenance/archive_and_shrink.sh` | 打包不可再生资产、清理可重建大件、算缩容容量 |
| `scripts/free_port.py` | 输出空闲 `MASTER_PORT`，避免中断后端口占用 |

---

## 三条硬约束

1. **仓库根执行命令**：代码里是 `config/...`、`dataset/...` 这类相对路径。
2. **大文件只放数据盘**：系统盘 30 GB，`scripts/env.sh` 负责把 7 个缓存目录重定向到 `/root/autodl-tmp`。
3. **评测与 SFT 的 thinking 模式保持一致**：本流程默认 `--thinking-mode on`。
