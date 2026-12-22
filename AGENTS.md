# AGENTS.md — 本仓库给所有 AI agent 的规则

动手前先按 `docs/README.md` 的表格选一篇文档读。规则冲突时以本文件为准。

## 文件布局

```text
config/         datagen_config.yaml 模型/GPU/vLLM；io_dataset_definitions.json 原始数据字段；
                llm_context_limits.yaml 上下文预算；metric_set.json 指标集；lib_*.yaml 库版 profile
helper/         数据集 IO、证据渲染、prompt、采样。每个数据集一套 <ds>_io.py / <ds>_evidence.py / <ds>_sampling.py
models/         build_ad_llm_dataset.py（ad/full/free）、build_ad_llm_self_discovery_dataset.py（self_disc）、rationalization_assemble.py
preprocessing/  每个数据集一个 <ds>_extract_context_evidence.py，产出证据文件
knowledge/      EG-lite、8 个信号、digest、划分断言
library/        库版：strategy、覆盖矩阵、路由、S4 目标、演化、评测、Gate A/B
data/           库版评测集独立入口
evaluation/     evaluate_{qwen,llama,mistral}_models.py，vLLM 评测
utils/          LLM 调用、日志、指标、时序 prompt
scripts/
  pipeline/     每个数据集一个端到端脚本；aiops2022_4class_pipeline.sh 是四分类变体
  lora/         每个数据集一个 SFT 脚本
  setup/        环境初始化与依赖安装
  checks/       环境、模型、数据、prompt 长度自检
  data/         数据检查、切分、POD_FAILURE 实验
  eval/         run_eval.sh
  analysis/     失败样本与评测结果事后分析
  maintenance/  归档与缩容
docs/           文档，git 不跟踪
dataset/ LLMs/ checkpoints/ results/ logs/   数据盘软链，git 不跟踪
```

- 所有命令在仓库根执行。`helper/aiops2022_io.py` 等模块在 import 时按 `config/...` 相对路径读配置，cwd 不是仓库根会直接报错。
- 新数据集要改四处：`helper/<ds>_*.py`、`preprocessing/<ds>_extract_context_evidence.py`、`models/build_ad_llm_dataset.py` 与 `models/build_ad_llm_self_discovery_dataset.py` 的 `BUILD_SPECS`（两份独立副本）、`scripts/pipeline/` 与 `scripts/lora/` 各一个脚本。
- 数据集标签字段和实体字段只写在 `config/io_dataset_definitions.json` 和 `helper/<ds>_io.py`，不要散落到 models 里。
- 数据、权重、检查点、结果写进 `dataset/`、`checkpoints/`、`results/`、`logs/`，不要落在仓库目录树，也不要提交。
- 新脚本放进对应子目录。`scripts/` 根下的同名文件是已被 `.gitignore` 的旧副本，不要再往根目录加文件。

## 文档规则

- 文档写在 `docs/`，入口 `docs/README.md`，设计总览在 `docs/design.md`。新增一篇要在入口表格加一行，写清内容和使用时机。
- 根目录 `README.md` 只写环境准备、pipeline 与入口；`docs/` 下的设计、方法、实测报告都提交到 git。`docs/analysis/` 只保留实测报告，不放下一步计划或推导草稿。
- `.gitignore` 忽略模型、数据、checkpoint、results、logs 与 per-run 产物；不要把大文件加回仓库。
- 改代码同步改文档：阶段或参数变 → `docs/run.md`；数据路径或格式变 → `docs/data.md`；方法、默认常量、公式变 → `docs/verification_checklist.md`；排错与收尾 → `docs/operations.md`。
- 方法改进写 `docs/improvements.md`，一个改进一个 `IMP-xxx` 条目，结构按该文件开头的记录规范。
- 参数表的默认值必须与代码一致；文档里的命令要能在仓库根直接复制执行。
- 不贴大段日志、JSON、模型输出。需要证据时给文件路径和生成命令。
- 不写 TODO、日期、"本次/本轮"、待办清单。

## 写作口吻

1. 直接写结论和事实：数字、命令、路径、原因。主语用"我们/本程序/某模块"，中文，平实，不夸大。
2. 不写先划界句：不写"这不是…也不是…，而是…"，不写"这不代表…""只证明…不作为…""不替代真机验收""本轮未重复…"这类声明。直接写它是什么、证明什么。
3. 判断一句话去留：删掉它，下一个改代码的人会不会误操作？会就留，改成肯定句或"注意：…"；不会就删。
4. 不记流水：少用"本轮/本次/当前轮"；历史写 `docs/improvements.md`。
5. 少用括号补充；一个意思写一次，别在多篇里复述同一段。

## 代码要求

- 注释、docstring、标识符用英文；面向人的文档和结论用中文。
- 不新增依赖。必须新增时写进 `requirements.txt`，并注明是否需要源码编译；`flash-attn` 这类依赖 torch 的包单独装，顺序见 `scripts/setup/install_deps.sh`。
- 路径、模型、超参从 `config/*.yaml`、CLI 参数或环境变量读，不写死在函数里。
- CLI 脚本用 `argparse`，`--dataset` 的取值来自 `BUILD_SPECS`。出错时返回非零并打印可直接执行的修复命令，参考 `scripts/checks/check_env.py`。
- 阶段幂等：输出已存在就跳过，`FORCE_*=1` 强制重跑。新增阶段沿用这个约定，并在 pipeline 头部注释列出开关。
- import 时不读大数据、不占 GPU，重活放在 `main()` 里。
- 聚合统计打到 stdout，逐样本明细写入文件，失败样本落盘而不是只打日志。
- 改完至少跑一遍：

```bash
python -m compileall -q helper models evaluation scripts utils preprocessing
python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2021
```
