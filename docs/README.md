# Self-Discovery 文档

Self-Discovery 用 LLM 从 metrics / logs / traces 中完成微服务异常检测与根因类型归因，并通过**结构化 P1 证据与轻量混合分诊路由（`65% HGB + 35% LogReg`）+ 可溯源多步假设推理（LoRA SFT）**形成神经-符号协同流水线。已完成 `aiops2022`（4 类）、`aiops2021`（5 类）、`aiops2025`（7 类）与 `nezha`（3 类）四数据集端到端闭环验证。

代码有两条流水线，共用证据层与评测层：

- **self_disc**：自由采样 → 打分 → 去重 → 聚类 → 挖全局路径 → 重写 SFT 目标（七阶段）。
- **库版 P0 lite**：把路径存成 strategy 库，加覆盖矩阵、路由、S4 目标、S5 训练、ADD/MERGE/PRUNE 外循环与 Gate A/B。

整体分层、数据流与判定口径见 [design.md](design.md)。

## 文档索引

| 文档 | 内容 | 什么时候看 |
|---|---|---|
| [design.md](design.md) | 系统设计：分层、数据流、两条流水线、指标与 gate、代码地图 | 先理解整体 |
| [setup.md](setup.md) | 机器、磁盘、环境、模型、数据准备 | 新机器 / 重装环境 |
| [run.md](run.md) | 七阶段 pipeline、库版 pipeline、参数、训练、评测 | 每次做实验 |
| [library.md](library.md) | 库版 P0 lite：profile、划分、指标、消融、产物、验证边界 | 跑库版 / 改库方法 |
| [verification_checklist.md](verification_checklist.md) | 整套方法的技术细节核验清单：231 条，按组件给代码位置、期望值与验证命令 | 改代码 / 复现 / 评审前逐条核验 |
| [data.md](data.md) | 数据目录、文件格式、模式矩阵、预处理 | 找文件 / 加数据集 |
| [operations.md](operations.md) | 排错、资产保留、缩容、恢复 | 出问题 / 收尾 |
| [hf_data_upload.md](hf_data_upload.md) | 把非公开数据打包传到私有 Hugging Face 库的执行步骤和备用传输方式 | 向合作者交付数据 |
| [analysis/](analysis/) | Gate A、Gate B、T1/T2 的实测报告 | 想复现结论 |
| [analysis/lib_r1_rerun.md](analysis/lib_r1_rerun.md) | r1 重跑：假设路由、digest 水平门、crossfit S4 与 Gate A 重判 | 查 I5/I6/I7 的验收数字 |
| [analysis/lib_r2_gate_a_and_sft.md](analysis/lib_r2_gate_a_and_sft.md) | r2 实测：IMP-019 修复后的全量 Gate A（含零模型与 `system` 放置）、S4、SFT 与三方对照 | 查 P0 lite 闭环最终结果 |
| [analysis/lib_p1_knowledge_and_sft.md](analysis/lib_p1_knowledge_and_sft.md) | P1 实测：实体归因与拓扑特征、30/30 CPU 规则门、47 维路由、S4/B4 与 SFT 三方对照 | 查 P1 知识层与 SFT 实测结果 |
| [analysis/lib_p2_r1_evolution.md](analysis/lib_p2_r1_evolution.md) | P2 演化与收尾实测：第 1 轮回滚、零重训校准卡、`p2_hybrid` 混合 PoE 路由与时间块 OOF | 查 `aiops2022` P2 最终结果与误差定位 |
| [analysis/lib_p2_aiops2021_transfer.md](analysis/lib_p2_aiops2021_transfer.md) | `aiops2021` 5 分类跨数据集迁移实测：同超参 `p2_hybrid` 全链路（S1–S7）与混淆矩阵分析 | 查 `aiops2021` 5 分类终测结果与复现命令 |
| [analysis/cross_domain_and_lofo.md](analysis/cross_domain_and_lofo.md) | 跨数据集迁移与 LOFO 未见故障实测：结果表、设置、数据下载链接 | 查迁移和未见类结果、取实验数据 |
| [analysis/open_world_lofo_route1.md](analysis/open_world_lofo_route1.md) | 开放世界门控与难负例重训的三组 LOFO 实测：检测收益来源、正常样本配比、包络消融、逐类未见结果 | 查门控方案效果、判断要不要继续重训大模型 |
| [analysis/open_world_route1_1_v2_diag.md](analysis/open_world_route1_1_v2_diag.md) | 零重训诊断：新证据摘要、门控裁剪、策略卡的独立作用，aiops2025 `JVM` 日志中的注入痕迹，跨系统重测 | 决定大模型在流水线里的分工、报告 aiops2025 `JVM` 结果前 |
| [analysis/open_world_route2_exploration.md](analysis/open_world_route2_exploration.md) | 开放世界 Route 2：14 个干净折上的新门控、未见类归因、自动策略卡、根因实体，以及验证集共用注入与换天误报的实测 | 查开放世界最终系统与各方向的留弃判决、选方案或用 `D_val` 前 |
| [analysis/open_world_route3.md](analysis/open_world_route3.md) | 开放世界 Route 3：多天正常样本、样例相似度融合、只定位组件的微调，以及原测试集日期捷径的实测 | 训练或评测检测模块前、选未见类归因与根因组件方案时 |
| [analysis/open_world_route4_xfer_rl.md](analysis/open_world_route4_xfer_rl.md) | 开放世界 Route 4：跨系统小样本适应的五方对比与样本效率曲线、GRPO 的得失、多天指标尺度、端到端结果 | 把诊断模型搬到新系统、决定标注多少工单、考虑用 GRPO 前 |
| [analysis/open_world_route6_stage0.md](analysis/open_world_route6_stage0.md) | 开放世界 Route 6 Stage 0：采样预算与均摊调用数 `N_eff`、类型/组件解耦融合（含 `aiops2025` 分类型拆解）、事件级聚合基准 | 查多视角采样开销、类型头与大模型分工边界或对齐外部 Baseline 事件级口径前 |
| [analysis/open_world_route6_baseline1_nezha.md](analysis/open_world_route6_baseline1_nezha.md) | 开放世界 Route 6 Baseline 1：`Nezha`（ESEC/FSE 2023）事件图适配与窗口级/事件级/联合诊断/端到端对比（实现在 `baselines/nezha/`） | 查 `Nezha` 外部基线实测数字与分故障类型归因前 |
| [analysis/open_world_route6_baseline3_baro_tracerca.md](analysis/open_world_route6_baseline3_baro_tracerca.md) | 开放世界 Route 6 Baseline 3：`BARO`（FSE 2024）与 `TraceRCA`（IWQoS 2021）窗口级/事件级/联合诊断/分故障类型与端到端对比（实现在 `baselines/baro/`、`baselines/tracerca/`） | 查统计变点与调用链单模态外部基线实测数字及覆盖率归因前 |
| [analysis/open_world_route6_baseline4_rag_sop.md](analysis/open_world_route6_baseline4_rag_sop.md) | 开放世界 Route 6 Baseline 4：免微调 `Few-Shot RAG + SOP Agent`（`Qwen3.5-9B`）2×2 选型、同融合解码器与单次调用配对对比、分故障类型与端到端实测（实现在 `baselines/rag_sop/`） | 量化参数化跨系统迁移 + 改名微调相对免微调检索提示的净收益前 |
| [analysis/open_world_route6_baseline2_diagfusion.md](analysis/open_world_route6_baseline2_diagfusion.md) | 开放世界 Route 6 Baseline 2：`DiagFusion / Eadro` 关系图注意力网络（目标从头 vs 预训练+微调 + `Eadro` 原生检测头）实测（实现在 `baselines/diagfusion/`） | 查有监督多模态 GNN 跨系统迁移与原生检测头对比前 |
| [analysis/open_world_route6_external_baselines.md](analysis/open_world_route6_external_baselines.md) | 开放世界 Route 6 总报告：Stage 0 + 全部四大类外部基线（`Nezha`、`DiagFusion/Eadro`、`BARO/TraceRCA`、`RAG-SOP`）窗口级/事件级/分故障类型/端到端总表 | 查阅或引用 Route 6 完整同台对比总表时 |
| [analysis/open_world_route5_cont_repair.md](analysis/open_world_route5_cont_repair.md) | 开放世界 Route 5：改名训练与多路融合对继续微调的改进、两个更强基线的配对比较、没有入选的训练配方 | 把诊断模型搬到新系统、决定类型由谁判断、改融合权重前 |
| [analysis/grpo_framework_survey.md](analysis/grpo_framework_survey.md) | P3.0 RLVR 框架调研与 2 卡 dry-run 基准：`ms-swift 4.5.0 GRPO` 选型、非守卫采样池与 ORM 奖励规格 | 查 P3 RLVR 框架与工程规格 |
| [analysis/lib_p3_rlvr_grpo.md](analysis/lib_p3_rlvr_grpo.md) | P3 RLVR 两轮 2 卡 GRPO 实测（`lam1` / `lam2_v2`）、6 个 checkpoint `D_val` 判决、诊断 `D_test` 与回滚归因 | 查 P3 RLVR 完整实验结论与收官口径 |
| [analysis/dataset_audit_and_b8_fix.md](analysis/dataset_audit_and_b8_fix.md) | B8 特征选择性漂移修复（`--drop-unanchored-trace-dur`）、B9 `Tomcat_*` 物理归因、`aiops2025` 7 分类诊断与四数据集去日期审计 | 查跨数据集审计结论、B8 优化与 `LIB_STRIP_DATES=1` 用法 |
| [analysis/lib_p2_aiops2025_transfer.md](analysis/lib_p2_aiops2025_transfer.md) | `aiops2025` 7 分类跨数据集迁移实测（去日期 + `p2_hybrid_clean` 同超参全链路 S0–S7 与混淆矩阵分析） | 查 `aiops2025` 7 分类终测结果与复现命令 |
| [analysis/lib_p2_nezha_transfer.md](analysis/lib_p2_nezha_transfer.md) | `nezha` 3 分类跨数据集迁移实测（去日期 + `p2_hybrid_clean` 同超参全链路 S0–S7 与跨系统泛化分析） | 查 `nezha` 3 分类终测结果与复现命令 |
| [analysis/sft_overfitting_analysis.md](analysis/sft_overfitting_analysis.md) | SFT 过拟合诊断：中间 checkpoint（`125/250`）`D_val`/`D_test` 轨迹与四数据集训练曲线 | 查 epoch 收敛甜点与 `epoch=2` 依据 |
| [analysis/ablation_no_router_guard.md](analysis/ablation_no_router_guard.md) | 无路由信息注入消融（`LIB_HIDE_ROUTER_INFO=1`）：组 A（无 guard）vs 组 B1/B2（有 guard，含零测试先验 `α=0`） | 查路由器导航与 `normal_guard` 独立收益证据 |
| [analysis/emb_knn_strategy_selection.md](analysis/emb_knn_strategy_selection.md) | 冻结 `Qwen3-Embedding-8B` 非参数 kNN 选策略（`Top-2+NORM`，固定库序无分数）在 `aiops2022`/`aiops2021` 的全链路实测与归因拆解 | 查无训练路由器下 LLM 候选内纠错率与跨日召回瓶颈 |
| [../handoff/](../handoff/) | 交接包：精选结果、逐样本 preds、运行日志、复现说明 | 交接 / 换机器 |
| [improvements.md](improvements.md) | IMP-xxx 技术改进记录（设计动机、默认值、验证证据） | 改方法前查先例 |

进度与待办在仓库根的 [`Implement.md`](../Implement.md) §0；本目录只放已完成部分的细节。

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

# 3) 自检
python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2022
bash scripts/checks/smoke_test.sh

# 4) 主实验：库版（阶段 0 → Gate A，通过后继续训练）
bash scripts/pipeline/aiops2022_library_pipeline.sh

# 或者 self_disc 七阶段
bash scripts/pipeline/aiops2022_pipeline.sh
```

时间量级：self_disc 的 SFT ≈ 2 h、合并 ≈ 10 min、评测 1.5–3 h；库版两卡闭环约 7 h（含 S4、SFT、baseline、D_val、报告）。数据合成与 122B 校验取决于是否已有缓存。

---

## 仓库布局

```text
Self-Discovery/
├── docs/                 文档（本目录）
├── config/               数据生成、模型/GPU、上下文预算、库版 profile
├── preprocessing/        证据抽取
├── knowledge/            EG-lite、8 个信号、digest、划分断言
├── library/              库版：strategy、覆盖、路由、S4、演化、评测、gate
├── models/               self_disc / full / free 数据合成，rationalization 拼装
├── helper/               数据集 IO、证据渲染、prompt、采样
├── evaluation/           vLLM 推理与标签解析
├── utils/                LLM / 日志 / 指标 / 时序工具
├── data/                 库版评测集独立入口
├── scripts/
│   ├── env.sh            由 autodl_setup.sh 生成，每个 shell 都要 source
│   ├── setup/            安装与初始化
│   ├── checks/           环境、数据、划分、smoke、V1–V6
│   ├── data/             数据检查与切分
│   ├── analysis/         逐样本诊断
│   ├── eval/             通用评测入口
│   ├── maintenance/      打包、清理、缩容
│   ├── lora/             每个数据集的 LoRA SFT
│   └── pipeline/         端到端流水线
├── dataset/   → /root/autodl-tmp/dataset       软链
├── LLMs/      → /root/autodl-tmp/LLMs          软链
├── checkpoints/ → /root/autodl-tmp/checkpoints 软链
├── results/   → /root/autodl-tmp/results       软链
└── logs/                 运行日志
```

代码只认**仓库根下的相对路径**，所以命令必须在仓库根执行。大文件一律放数据盘，软链由 `scripts/setup/autodl_setup.sh` 创建。

---

## 脚本速查

### 安装与初始化

| 脚本 | 用途 |
|---|---|
| `scripts/setup/autodl_setup.sh` | 建目录、转 LF、写 `scripts/env.sh`、建 conda 环境、建软链、检查 GPU/共享内存/磁盘 |
| `scripts/setup/install_deps.sh` | `mindlog` 环境：torch → 纯 wheel 包 → `flash-attn --no-build-isolation` |
| `scripts/setup/install_swift_env.sh` | `swift` 环境：torch + torchvision、ms-swift、liger-kernel、GDN 快路径依赖 |

### 检查

| 脚本 | 用途 |
|---|---|
| `scripts/checks/check_env.py` | 包、torch/CUDA/sm_120、关键目录 |
| `scripts/checks/check_llm.py` | vLLM 能否起、上下文预算、embedding 编码 |
| `scripts/checks/check_fast_path.py` | GDN 是否走 `fla` Triton 快路径 |
| `scripts/checks/check_flash_attn.py` | 真实前向 + 反向，确认 flash-attn kernel 可执行 |
| `scripts/checks/check_dataset.py` | 原始数据集目录结构与日期文件夹 |
| `scripts/checks/check_prepared.py` | 中间产物齐不齐、该从第几步开始 |
| `scripts/checks/measure_prompt_tokens.py` | prompt 长度分位数，定 `max_model_len` / `MAX_LENGTH` |
| `scripts/checks/smoke_test.sh` | 模型自检 + 数据检查，可选 5 步 SFT |
| `scripts/checks/check_split_manifest.py` | 库版阶段 0 硬门：互斥/包含、每层数量、rollouts 归位、`w` 唯一 |
| `scripts/checks/check_lib_smoke.py` | 库版冒烟：禁标量目标、五组受控 prompt、划分守卫、测试集守卫 |
| `scripts/checks/lib_validation.py` | 算法级验收 V1–V6 |

### 数据与诊断

| 脚本 | 用途 |
|---|---|
| `scripts/data/analyze_dataset_distribution.py` | 类别、日期、独立故障注入数、train/test 泄漏检查 |
| `scripts/data/pick_dataset_file.py` | 按标签集合挑选正确的 dataset 文件 |
| `scripts/analysis/inspect_discovery_failures.py` | discovery 失败样本的原始输出与原因直方图 |
| `scripts/analysis/diagnose_self_disc_eval.py` | 从 `generated_answer.json` 分层诊断格式、预测、证据 |
| `scripts/analysis/diagnose_lib_eval.py` | 库版 `preds_*.jsonl` 的只读诊断：per-type、per-date、混淆矩阵 |
| `scripts/analysis/cascade_gate_a.py` | E→D 级联的 post-hoc 判定 |

### 运行与收尾

| 脚本 | 用途 |
|---|---|
| `scripts/pipeline/*.sh` | 端到端流水线，自动跳过已完成产物 |
| `scripts/pipeline/aiops2022_library_pipeline.sh` | 库版流水线（阶段 0–9，Gate A 之前不训练） |
| `scripts/lora/Qwen3.5-9B-swift-*.sh` | 单数据集 LoRA SFT |
| `scripts/eval/run_eval.sh` | `<tag> <mode>` → 测试集/模型/输出目录 |
| `scripts/maintenance/archive_and_shrink.sh` | 打包不可再生资产、清理可重建大件、算缩容容量 |
| `scripts/free_port.py` | 输出空闲 `MASTER_PORT` |

---

## 三条硬约束

1. **仓库根执行命令**：代码里是 `config/...`、`dataset/...` 这类相对路径。
2. **大文件只放数据盘**：系统盘 30 GB，`scripts/env.sh` 把缓存目录重定向到 `/root/autodl-tmp`；`/LLMs`、`/dataset`、`/checkpoints`、`/results`、`/logs` 均被 `.gitignore` 忽略。
3. **评测与 SFT 的 thinking 模式保持一致**：本流程默认 `--thinking-mode on`；库版测试集只在最终 checkpoint 定稿后评一次。
