# Self-Discovery

用 LLM 与轻量结构化分诊路由协同，从微服务遥测（`metrics / logs / traces`）中完成异常检测（AD）、异常类型归因（ATI）与带证据 ID 溯源的诊断推理。支持 `aiops2022`（4 类）、`aiops2021`（5 类）、`aiops2025`（7 类）与 `nezha`（3 类）。

核心架构包含两条流水线，共用证据层与评测层：
- **库版（现役主线，P0 lite → P1 → P2）**：`EG-lite` / P1 实体与拓扑特征 → P1 规则门与验证卡 → `65% HGB + 35% LogReg` 混合分诊路由与多维 `normal_guard` → S4 离线筛选式目标构建（`crossfit`）→ LoRA SFT → `D_val` / `D_test` 评测。
- **`self_disc`（基线流水线）**：自由采样 → 打分 → 去重 → 聚类 → 挖全局路径 → 重写 SFT 目标（七阶段）。

---

## 四数据集终测总览（`D_test`，主口径按测试集真实负正比加权，单位 `pp`）

| 数据集 | 分类数 | 去日期 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `normal_guard` 省调用 (`lost_tp`) | 实测报告 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `aiops2022` (`p2_hybrid_clean`) | 4 类 | — | `76.42` | `94.03` | `73.91` | `80.28` | `75.4%` (`0`) | [lib_p2_r1_evolution.md](docs/analysis/lib_p2_r1_evolution.md) / [dataset_audit_and_b8_fix.md](docs/analysis/dataset_audit_and_b8_fix.md) |
| `aiops2021` (`p2_hybrid`) | 5 类 | — | `90.78` | `97.40` | `70.63` | `73.83` | `83.0%` (`0`) | [lib_p2_aiops2021_transfer.md](docs/analysis/lib_p2_aiops2021_transfer.md) |
| `aiops2025` (`v2_sft`) | 7 类 | `LIB_STRIP_DATES=1` | `89.18` | `97.45` | `76.00` | `80.10` | `84.4%` (`0`) | [lib_p2_aiops2025_transfer.md](docs/analysis/lib_p2_aiops2025_transfer.md) |
| `nezha` (`p2_hybrid`) | 3 类 | `LIB_STRIP_DATES=1` | `88.64` | `97.00` | `81.82` | `88.13` | `79.5%` (`0`) | [lib_p2_nezha_transfer.md](docs/analysis/lib_p2_nezha_transfer.md) |

关键诊断结论：
- **去路由注入消融**（[ablation_no_router_guard.md](docs/analysis/ablation_no_router_guard.md)）：`LIB_HIDE_ROUTER_INFO=1` 下 `aiops2022` / `aiops2021` 跌至 `65.06/63.81pp` 与 `72.47/56.01pp`，单独叠加 `normal_guard`（含零测试先验 `α=0`）各零损拦掉 12 条 FP（`+3.29 / +3.17pp`）。
- **冻结 Embedding 非参数选策略**（[emb_knn_strategy_selection.md](docs/analysis/emb_knn_strategy_selection.md)）：`LIB_HIDE_ROUTER_INFO=1` 下用冻结 `Qwen3-Embedding-8B` 的 `E4-kNN-Raw-k5-bal` 筛选 `Top-2 + H_NORM`（固定库序、零分数），四组评测候选内纠错率 `83.3%–89.9%`、`[Select]` 较 `Emb Top-1` 高 `+13.0` 至 `+44.6pp`；`aiops2022 D_test` 达 `69.84/66.16pp`（`+B1 guard` `74.04pp`，纯 kNN 仅 `31.88/42.24pp`），`aiops2021 D_test` 因 kNN 跨日召回跌至 `60.1%` 而停在 `66.90/45.41pp`。
- **SFT 过拟合诊断**（[sft_overfitting_analysis.md](docs/analysis/sft_overfitting_analysis.md)）：无崩塌式过拟合，`1.5–2.0 epochs` 进入平台期，新默认 SFT 设为 `NUM_TRAIN_EPOCHS=2`、`SAVE_STEPS=100`。
- **P3 RLVR 结论**（[lib_p3_rlvr_grpo.md](docs/analysis/lib_p3_rlvr_grpo.md)）：强路由卡锚定下四数据集非守卫 `D_val` 的 `pass@8 − greedy` 仅 `+1.44–3.95pp`，两轮 GRPO 均未过显著性 Gate 并回滚。

---

## 跨数据集迁移与未见故障（LOFO）

测试时不给路由结果和 P1 规则卡。单位 pp，`D_test` 原始分布，跨系统为 9 组均值，LOFO 为 3 组均值。

| 方案 | 跨系统 AD F1 | 跨系统类型准确率 | LOFO AD F1 | LOFO 未见类型正确 |
|---|---:|---:|---:|---:|
| GBDT 路由器 | `15.5` | `20.1` | `86.5` | `0.0` |
| 基座 + 策略库 | `24.3` | `37.7` | `24.0` | `25.4` |
| 微调单路径 | `30.1` | `32.5` | `42.3` | `9.5` |
| 微调策略库（2 epoch） | `37.8` | `33.4` | `38.7`（插卡） | `30.4`（插卡） |

策略库能让模型说出没训练过的故障类型，同域检出远不如路由器。结论、逐组结果和数据下载链接见 [docs/analysis/cross_domain_and_lofo.md](docs/analysis/cross_domain_and_lofo.md)。

开放世界门控（路由器 + P1 规则 + 正常包络）放在大模型之前，三组 LOFO 均值：

| 方案（插卡） | AD F1 | 已见类型正确 | 未见类型正确 | 省调用 |
|---|---:|---:|---:|---:|
| GBDT 路由器 | `86.5` | `77.4` | `0.0` | — |
| 门控 + 未微调基座 | `79.0` | `33.3` | `25.4` | `81.9%` |
| 门控 + 难负例重训（`ow`） | `78.7` | `45.9` | `26.1` | `81.9%` |
| 门控 + 正负 1:1 重训（`ow_bal`） | `59.4` | `21.7` | `31.3` | `81.9%` |

检测收益全部来自门控：门控没有拦下的窗口不经大模型、一律判异常，AD F1 也有 `78.8`。重训提高已见类型识别，对未见类型没有可见提升。详见 [docs/analysis/open_world_lofo_route1.md](docs/analysis/open_world_lofo_route1.md)。

修复证据摘要和门控后，未微调基座不重训即可把未见类型正确率提到 `31.9`，仍不能可靠判正常。让路由器负责检测与高置信已见类、大模型只归因其余窗口，三组均值为 AD F1 `86.9`、类型准确率 `57.5`、未见类型正确 `24.1`、省调用 `92.6%`。aiops2025 的 `JVM` 日志含故障注入工具的痕迹，相关数字见 [docs/analysis/open_world_route1_1_v2_diag.md](docs/analysis/open_world_route1_1_v2_diag.md)。

---

## 文档指引

| 文档 | 内容 | 适用场景 |
|---|---|---|
| [Implement.md](Implement.md) | 总进度看板、指标纪律、§0.1 现役结果与 §0.3 可选后续路线 | 先看全局进度与待办 |
| [docs/README.md](docs/README.md) | 文档总索引与全部脚本速查 | 查任意文档/脚本入口 |
| [docs/design.md](docs/design.md) | 系统分层、数据流、两条流水线与 gate 口径 | 理解整体架构 |
| [docs/setup.md](docs/setup.md) | 机器、磁盘、环境、模型与数据准备 | 新机器 / 装环境 |
| [docs/run.md](docs/run.md) | `self_disc` 与库版端到端命令与参数 | 跑实验 / 复现 |
| [docs/verification_checklist.md](docs/verification_checklist.md) | 方法核验清单与技术细节对照 | 评审 / 复现核验 |
| [docs/library.md](docs/library.md) | 库版方法细节：划分、路由、P1 规则、演化、验证边界 | 改库版方法 |
| [docs/data.md](docs/data.md) | 数据目录、字段格式与预处理 | 找文件 / 接新数据集 |
| [docs/operations.md](docs/operations.md) | 排错、资产保留、缩容与恢复 | 运维 / 清理磁盘 |
| [docs/improvements.md](docs/improvements.md) | `IMP-001` 至 `IMP-032` 技术改进记录 | 查历史改动与证据 |
| [docs/analysis/](docs/analysis/) | 全部实测分析报告（迁移、消融、audit、RLVR、过拟合） | 查数字与复现命令 |

---

## 代码导航

```text
config/         datagen_config.yaml, io_dataset_definitions.json, lib_2gpu.yaml (profile/超参)
preprocessing/  各数据集证据抽取脚本 (<ds>_extract_context_evidence.py)
helper/         数据集 IO、证据渲染、Prompt 模板与采样 (<ds>_{io,evidence,sampling}.py, prompt.py)
knowledge/      signals.py (四数据集指标/日志/Trace 解析与 P1 特征), eg_lite.py (EG/digest/开关)
library/        库版核心：split / strategy / knowledge_rules / router / router_fit / emb_selector /
                build_initial_library / build_sft_targets / evolve / eval_final / metrics / bootstrap
models/         self_disc / full / free 数据合成与 rationalization 拼装
evaluation/     evaluate_{qwen,llama,mistral}_models.py (vLLM 评测)
utils/          LLM 客户端、日志、指标、时序工具
scripts/
  setup/        autodl_setup.sh, install_deps.sh, install_swift_env.sh
  checks/       check_env.py, check_prepared.py, check_split_manifest.py, check_lib_smoke.py, lib_validation.py
  pipeline/     <ds>_pipeline.sh, aiops2022_library_pipeline.sh
  lora/         Qwen3.5-9B-swift-{aiops21,aiops22,aiops25,nezha,grpo}.sh (默认 2 epoch, save_steps=100)
docs/           设计、方法、运行手册与全部实测分析报告
```

---

## 最短路径与常用环境变量开关

```bash
cd /root/autodl-tmp/proj/Self-Discovery
bash scripts/setup/autodl_setup.sh
source scripts/env.sh

conda activate "$MINDLOG_ENV" && bash scripts/setup/install_deps.sh
conda activate "$SWIFT_ENV"   && bash scripts/setup/install_swift_env.sh

# 自检
python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2022
python scripts/checks/check_lib_smoke.py

# 库版主实验
bash scripts/pipeline/aiops2022_library_pipeline.sh

# self_disc 七阶段基线
bash scripts/pipeline/aiops2022_pipeline.sh
```

常用控制开关：
- `LIB_P1_MODE=1`：启用 `digest-p1` 与 P1 规则验证卡；
- `LIB_STRIP_DATES=1`：剥离 `YYYY-MM-DD` 日历日期（保留 `HH:MM:SS` 与相对时间对齐，跨系统/纯异常日数据集必开）；
- `LIB_HIDE_ROUTER_INFO=1`：消融开关，彻底移除 Prompt 中 `p1-router` 概率行与 `[Verify]` 中 `router=` 锚点，并在 S4 使用 `select_mode=self` 自主盲解；
- `--drop-unanchored-trace-dur`（`library.router_fit`）：剔除跨日漂移的 4 个无锚定 trace 时延特征（`IMP-028`）；
- `--emb-routes <json>`（`library.build_sft_targets` / `library.eval_final`）：用 `python -m library.emb_selector` 导出的冻结 Embedding 候选集（`top2_plus_norm`，固定库序渲染、零分数）替代训练路由选策；
- `NUM_TRAIN_EPOCHS=2 SAVE_STEPS=100`：S5 LoRA SFT 默认配置（`scripts/lora/Qwen3.5-9B-swift-{aiops21,aiops22,aiops25}.sh`）。

所有命令都在仓库根目录执行。数据、权重、checkpoint 与 `results/` / `logs/` 通过软链放在 `/root/autodl-tmp`，均已被 `.gitignore` 忽略。
