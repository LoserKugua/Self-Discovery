# 交接包

这个目录是给接手的人用的：代码之外，只保留能复算结论的小体积结果与运行日志。大权重、原始数据集、vLLM 评测中间集不在这里。

## 先读什么

1. [../docs/design.md](../docs/design.md)：系统分层、数据划分、两条流水线、指标与 gate。
2. [../docs/README.md](../docs/README.md)：最短路径与文档索引。
3. [../Implement.md](../Implement.md) §0：当前进度、已完成项、TODO。
4. [results/lib_r0/README.md](results/lib_r0/README.md)：这一轮 r0 的结果包与复算命令。
5. [../docs/analysis/](../docs/analysis/)：Gate A、Gate B、T1/T2 的实测报告。

## 当前状态

| 项 | 结果 |
|---|---|
| Gate A | 失败（H2/H3 未过） |
| Gate A-cascade（E→D） | 通过：`ad_f1 71.86pp`、`ati_macro_f1 54.21pp` |
| Gate B | 失败：测试集库版 `30.70pp` vs baseline `67.39pp` |
| r0 重建（本轮 T1/T2 用） | S4 `596/960`；D_val self `71.88pp`、forced `78.21pp` |
| T1-A（class 概率阈值） | 无增益：`tau=0.0601`，self `+0.15pp`（`P=0.544`） |
| T1-B（证据 stage-1） | AD `+5.00pp`（`P=0.979`）、FP 86→53，但 ATI `−5.00pp`，未过四元组谓词 |
| T2（库块消融） | `system`/`top2`/`top4` 在 D_val self 过四元组谓词；`system +4.06/+8.04pp`，`top2 +2.39/+10.81pp` |

这些数字的来源、口径与 bootstrap 见 [../docs/analysis/lib_p0_lite_t1_t2.md](../docs/analysis/lib_p0_lite_t1_t2.md)。Gate A/B 的原始产物在归档轮已清理，只剩报告；本轮没有跑测试集。

## 结果包

`results/lib_r0/`（约 24 MB）包含：

- `preds/`：所有 D_val 逐样本预测（baseline、system/top2/top4、calibrated、stage1、two-call）。
- `metrics_*.json`：四元组、per-type、per-date、select agreement。
- `calibration.*`、`stage1_*`、`t2_ablation_val.*`、`two_call_val.json`：T1/T2 的判定与 bootstrap。
- `compressed/`：覆盖矩阵、S4 盲解/GT、596 条 SFT 目标（gzip）。
- `dval_generated/`：probe/baseline/system/top2 的 D_val 原始回答（gzip）。
- `run_meta.json`、`split_manifest.json`、`library_it0.json`、`router.json`、`rules.json`、`sft_stats.json`、`checkpoint_manifest.json`。
- `report.md`：`library.report` 的 D_val 报告。

复算：

```bash
RUN=handoff/results/lib_r0
python -m library.metrics --preds "$RUN/preds/preds_val_self.jsonl"
python -m library.calibrate --probe "$RUN/preds/preds_probe_self.jsonl" \
    --target val_self:"$RUN/preds/preds_val_self.jsonl" --out-dir /tmp/cal
python -m library.eval_variants --stage summarize --run-dir "$RUN"
```

## 跨数据集迁移与 LOFO

`results/xfer_lofo/` 按运行目录存放指标、逐样本预测（只有样本号和标签）、划分清单、策略库、路由器、训练 loss 曲线和 Slurm 脚本。`logs/xfer_lofo/` 是作业日志，只保留进度、指标和报错行。

带遥测原文或模型输出的文件不入库：证据、rollouts、SFT 训练文本、评测中间集、生成结果和 LoRA 权重。它们在 [Google Drive 下载链接](https://drive.google.com/drive/folders/1AwVFRerZCzPtBoOdv8Gx0j13zhyOyqPq)里。结果表和结论见 [../docs/analysis/cross_domain_and_lofo.md](../docs/analysis/cross_domain_and_lofo.md)。重新导出：

```bash
python3 bq_workspace/export_results.py
```

## 开放世界门控（Route 1）

`results/open_world/` 存放三组 LOFO 两种训练集的指标、逐样本预测（只有样本号和标签）、门控参数、P1 规则、策略库、S4 统计和 Slurm 脚本；`ow_report.json` 是全部方案与门控组合的汇总，`ow_bootstrap.json` 是配对 bootstrap。结论见 [../docs/analysis/open_world_lofo_route1.md](../docs/analysis/open_world_lofo_route1.md)。

## 开放世界零重训诊断（Route 1.1）

`results/open_world_v2/` 存放修复后提示词的基座预测、两组对照、跨系统重测、门控参数和 Slurm 脚本；`ow_v2_diag.json` 是全部组合的汇总。结论见 [../docs/analysis/open_world_route1_1_v2_diag.md](../docs/analysis/open_world_route1_1_v2_diag.md)。

## 日志

| 日志 | 内容 |
|---|---|
| `logs/aiops2022_lib_2gpu_20261210_101144.log` | 划分、EG、typing、初始库挖掘、D_probe 覆盖矩阵、路由 |
| `logs/aiops2022_lib_2gpu_20261210_112916.log` | S4 盲解、GT 兜底、SFT、D_val、probe、T1 校准 |
| `logs/t1t2_run.out` | 裁剪版 pipeline 的完整 stdout，含 OOM、V4 拒绝、`profile_get` 等问题的原始报错 |
| `logs/t1_val_classprob.out` | D_val 带 `--class-prob` 的重跑 |
| `logs/t2_ablation.out` | T2 三个变体与两次调用的评测输出 |
| `logs/pipeline_2gpu_clean.log` | 归档轮的 r0 全流程（Gate B 之前） |
| `logs/lib_test_final.log` | 归档轮的测试集评测（Gate B 的 `30.70pp`） |
| `logs/lib_ablation4.log` / `logs/lib_cover_probe4.log` | `digest-lite-4` 的五组消融与 D_probe 覆盖矩阵 |

这些日志是原始文本，没有做脱敏；里面只有路径、指标和模型输出，没有凭据。

## 不在这里的东西

- **merged 权重**（18 GB/个）：用 `swift export --use-hf true --adapters <checkpoint> --merge_lora true` 从 adapter 重建。
- **LoRA adapter**（58 MB）：`checkpoint_manifest.json` 记录路径与 SHA256；本机归档在 `/root/autodl-tmp/keep/lib_p0_lite_r0_adapter/`，不进 git。
- **`eval_data/`**（99 MB）：`python -m library.eval_final --build-only --split val --mode both` 可重建。
- **`eg.jsonl` / `typed_rollouts.jsonl`**：CPU 重算，约 1 分钟。
- **原始数据与模型**：`dataset/`、`LLMs/` 不在仓库；按 [../docs/setup.md](../docs/setup.md) 准备。
- **D_val 的其它变体原始回答**（top4、two-call 等）：只有 preds；需要原文时按 `run.md` 重跑对应变体。

## 复现整轮

```bash
cd <repo>
bash scripts/setup/autodl_setup.sh && source scripts/env.sh
python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2022

# 重建 r0（跳过 Gate A/消融/baseline/外循环）
SKIP_VALIDATION=1 SKIP_VAL_COVER=1 SKIP_ABLATION=1 SKIP_GATEA=1 \
SKIP_BASELINE=1 SKIP_OUTER=1 SKIP_REPORT=1 \
bash scripts/pipeline/aiops2022_library_pipeline.sh

# T1 + T2
python -m library.eval_final --split probe --mode self --model <merged> --class-prob
python -m library.calibrate --probe results/lib/r0/preds_probe_self.jsonl \
    --target val_self:results/lib/r0/preds_val_self.jsonl
for V in system top2 top4; do
  python -m library.eval_final --split val --mode both --model <merged> \
      --prompt-variant $V --class-prob
done
python -m library.eval_variants --stage two-call --split val --model <merged> --class-prob
python -m library.eval_variants --stage summarize --split val
```

## 开放世界 Route 2

`results/open_world_route2/` 是干净折实验的结果包，报告见 [../docs/analysis/open_world_route2_exploration.md](../docs/analysis/open_world_route2_exploration.md)：

- `frozen.json`：测试前写定的门控、融合规则、实体模型和卡片方案。
- `final.json`：每折、每个数据集和汇总的点估计、置信区间与配对差。
- `gate_selection*.json`、`system_selection*.json`：选择依据；`_gcv` 是按注入分组的口径。
- `arms_*.json`、`sft_*.json`、`cards/`、`crossday/`：提示词对比、微调、自动卡片全文与得分、换天误报。
- `preds/`：逐样本预测，以及测试集的路由概率与新颖度，只有样本号、标签和数值。
- `slurm/`：作业脚本，运行前替换 `<user>` 与 `<account>`。LoRA 权重和模型原始回答不入库。

## 开放世界 Route 3

`results/open_world_route3/` 是结果包，报告见 [../docs/analysis/open_world_route3.md](../docs/analysis/open_world_route3.md)：

- `frozen.json`：测试前写定的门控、融合规则与组件模型。
- `final.json`：每折与汇总的点估计、置信区间、配对差；`folds.*.fresh` 是新日期误报。
- `gate_selection_gcv_per_dataset.json`、`system_selection_gcv.json`、`entity_val.json`：选择依据；`entity_test.json` 是组件定位的测试结果。
- `preds/`：逐样本预测，以及测试集和新日期的路由概率与新颖度，只有样本号、标签和数值。
- `slurm/`：作业脚本，运行前替换 `<user>` 与 `<account>`。

## 开放世界 Route 4

`results/open_world_route4/` 是跨系统小样本适应的结果包，报告见 [../docs/analysis/open_world_route4_xfer_rl.md](../docs/analysis/open_world_route4_xfer_rl.md)：

- `frozen.json`：测试前写定的门控、各方法变体和作答方式。
- `eval_dev.json`、`eval_test.json`：各方法的点估计、置信区间、各套工单分数、配对差、按组件和按应用的拆分；`k0` 表示全部注入。
- `system_dev.json`、`system_test.json`：端到端结果。`detector.json`：单天与多天指标尺度的检测对比。`reward_spread.json`：组内奖励差异。
- `gate_selection_gcv_per_dataset.json`：门控的选择依据。
- `grpo_training.json`：每次 GRPO 的步数、单步秒数、截断率和奖励。
- `preds/`：逐样本的类型与前三个组件，以及各套工单检测器的分数，只有样本号、标签和数值。`tickets.json` 是每次适应所用工单的窗口编号。
- `slurm/`：作业脚本与运行清单，运行前替换 `<user>` 与 `<account>`。LoRA 权重和模型原始回答不入库。

## 开放世界 Route 5

`results/open_world_route5/` 是改进继续微调的结果包，报告见 [../docs/analysis/open_world_route5_cont_repair.md](../docs/analysis/open_world_route5_cont_repair.md)：

- `frozen.json`：测试前写定的配方、解码器、主指标和代码哈希。
- `eval_held.json`、`eval_test.json`：各配方与解码器的点估计、置信区间、配对差和按工单数的拆分。
- `baselines_held.json`、`baselines_test.json`：与“路由器判类型 + 继续微调定位组件”和只用小模型的配对比较。
- `system_held.json`、`system_test.json`：端到端结果。
- `preds/`：五个系统逐样本的类型与前三个组件，只有样本号和标签。
- `slurm/`：作业脚本与运行清单，运行前替换 `<user>` 与 `<account>`。LoRA 权重和模型原始回答不入库。

## 开放世界 Route 6

`results/open_world_route6/` 存放外部基线与效率补全分析结果（基线代码独立在 `baselines/<name>/` 二级子目录，共享适配器与评测工具在 `baselines/` 根下）：

- `stage0_summary.json`：本地 CPU 复算的采样预算与均摊调用数 `N_eff`、类型/组件解耦融合（`held`、`D_test` 纯归因与端到端、`aiops2025` 分类型拆解）以及事件级（`injection_id` 聚合）基准；报告见 [../docs/analysis/open_world_route6_stage0.md](../docs/analysis/open_world_route6_stage0.md)。
- `nezha_frozen.json`、`nezha_summary.json`、`preds/nezha_test_*.jsonl.gz`：Baseline 1 `Nezha`（ESEC/FSE 2023）冻结超参、留出核查、窗口级/事件级/联合诊断/分故障类型与端到端结果；报告见 [../docs/analysis/open_world_route6_baseline1_nezha.md](../docs/analysis/open_world_route6_baseline1_nezha.md)。
- `baseline3_frozen.json`、`baseline3_summary.json`、`preds/{baro,tracerca}_test_*.jsonl.gz`：Baseline 3 `BARO`（FSE 2024）与 `TraceRCA`（IWQoS 2021）冻结超参、留出核查、调用链覆盖率、窗口级/事件级/联合诊断/分故障类型与端到端结果；报告见 [../docs/analysis/open_world_route6_baseline3_baro_tracerca.md](../docs/analysis/open_world_route6_baseline3_baro_tracerca.md)。
- `rag_sop_frozen.json`、`rag_sop_summary.json`、`preds/rag_sop_test_*.jsonl.gz`：Baseline 4 免微调 `Few-Shot RAG + SOP Agent`（`Qwen3.5-9B`）2×2 选型、格式/token 账本、窗口级/事件级/联合诊断/分故障类型与端到端结果；报告见 [../docs/analysis/open_world_route6_baseline4_rag_sop.md](../docs/analysis/open_world_route6_baseline4_rag_sop.md)。
- `diagfusion_frozen.json`、`diagfusion_summary.json`、`preds/diagfusion_test_*.jsonl.gz`：Baseline 2 `DiagFusion / Eadro` 关系图注意力网络（`Target-Only` vs `Pretrain+FT` 与 `Eadro` 原生检测头）冻结超参、窗口级/事件级/联合诊断/分故障类型与端到端结果；分项报告见 [../docs/analysis/open_world_route6_baseline2_diagfusion.md](../docs/analysis/open_world_route6_baseline2_diagfusion.md)，总报告见 [../docs/analysis/open_world_route6_external_baselines.md](../docs/analysis/open_world_route6_external_baselines.md)。

## 交接时注意

- 数据、权重、checkpoint、`results/`、`logs/` 在 `.gitignore` 里；只有本目录与 `docs/analysis/` 的精选结果进 git。
- 测试集纪律：一个 phase 只评一次，且必须对应最终 checkpoint；`TestEvalGuard` 会拒绝第二次。
- `results/`、`checkpoints/`、`LLMs/`、`dataset/` 是数据盘软链；换机器后先跑 `scripts/setup/autodl_setup.sh`。
- 本轮修过的四个阻塞问题写在 [../docs/operations.md](../docs/operations.md) §9：阶段 2 OOM、`ApplicabilityPredicate.reason`、pipeline `profile_get` 的 `"None"`、V4 的 `select_primary` 类型名。
