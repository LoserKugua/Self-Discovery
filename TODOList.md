# Route 6 远端修复与全口径对齐重跑计划

本文件交接 Route 6 的剩余修复、远端多天尺度对齐重跑与一键汇总脚本任务。全部四大外部 Baseline（`Nezha`、`DiagFusion/Eadro`、`BARO/TraceRCA`、`RAG-SOP`）与 Stage 0 的代码框架、单元测试与本机首版实测已完成并随本提交入库；远端执行方**无需重写基线框架**，只需修复已定位问题、在完整多天数据环境下重跑对齐，并补齐一键重跑与总表生成脚本。所有命令在仓库根执行。

---

## 1. 已完成项（本机已完成并入库）

### 1.1 代码与目录结构
外部基线独立放在 `baselines/` 二级子目录（`library/` 仅保留策略库与演化代码），全部模块已通过 `compileall`、`--selftest` 与 `check_lib_smoke.py`（新建/修改文件零告警）：

- **共享适配器与评测原语**：
  - `baselines/data_adapter.py`：统一脱敏（`strip_injection_logs` + `strip_calendar_dates`）、`800` 条 `D_tr` 正常窗口与 `held/D_test` 逐 ID 对齐（自动优先读取远端 `results/lib/r4/data/<ds>/extra_records.jsonl`）。
  - `baselines/eval_utils.py`：注入聚类、双端/严格口径打分、倒数排名事件级聚合、按 `injection_id` 分层配对 bootstrap、Route 5 票数子采样。
- **五大独立基线子包**：
  - `baselines/nezha/`（Baseline 1：`Nezha` ESEC/FSE 2023 多模态事件图对比定位）
  - `baselines/diagfusion/`（Baseline 2：`DiagFusion` TSC 2023 / `Eadro` ICSE 2023 无组件名稠密多关系 GAT + 原生检测头）
  - `baselines/baro/`（Baseline 3a：`BARO` FSE 2024 `median/IQR/MAD` + 序列内中位数变点跳变）
  - `baselines/tracerca/`（Baseline 3b：`TraceRCA` IWQoS 2021 纯调用链异常项集 `JI × IS`）
  - `baselines/rag_sop/`（Baseline 4：免微调 `LLMs/Qwen3.5-9B` `Few-Shot RAG + SOP Agent`，含物理/Embedding 检索、匿名化、prefix cache 友好的仅目标窗改名与 Route 5 三小模型融合）
- **调度与评测脚本**：
  - `scripts/analysis/open_world_route6_stage0.py`
  - `scripts/analysis/open_world_route6_nezha.py`
  - `scripts/analysis/open_world_route6_diagfusion.py`
  - `scripts/analysis/open_world_route6_baseline3.py`
  - `scripts/analysis/open_world_route6_rag_sop.py`

### 1.2 本机首版结果与报告（供远端重跑后逐项对照）
- 结果归档：`handoff/results/open_world_route6/`（含 `stage0_summary.json`、`{nezha,diagfusion,baseline3,rag_sop}_{frozen,summary}.json` 与 `preds/*_test_*.jsonl.gz`）。
- 报告文档：`docs/analysis/open_world_route6_{stage0,baseline1_nezha,baseline2_diagfusion,baseline3_baro_tracerca,baseline4_rag_sop,external_baselines}.md`。

**本机首版 4 组迁移窗口级宏平均速查（`Entity@1 / Type / Joint`）**：

| 系统 | `k=1` | `k=3` | `k=5` | `k=10` | `all` |
|---|---:|---:|---:|---:|---:|
| `TraceRCA+stat_type` | `28.0 / 67.2 / 17.4` | `28.0 / 75.3 / 18.5` | `28.0 / 81.6 / 21.3` | `28.0 / 87.3 / 22.9` | `28.0 / 87.7 / 23.1` |
| `BARO+stat_type` | `62.0 / 67.2 / 43.3` | `62.0 / 75.3 / 45.9` | `62.0 / 81.6 / 50.3` | `62.0 / 87.3 / 53.3` | `62.0 / 87.7 / 52.8` |
| `Nezha+stat_type` | `66.0 / 67.2 / 49.0` | `66.0 / 75.3 / 51.2` | `66.0 / 81.6 / 55.5` | `66.0 / 87.3 / 58.9` | `66.0 / 87.7 / 59.9` |
| `RAG-SOP greedy` | `76.0 / 53.6 / 45.5` | `73.1 / 52.3 / 42.7` | `73.9 / 50.4 / 42.2` | `73.6 / 50.9 / 41.7` | `73.0 / 53.4 / 42.1` |
| `RAG-SOP fused` | `78.0 / 60.6 / 51.4` | `79.0 / 70.2 / 58.6` | `80.2 / 73.3 / 61.4` | `80.8 / 75.4 / 64.0` | `80.8 / 78.4 / 64.5` |
| `DF target` | `74.4 / 59.3 / 50.5` | `76.7 / 68.3 / 56.9` | `75.0 / 72.0 / 57.9` | `77.0 / 77.6 / 63.1` | `80.1 / 83.3 / 67.6` |
| `DF pretrain+ft` | `71.4 / 63.8 / 47.5` | `77.6 / 70.1 / 58.6` | `78.1 / 73.4 / 61.0` | `80.4 / 79.4 / 68.6` | `79.5 / 81.5 / 67.2` |
| `no LLM` | `77.3 / 67.2 / 53.9` | `78.1 / 75.3 / 59.9` | `75.4 / 81.6 / 62.6` | `75.9 / 87.3 / 66.6` | `76.2 / 87.7 / 66.6` |
| `cont greedy` | `75.4 / 60.9 / 50.0` | `74.1 / 62.5 / 48.8` | `77.6 / 67.5 / 55.4` | `78.6 / 66.5 / 54.5` | `81.8 / 74.1 / 64.0` |
| `ren fused` | `79.3 / 68.4 / 58.2` | `82.8 / 75.7 / 64.8` | `83.6 / 78.2 / 66.6` | `84.8 / 81.4 / 70.2` | `86.5 / 84.2 / 73.7` |
| `ren+stat_type` | `79.3 / 67.2 / 56.6` | `82.8 / 75.3 / 63.9` | `83.6 / 81.6 / 69.2` | `84.8 / 87.3 / 75.3` | `86.5 / 87.7 / 76.3` |

---

## 2. 远端必须修复的问题与补齐项

原则：先修代码并完成全部 `--selftest`，全部超参/设计选型**只在 `aiops2022 held` 上冻结**，最后一次性重跑 `D_test`。禁止看 `D_test` 后事后调参。

### 2.1 修复 1（高优）：`Nezha` 日志模板漏掩码混合字母数字 token（致 `aiops2025 DISK = 0.0`）

- **问题根因**：[baselines/nezha/model.py](baselines/nezha/model.py) 中的 `log_template()` 仅使用 `\b\d+(?:\.\d+)?\b` 掩码纯数字，未掩码币种金额或混合 ID token（如 `cad1166`、`jpy259356`、`usd482`）。在 `aiops2025 DISK` 上，`paymentservice` / `checkoutservice` 的正常 `INFO` 日志因此被误判为稀缺模板并叠加上游 `shippingservice` 时延抖动，将目标宿主机 `aiops-k8s-08` 的 `NodeFilesystem.UsageRate` 挤出 Top-1（得分 `0.0 / 50.0`）。
- **修复要求**：
  1. 升级 `log_template()`：对含数字的混合字母数字 token 统一掩码（例如 Drain3 风格或正则覆盖 `\b[a-z]{1,8}\d+[a-z0-9_-]*\b` 与 `\b\d+[a-z]+[a-z0-9_-]*\b`，保留错误类名语义），同时检查是否误伤合法异常关键词或端口号。
  2. 在 `baselines/nezha/model.py` 的 `selftest()` 中新增回归用例：构造含随机币种金额（`cad1166`、`jpy259356`）`INFO` 日志与宿主机磁盘使用率突增并存的合成窗口，断言宿主机仍命中 `Top-1`。
  3. 仅在 `aiops2022 held` 上重新执行 `open_world_route6_nezha.py --select-held` 冻结 `nezha_frozen.json`，再运行 `--eval-test` 更新 `nezha_summary.json` 与 `preds/nezha_test_*.jsonl.gz`；在报告中对比修复前后 `aiops2025 DISK` 与 4 组宏平均变化。

### 2.2 修复 2（高优）：按远端多天正常尺度与 `extra_records.jsonl` 全量重跑对齐

- **问题根因**：本机缺少 `results/lib/r4/data/<ds>/extra_records.jsonl` 与多天 `metric_norm_stats.json`，因此本机运行 `aiops2021` 与 `aiops2025` 时使用的是单/双天 `800` 条正常窗口与尺度（`nezha` 已 143/143 完全一致）。本机 `RAG-SOP` 的 `k=5, s0` 本地 `no LLM` 对齐率：`aiops2021 127/143 (E@1)` / `135/143 (Type)`、`aiops2025 107/125` / `115/125`、`nezha 143/143` / `143/143`。
- **对齐要求**：
  1. 远端启动前校验 `results/lib/r4/data/{aiops2021,aiops2022,aiops2025,nezha}/{split_manifest.json,metric_norm_stats.json}` 与多天 `extra_records.jsonl`（至少 `aiops2021` 与 `aiops2025`）均存在。
  2. 清理本机旧缓存或由重跑开关触发重建：`results/lib/r6/diagfusion/graphs/*.pkl`、`results/lib/r6/rag_sop/`（保留已确认无误的格式逻辑，重建图与提示词以采用多天尺度）。
  3. 确认 `baselines/data_adapter.py` 与 `baselines/rag_sop/retriever.py` 读取远端多天 `800` 条正常窗口及多天 `metric_norm_stats.json`；重跑 `Nezha`、`BARO`、`TraceRCA`、`DiagFusion/Eadro`、`RAG-SOP`。
  4. **强制对齐断言**：重跑后 `RAG-SOP` 评测中本地 `no LLM`（或直接复用 `results/lib/r5/ranker/test/`、`results/lib/r5/types/test/`）与 `handoff/results/open_world_route5/preds/test_<ds>.jsonl.gz` 必须达成 **`100.0%` 一致**（`aiops2021 143/143`、`aiops2025 125/125`、`nezha 143/143`）。

### 2.3 补齐 3（高优）：Stage 0 补全 `N ∈ {3, 5, 9}` 精确采样预算曲线

- 在远端执行：
  ```bash
  python scripts/analysis/open_world_route6_stage0.py \
      --raw-r5-root results/lib/r5 \
      --out handoff/results/open_world_route6/stage0_summary.json
  ```
- 补齐 `N = 1, 3, 5, 9, 11, 19` 的 `Entity@1 / Entity@3 / Type / Joint` 与均摊调用次数 `N_eff`，以及 `N = 3, 5` 下纯原提示词采样投票 vs 含改名视角的对照；同步更新 `docs/analysis/open_world_route6_stage0.md`。

### 2.4 补齐 4（中优）：`DiagFusion / Eadro` 原生检测头补充 `FRESH_DAYS` 换天误报率

- 本机缺少 `FRESH_DAYS` 原始正常窗口 JSONL（`aiops2021` 1,200 窗、`aiops2025` 1,600 窗）。
- 远端已具备该数据：在 `open_world_route6_diagfusion.py` 中接入 `FRESH_DAYS` 构图（同样严格去日期与去注入日志），评估 `Eadro` 原生检测头的 `fresh_FPR`，与 Route 4 冻结多天门控并列汇报。重点核验 `Eadro` 在 `aiops2021` 上的高检出率（本机 `95.8% / AD_F1 90.2`）在换天漂移下是否保持低误报。

### 2.5 补齐 5（中优）：`BARO` 官方 `BOCPD` 与当前 `RobustScorer` 在 `aiops2022 held` 对照核查

- 在独立环境或现有环境安装/参照 `phamquiluan/baro`（或 `RCAEval`）的原生 `BOCPD` 分支，**仅在 `aiops2022 held`** 上与当前 `baselines/baro/`（`median/IQR/MAD + 序列内中位数变点跳变`）对比。
- 若 1 分钟短窗口下 `BOCPD` 明显退化，保留当前更强版本写入 `baseline3_frozen.json`，并在 `docs/analysis/open_world_route6_baseline3_baro_tracerca.md` 记录实测对比数字。若 `BOCPD` 胜出，则用其冻结并重跑 `D_test`。

### 2.6 补齐 6（中优）：`RAG-SOP` 远端 `aiops2022 held` 精确工单对齐复核

- 本机因清单顺序差异，`seed 77` 抽样与 `held_aiops2022` 存在 8 次注入重叠，脚本自动回退到严格不重叠的 `129` 条工单。
- 远端在 `results/lib/r4` 完整环境下复核精确 `25-22-k5-s0` 留出选型（零重叠断言），确认 `phys_orig` 胜出结论（或更新冻结配置）后再跑 `D_test`（`cot`、`cot-draws`、`views`）。

### 2.7 保持口径纪律
- `TraceRCA` 保持纯调用链原生算法，不添加针对宿主机或缺失 Span 的人工补丁；在分故障类型表与总表中持续配对汇报 `trace_gold_cov` 与覆盖子集成绩。
- 报告中保留全部外部基线局部胜出项（如 `BARO` 在 `aiops2025 CODE_ERROR`、`RAG-SOP` / `DF pretrain+ft` 在 `nezha CODE_ERROR` 与 `nezha` 端到端 `all`）。

---

## 3. 一键重跑与总表自动生成脚本（交由远端执行方编写）

新建脚本遵循 `AGENTS.md` 约定：`argparse` CLI、阶段幂等（已存在产物跳过，`FORCE_R6=1` 强制重跑）、禁止使用触发 `check_lib_smoke.py` `no_scalar_objective_naming` 的 `*score*` 标识符。

1. **一键端到端重跑脚本**：`scripts/pipeline/open_world_route6_rerun_all.py`（及可选 `.sh` / Slurm 提交包装放入 `handoff/results/open_world_route6/slurm/`）：
   - 前置校验：检查 `results/lib/r4/data/<ds>/`（含 `extra_records.jsonl`、`metric_norm_stats.json`）、`results/lib/r5/`、`LLMs/Qwen3.5-9B`、`LLMs/Qwen3-Embedding-8B` 存在；缺失则返回非零并打印修复命令。
   - 参数支持：`--force`（对应 `FORCE_R6=1` 清理 `results/lib/r6/` 缓存并重跑）、`--skip-rag-infer`（仅 CPU 复算阶段）、`--stages stage0,nezha,baseline3,diagfusion,rag_sop,master`、`--gpus 0,1`。
   - 执行顺序与门禁：先跑 `compileall` 与全部 `baselines.* --selftest` → Stage 0 (`--raw-r5-root results/lib/r5`) → Baseline 1 (`Nezha`, `--all`) → Baseline 3 (`BARO + TraceRCA`, `--all`) → Baseline 2 (`DiagFusion/Eadro`, `--audit --select-held --eval-test`, 含 `FRESH_DAYS`) → Baseline 4 (`RAG-SOP`, `--select-held` → `--prep-test` → 双卡并行 `--infer-test` → `--eval-test`) → 自动调用总表脚本。
2. **总表自动生成脚本**：`scripts/analysis/open_world_route6_master_table.py`：
   - 直接读取 `handoff/results/open_world_route6/*.json`（禁止人工抄数字）。
   - 自动校验所有基线的 `no LLM` 对照与 Route 5 `baselines_test.json` / `system_test.json` 绝对差为 `0.0 pp`，不一致时直接报错退出。
   - 输出 `handoff/results/open_world_route6/master_summary.json` 以及可直接写入 `docs/analysis/open_world_route6_external_baselines.md` 的 Markdown 表格（含窗口级 `k=1..all`、配对 bootstrap 95% CI、事件级 `RR` 与原生事件级、15 类分故障类型 `Entity@1` 与 `trace_gold_cov`、15 单元端到端 + `Eadro` `FRESH_DAYS` `FPR`）。

---

## 4. 验收门禁与交付

1. **零泄漏审计**：全部基线与 `RAG-SOP` 输入的日历日期残留为 `0`、Byteman 注入日志残留为 `0`、路由/后验关键词残留为 `0`、`train/tickets` 与 `held/D_test` 的 `sample_id` 及全局注入链重叠为 `0`。
2. **复现一致性**：Stage 0 与 Route 5 差 `0.0 pp`；`RAG-SOP` 的本地 `no LLM` 与 Route 5 `k=5, s0` 达到 `aiops2021 143/143`、`aiops2025 125/125`、`nezha 143/143`。
3. **回归命令全通过**：
   ```bash
   python -m compileall -q baselines helper models evaluation scripts utils preprocessing knowledge library
   python -m baselines.{eval_utils,data_adapter,nezha,baro,tracerca,rag_sop,diagfusion} --selftest
   python scripts/analysis/open_world_route6_{stage0,nezha,baseline3,rag_sop,diagfusion}.py --selftest
   python scripts/checks/check_lib_smoke.py
   python scripts/checks/check_env.py
   python scripts/checks/check_prepared.py --dataset aiops2021
   ```
   要求 `check_lib_smoke.py` 对全部新建与修改文件零告警。
4. **文档与提交**：更新 `handoff/results/open_world_route6/`（含 Slurm 脚本与 `master_summary.json`）、`docs/analysis/open_world_route6_*.md`（在各报告补充修复前后与本机/远端差异小节）、`docs/README.md`、`docs/run.md`、`handoff/README.md`；权重、图缓存与大模型原始输出留在 `checkpoints/` 与 `results/`，不入 git；验收通过后提交并推送至 `origin/main`。
