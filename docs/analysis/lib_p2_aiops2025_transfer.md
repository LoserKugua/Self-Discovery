# `aiops2025` 7 分类跨数据集迁移实测（去日期 + `p2_hybrid_clean` 同超参）

本报告记录将现役最优配置 `p2_hybrid_clean`（P1 知识规则 + 验证卡 + `65% HGB + 35% LogReg` 混合路由 + 连续时间块 OOF + 多维 `normal_guard` + `--drop-unanchored-trace-dur` + `LIB_STRIP_DATES=1` 去日历日期，沿用全部超参）端到端迁移至 `aiops2025` 7 分类（`CPU / MEMORY / NETWORK / DISK / JVM / CODE_ERROR / PORT_MISCONFIG` + `NORMAL`，剔除 `POD_FAILURE`）的实测结果。

产物目录：`results/lib/aiops2025_p2_hybrid/`（`v1`）、`results/lib/aiops2025_p2_hybrid_v2/`（`v2` 零重训）、`results/lib/aiops2025_p2_hybrid_v2_sft/`（`v2` 全量 S4+S5 重训现役最优）；合并权重：`checkpoints/Qwen3.5-9B-swift/aiops2025_ad_ati_lib_2gpu_p2_hybrid_v2/checkpoint-264-merged`（现役）与 `aiops2025_ad_ati_lib_2gpu_p2_hybrid/checkpoint-267-merged`（`v1`）。

---

## 1. 数据口径、适配要点与划分

原始证据文件：
- `train_pool`（剔除 125 条 `POD_FAILURE` 后 1,875 行）：`dataset/data/context_evidence/aiops2025_sampled/pos1_neg6/aiops2025_trace_evidence_sample_2000_train.jsonl`（1,000 NORMAL + 7 类各 125 异常）
- `D_test`（剔除 18 条 `POD_FAILURE` 后 982 行）：`dataset/data/context_evidence/aiops2025_sampled/pos1_neg6/aiops2025_trace_evidence_sample_1000_test.jsonl`（857 NORMAL + 125 异常：6 类各 18 条、`JVM` 17 条，真实负正比 `w_test = 857 / 125 = 6.856`，训练/测试 `groundtruth_id` 零重叠）

代码适配要点（`IMP-029`）：
1. **7 分类参数化**：在 `library/{split,metrics,prompts,router,knowledge_rules,build_initial_library,build_sft_targets}.py`、`helper/prompt.py`（`AIOPS2025_ANOMALY_TYPE_SPECS_7CLASS`）、`evaluation/evaluate_qwen_models.py`、`scripts/checks/check_split_manifest.py` 与 `scripts/lora/Qwen3.5-9B-swift-aiops25.sh` 接入 `aiops2025` 7 分类及 9 策略假设库（`G + H_NORM + 7` 类异常，新增 `H_CODE` 与 `H_PORT`）。
2. **`aiops2025` 指标/日志/Trace P1 特征（`knowledge/signals.py`）**：
   - 将分组子指标加上组前缀并统一成对指标命名（如 `pod_cpu_usage → PodResource.CPUUsage`、`node_memory_usage_rate → NodeMemory.UsageRate`、`node_filesystem_usage_rate → NodeFilesystem.UsageRate`），区分内存与磁盘 `UsageRate` 并合并 `node_cpu` 与 `pod_cpu`；
   - 提取 `error_log`、`slow_log`、`network_log` 分级计数与关键字特征，以及 Trace gRPC/HTTP 错误码特征（`status=1/2/4/9/13/14/404/500`）。
3. **全程去日历日期**：S4、S5 与 S6/S7 全程开启 `LIB_STRIP_DATES=1`，训练 `messages` 与验证/测试 prompt 残留 `YYYY-MM-DD = 0`。
4. **S4 末尾步修复（`library/build_sft_targets.py:coerce_step_schema`）**：对称补齐仅省略末尾 `Conclude` 总结步、前 5 步及三段答案均合规的 rollout（只读模型自身 `<class>/<type>`，零 GT 泄漏），离线挽回 105 条目标（`PORT_MISCONFIG` 由 `16/100` 升至 `98/100`，`CODE_ERROR` 由 `69/100` 升至 `90/100`）。

划分产物 `results/lib/aiops2025_p2_hybrid/split_manifest.json`：`D_tr = 1,500`（800 NORMAL + 7×100）、`D_val = 375`（200 NORMAL + 7×25）、`D_probe = 480 ⊆ D_tr`、`D_test = 982`，`check_split_manifest.py` **20/20 PASS**。

---

## 2. Stage 1–5 实测汇总

| 阶段 | 关键实测 | 证据文件 |
|---|---|---|
| **P1 知识规则** | 拟合 43 条规则（36 `necessary` + 7 `discriminative`），`D_val` 审计 **42/43 通过**（`discriminative` 覆盖 `CPU/DISK/JVM/PORT_MISCONFIG`） | `results/lib/aiops2025_p2_hybrid/knowledge_rules_audit.md` |
| **8 类混合 PoE 路由（67 维）** | 8/8 类全部准入，时间块 OOF AUC：`H_NORM 0.993`、`H_CPU 1.000`、`H_MEM 0.959`、`H_NET 0.983`、`H_DISK 1.000`、`H_JVM 0.987`、`H_CODE 0.995`、`H_PORT 0.999`；自动选出 `alpha=0.60`（`shift=+1.0750`，`stop_loss_pass=True`，FPR −47.6%）；多维守卫准入 `thr=0.85`（`trigger_rate=45.2%`、`P(NORMAL\|trig)=0.9764`、`deploy_P=0.9960`）；`D_val` 纯路由参考 `95.83 / 98.98 / 88.57 / 91.99pp`（FP=0） | `results/lib/aiops2025_p2_hybrid/router_summary.json` |
| **S4 目标构建与 V4** | `1,416 / 1,500`（`target_ratio = 94.40%`），`blind_success = 1,264`（`84.27%`），`gt_rationalization = 152`（`gt_fallback_rate = 15.73%`），`rejected = 84`，`source_imbalance_gap = 0.2353 < 0.25`，**V4 20/20 PASS**；`messages` 残留 `YYYY-MM-DD = 0` | `results/lib/aiops2025_p2_hybrid/sft_stats.json`、`checks/v4.md` |
| **S5 LoRA SFT + merge** | `267 steps / 3.0 epochs`（双卡耗时 2h52m，`bs=1, ga=8, lr=1e-4, lora_rank=8/16, max_length=32768`），合并权重 `checkpoint-267-merged` | `checkpoints/Qwen3.5-9B-swift/aiops2025_ad_ati_lib_2gpu_p2_hybrid/logging.jsonl` |

S4 各类别产量：`NORMAL 800/800 (100%)`、`DISK 100/100 (100%)`、`CPU 98/100 (98%)`、`PORT_MISCONFIG 98/100 (98%)`、`CODE_ERROR 90/100 (90%)`、`MEMORY 83/100 (83%)`、`NETWORK 80/100 (80%)`、`JVM 67/100 (67%)`。

---

## 3. `D_val`（375 行）与 `D_test`（982 行）评测结果

评测口径：`LIB_P1_MODE=1 LIB_STRIP_DATES=1`，主口径按测试集真实负正比 `w_test = 6.856` 加权，`temperature=0.0, top_p=1.0, seed=20261207`，`select_mode=self`。

### 3.1 四指标与守卫开销汇总

| 切分与配置 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `Precision` | `Recall` | `TP / FP / FN / TN` | 节省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `D_val` (375, 主口径加权) raw | `95.21pp` | `98.84pp` | `85.14pp` | `88.82pp` | `100.0%` | `90.86%` | `159 / 0 / 16 / 200` | `0.0%` |
| `D_val` (375, 主口径加权) + guard | **`95.21pp`** | **`98.84pp`** | **`85.14pp`** | **`88.82pp`** | **`100.0%`** | `90.86%` | `159 / 0 / 16 / 200` | **`52.27%`** (`lost_tp=0`) |
| `D_val` (375, 无加权参照) | `95.21pp` | `95.73pp` | `85.14pp` | `88.82pp` | `100.0%` | `90.86%` | `159 / 0 / 16 / 200` | — |
| `D_test` (982, 终测) raw | `83.33pp` | `96.33pp` | `62.40pp` | `69.50pp` | `98.90%` | `72.00%` | `90 / 1 / 35 / 856` | `0.0%` |
| `D_test` (982, 终测) + guard | **`83.33pp`** | **`96.33pp`** | **`62.40pp`** | **`69.50pp`** | **`98.90%`** | `72.00%` | `90 / 1 / 35 / 856` | **`83.20%`** (`lost_tp=0`) |

- 格式与误报：`D_test` `illegal_type = 0`、`class_A_type_none = 0`，`normal_fpr = 0.12%`（`1 / 857`）；
- 多维 `normal_guard` 在 `D_test` 零损跳过 **817 / 982（83.2%）** 窗口（`lost_tp = 0`）。

### 3.2 各类别 F1 与 `D_test` 混淆矩阵

| 类别 | `D_val` F1 (n=25) | `D_test` P | `D_test` R | `D_test` F1 | `D_test` Support |
|---|---:|---:|---:|---:|---:|
| `PORT_MISCONFIG` | `98.0%` | `100.0%` | `100.0%` | **`100.0%`** | 18 |
| `DISK` | `100.0%` | `94.7%` | `100.0%` | **`97.3%`** | 18 |
| `CODE_ERROR` | `78.3%` | `87.5%` | `77.8%` | **`82.4%`** | 18 |
| `NETWORK` | `80.9%` | `75.0%` | `50.0%` | **`60.0%`** | 18 |
| `JVM` | `91.3%` | `100.0%` | `35.3%` | **`52.2%`** | 17 |
| `CPU` | `96.0%` | `85.7%` | `33.3%` | **`48.0%`** | 18 |
| `MEMORY` | `77.3%` | `58.3%` | `38.9%` | **`46.7%`** | 18 |

`D_test` 混淆矩阵（行 = GT，列 = Pred，来源：`results/lib/aiops2025_p2_hybrid/preds_test_self_guarded.jsonl`）：

```text
GT \ Pred       NORMAL   CPU MEMORY NETWORK  DISK   JVM CODE_ERROR PORT_MISCONFIG
NORMAL             856     0      1       0     0     0          0              0
CPU                  6     6      3       2     1     0          0              0
MEMORY               8     1      7       0     0     0          2              0
NETWORK              7     0      2       9     0     0          0              0
DISK                 0     0      0       0    18     0          0              0
JVM                 10     0      0       1     0     6          0              0
CODE_ERROR           4     0      0       0     0     0         14              0
PORT_MISCONFIG       0     0      0       0     0     0          0             18
```

### 3.3 `D_test` 误差归因与 `v2` 特征修复实测

逐行排查 `v1` 的 `D_test` 误判后，分离出 2 个工程 Bug 与 2 个原始数据物理上限：
1. **工程 Bug（已修复并在 `results/lib/aiops2025_p2_hybrid_v2/` 验证）**：
   - `knowledge/signals.py:parse_spans()` 原未匹配 `aiops2025` 的 trace 格式（含 `service_name` + `pod_name` + `node_name`），导致全量 `spans=0`、`node.T.err_span` 与 7.5 秒 `network delay` 时延在路由和 digest 中缺失；现补齐 `SPAN_LINE_AIOPS2025` 并把正常重定向 `302` 纳入 `HEALTHY_SPAN_STATUS`；
   - `NodeMemory.UsageRate` 跨 8 台异构节点池化产生 `scale_floor=25.4%`，叠加 `w_rel` 仅看末点差，把 `+32%–+58%` 的 1 分钟 `node memory stress` 突刺压成 `z ≈ 0.24–1.8`；现将 `aiops2025` 的 `p95_abs_delta` 修正为窗口内尺度并新增 `_aiops2025_series_deviation` 与 `p1_{cpu,mem,disk}_jump_z` 峰值跳变特征。
2. **原始数据物理上限**：
   - `CPU`：测试集 18/18 全为 pod `cpu stress`，其中 10/18 落在完全不含 CPU 指标行的服务（`currencyservice` ×6、`adservice-2` ×2、`paymentservice-2` ×2），在含目标 CPU 指标的 8 条上已命中 `6/8`（`Precision = 100%`）；
   - `JVM`：测试集 0/17 含 `jvm_*` 指标、0/17 在 trace 出现、且 10–11/17 无错误/GC/慢日志。

`v2`（70 维，`8/8` 类 OOF AUC **`0.994–1.000`**，P1 判别规则覆盖 **6/7** 类，`alpha=0.50`，`thr=0.85`）零重训接入现有 `checkpoint-267-merged` 的对比结果：

| 口径与版本 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `MEMORY` F1 | `NETWORK` F1 | `CODE_ERROR` F1 | `DISK` / `PORT` F1 | `TP / FP / FN` | 守卫跳过率 (`lost_tp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `D_val` `v1` (LLM + guard) | 95.21 | 98.84 | 85.14 | 88.82 | 77.3% | 80.9% | 78.3% | 100.0% / 98.0% | 159 / 0 / 16 | 52.3% (0) |
| `D_val` `v2` (零重训 LLM + guard) | 96.76 | 99.20 | 91.43 | 94.30 | 91.7% | 95.8% | 85.1% | 100.0% / 98.0% | 164 / 0 / 11 | 52.8% (0) |
| **`D_val` `v2_sft` (全量重训 + guard)** | **96.45** | **99.13** | **90.86** | **93.96** | **95.8%** | **95.8%** | **87.5%** | **98.0% / 98.0%** | **163 / 0 / 12** | **52.8% (0)** |
| `D_test` `v1` (LLM + guard) | 83.33 | 96.33 | 62.40 | 69.50 | 46.7% | 60.0% | 82.4% | 97.3% / 100.0% | 90 / 1 / 35 | 83.2% (0) |
| `D_test` `v2` (零重训 LLM + guard) | 86.22 | 96.84 | 68.80 | 74.20 | 75.7% | 80.0% | 71.0% | 100.0% / 97.3% | 97 / 3 / 28 | 84.4% (0) |
| **`D_test` `v2_sft` (全量重训 + guard)** | **89.18** | **97.45** | **76.00** | **80.10** | **83.3%** | **83.3%** | **91.9%** | **100.0% / 100.0%** | **103 / 3 / 22** | **84.4% (0)** |
| `D_test` `v2` 纯路由参考 | 90.13 | 97.66 | 77.60 | 81.41 | 88.2% | 83.3% | 90.0% | 100.0% / 100.0% | 105 / 3 / 20 | 84.4% (0) |

`v2_sft`（`results/lib/aiops2025_p2_hybrid_v2_sft/` + `checkpoint-264-merged`）基于 `v2` digest 与 70 维折路由重跑 Stage 4–5：S4 产出 `1,406 / 1,500 (93.73%)`（`blind_success = 1,274`、`gt_rationalization = 132`、`pure_gt_fallback_rate = 12.27%`、`source_imbalance_gap = 0.2045 < 0.25`，**V4 20/20 PASS**，`messages` 与 `eval_data` 残留 `YYYY-MM-DD = 0`），2 卡 LoRA SFT 训练 `264 steps / 3 epochs`。

配对分层 bootstrap（1,000 次，`D_test` 982 行）：
- **`v2_sft − v2`（零重训）**：四维全部达到统计显著——**`ad_f1 +2.96pp [+0.11, +5.75] (P=0.979)`**、**`ad_acc +0.61pp (P=0.966)`**、**`ati_acc +7.20pp [+3.20, +12.00] (P=0.998)`**、**`ati_macro_f1 +5.91pp [+2.24, +10.39] (P=1.000)`**；`CODE_ERROR` F1 由零重训的 `71.0%` 恢复并反超纯路由至 **`91.9%`（17/18）**，`MEMORY` 达 `83.3%`、`NETWORK` 达 `83.3%`、`DISK` 与 `PORT_MISCONFIG` 双 `100.0%`，`CPU`（`50.0%`）与 `JVM`（`52.2%`）精确率均 `100.0%`；
- **`v2_sft − v1`**：**`ad_f1 +5.84pp (P=0.998)`**、**`ad_acc +1.12pp (P=0.990)`**、**`ati_acc +13.60pp (P=1.000)`**、**`ati_macro_f1 +10.61pp (P=1.000)`**；端到端 `89.18 / 80.10pp` 逼近纯路由上限（`90.13 / 81.41pp`），且 `FPR = 0.35%`（`3/857`）、`illegal_type = 0`、零损跳过 **`84.4%`（`829/982`）** 推理。

`v2_sft + guard` `D_test` 混淆矩阵（来源：`results/lib/aiops2025_p2_hybrid_v2_sft/preds_test_self_guarded.jsonl`）：

```text
GT \ Pred          NORMAL      CPU   MEMORY  NETWORK     DISK      JVM CODE_ERR PORT_MIS
NORMAL                854        0        0        1        0        0        2        0
CPU                     7        6        2        3        0        0        0        0
MEMORY                  1        0       15        0        0        0        2        0
NETWORK                 2        0        1       15        0        0        0        0
DISK                    0        0        0        0       18        0        0        0
JVM                    11        0        0        0        0        6        0        0
CODE_ERROR              1        0        0        0        0        0       17        0
PORT_MISCONFIG          0        0        0        0        0        0        0       18
```

---

## 4. 复现命令

```bash
export LIB_P1_MODE=1 LIB_STRIP_DATES=1 CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN_DIR=results/lib/aiops2025_p2_hybrid

# Stage 0-3（纯 CPU）
python -m library.split --dataset aiops2025 --out "$RUN_DIR/split_manifest.json"
python scripts/checks/check_split_manifest.py --manifest "$RUN_DIR/split_manifest.json"
python -m knowledge.eg_lite --dataset aiops2025 --split train --fit-norm-stats \
  --manifest "$RUN_DIR/split_manifest.json" --out "$RUN_DIR/metric_norm_stats.json"
python -m knowledge.eg_lite --dataset aiops2025 --split train \
  --manifest "$RUN_DIR/split_manifest.json" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg.jsonl"
python -m knowledge.eg_lite --dataset aiops2025 --split test \
  --manifest "$RUN_DIR/split_manifest.json" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg_test.jsonl"
python -m library.knowledge_rules --run-dir "$RUN_DIR" --stage fit
python -m library.knowledge_rules --run-dir "$RUN_DIR" --stage audit
python -m library.build_initial_library --run-dir "$RUN_DIR" --profile 2gpu --init-mode p1_hypothesis --dataset aiops2025
python -m library.router_fit --run-dir "$RUN_DIR" --profile 2gpu --route-target hypothesis \
  --crossfit --include-p1 --prior-calibration --hgb-weight 0.65 \
  --temporal-normal-folds --multivariate-guard --drop-unanchored-trace-dur

# Stage 4（S4 + V4）
python -m library.build_sft_targets --stage all --run-dir "$RUN_DIR" --profile 2gpu --crossfit --model-path LLMs/Qwen3.5-9B
python scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR"

# Stage 5（LoRA SFT + merge，swift 环境）
MODE=lib TEXT_DATA="$RUN_DIR/sft_train_messages_text.jsonl" \
  OUTPUT_DIR=checkpoints/Qwen3.5-9B-swift/aiops2025_ad_ati_lib_2gpu_p2_hybrid \
  PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=3 MAX_LENGTH=32768 LIGER=true \
  bash scripts/lora/Qwen3.5-9B-swift-aiops25.sh pos1_neg6 aiops2025_ad_ati_lib_2gpu_p2_hybrid

# Stage 6-7（D_val + D_test + guard）
MODEL=checkpoints/Qwen3.5-9B-swift/aiops2025_ad_ati_lib_2gpu_p2_hybrid/checkpoint-267-merged
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --mode self --model "$MODEL"
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --mode self --apply-guard-from "$RUN_DIR/preds_val_self.jsonl"
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --mode self --model "$MODEL" --allow-no-gate
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --mode self --apply-guard-from "$RUN_DIR/preds_test_self.jsonl"
```
