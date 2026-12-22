# `aiops2021` 5 分类跨数据集迁移实测（`p2_hybrid` 同超参）

本报告记录将 `aiops2022` 最优配置 `p2_hybrid`（P1 知识规则 + 验证卡 + `65% HGB + 35% LogReg` 混合路由 + 连续时间块 OOF + 多维 `normal_guard`，沿用全部超参）完整迁移至 `aiops2021` 5 分类（`CPU / MEMORY / NETWORK / DISK / JVM` + `NORMAL`）的实测结果。产物目录：`results/lib/aiops2021_p2_hybrid/`，合并权重：`checkpoints/Qwen3.5-9B-swift/aiops2021_ad_ati_lib_2gpu_p2_hybrid/checkpoint-288-merged`。

---

## 1. 数据分布诊断与划分

原始证据文件：

- `train_pool`（2000 行）：`dataset/data/context_evidence/aiops2021_sampled/pos1_neg6/aiops2021_trace_evidence_sample_2000_train.jsonl`（1000 NORMAL + 5 类各 200 异常，单条均值 `15.7 KB`）
- `D_test`（1000 行）：`dataset/data/context_evidence/aiops2021_sampled/pos1_neg6/aiops2021_trace_evidence_sample_1000_test.jsonl`（857 NORMAL + 143 异常，每类 28–29 条，真实负正比 `w_test = 857 / 143 = 5.993007`）

数据检查结论：

- `aiops2021` 不含 `POD_FAILURE`，五类异常在 metrics 与 traces 中的 `affected_service` 归因命中率均为 `100.0% (200/200)`，无空模态或未匹配行，五类全保留；
- `42.2%` 指标序列（`53,372 / 126,360`）仅含 2 个采样点，`knowledge/signals.py` 在 `dataset="aiops2021"` 分支放宽序列长度至 `>= 1`，先于 `CPU/MEMORY` 匹配 `JVM_*` 指标，并在 `fit_metric_norm_stats` 引入零中位数尺度下限（`pct_floor=0.5`）防止空闲磁盘指标（如 `DSKPercentBusy`）产生虚高 z 值。

划分产物 `results/lib/aiops2021_p2_hybrid/split_manifest.json`：`D_tr = 1600`（800 NORMAL + 5×160）、`D_val = 400`（200 NORMAL + 5×40）、`D_probe = 480 ⊆ D_tr`、`D_test = 1000`。

---

## 2. P1 规则门、6 类混合路由与 S4/S5

全部沿用 `aiops2022` `p2_hybrid` 参数（`--hgb-weight 0.65 --temporal-normal-folds --prior-calibration --multivariate-guard --crossfit --include-p1`，SFT 基座 `LLMs/Qwen3.5-9B`，`bs=1, ga=8, epochs=3, lr=1e-4, lora_rank=8/16, max_length=32768`）：

| 阶段 | 关键实测 | 证据文件 |
|---|---|---|
| **P1 知识规则门** | 拟合 35 条规则（25 `necessary` + 10 `discriminative`），`D_val` 审计 **33/35 通过**，覆盖全部 5/5 异常类型（CPU `0.833/25` & `0.906/29`、MEMORY `0.875/28`、NETWORK `0.955/21` & `0.960/24`、DISK `0.833/25` & `0.962/25`、JVM `0.889/16` & `1.000/9`） | `results/lib/aiops2021_p2_hybrid/knowledge_rules_audit.json` |
| **混合 PoE 路由 + 时间块 OOF** | 6 类 OOF AUC：`H_NORM 0.9905`、`H_CPU 0.9997`、`H_MEM 0.9825`、`H_NET 0.9988`、`H_DISK 0.9827`、`H_JVM 0.9972`；自动选出 `alpha=0.60`（`shift=+1.0744`，`stop_loss_pass=True`，加权 `ad_f1 79.39 → 81.08pp`，`ati_macro_f1 95.87pp`）；多维守卫准入 `thr=0.85`（`trigger_rate=44.1%`、`P(NORMAL\|trig)=0.9816`、`deploy_P=0.9969`） | `results/lib/aiops2021_p2_hybrid/router_summary.json` |
| **S4 目标构建与 V4** | `1530 / 1600`（`target_ratio = 95.63%`），`blind_success = 1438 (89.88%)`、`gt_rationalization = 92`（`gt_fallback_rate = 10.13%`）、`rejected = 70`、`source_imbalance_gap = 0.0382`、`blind_class_a_type_none = 0`；**V4 20/20 项 PASS** | `results/lib/aiops2021_p2_hybrid/sft_stats.json`、`checks/v4.md` |
| **S5 LoRA SFT + merge** | `288 steps / 3.0 epochs`（双卡耗时 1h48m），`loss: 0.5339 → 0.0684`（`train_loss = 0.1255`），合并权重 `checkpoint-288-merged`（`18G`） | `checkpoints/Qwen3.5-9B-swift/aiops2021_ad_ati_lib_2gpu_p2_hybrid/logging.jsonl` |

S4 各类别产量：`NORMAL 775/800 (96.9%)`、`CPU 158/160 (98.8%)`、`DISK 154/160 (96.3%)`、`JVM 152/160 (95.0%)`、`NETWORK 150/160 (93.8%)`、`MEMORY 141/160 (88.1%)`。

---

## 3. `D_val`（400 行）与 `D_test`（1000 行）评测结果

评测口径与 `aiops2022` 一致：主口径按测试集真实负正比 `w_test = 5.993007` 加权，`temperature=0.0, top_p=1.0, seed=20261207`，`select_mode=self`。

### 3.1 四指标与守卫开销汇总

| 切分与配置 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `Precision` | `Recall` | `TP / FP / FN / TN` | 节省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `D_val` (400, 主口径加权) raw | `93.14pp` | `98.00pp` | `94.00pp` | `96.33pp` | `98.45%` | `95.00%` | `190 / 3 / 10 / 197` | `0.0%` |
| `D_val` (400, 主口径加权) + guard | **`93.14pp`** | **`98.00pp`** | **`94.00pp`** | **`96.33pp`** | `98.45%` | `95.00%` | `190 / 3 / 10 / 197` | **`49.75%`** (`lost_tp=0`) |
| `D_val` (400, 无加权参照) | `96.69pp` | `96.75pp` | `94.00pp` | `96.33pp` | `98.45%` | `95.00%` | `190 / 3 / 10 / 197` | — |
| `D_test` (1000, 终测) raw | `90.78pp` | `97.40pp` | `70.63pp` | `73.83pp` | `92.09%` | `89.51%` | `128 / 11 / 15 / 846` | `0.0%` |
| `D_test` (1000, 终测) + guard | **`90.78pp`** | **`97.40pp`** | **`70.63pp`** | **`73.83pp`** | **`92.09%`** | **`89.51%`** | `128 / 11 / 15 / 846` | **`83.00%`** (`lost_tp=0`) |

- 格式合规：`D_test` `illegal_type = 0`、`class_A_type_none = 0`，`normal_fpr = 1.28%`（`11 / 857`）。
- 多维 `normal_guard` 在 `D_test` 跳过 **830 / 1000（83.0%）** 窗口且 `lost_tp = 0`，四指标保持零损。

### 3.2 各类别 F1 与 `D_test` 混淆矩阵

| 类别 | `D_val` F1 (n=40) | `D_test` P | `D_test` R | `D_test` F1 | `D_test` Support |
|---|---:|---:|---:|---:|---:|
| `MEMORY` | `91.9%` | `86.7%` | `89.7%` | **`88.1%`** | 29 |
| `NETWORK` | `96.1%` | `85.7%` | `82.8%` | **`84.2%`** | 29 |
| `DISK` | `100.0%` | `85.7%` | `64.3%` | **`73.5%`** | 28 |
| `CPU` | `97.6%` | `62.5%` | `69.0%` | **`65.6%`** | 29 |
| `JVM` | `96.1%` | `76.5%` | `46.4%` | **`57.8%`** | 28 |

`D_test` 混淆矩阵（行 = GT，列 = Pred，来源：`results/lib/aiops2021_p2_hybrid/preds_test_self_guarded.jsonl`）：

```text
GT \ Pred   NORMAL   CPU  MEMORY  NETWORK  DISK  JVM
NORMAL         846     0       0        3     4    4
CPU              4    20       0        0     1    4
MEMORY           1     0      26        1     1    0
NETWORK          4     0       0       24     1    0
DISK             4     0       3        3    18    0
JVM              2    12       1        0     0   13
```

### 3.3 `D_test` 误差归因

- 异常检测跨日期泛化稳健：`D_val 93.14pp → D_test 90.78pp`（`−2.36pp`，`Precision 92.09%`、`Recall 89.51%`、`FPR 1.28%`）。
- `D_test` 的类型混淆集中在 **`JVM → CPU` 单点（12/28）**，叠加 `CPU → JVM`（4/29）共占全部类间误判的 `59.3%`：
  - `2021-03-10` 全部 `7/7` 条 `JVM` 样本与未见日期 `2021-03-12` 的 `3/7` 条 `JVM` 样本被判为 `CPU`；
  - 对应 `eg_test.jsonl` 证据显示这些故障窗口中宿主 `OSLinux-CPU_CPU.CPULoad` 偏离高达 `z=30.47`，而 `JVM_CPULoad` 仅 `z=2.97`（`2021-03-06` 另有 2 例宿主 `CPUCpuUtil z=21.79` 而仅观测到平稳 `HeapMemoryUsed z=0.26`），模型稳定检出异常但归入 `CPU`。

---

## 4. 复现命令与产物路径

```bash
export LIB_P1_MODE=1 CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN_DIR=results/lib/aiops2021_p2_hybrid

# Stage 3（纯 CPU）：划分、尺度、EG、初始库、P1 规则、混合路由
python -m library.split --dataset aiops2021 --out "$RUN_DIR/split_manifest.json"
python -m knowledge.eg_lite --dataset aiops2021 --manifest "$RUN_DIR/split_manifest.json" \
  --fit-norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg.jsonl"
python -m knowledge.eg_lite --dataset aiops2021 --manifest "$RUN_DIR/split_manifest.json" \
  --split test --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg_test.jsonl"
python -m library.build_initial_library --dataset aiops2021 --init-mode p1_hypothesis --run-dir "$RUN_DIR" --profile 2gpu
python -m library.knowledge_rules --stage fit --run-dir "$RUN_DIR" --profile 2gpu
python -m library.knowledge_rules --stage audit --run-dir "$RUN_DIR" --profile 2gpu
python -m library.router_fit --run-dir "$RUN_DIR" --profile 2gpu --route-target hypothesis \
  --crossfit --include-p1 --prior-calibration --hgb-weight 0.65 --temporal-normal-folds --multivariate-guard

# Stage 4：S4 目标与 V4 校验
python -m library.build_sft_targets --stage all --run-dir "$RUN_DIR" --profile 2gpu --crossfit --model-path LLMs/Qwen3.5-9B
python scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR"

# Stage 5：LoRA SFT + merge（swift 环境）
MODE=lib LIB_RUN_DIR="$RUN_DIR" TEXT_DATA="$RUN_DIR/sft_train_messages_text.jsonl" \
  PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=3 MAX_LENGTH=32768 LIGER=true \
  bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh pos1_neg6 aiops2021_ad_ati_lib_2gpu_p2_hybrid

# Stage 6 & 7：D_val / D_test 评测与多维守卫
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --mode self
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --apply-guard-from "$RUN_DIR/preds_val_self.jsonl"
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --mode self --allow-no-gate
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --apply-guard-from "$RUN_DIR/preds_test_self.jsonl"
```

关键结果文件：`results/lib/aiops2021_p2_hybrid/metrics_val_self{,_guarded}.json`、`results/lib/aiops2021_p2_hybrid/test_metrics.json`、`results/lib/aiops2021_p2_hybrid/metrics_test_self_guarded.json`、`results/lib/aiops2021_p2_hybrid/preds_test_self_guarded.jsonl`。
