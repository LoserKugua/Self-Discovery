# `nezha` 3 分类跨数据集迁移实测（去日期 + `p2_hybrid_clean` 同超参）

本报告记录将现役最优配置 `p2_hybrid_clean`（P1 知识规则 + 验证卡 + `65% HGB + 35% LogReg` 混合路由 + 连续时间块 OOF + 多维 `normal_guard` + `--drop-unanchored-trace-dur` + `LIB_STRIP_DATES=1` 去日历日期，沿用全部超参）端到端迁移至 `nezha` 3 分类（`CPU / NETWORK / CODE_ERROR` + `NORMAL`，全量保留无剔除）的实测结果。

产物目录：`results/lib/nezha_p2_hybrid/`，合并权重：`checkpoints/Qwen3.5-9B-swift/nezha_ad_ati_lib_2gpu_p2_hybrid/checkpoint-291-merged`。

---

## 1. 数据口径、适配要点与划分

原始证据文件：
- `train_pool`（2,000 行）：`dataset/data/context_evidence/nezha_sampled/pos1_neg6/nezha_trace_evidence_sample_2000_train.jsonl`（1,000 `NORMAL` + 334 `CPU` + 333 `NETWORK` + 333 `CODE_ERROR`）
- `D_test`（1,000 行）：`dataset/data/context_evidence/nezha_sampled/pos1_neg6/nezha_trace_evidence_sample_1000_test.jsonl`（857 `NORMAL` + 48 `CPU` + 48 `NETWORK` + 47 `CODE_ERROR`，真实负正比 `w_test = 857 / 143 = 5.993007`，训练/测试窗口与异常事件均零重叠）

系统与子类型结构：
- `nezha` 跨两套微服务系统：`2022-08-22/23` 为 Online Boutique，`2023-01-29/30` 为 Train-Ticket；其中 `2023-01-29` 在训练集里近乎全为 `NORMAL`（`270 NORMAL` vs `2 ANOMALY`），而测试集有 `13` 条异常，全程开启 `LIB_STRIP_DATES=1` 消除日期伪相关；
- 三类均保持均衡，无需剔除任何类别；`D_test` 的 `CODE_ERROR` 全部为 `return`（`checkoutservice-e502e` 24 条 + `adservice-75321` 23 条）。

代码适配要点（`IMP-030`）：
1. **3 分类参数化**：在 `library/{split,metrics,prompts,router,knowledge_rules,build_initial_library,build_sft_targets}.py` 与 `scripts/lora/Qwen3.5-9B-swift-nezha.sh` 接入 `nezha` 3 分类及 5 策略假设库（`G + H_NORM + H_CPU + H_NET + H_CODE`）；`library/prompts.py:render_evidence_block` 对 `nezha` 渲染 `- observed_pods:`，`library/build_sft_targets.py` 对 `nezha` 渲染 `NEZHA_LABEL_BLOCK`（`affected_pod`）。
2. **`nezha` 指标/日志/Trace P1 特征（`knowledge/signals.py`）**：
   - 修复 `LOG_SEVERITY` 大小写匹配（支持小写 `severity=error|warn`），新增 `SPAN_LINE_NEZHA` 解析无 `status_code` 的 span 行；
   - 新增 `_parse_metric_series_nezha` 解析折叠多序列（含 `EdgeLatency` 独立时间戳）与单序列指标，并基于 `D_tr NORMAL` 窗口内 `p95_abs_delta` 与峰值跳变提取 31 个 P1 特征（核心包括 `p1_cpu_rate_{max,jump}`、`p1_net_edge_gap = max(source_50 - destination_50)`、`p1_code_sr_{present,deficit,drop}` 及 `p1_log_{err,warn}_sev`）；去除 4 个无锚定 trace 时延维后保留 42 个有效特征维。
3. **跨模态核验步骤标注**：在缺少 `EdgeLatency` 指标的 Train-Ticket 窗口上允许 `H_NORM.2`、`H_CPU.2`、`H_NET.1`、`H_CODE.2` 以 `[MT]` 引用 Trace 或 Metric，避免跨系统模态缺省导致的误拒。

划分产物 `results/lib/nezha_p2_hybrid/split_manifest.json`：`D_tr = 1,600`（800 NORMAL + 267 CPU + 266 NETWORK + 267 CODE_ERROR）、`D_val = 400`（200 NORMAL + 67 CPU + 67 NETWORK + 66 CODE_ERROR）、`D_probe = 480 ⊆ D_tr`、`D_test = 1,000`，`check_split_manifest.py` **20/20 PASS**。

---

## 2. Stage 1–5 实测汇总

| 阶段 | 关键实测 | 证据文件 |
|---|---|---|
| **P1 知识规则** | 拟合 16 条规则（10 `necessary` + 6 `discriminative`），`D_val` 审计 **16/16 全部通过**（`gate_passed=True`，覆盖全部 3/3 类） | `results/lib/nezha_p2_hybrid/knowledge_rules_audit.md` |
| **4 类混合 PoE 路由（42 维）** | 4/4 类全部准入，时间块 OOF AUC：**`H_NORM 0.997`、`H_CPU 1.000`、`H_NET 0.998`、`H_CODE 0.999`**；自动选出 `alpha=0.75`（`shift=+1.3429`，`stop_loss_pass=True`，FPR −29.5%）；多维守卫准入 `thr=0.85`（`trigger_rate=43.9%`、`P(NORMAL\|trig)=0.9943`、`deploy_P=0.9990`） | `results/lib/nezha_p2_hybrid/router_summary.json` |
| **S4 目标构建与 V4** | **`1,539 / 1,600`（`target_ratio = 96.19%`）**，`blind_success = 1,494`（`93.38%`），`gt_rationalization = 45`（`gt_fallback_rate = 6.63%`，`pure_gt_fallback_rate = 5.00%`），`rejected = 61`，`source_imbalance_gap = 0.0181 < 0.25`，**V4 20/20 PASS**；`messages` 残留 `YYYY-MM-DD = 0` | `results/lib/nezha_p2_hybrid/sft_stats.json`、`checks/v4.md` |
| **S5 LoRA SFT + merge** | `291 steps / 3.0 epochs`（`bs=1, ga=8, lr=1e-4, lora_rank=8/16, max_length=32768`），合并权重 `checkpoint-291-merged` | `checkpoints/Qwen3.5-9B-swift/nezha_ad_ati_lib_2gpu_p2_hybrid/logging.jsonl` |

S4 各类别产量：`CPU 267/267 (100.0%)`、`NORMAL 785/800 (98.1%)`、`NETWORK 260/266 (97.7%)`、`CODE_ERROR 227/267 (85.0%)`。

---

## 3. `D_val`（400 行）与 `D_test`（1,000 行）评测结果

评测口径：`LIB_P1_MODE=1 LIB_STRIP_DATES=1`，主口径按测试集真实负正比 `w_test = 5.993007` 加权，`temperature=0.0, top_p=1.0, seed=20261207`，`select_mode=self`（`eval_data` 验证/测试 prompt 残留 `YYYY-MM-DD = 0`）。

### 3.1 四指标与守卫开销汇总

| 切分与配置 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `Precision` | `Recall` | `TP / FP / FN / TN` | 节省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `D_val` (400, 主口径加权) raw | `98.48pp` | `99.57pp` | `95.50pp` | `96.87pp` | `100.0%` | `97.00%` | `194 / 0 / 6 / 200` | `0.0%` |
| `D_val` (400, 主口径加权) + guard | **`98.48pp`** | **`99.57pp`** | **`95.50pp`** | **`96.87pp`** | **`100.0%`** | `97.00%` | `194 / 0 / 6 / 200` | **`48.0%`** (`lost_tp=0`) |
| `D_val` (400, 无加权参照) | `98.48pp` | `98.50pp` | `95.50pp` | `96.87pp` | `100.0%` | `97.00%` | `194 / 0 / 6 / 200` | — |
| `D_test` (1,000, 终测) raw | `88.64pp` | `97.00pp` | `81.82pp` | `88.13pp` | `96.69%` | `81.82%` | `117 / 4 / 26 / 853` | `0.0%` |
| `D_test` (1,000, 终测) + guard | **`88.64pp`** | **`97.00pp`** | **`81.82pp`** | **`88.13pp`** | **`96.69%`** | `81.82%` | `117 / 4 / 26 / 853` | **`79.5%`** (`lost_tp=0`) |
| `D_test` (1,000) 纯路由参考 | `88.64pp` | `97.00pp` | `81.82pp` | `88.13pp` | `96.69%` | `81.82%` | `117 / 4 / 26 / 853` | `79.5%` |

- 格式与一致性：`D_test` `illegal_type = 0`、`class_a_type_none = 0`，`normal_fpr = 0.47%`（`4 / 857`）；端到端 SFT 模型在 `D_test` 上与纯路由达到完全一致的 `88.64 / 97.00 / 81.82 / 88.13pp`（零路由→LLM 折损）；
- 多维 `normal_guard` 在 `D_test` 零损跳过 **795 / 1,000（79.5%）** 窗口（`lost_tp = 0`）；
- **去日期跨系统泛化验证**：在训练集几乎全为 `NORMAL` 的 Train-Ticket 日期 `2023-01-29`（233 行）与 `2023-01-30`（230 行）上，`D_test` 均达到 **`ad_f1 = 100.00pp`、`ad_acc = 100.00pp`、`ati_acc = 100.00pp`**（全部 463 条 Train-Ticket 测试样本 100% 命中）。

### 3.2 各类别 F1 与 `D_test` 混淆矩阵

| 类别 | `D_val` F1 | `D_test` P | `D_test` R | `D_test` F1 | `D_test` Support |
|---|---:|---:|---:|---:|---:|
| `CPU` | `97.8%` | `100.0%` | `100.0%` | **`100.0%`** | 48 |
| `NETWORK` | `99.2%` | `100.0%` | `93.8%` | **`96.8%`** | 48 |
| `CODE_ERROR` | `93.5%` | `100.0%` | `51.1%` | **`67.6%`** | 47 |

`D_test` 混淆矩阵（行 = GT，列 = Pred，来源：`results/lib/nezha_p2_hybrid/preds_test_self_guarded.jsonl`）：

```text
GT \ Pred           NORMAL         CPU     NETWORK  CODE_ERROR
NORMAL                 853           0           3           1
CPU                      0          48           0           0
NETWORK                  3           0          45           0
CODE_ERROR              23           0           0          24
```

`D_test` 全部 30 条误差归因（**跨类混淆为 0**，三类异常精确率均为 `100.0%`）：
- `CODE_ERROR` 漏报 23 条：全部为 `adservice-75321` 的 `return` 故障（`23/23` 无 `severity=error/warn` 日志，仅体现为 `frontend SuccessRate(%)` 跌落至 `88–90%` 且与测试集 105 条紧邻故障窗边缘的 `NORMAL` 样本高度重叠）；而在含明确错误日志的 `checkoutservice-e502e` `return` 上命中 **`24/24 (100.0%)`**；
- `NETWORK` 漏报 3 条：均为 `checkoutservice-e502e` `network_delay`；
- `NORMAL` 误报仅 4 条（`3 NETWORK + 1 CODE_ERROR`，`FPR = 0.47%`）。

---

## 4. 复现命令

```bash
export LIB_P1_MODE=1 LIB_STRIP_DATES=1 CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN_DIR=results/lib/nezha_p2_hybrid

# Stage 0-3（纯 CPU）
python -m library.split --dataset nezha --out "$RUN_DIR/split_manifest.json"
python scripts/checks/check_split_manifest.py --manifest "$RUN_DIR/split_manifest.json"
python -m knowledge.eg_lite --dataset nezha --split train --fit-norm-stats \
  --manifest "$RUN_DIR/split_manifest.json" --out "$RUN_DIR/metric_norm_stats.json"
python -m knowledge.eg_lite --dataset nezha --split train \
  --manifest "$RUN_DIR/split_manifest.json" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg.jsonl"
python -m knowledge.eg_lite --dataset nezha --split test \
  --manifest "$RUN_DIR/split_manifest.json" --norm-stats "$RUN_DIR/metric_norm_stats.json" --out "$RUN_DIR/eg_test.jsonl"
python -m library.knowledge_rules --run-dir "$RUN_DIR" --stage fit
python -m library.knowledge_rules --run-dir "$RUN_DIR" --stage audit
python -m library.build_initial_library --run-dir "$RUN_DIR" --profile 2gpu --init-mode p1_hypothesis --dataset nezha
python -m library.router_fit --run-dir "$RUN_DIR" --profile 2gpu --route-target hypothesis \
  --crossfit --include-p1 --prior-calibration --hgb-weight 0.65 \
  --temporal-normal-folds --multivariate-guard --drop-unanchored-trace-dur

# Stage 4（S4 + V4）
python -m library.build_sft_targets --stage all --run-dir "$RUN_DIR" --profile 2gpu --crossfit --model-path LLMs/Qwen3.5-9B
python scripts/checks/lib_validation.py --stage v4 --run-dir "$RUN_DIR"

# Stage 5（LoRA SFT + merge，swift 环境）
MODE=lib LIB_TRAIN_DATA="$RUN_DIR/sft_train_messages_text.jsonl" \
  PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=3 MAX_LENGTH=32768 LIGER=true \
  bash scripts/lora/Qwen3.5-9B-swift-nezha.sh pos1_neg6 nezha_ad_ati_lib_2gpu_p2_hybrid
swift export --use-hf true \
  --adapters checkpoints/Qwen3.5-9B-swift/nezha_ad_ati_lib_2gpu_p2_hybrid/checkpoint-291 --merge_lora true

# Stage 6-7（D_val + D_test + guard）
MODEL=checkpoints/Qwen3.5-9B-swift/nezha_ad_ati_lib_2gpu_p2_hybrid/checkpoint-291-merged
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --mode self --model "$MODEL"
python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split val --mode self --apply-guard-from "$RUN_DIR/preds_val_self.jsonl"
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --mode self --model "$MODEL" --allow-no-gate
FINAL_TEST=1 python -m library.eval_final --run-dir "$RUN_DIR" --profile 2gpu --split test --mode self --apply-guard-from "$RUN_DIR/preds_test_self.jsonl"
```
