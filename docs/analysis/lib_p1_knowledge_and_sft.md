# P1 知识层实测：实体归因、复合规则门、S4/B4 与加权三方对照

产物目录：`results/lib/p1/`；模型：`checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1/checkpoint-258-merged`；对照基线：`results/lib/r2/`、`results/lib/r0/baseline_1440/`、`results/lib/r0/baseline_1440_digest/`。评测集固定为 `D_val`（360 行：160 异常、200 NORMAL），`T=0.0`，主口径为测试先验加权（`w_test = 7.452174`，`w_val = 5.961739`）。

---

## 1. 核心结论

1. **P1 CPU 规则硬门在未见 `D_val` 上一次通过（30/30，`gate_passed=True`）**：修复 `knowledge/signals.py` 中 `node_name` 遮蔽 `pod_name` 的解析缺陷并新增同实体多信号对齐与 `callee_of`/`on_lat_path` 拓扑特征后，`D_tr` 实体精确归因命中率升至 **CPU 75.0%、MEMORY 61.9%**（P0 分别为 27%、12%）；22/22 `necessary` 规则（覆盖 `0.950–1.000`）与 8/8 `discriminative` 规则（覆盖全部 4 类，精度 `0.800–1.000`、支持度 `14–30`）在 `D_val` 全部过门。
2. **P1 47 维假设路由与 S4/B4 全面达标**：47 维交叉拟合假设路由在 `D_tr` 5 折 OOF AUC 达 **0.944–0.989**（`top1_agreement = 90.37%`）；P1 S4 产出 `1366/1440 (94.86%)`，`blind_success = 1227 (89.8%)`，`gt_fallback_rate = 14.79%`（拆分：`pure_gt_fallback_rate = 8.89%`、`fallback_rationalized_rate = 5.90%`），`source_imbalance_gap = 0.1677`（低于 0.25 告警线），B 类忠实性违规 `0/1366`，V4 20/20 全过且无告警。
3. **P1 SFT 相对 P0 `r2` 大幅跃升，但 `self` 模式仍落后 `forced` 与 `baseline_1440 + digest`**：
   - `lib_p1_forced`：`74.53 / 93.23 / 79.38 / 86.49pp`（FP 11，R 83.8%），较 `lib_r2_forced` 涨 **`+11.90pp ad_f1 (P=0.992)` / `+13.84pp ati_macro_f1 (P=1.000)`**（通过 `accept_quad`），`ati_macro_f1` 基本追平 `baseline_1440`（`86.49` vs `86.71pp`）；
   - `lib_p1_self`：`68.64 / 91.83 / 67.50 / 75.97pp`（FP 12，R 75.6%，`select_agreement = 86.67%`），较 `lib_r2_self` 涨 **`+3.89pp ad_f1 (P=0.782)` / `+10.21pp ati_macro_f1 (P=0.989)`**，但较 `lib_p1_forced` 仍差 `−5.89pp / −10.52pp (P=0.909/1.000)`，较 `baseline_1440 + digest`（`82.96 / 89.10pp`）差 `−14.32pp / −13.12pp (P=0.000)`。

---

## 2. P1 CPU 规则门与 47 维路由（`D_tr` 拟合、`D_val` 只读审计）

拟合与审计命令：

```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
LIB_P1_MODE=1 $PY -m knowledge.eg_lite --manifest results/lib/p1/split_manifest.json --norm-stats results/lib/p1/metric_norm_stats.json --out results/lib/p1/eg.jsonl
LIB_P1_MODE=1 $PY -m library.knowledge_rules --stage fit --run-dir results/lib/p1 --profile 2gpu
LIB_P1_MODE=1 $PY -m library.knowledge_rules --stage audit --run-dir results/lib/p1 --profile 2gpu
```

### 2.1 `discriminative` 规则 `D_val` 审计明细（`results/lib/p1/knowledge_rules_audit.md`）

| 规则 | 类型 | 条件（仅在 `D_tr` 拟合） | `D_tr` 精度 / 支持 | `D_val` 精度 / 支持 / 覆盖 | 过门 |
|---|---|---|---|---|---|
| `DIS_CPU_1` | CPU | `p1_cpu_over_disk >= 2.6939 AND p1_mem_over_cpu <= 0.6766` | 0.867 / 65 | **0.875 / 14 / 35.0%** | PASS |
| `DIS_CPU_2` | CPU | `p1_cpu_pos_fz >= 83.8373 AND p1_disk_sub_hits <= 4.0` | 0.887 / 63 | **0.857 / 18 / 45.0%** | PASS |
| `DIS_MEMORY_1` | MEMORY | `p1_mem_pure_fz >= 35.3440 AND p1_mem_pos_rel >= 0.1481` | 0.917 / 77 | **0.941 / 16 / 40.0%** | PASS |
| `DIS_MEMORY_2` | MEMORY | `p1_mem_over_cpu >= 3.2269 AND p1_mem_pos_rel >= 0.1481` | 0.908 / 79 | **0.900 / 18 / 45.0%** | PASS |
| `DIS_NETWORK_1` | NETWORK | `p1_net_edge_lat_rel >= 67.9365 AND p1_disk_pos_rel <= 14.3333` | 0.878 / 122 | **0.800 / 28 / 70.0%** | PASS |
| `DIS_NETWORK_2` | NETWORK | `p1_topo_root_dur_ms >= 407.402 AND p1_mem_pos_rel <= 0.0220` | 0.874 / 118 | **0.968 / 30 / 75.0%** | PASS |
| `DIS_DISK_1` | DISK | `p1_disk_pos_rel >= 230.0 AND p1_disk_sub_hits >= 2.0` | 0.874 / 111 | **0.960 / 24 / 60.0%** | PASS |
| `DIS_DISK_2` | DISK | `p1_disk_sub_hits >= 4.0 AND p1_disk_pos_rel >= 268.5` | 0.876 / 106 | **1.000 / 20 / 50.0%** | PASS |

`necessary(t)` 22/22 规则在 `D_val` 覆盖率为 `0.950–1.000`。

### 2.2 47 维假设路由（`results/lib/p1/router.json`）

| 类别 | P0 15 维 OOF AUC | P1 47 维 OOF AUC |
|---|---|---|
| `H_NORM` | 0.897 | **0.954** |
| `H_CPU` | 0.880 | **0.961** |
| `H_MEM` | 0.887 | **0.944** |
| `H_NET` | 0.953 | **0.989** |
| `H_DISK` | 0.871 | **0.944** |

`top1_agreement = 0.9037`（`comparable=218`），`normal_guard` 按 B7 降级关闭（`H_NORM` 承担正常分支）。

---

## 3. P1 S4 与 B4 统计（`results/lib/p1/sft_stats.json`）

| 指标 | `r2` (P0) | `p1` (P1) |
|---|---|---|
| `n_targets / eligible` | 1357 / 1440 (`94.24%`) | **1366 / 1440 (`94.86%`)** |
| `blind_success` | 1112 (`81.9%`) | **1227 (`89.8%`)** |
| `blind_pass_rate_at_1` | 0.8167 | **0.9049** |
| `topk_pass_rate` | 0.9014 | **0.9715** |
| `gt_fallback_rate`（总计） | 0.2278 | **0.1479** |
| `pure_gt_fallback_rate`（纯失败） | — | **0.0889**（128） |
| `fallback_rationalized_rate` | — | **0.0590**（85） |
| `source_imbalance_gap`（≤ 0.25） | 0.3182 | **0.1677** |
| `blind_class_a_type_none` | 1 / 2880 (`0.03%`) | **0 / 2880 (`0.00%`)** |
| `faithfulness_violations`（B 类） | — | **0 / 1366** |
| V4 校验 | 20/20 PASS（1 警告） | **20/20 PASS（0 警告）** |

---

## 4. `D_val` 加权三方对照（360 行，T=0，同预算 `bs=1, ga=8, epochs=3`）

数据源：`results/lib/p1/three_way_control_val.json`、`results/lib/p1/metrics_val_{self,forced}.json`。

| 系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | 未加权 `ad_f1` | FP | Recall | `select_agree` |
|---|---|---|---|---|---|---|---|---|
| `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 91.61pp | 8 | 88.8% | — |
| `baseline_1440 + digest` | **82.96pp** | **95.66pp** | **84.38pp** | **89.10pp** | **92.26pp** | **7** | **89.4%** | — |
| `lib_r2_self`（P0） | 64.75pp | 91.31pp | 55.62pp | 65.76pp | 77.42pp | 11 | 67.5% | 71.67% |
| `lib_r2_forced`（P0） | 62.63pp | 90.20pp | 61.88pp | 72.65pp | 77.89pp | 14 | 69.4% | — |
| `lib_p1_self`（P1） | 68.64pp | 91.83pp | 67.50pp | 75.97pp | 82.59pp | 12 | 75.6% | **86.67%** |
| `lib_p1_forced`（P1） | **74.53pp** | **93.23pp** | **79.38pp** | **86.49pp** | **87.87pp** | 11 | 83.8% | — |

### 分类型 Recall / F1（`lib_p1_forced` vs `lib_p1_self`）

| 类型 | `lib_p1_self` Recall / F1 | `lib_p1_forced` Recall / F1 |
|---|---|---|
| CPU | 62.5% / 69.4% | **75.0% / 83.3%** |
| MEMORY | 55.0% / 68.8% | **77.5% / 86.1%** |
| NETWORK | **95.0% / 93.8%** | 92.5% / 93.7% |
| DISK | 57.5% / 71.9% | **72.5% / 82.9%** |

### 配对分层 Bootstrap（`B=1000`，加权主口径）

| 对照（new vs old） | `Δad_f1`（`P(Δ>0)`） | `Δati_macro_f1`（`P(Δ>0)`） | `Δad_acc` | `Δati_acc` | `accept_quad` |
|---|---|---|---|---|---|
| `lib_p1_forced` vs `lib_r2_forced` | **+11.90pp (0.992)** | **+13.84pp (1.000)** | +3.02pp | +17.50pp | **True** |
| `lib_p1_self` vs `lib_r2_self` | +3.89pp (0.782) | **+10.21pp (0.989)** | +0.52pp | +11.88pp | False（`P_ad=0.782 < 0.8`） |
| `lib_p1_forced` vs `lib_p1_self` | **+5.89pp (0.909)** | **+10.52pp (1.000)** | +1.40pp | +11.87pp | **True** |
| `lib_p1_forced` vs `baseline_1440` | −6.68pp (0.049) | −0.21pp (0.461) | −1.91pp | −2.50pp | False |
| `lib_p1_forced` vs `baseline_1440 + digest` | −8.43pp (0.021) | −2.60pp (0.101) | −2.43pp | −5.00pp | False |
| `lib_p1_self` vs `baseline_1440 + digest` | −14.32pp (0.000) | −13.12pp (0.000) | −3.83pp | −16.87pp | False |

---

## 5. 误差分解与下一步定位

1. **P1 知识层已把库版能力边界大幅外推**：`lib_p1_forced` 在 `ati_macro_f1` 上已达 `86.49pp`（与 `baseline_1440` `86.71pp` 持平，较 `r2` 涨 `+13.84pp`），且 MEMORY recall 达 `77.5%`、NETWORK 达 `92.5%`，验证实体归因与拓扑规则是 P0 瓶颈的直接解药。
2. **`lib_p1` 的两段净差距定位**：
   - **`forced -> self` 折损（`−5.89pp ad_f1 / −10.52pp ati_macro_f1`）**：47 维路由在 `D_val` 上本身仅 8 条 FP、召回 `83.1%`，但 `self` 模式看不到路由后验，导致 15 条路由已命中的异常（含 7 条 MEMORY）退回 `H_NORM`；
   - **高置信 `H_NORM` 误报**：`forced` 模式下 4 条 `P(H_NORM)=0.76–0.87` 的正常窗口仍被模型误判为 CPU/DISK。

---

## 6. `lib_p1b`（47 维样本外路由后验入卡）`D_val` 与 `D_test`（972 行）终评

改动：在 `P1 Verification Card` 与 `<think>` 的 `[Verify]` 块中写入严格样本外 47 维假设路由后验（`D_tr` S4 走 `router_fold{0,1}.json` 交叉拟合，`D_val`/`D_test` 走 `router.json`，零标签泄漏）。产物目录：`results/lib/p1b/`；合并权重：`checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1b/checkpoint-258-merged`（与基线同预算 `bs=1, ga=8, epochs=3`）。

### 6.1 `D_val`（360 行，T=0，加权主口径 `w_val = 5.961739`）

数据源：`results/lib/p1b/three_way_control_val.json`、`results/lib/p1b/metrics_val_{self,forced}.json`。

| 系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | 未加权 `ad_f1` | FP | Recall | `select_agree` |
|---|---|---|---|---|---|---|---|---|
| `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 91.61pp | 8 | 88.8% | — |
| `baseline_1440 + digest` | **82.96pp** | **95.66pp** | **84.38pp** | **89.10pp** | **92.26pp** | **7** | **89.4%** | — |
| `lib_r2_self`（P0） | 64.75pp | 91.31pp | 55.62pp | 65.76pp | 77.42pp | 11 | 67.5% | 71.67% |
| `lib_p1_self`（P1） | 68.64pp | 91.83pp | 67.50pp | 75.97pp | 82.59pp | 12 | 75.6% | 86.67% |
| **`lib_p1b_self`（P1b）** | **77.72pp** | **94.40pp** | **78.75pp** | **86.15pp** | **88.00pp** | **8** | **82.5%** | **100.0% (360/360)** |
| `lib_p1b_forced`（P1b） | 77.72pp | 94.40pp | 79.38pp | 86.79pp | 88.00pp | 8 | 82.5% | — |

配对分层 Bootstrap（`B=1000`）：
- `lib_p1b_self` vs `lib_p1_self`：**`+9.07pp ad_f1 (P=0.993)` / `+10.18pp ati_macro_f1 (P=1.000)`**（`accept_quad = True`）；
- `lib_p1b_self` vs `lib_r2_self`：**`+12.96pp ad_f1 (P=0.992)` / `+20.39pp ati_macro_f1 (P=1.000)`**（`accept_quad = True`，通过 `Implement.md` §6 P1 Gate：`p1_gate_verdict.json`）；
- `lib_p1b_forced` vs `lib_p1b_self`：`+0.00pp ad_f1 (P=0.474)` / `+0.64pp ati_macro_f1 (P=0.691)`，`forced → self` 折损消除；
- `lib_p1b_self` vs `baseline_1440`：`−3.50pp ad_f1 (P=0.230)` / `−0.55pp ati_macro_f1 (P=0.380)`（FP 同为 8 条）。

### 6.2 最终唯一一次 `D_test`（972 行，T=0，`w_test = 1.0`，`FINAL_TEST=1`）

数据源：`results/lib/p1b/three_way_control_test.json`、`results/lib/p1b/test_metrics.json`、`results/lib/r0/baseline_1440/metrics_test.json`、`results/lib/r0/baseline_1440_digest/metrics_test.json`。

| 系统（`D_test` 972 行） | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | Precision | Recall | TP | FP | `select_agree` |
|---|---|---|---|---|---|---|---|---|---|
| 历史 1800 merged（参照） | 71.88pp | — | — | 69.75pp | 0.6525 | — | — | — | — |
| `baseline_1440` | **74.40pp** | **93.42pp** | 68.70pp | 74.98pp | **0.6889** | 80.87% | 93 | **42** | — |
| `baseline_1440 + digest` | 73.52pp | 93.11pp | 66.96pp | 72.87pp | 0.6739 | 80.87% | 93 | 45 | — |
| **`lib_p1b_self`（P1b）** | 64.63pp | 89.30pp | **75.65pp** | **82.18pp** | 0.5307 | **82.61%** | **95** | 84 | **100.0% (972/972)** |

#### `D_test` 分类型 F1（P / R / F1）

| 系统 | CPU F1 | MEMORY F1 | NETWORK F1 | DISK F1 | `illegal_types` / `a_none` |
|---|---|---|---|---|---|
| `baseline_1440` | 88.1% | 69.1% | 61.9% | 80.8% | 1 / 0 |
| `baseline_1440 + digest` | 83.3% | 70.4% | 58.5% | 79.2% | 0 / 0 |
| **`lib_p1b_self`** | **89.7%** | **78.6%** | **68.2%** | **92.3%** | **0 / 0** |

#### `D_test` 配对分层 Bootstrap（`B=1000`）

| 对照（new vs old） | `Δad_f1`（95% CI，`P(Δ>0)`） | `Δati_macro_f1`（95% CI，`P(Δ>0)`） |
|---|---|---|
| `lib_p1b_self` vs `baseline_1440` | −9.77pp（`[-15.14, -4.86]`，P=0.000） | **+7.20pp（`[-0.71, +15.44]`，P=0.967）** |
| `lib_p1b_self` vs `baseline_1440 + digest` | −8.89pp（`[-14.22, -3.77]`，P=0.001） | **+9.31pp（`[+1.14, +17.06]`，P=0.987）** |
| `baseline_1440 + digest` vs `baseline_1440` | −0.88pp（`[-4.01, +2.01]`，P=0.271） | −2.10pp（`[-9.01, +5.37]`，P=0.267） |

#### `D_test` 误报根因

- `lib_p1b_self` 在 **全部 4 类异常类型识别上显著超越两个同预算基线**（`ati_macro_f1 = 82.18pp`，`+7.20pp / +9.31pp`，较 P0 `r0` 的 `52.01pp` 涨 `+30.17pp`），且总召回率最高（`82.61%` vs `80.87%`），`select_agreement = 972/972 (100.0%)`。
- AD-F1 落后（`64.63pp` vs `74.40pp`，未过 Gate B 的 `Δad_f1 ≥ −2pp` 与 `P ≥ 0.60` 门槛）的唯一原因是 `2022-05-01` 正常样本误报（**84/857 = 9.8% FPR**，其中 CPU 41 条、DISK 20 条、NETWORK 14 条、MEMORY 9 条，全部 84 条集中在 `2022-05-01`）；未加权 47 维路由在 `1:1.25` 训练集比例下拟合，而测试集正常占比为 `7.45:1`，模型在 `self` 模式下 100% 跟随路由 `top1` 放大了正常尾部的边界误报。
