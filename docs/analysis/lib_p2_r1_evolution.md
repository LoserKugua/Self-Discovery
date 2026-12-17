# P2 第 1 轮 GPU 演化实测（`results/lib/p2/rounds/r1/`）

基线 `B0`：`lib_p1b_self`（`results/lib/p1b/preds_val_self.jsonl`、`checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1b/checkpoint-258-merged`）。评测集固定为 `D_val`（360 行：160 异常、200 NORMAL），`T=0.0`，主口径为测试先验加权（`w_test=7.452174`、`w_val=5.961739`）。两个候选在 S4 盲解阶段均以 `B0` 为 $\pi_r$，S5 均从基座 `LLMs/Qwen3.5-9B` 按同预算（`bs=1, ga=8, epochs=3`）重训。

---

## 1. 结论

1. **第 1 轮正式判决：拒绝并回滚至 `B0`（`results/lib/p2/rounds/r1/decision.json`）**。`n_cand = 2`，多重比较校正后接受门槛 `P(Δ>0) ≥ 0.900`。两个候选在 `D_val` `self` 形态下均未通过 §1 四元组接受谓词，`library.evolve --stage select` 按规则回滚到 `p1b`。
2. **两候选对比与关键发现**：
   - `split_H_NORM`（7 策略，将 `H_NORM` 按 `p_class=0.90` 拆分为 `H_NORM.1` / `H_NORM.2`）：`self` 为 `71.91 / 92.49 / 77.50 / 85.31pp`（FP=12，FN=30，`select_agreement=360/360`），相对 `p1b` `Δad_f1 = −5.80pp (P=0.073)`、`Δati_macro_f1 = −0.84pp (P=0.284)`；仅 DISK F1 提升 `+2.07pp`（`82.86 → 84.93%`）。
   - `mutate_H_NORM_H_CPU_H_DISK`（6 策略，`MUTATE+CARD` 引用 `DIS_CPU_1/2` 与 `DIS_DISK_1/2` + S4 `--h-norm-guard-p 0.90` 防翻盘守卫）：`self` 为 `73.64 / 93.23 / 77.50 / 85.85pp`（FP=10，FN=32，`select_agreement=360/360`，零格式重试），相对 `p1b` `Δad_f1 = −4.07pp (P=0.170)`、`Δati_macro_f1 = −0.30pp (P=0.402)`；CPU F1 升至 **`85.71%`**（`+2.38pp`）、NETWORK F1 升至 **`93.67%`**（`+1.36pp`）。
   - **`forced` 对照暴露决定性机制**：`mutate_H_NORM_H_CPU_H_DISK` 在 `forced` 下将 `D_val` FP 压至 **`6/200`（3.0% FPR，低于 `baseline_1440` 的 8 条与 `baseline_1440 + digest` 的 7 条）**，加权 `ad_f1` 达 **`78.32pp`**、加权 `ad_acc` 达 **`94.84pp`**（均高于 `p1b` 的 `77.72 / 94.40pp`）；但 `ati_macro_f1` 为 `83.01pp`（FN=34）。

---

## 2. `D_val` 完整对比表（360 行，T=0，加权主口径）

数据源：`results/lib/p2/rounds/r1/decision.json`、`results/lib/p2/rounds/r1/candidates/*/metrics_val_{self,forced}.json`、`results/lib/p1b/metrics_val_self.json`。

| 系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | 未加权 `ad_f1` | FP | FN | `select_agree` |
|---|---|---|---|---|---|---|---|---|
| `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 91.61pp | 8 | 18 | — |
| `baseline_1440 + digest` | **82.96pp** | **95.66pp** | **84.38pp** | **89.10pp** | **92.26pp** | 7 | **17** | — |
| `lib_p1b_self`（`B0`） | **77.72pp** | **94.40pp** | **78.75pp** | **86.15pp** | **88.00pp** | 8 | **28** | 100.0% |
| `split_H_NORM`（`self`） | 71.91pp | 92.49pp | 77.50pp | 85.31pp | 86.09pp | 12 | 30 | 100.0% |
| `split_H_NORM`（`forced`） | 67.48pp | 90.95pp | 74.38pp | 82.87pp | 84.11pp | 15 | 33 | — |
| `mutate_H_NORM_H_CPU_H_DISK`（`self`） | 73.64pp | 93.23pp | 77.50pp | 85.85pp | 85.91pp | 10 | 32 | 100.0% |
| `mutate_H_NORM_H_CPU_H_DISK`（`forced`） | **78.32pp** | **94.84pp** | 74.38pp | 83.01pp | 86.10pp | **6** | 34 | — |

### 分类型 F1（`self`，`D_val`）

| 系统 | CPU F1 | MEMORY F1 | NETWORK F1 | DISK F1 | `illegal` / `a_none` |
|---|---|---|---|---|---|
| `lib_p1b_self`（`B0`） | 83.33% | **86.11%** | 92.31% | 82.86% | 0 / 0 |
| `split_H_NORM`（`self`） | 81.16% | 82.86% | 92.31% | **84.93%** | 0 / 0 |
| `mutate_H_NORM_H_CPU_H_DISK`（`self`） | **85.71%** | 82.86% | **93.67%** | 81.16% | 0 / 0 |

### S4 趋势对照（`sft_stats.json`）

| 指标 | `p1b`（`B0`） | `split_H_NORM` | `mutate_H_NORM_H_CPU_H_DISK` |
|---|---|---|---|
| `n_targets / eligible` | 1366 / 1440 (`94.86%`) | 1382 / 1440 (`95.97%`) | 1359 / 1440 (`94.38%`) |
| `blind_success` | 1227 (`85.21%`) | 1239 (`86.04%`) | **1240 (`86.11%`)** |
| `gt_fallback_rate` | 14.79% | 13.96% | **10.69%**（纯 GT `5.14%`） |
| `h_norm_guard_anomaly_dropped` | 0 | 0 | 46 |
| `source_imbalance_gap` | 0.1677 | **0.1404** | 0.1577 |
| `faithfulness_violations` | 0 | 0 | 0 |

---

## 3. 误差定位与机制解释

1. **校准路由本身有效，但 `self` 模式下的 `H_NORM` 翻盘仍是主误报源**：`alpha=0.60` 校准路由在 `D_val` 200 条 NORMAL 上仅将 2 条误路由至异常策略（`H_CPU` 0 条、`H_MEM` 0 条、`H_NET` 1 条、`H_DISK` 1 条，路由器自身 FPR 仅 `1.0%`）。
   - 在 `split_H_NORM` 中，`H_NORM.2` 收到的 9 条正常样本有 5 条被翻盘为 CPU 误报，`H_NORM.1` 仍有 5 条高置信翻盘（共 10/12 FP 来自 `H_NORM`）；
   - 在 `mutate_H_NORM_H_CPU_H_DISK` 中，尽管 S4 守卫已清空 `p_NORM ≥ 0.90` 且无规则触发的矛盾训练标签，但 `self` 模式下仍有 8/10 条 FP 来自 `H_NORM` 翻盘（其中 5 条 `p_NORM = 0.90–0.98`）；而 `forced` 形态通过证据前的强制策略指令把 FP 压至 `6/200`（`ad_f1 = 78.32pp`）。
2. **`alpha = 0.60` 的召回代价**：将 NORMAL logit 平移 `+1.0712` 把部分弱信号异常（尤其 DISK 与 MEMORY）推进 `H_NORM`，使 `FN` 从 28 增至 32–34，压低 `ati_acc` 与 `ati_macro_f1`。
3. **工程修补（见 `docs/improvements.md` IMP-023）**：修复了 `build_sft_targets.py`、`coverage.py` 与 `lib_validation.py` 中策略 ID 正则不支持点号（`.`）的缺陷，并修正 `Router.route()` 同类型子策略下的 `fallback` 选取逻辑。

---

## 4. 零重训先验与多维 `normal_guard` 实测（`results/lib/p2_guard/`）

### 4.1 `--prompt-variant system`（`D_val`，零重训，已否决）

在已按 `user` 放置训练的 `p1b` 与 `mutate_3` 上将库块移到 `system` 段会破坏训推一致性，双双大幅回退：
- `p1b`：`77.72 / 86.15pp`（FP=8, FN=28）→ `system` `68.97 / 82.59pp`（FP=13, FN=35，`−8.75 / −3.56pp`）；
- `mutate_3`：`73.64 / 85.85pp`（FP=10, FN=32）→ `system` `67.50 / 82.94pp`（FP=13, FN=39，`−6.14 / −2.91pp`）。

### 4.2 `D_tr` 拟合多维 P1+P2 `normal_guard`（零重训叠加 `p1b_self`）

在 `results/lib/p2_guard/` 中仅用 `D_tr`（1440 行）拟合 `alpha=0.60` 47 维校准路由与多维 `normal_guard`（`primary == H_NORM` 且 `p_NORM ≥ thr` 且零条 P1 `discriminative` 规则触发），按 `config/lib_2gpu.yaml` 预注册门槛 `guard_min_normal_precision = 0.95` 自动选出 `thr = 0.95`（`D_tr` OOF `trigger_rate = 44.4%`、`P(NORMAL|trig) = 0.9516`、`deploy_P = 0.9915`，首次通过原 `0.95` 守卫准入门）。

叠加到冻结 `lib_p1b_self` 预测上的 `D_val`（360 行）与 `D_test`（972 行，`FINAL_TEST=1`）实测（数据源：`results/lib/p2_guard/metrics_{val,test}_self_guarded.json`）：

| 集合与系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | Precision | Recall | FP | FN | 省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_val` `lib_p1b_self`（原版） | 77.72pp | 94.40pp | 78.75pp | 86.15pp | 0.7347 | 82.50% | 8 | 28 | 0.0% |
| `D_val` **`p1b + 多维 guard`** | **80.18pp** | **95.21pp** | 78.12pp | 85.74pp | **0.7855** | 81.88% | **6** | 29 | **43.6%** |
| `D_test` `baseline_1440` | **74.40pp** | **93.42pp** | 68.70pp | 74.98pp | **0.6889** | 80.87% | **42** | 22 | 0.0% |
| `D_test` `baseline_1440 + digest` | 73.52pp | 93.11pp | 66.96pp | 72.87pp | 0.6739 | 80.87% | 45 | 22 | 0.0% |
| `D_test` `lib_p1b_self`（原版） | 64.63pp | 89.30pp | **75.65pp** | **82.18pp** | 0.5307 | **82.61%** | 84 | **20** | 0.0% |
| `D_test` **`p1b + 多维 guard`** | **65.74pp** | **89.81pp** | **75.65pp** | **82.18pp** | **0.5460** | **82.61%** | **79** | **20** | **47.9%** |

- **配对分层 Bootstrap（`B=1000`）**：
  - `D_val`：`+2.46pp ad_f1`（`[−0.73, +6.79]`，`P=0.859`），FP `8 → 6`（低于双基线），`ad_acc 95.21pp` 超 `baseline_1440`（`95.14pp`）；
  - `D_test`：**`+1.12pp ad_f1`（`[+0.24, +2.21]`，`P=0.995`）**，`saved_fp = 5`（DISK 3、CPU 2），**`lost_tp = 0`**，`ati_macro_f1` 保持 `82.18pp`（`+7.20 / +9.31pp` 超双基线），同时跳过 **47.9%（466/972）** 窗口的 LLM 推理。
- **剩余 79 条 `D_test` FP 的精确归因**：79 条中有 **76 条**在原 `p1b`（`alpha=0.0`）验证卡里被路由为异常策略（`H_CPU=40, H_DISK=15, H_NET=13, H_MEM=8`）；而在 `p2`（`alpha=0.60`）路由下，其中 **30 条**已直接改判为 `H_NORM`（`p_NORM ∈ [0.50, 0.95)`），只是离线叠在 `p1b` 旧预测上未把 `alpha=0.60` 验证卡真正喂给 `p1b` 模型重跑推理。

### 4.3 零重训在线推理（`results/lib/p2_live/`：`p1b` 权重 + `alpha=0.60` 验证卡 + `thr=0.95` 守卫）

不重训模型，直接将 `results/lib/p2_guard/router.json`（含 `D_tr` OOF 拟合的 `alpha=0.60` 校准路由与 `thr=0.95` 多维守卫）接入现役 `p1b/checkpoint-258-merged`，在 `D_val`（360 行）与 `D_test`（972 行，`FINAL_TEST=1`）上执行在线推理并叠加守卫短路（数据源：`results/lib/p2_live/metrics_{val,test}_self{,_guarded}.json`）：

| 集合与系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | Precision | Recall | FP | FN | FPR | 省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_val` `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 0.7485 | 88.75% | 8 | 18 | 4.00% | 0.0% |
| `D_val` `baseline_1440 + digest` | **82.96pp** | 95.66pp | **84.38pp** | **89.10pp** | 0.7740 | **89.38%** | 7 | **17** | 3.50% | 0.0% |
| `D_val` `lib_p1b_self` | 77.72pp | 94.40pp | 78.75pp | 86.15pp | 0.7347 | 82.50% | 8 | 28 | 4.00% | 0.0% |
| `D_val` `p2_live_raw`（`alpha=0.60` 卡） | 78.69pp | 94.91pp | 75.00pp | 83.43pp | 0.7802 | 79.38% | 6 | 33 | 3.00% | 0.0% |
| `D_val` **`p2_live + guard (0.95)`** | **81.33pp** | **95.72pp** | 74.38pp | 83.00pp | **0.8409** | 78.75% | **4** | 34 | **2.00%** | **43.6%** |
| `D_test` `baseline_1440` | **74.40pp** | **93.42pp** | 68.70pp | 74.98pp | **0.6889** | 80.87% | **42** | 22 | **4.90%** | 0.0% |
| `D_test` `baseline_1440 + digest` | 73.52pp | 93.11pp | 66.96pp | 72.87pp | 0.6739 | 80.87% | 45 | 22 | 5.25% | 0.0% |
| `D_test` `lib_p1b_self` | 64.63pp | 89.30pp | **75.65pp** | **82.18pp** | 0.5307 | **82.61%** | 84 | **20** | 9.80% | 0.0% |
| `D_test` `p2_live_raw`（`alpha=0.60` 卡） | 68.66pp | 91.36pp | 73.91pp | 80.93pp | 0.6013 | 80.00% | 61 | 23 | 7.12% | 0.0% |
| `D_test` **`p2_live + guard (0.95)`** | **69.43pp** | **91.67pp** | 73.91pp | 80.93pp | **0.6133** | 80.00% | **58** | 23 | **6.77%** | **47.9%** |

- **配对分层 Bootstrap（`B=1000`）**：
  - `D_val`（`p2_live + guard`）：相对 `lib_p1b_self` `Δad_f1 = +3.61pp ([−3.52, +10.94], P=0.844)`、`Δati_macro_f1 = −3.15pp ([−5.77, −0.88])`；`ad_f1`（`81.33pp`）超过 `baseline_1440`（`81.21pp`），`ad_acc`（`95.72pp`）同时超过两基线，FP 减半至 4 条（`2.00% FPR`）。
  - `D_test`（`p2_live + guard`）：相对 `lib_p1b_self` **`Δad_f1 = +4.81pp ([+1.08, +8.54], P=0.996)`**、`Δati_macro_f1 = −1.24pp ([−5.46, +2.06], P=0.274)`；相对 `baseline_1440` `Δad_f1 = −4.97pp ([−9.81, +0.12])`、**`Δati_macro_f1 = +5.96pp ([−1.86, +13.92], P=0.941)`**；相对 `baseline_1440 + digest` `Δad_f1 = −4.08pp ([−9.17, +1.02])`、**`Δati_macro_f1 = +8.06pp ([+0.17, +15.64], P=0.977)`**。
- **`D_test` 分类型与合规指标（`p2_live + guard`）**：CPU F1 **`91.80%`**（`+2.14pp` 超 `p1b`）、DISK F1 **`92.31%`**（持平）、MEMORY F1 `74.51%`、NETWORK F1 `65.12%`；非守卫窗口 `select_agreement = 506/506 (100.0%)`、`illegal = 0`、`a_none = 0`；守卫额外拦截 3 条 FP（DISK 2、CPU 1）、`lost_tp = 0`，跳过 **47.9%（466/972）** 窗口推理。
- **Gate B 核对与剩余 58 条 `D_test` FP 定位**：
  - `D_test` Precision 由 `0.5307` 升至 **`0.6133`（已过 `≥ 0.60` 门槛）**，`ati_macro_f1 = 80.93pp` 保持对两基线 `+5.96 / +8.06pp` 优势；`ad_f1` 相对 `baseline_1440` 的差距由 `−9.77pp` 压缩近半至 `−4.97pp`（仍未达 `≥ 72.40pp` 非劣门槛）。
  - FP 由 `84 → 58`（降 `31.0%`：CPU `41→30`、DISK `20→13`、MEMORY `9→4`、NETWORK `14→11`），全部 58 条仍在 `2022-05-01` 且均为 `branch=routed`：47 条仍被 `alpha=0.60` 路由器判为异常策略（`H_CPU=28`、`H_NET=11`、`H_DISK=6`、`H_MEM=2`），11 条为 `H_NORM` 翻盘。

### 4.4 混合路由（`65% HGB + 35% LogReg`）+ 连续时间块 OOF 零重训实测（`results/lib/p2_hybrid/`）

`D_tr` 诊断发现：旧线性路由 `l2=1.0` 在 `n=1440` 下有效惩罚仅 `0.0007`，在 47 维共线特征上产生大幅正负抵消权重，且随机 5 折 CV 因 `2022-05-01` 相邻分钟窗口泄漏严重低估未见时间块的误报（随机 CV FP=30 vs 连续 4 时间块 `TempCV` FP=46）。为此新增两项可配置能力（[router.py](../../library/router.py)、[router_fit.py](../../library/router_fit.py)）：① **Logit 空间 Product-of-Experts 融合（`--hgb-weight 0.65`）**，将 3 种子浅层正则 `HistGradientBoostingClassifier(d=3, l2=5, leaf=20)` 与线性 softmax 融合；② **连续时间块 OOF（`--temporal-normal-folds`）**，使先验平移扫描与多维守卫拟合均基于真实的未见时间块 OOF。

- **`D_tr` 诚实时间块 OOF（`results/lib/p2_hybrid/router_summary.json`）**：5 类 OOF AUC 全线提升至 `0.951–0.993`（`NORMAL 0.973`、`CPU 0.971`、`MEMORY 0.982`、`NETWORK 0.993`、`DISK 0.951`）；自动选出 `alpha=0.40`（`shift=+0.7141`，`stop_loss_pass=True`，`ad_f1 78.80 → 82.21pp`、`ati_macro_f1 89.28 → 88.28pp`）；多维守卫自动选出 `thr=0.85`（`trigger_rate=51.8%`、`P(NORMAL|trig)=0.9558 ≥ 0.95`、`deploy_P=0.9923`）。
- **零重训接入 `p1b/checkpoint-258-merged` 的 `D_val`（360 行）与 `D_test`（972 行，`FINAL_TEST=1`）实测**（数据源：`results/lib/p2_hybrid/metrics_{val,test}_self{,_guarded}.json`）：

| 集合与系统 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | Precision | Recall | TP / FP / FN | FPR | 省 LLM 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_val` `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 0.7485 | 88.75% | 142 / 8 / 18 | 4.00% | 0.0% |
| `D_val` `baseline_1440 + digest` | 82.96pp | 95.66pp | **84.38pp** | 89.10pp | 0.7740 | **89.38%** | 143 / 7 / 17 | 3.50% | 0.0% |
| `D_val` `lib_p1b_self`（`B0`） | 77.72pp | 94.40pp | 78.75pp | 86.15pp | 0.7347 | 82.50% | 132 / 8 / 28 | 4.00% | 0.0% |
| `D_val` `p2_hybrid_raw` | 83.84pp | 96.10pp | 83.12pp | **89.40pp** | 0.8213 | 85.62% | 137 / 5 / 23 | 2.50% | 0.0% |
| `D_val` **`p2_hybrid + guard (0.85)`** | **85.04pp** | **96.46pp** | 82.50pp | 89.01pp | **0.8508** | 85.00% | 136 / **4** / 24 | **2.00%** | **54.2%** |
| `D_test` `baseline_1440` | **74.40pp** | **93.42pp** | 68.70pp | 74.98pp | **0.6889** | 80.87% | 93 / **42** / 22 | **4.90%** | 0.0% |
| `D_test` `baseline_1440 + digest` | 73.52pp | 93.11pp | 66.96pp | 72.87pp | 0.6739 | 80.87% | 93 / 45 / 22 | 5.25% | 0.0% |
| `D_test` `lib_p1b_self` | 64.63pp | 89.30pp | **75.65pp** | **82.18pp** | 0.5307 | **82.61%** | **95** / 84 / **20** | 9.80% | 0.0% |
| `D_test` `p2_live + guard (0.95)` | 69.43pp | 91.67pp | 73.91pp | 80.93pp | 0.6133 | 80.00% | 92 / 58 / 23 | 6.77% | 47.9% |
| `D_test` `p2_hybrid_raw` | 70.37pp | 91.77pp | 73.91pp | 80.47pp | 0.6129 | **82.61%** | **95** / 60 / **20** | 7.00% | 0.0% |
| `D_test` **`p2_hybrid + guard (0.85)`** | **71.43pp** | **92.18pp** | 73.91pp | 80.47pp | **0.6291** | **82.61%** | **95** / **56** / **20** | **6.53%** | **68.1%** |

- **配对分层 Bootstrap（`B=1000`）**：
  - `D_val`（`p2_hybrid + guard`）：相对 `lib_p1b_self` **`Δad_f1 = +7.32pp ([+0.00, +14.14], P=0.973)`**、**`Δati_macro_f1 = +2.85pp ([−1.19, +7.02], P=0.921)`**，`Δad_acc = +2.06pp`、`Δati_acc = +3.75pp`，**四维全面通过 §1 接受谓词与 §7 Gate**；相对 `baseline_1440` 四维全胜（`+3.83 / +1.32 / +0.62 / +2.30pp`），相对 `baseline_1440 + digest` 反超 `ad_f1`（`+2.08pp`）与 `ad_acc`（`+0.80pp`），`raw` 版同时反超 `ati_macro_f1`（`89.40 vs 89.10pp`）。
  - `D_test`（`p2_hybrid + guard`）：相对 `lib_p1b_self` **`Δad_f1 = +6.80pp ([+2.98, +10.60], P=1.000)`**、召回零损失（`95/115 = 82.61%`）、FP 由 `84 → 56`（降 `33.3%`：CPU `41→34`、DISK `20→12`、NETWORK `14→6`、MEMORY `9→3`、非法类型 `'...'` 1 条），跳过 **68.1%（662/972）** LLM 推理且守卫 `lost_tp = 0`（`saved_fp = 4`）；相对 `baseline_1440` 为 `Δad_f1 = −2.97pp ([−7.37, +1.92], P=0.130)`、**`Δati_macro_f1 = +5.50pp ([−2.63, +13.88], P=0.910)`**，相对 `baseline_1440 + digest` 为 `Δad_f1 = −2.09pp ([−6.91, +3.21])`、**`Δati_macro_f1 = +7.60pp ([−0.53, +15.73], P=0.965)`**。
- **合规与 Gate B 核对**：非守卫窗口 `select_agreement = 100.0%`（`D_val` 165/165、`D_test` 310/310）、零格式重试、`a_none = 0`；`D_test` Precision `0.6291 ≥ 0.60`、`ati_macro_f1 80.47pp` 显著领先双基线，`ad_f1 = 71.43pp` 距 Gate B `72.40pp` 非劣门槛仅差 `0.97pp`（约 4 条 FP）。
