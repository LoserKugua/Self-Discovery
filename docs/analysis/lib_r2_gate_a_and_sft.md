# r2 端到端实测：IMP-019 修复后的 Gate A、S4 与三方 SFT 对照

**口径**：全部四元组为主口径（NORMAL 按部署先验缩放，`w_test=7.452174`，D_val `w_split=5.961739`）；不加权值并列参考，不进判决。产物目录为 `results/lib/r2/`，模型为 `LLMs/Qwen3.5-9B`（2 × RTX PRO 6000，贪婪解码 `T=0, seed=20261207`）。

**结论**：
1. IMP-019 修复（去除重复 `LIB_EVIDENCE_BLOCK`、前移 `{forced_block}`、清理 `LIB_SELECT_RULES`/`LIB_OUTPUT_FORMAT`、补齐 `run_ablation()` 对 C/D 组按 `router.json` 路由、修复 `gate_a.py:null_control()` 的 `strategy_id` 读取）后，全链路 `<class>A + <type>None` 矛盾由 97.5% 降至 **≤0.03%**，`illegal_types=0`。
2. **Gate A**：`user` 放置版中 `H1`、`H1_vs_null`、`H2` 全过，`H3` 仅因 `ati_acc` 差 1 个样本（90/160 vs 91/160，−0.62pp vs −0.50pp 容差）判 FAIL；将库块移至 `system`（`Group D_system`）后，**`H1`、`H1_vs_null`、`H2`、`H3` 四项全部通过**（`D_system` 基座无 SFT 达 `ad_f1=61.72pp / ati_macro_f1=70.87pp / FP=13`）。
3. **S4 + V4**：`targets=1357/1440 (94.24%)`，`blind_success=1112 (81.9%)`，`gt_fallback_rate=22.78%`（由 r1 的 75.1% 压低 52.3pp），`blind_class_a_type_none=1/2880 (0.03%)`，V4 20/20 全过。
4. **S5 LoRA SFT 与 D_val 加权三方对照**：同预算（`bs=1, accum=8, epochs=3`）训练后，`lib_r2_self` 较旧 `lib_r0_self` 大幅提升（`ad_f1 56.10 → 64.75pp`，`ati_macro_f1 40.09 → 65.76pp`），但仍显著落后 `baseline_1440 + digest`（`82.96 / 89.10pp`，差 `−18.21pp / −23.34pp`，`P=0.000`）。P0 lite 的工程缺陷已出清，剩余差距来自 P0 四步模板的召回与实体级归因瓶颈（P1 范围）。

---

## 1. 阶段 3 覆盖矩阵、路由与扰动零模型

产物：`results/lib/r2/{coverage_probe,coverage_val,coverage_val_null}_summary.json`、`router_summary.json`。

- `coverage_probe`（240 × 6 = 1440 格）：`class_a_type_none=0/1440`，`parse_failures=1`，`prefill_miss_rate=0.0049`。
- `router_fit --crossfit`（D_tr 1440，假设路由）：5 条 OOF OvR AUC `H_NORM 0.891 / H_CPU 0.876 / H_MEM 0.887 / H_NET 0.946 / H_DISK 0.873`，全过 0.65 门；`R0=G`，`tau_route=0.75`，`normal_guard` 未入库。
- `coverage_val`（360 × 6 = 2160 格）：`class_a_type_none=1/2160 (0.05%)`，`R0(sim) ad_f1=47.33pp / ati_macro_f1=38.46pp`，`R_oracle(sim) 92.26pp / 82.23pp`。
- `coverage_val_null`（360 × 5 = 1800 格，`G_perm1..5`）：`class_a_type_none=0/1800`，`null_oracle 83.64pp / 74.76pp`。
- V1、V2、V3、V5 全部通过。

---

## 2. Gate A（五组实跑 + `Group D_system`）

产物：`results/lib/r2/ablation.json`、`ablation_D_system.json`、`gate_a_verdict.json`、`gate_a.md`。

| 组 | 内容 | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | 不加权 `ad_f1` | P (w) | R | FP (/200) | `a_none` |
|---|---|---|---|---|---|---|---|---|---|---|
| A | R0 (`G`)，无 digest | 17.14pp | 89.28pp | 6.88pp | 12.16pp | 17.14pp | 1.000 | 0.094 | 0 | 0 |
| B | R0 (`G`)，有 digest | 44.58pp | 88.42pp | 27.50pp | 39.38pp | 54.08pp | 0.514 | 0.394 | 10 | 0 |
| C | 全库 + 路由，无 digest | 65.55pp | 93.94pp | 46.25pp | 60.87pp | 65.55pp | 1.000 | 0.488 | 0 | 0 |
| D | 全库 + 路由 + digest（`user`） | 61.85pp | 90.79pp | 56.25pp | 68.64pp | 74.26pp | 0.606 | 0.631 | 11 | 0 |
| D (`system`) | 全库（system）+ 路由 + digest | 61.72pp | 90.28pp | **59.38pp** | **70.87pp** | **75.99pp** | 0.578 | 0.662 | 13 | 0 |
| E | 无库，有 digest | 25.66pp | 36.15pp | 56.88pp | 57.65pp | 65.93pp | 0.149 | 0.931 | 143 | 0 |

四项预注册假设判决：

| 假设 | 对比 | Δ `ad_f1` | `P(>0)` | Δ `ati_macro_f1` | `P(>0)` | Δ `ad_acc` | Δ `ati_acc` | 结果 |
|---|---|---|---|---|---|---|---|---|
| H1 | `R_oracle` vs `R0` | +44.92pp | 1.000 | +43.76pp | 1.000 | +7.68pp | +50.00pp | **PASS** |
| H1_vs_null | 真实库 oracle vs 5×步骤重排 null | +8.62pp | 1.000 | +7.47pp | 0.987 | +1.63pp | +12.50pp | **PASS** |
| H2 (`user`) | D vs A | +44.71pp | 1.000 | +56.48pp | 1.000 | +1.51pp | +49.38pp | **PASS** |
| H3 (`user`) | D vs E | +36.20pp | 1.000 | +10.98pp | 0.994 | +54.64pp | −0.62pp | FAIL（差 1 例） |
| H2 (`system`) | D (`system`) vs A | +44.57pp | 1.000 | +58.70pp | 1.000 | +1.00pp | +52.50pp | **PASS** |
| H3 (`system`) | D (`system`) vs E | +36.06pp | 1.000 | +13.21pp | 0.999 | +54.13pp | +2.50pp | **PASS** |

净归因（`user` 组）：库净贡献 `C − A = +48.40pp / +48.70pp`，`D − E = +36.20pp / +10.98pp`；digest 净贡献 `B − A = +27.44pp / +27.22pp`。

---

## 3. 阶段 4 S4 数据构建与 V4 校验

产物：`results/lib/r2/sft_stats.json`、`results/lib/r2/checks/v4.md`。

| 项 | r1（修 B1/B2 前） | r2（修 B1/B2 后） | 门槛 |
|---|---|---|---|
| 目标数 / 占比（D_tr 1440） | 1345（93.4%） | **1357（94.24%）** | ≥ 90%（crossfit） |
| `blind_success` | 334（24.8%） | **1112（81.9%）** | — |
| `gt_rationalization` | 1011 | **245** | — |
| `gt_fallback_rate` | 75.1%（不通过） | **22.78%（通过）** | ≤ 60% |
| NORMAL 盲解成功数 | 64 / 800（8.0%） | **757 / 800（94.6%）** | — |
| `blind_class_a_type_none` | 755 / 774（H_NORM 97.5%） | **1 / 2880（0.03%）** | ≤ 2% |
| `source_imbalance_gap` | 0.4528 | **0.3182** | 警告线 0.25 |
| V4 全部检查 | FAIL（1345 行 B2 残留） | **PASS（20/20）** | 全过 |

---

## 4. 阶段 5/6：同预算 LoRA SFT 与 D_val 加权三方对照

checkpoint：`checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_r2/checkpoint-255-merged`（`bs=1, accum=8, epochs=3, max_length=32768`，global batch 16）。产物：`results/lib/r2/metrics_val_{self,forced,self_system}.json`、`results/lib/r2/three_way_control_val.json`。

| 模型（D_val 360，加权） | 加权 `ad_f1` | 加权 `ad_acc` | `ati_acc` | `ati_macro_f1` | 不加权 `ad_f1` | P (w) | R | FP (/200) | `illegal` | `a_none` |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline_1440` | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 91.61pp | 0.749 | 0.888 | 8 | 0 | 0 |
| **`baseline_1440 + digest`** | **82.96pp** | **95.66pp** | **84.38pp** | **89.10pp** | **92.26pp** | **0.774** | **0.894** | **7** | 0 | 0 |
| `lib_r2_self`（部署形态） | 64.75pp | 91.31pp | 55.62pp | 65.76pp | 77.42pp | 0.622 | 0.675 | 11 | 0 | 0 |
| `lib_r2_forced`（冻结路由） | 62.63pp | 90.20pp | 61.88pp | 72.65pp | 77.89pp | 0.571 | 0.694 | 14 | 0 | 0 |
| `lib_r2_self_system` | 64.92pp | 90.65pp | 55.62pp | 62.62pp | 80.41pp | 0.584 | 0.731 | 14 | 0 | 1 |
| *(对照：r0 `lib_r0_self`)* | *56.10pp* | *90.35pp* | *31.25pp* | *40.09pp* | *60.91pp* | *0.713* | *0.463* | *5* | *n/a* | *n/a* |

配对加权 bootstrap（相对 `baseline_1440 + digest`）：
- `lib_r2_self − baseline_1440_digest`：`Δad_f1 = −18.21pp (P=0.000)`、`Δad_acc = −4.35pp`、`Δati_acc = −28.75pp`、`Δati_macro_f1 = −23.34pp (P=0.000)`。
- `lib_r2_forced − baseline_1440_digest`：`Δad_f1 = −20.33pp (P=0.000)`、`Δati_macro_f1 = −16.44pp (P=0.000)`。
- 各类 F1 对比（`lib_r2_self` vs `lib_r2_forced` vs `baseline_1440 + digest`）：
  - CPU：`62.5%` / `67.7%` vs `86.5%`
  - MEMORY：`55.6%` / `65.7%` vs `84.6%`
  - NETWORK：`85.3%` / `86.5%` vs `94.9%`
  - DISK：`59.6%` / `70.8%` vs `90.4%`
- 内化选择一致率（`select_agreement`）：`lib_r2_self` 为 `258/360 = 71.67%`（`missing_select=0`），`lib_r2_forced` 为 `360/360 = 100.0%`；`self` 相对 `forced` 损失 `−6.25pp ati_acc / −6.89pp ati_macro_f1`。
- I11 落盘验收：`metrics_val_{self,forced,self_system}.json` 均完整记录 `illegal_types` 与 `evaluator_result.illegal_type_count=0`。

---

## 5. 瓶颈归因与复现命令

- **为什么库版 SFT 仍低于 `baseline_1440 + digest`**：
  1. **S4 目标信息量上限**：`baseline_1440 + digest` 的 1440 条目标来自 `self_disc` 自由多步推理（召回 89.4%）；r2 S4 目标为基座在 4 步短模板上的盲解自蒸馏（`lib_r2_self` 仅较基座 `Group D` 涨 `+2.90pp ad_f1`，异常召回卡在 67.5%）。
  2. **实体级判别信号不足（B6）**：CPU / MEMORY / DISK 召回仅 42.5–55.0%，缺少同实体跨模态对齐与 trace 拓扑谓词（`callee_of`/`on_lat_path`），需进入 P1 知识层解决。
  3. **内化路由损失**：`self` 形态 28.3% 样本偏离冻结路由，损失 6.9pp `ati_macro_f1`。

复现入口（仓库根）：

```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
RUN_DIR=results/lib/r2 NULL_CONTROL=1 bash scripts/pipeline/aiops2022_library_pipeline.sh
```
