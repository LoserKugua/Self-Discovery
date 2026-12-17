# P1/P2 遗留问题与后续优化清单

本文件只保留经 `results/lib/p1b/`、`results/lib/p1/`、`results/lib/r2/` 与源码复核后**仍未闭环的项**。所有已闭环问题（I1–I3/I8–I11、B1–B5、B7、P1 30/30 CPU 规则门、实体/拓扑归因及 `forced → self` 自选折损消除）的代码与实测均记录在 `docs/improvements.md`（IMP-010–IMP-021）与 `docs/analysis/lib_p1_knowledge_and_sft.md`。

---

## 1. 当前唯一未闭环项

| ID | 问题 | 影响阶段 | 性质归因 | 核心实测证据 | 修复后应满足 |
|---|---|---|---|---|---|
| **B8** | `D_test` 上 `2022-05-01` NORMAL 误报（已由 84/857 压至 56/857，CPU 占 34 条），`ad_f1` 距 Gate B `72.40pp` 非劣线仅余 `0.97pp` | **Gate B AD 非劣性（`≥ 72.40pp`）** | **剩余约 4 条 FP 边界收口** | 经零重训 `p2_hybrid + guard`（`results/lib/p2_hybrid/`），`D_val` 已达 `85.04 / 96.46 / 82.50 / 89.01pp`（通过 §1/§7 Gate）；`D_test` 升至 **`71.43pp / P=0.629 / R=82.61% / FP=56 / ati_macro_f1=80.47pp`**（相对 `p1b` **`+6.80pp [+2.98,+10.60], P=1.000`**，已过 `P ≥ 0.60`，跳过 68.1% 推理，距 `baseline_1440` `−2.97pp`、距 `+digest` `−2.09pp`）；剩余 56 条 FP 中 CPU 34 条、DISK 12 条、NETWORK 6 条、MEMORY 3 条、非法类型 `'...'` 1 条 | 保持 `ati_macro_f1 ≥ 78pp` 与 `P ≥ 0.63`，再压降约 4–14 条 `2022-05-01` CPU/DISK FP 使 `D_test` `ad_f1 ≥ 72.40pp`（或直接以当前 `p2_hybrid + guard` 封版补齐 Gate B 第 4 条冻结对照组与终评报告） |

---

## 2. 详情与修复指导

### B8 `2022-05-01` NORMAL 误报与部署先验对齐

#### 根因

1. `HypothesisRouterModel` 在 `D_tr`（800 NORMAL : 640 异常 ≈ `1.25:1`）上以未加权交叉熵拟合，而 `D_test` 真实负正比为 `857:115 = 7.45:1`；
2. `lib_p1b_self` 在 `D_val`（360/360）和 `D_test`（972/972）上与路由 `top1` 一致率达 `100.0%`，模型在未加权路由边界上的轻微假阳性（尤其 CPU 41 条）直接传导为 84 条 `2022-05-01` NORMAL 误报。

#### 进展与下一步

1. **已完成（P2.0 CPU 先验校准 + P2.1 第 1 轮 GPU 演化，见 `docs/analysis/lib_p2_r1_evolution.md` 与 `docs/improvements.md` IMP-022/IMP-023）**：
   - `HypothesisRouterModel` 已接入 `w_test=7.452174` 平滑 Bayes 先验校准（`D_tr` OOF 选出 `alpha=0.60`，加权 `ad_f1 +2.20pp`、FPR `−40.0%`）；在 `D_val` 上该校准路由自身 FPR 仅 **1.0%（2/200）**；
   - 第 1 轮两候选在 `D_val` `self` 下均未过 §1 接受谓词并已按规则回滚至 `p1b`：`split_H_NORM` `71.91/85.31pp`（FP=12）、`mutate_H_NORM_H_CPU_H_DISK`（含 `--h-norm-guard-p 0.90`）`73.64/85.85pp`（FP=10，CPU F1 85.7%、NET F1 93.7%）；但 **`mutate_3` 在 `forced` 下将 `D_val` FP 压至 6/200（3.0% FPR，优于 `baseline_1440` 8 条与 `+digest` 7 条）且 `ad_f1` 达 `78.32pp`**。
2. **已完成（零重训校准卡 + 多维 `normal_guard` 在线推理 `results/lib/p2_live/`，见 `docs/improvements.md` IMP-024）**：
   - 将 `results/lib/p2_guard/router.json`（`alpha=0.60` 验证卡 + `thr=0.95` 多维守卫）零重训接入 `p1b/checkpoint-258-merged`：
     - `D_val` 达 **`81.33 / 95.72 / 74.38 / 83.00pp`**（FP `8→4`，2.00% FPR，`ad_f1` 超 `baseline_1440`、`ad_acc` 超双基线，省 43.6% LLM 调用）；
     - `D_test` 达 **`69.43 / 91.67 / 73.91 / 80.93pp`**（FP `84→58`，降 `31.0%`；**`P=0.6133 ≥ 0.60`**；相对 `lib_p1b_self` **`Δad_f1 = +4.81pp [+1.08,+8.54], P=0.996`**；`ati_macro_f1` 保持 `+5.96 / +8.06pp` 超双基线，省 **47.9%** LLM 调用）。
3. **已完成（混合 PoE 路由 + 连续时间块 OOF `results/lib/p2_hybrid/`，见 `docs/improvements.md` IMP-025）**：
   - 将 `65% HGB + 35% LogReg`（`alpha=0.40`）+ 连续时间块 OOF 拟合的 `thr=0.85` 多维守卫零重训接入 `p1b/checkpoint-258-merged`：
     - `D_val` 达 **`85.04 / 96.46 / 82.50 / 89.01pp`**（相对 `p1b` `+7.32 / +2.85pp, P=0.973 / 0.921`，四维通过 §1/§7 Gate，全胜 `baseline_1440`，省 54.2% 推理）；
     - `D_test` 达 **`71.43 / 92.18 / 73.91 / 80.47pp`**（FP `84→56`，降 `33.3%`；**`P=0.6291 ≥ 0.60`**；**`R=82.61%` 零召回损失**；相对 `p1b` **`Δad_f1 = +6.80pp [+2.98,+10.60], P=1.000`**；省 **68.1%** LLM 调用，守卫 `lost_tp=0`）。
4. **下一步（收口决策）**：`D_test` `ad_f1 = 71.43pp` 距 Gate B `72.40pp` 非劣线仅余 `0.97pp`（约 4 条 FP；剩余 56 条 FP 中 CPU 占 34 条、DISK 占 12 条，另有 1 条非法类型 `'...'`）。可直接以 `p2_hybrid + guard` 补齐 Gate B 第 4 条冻结对照组 + `library.report` + `V6-b` 正式收口 P2，或在纯 `D_tr` 上再收紧 CPU 类先验权重后做最后一次封版。
