# P0 lite / Gate B 结果

P0 lite 的两卡训练闭环已经跑完：S4 目标、库版 SFT、`baseline_1440`、D_val 双形态、一轮外循环、Gate B 和一次测试集评测。结论是 **Gate B 失败**：库版模型在 D_val 和测试集上都明显低于同预算基线，外循环没有产生可接受的编辑。

profile：`2gpu`（2 × RTX PRO 6000 96 GiB）。本轮 `results/lib/r0/` 与 `checkpoints/` 已清理；下面的路径是产物约定，数字保存在本文。Gate A 的原始判决仍是失败；训练入口用的是 E→D 级联 gate（见 [lib_p0_lite_gate_a.md](lib_p0_lite_gate_a.md) §10）。

**口径说明**：本文的四元组是不加权口径。`library/metrics.py` 已改为按测试先验加权（`D_val` 的 `w_split=5.961739`，加权后库版 D_val `ad_f1` 从 71.93pp 降到 34.04pp），不加权值现在记在 `unweighted` 字段；按旧口径读本文数字会高估约一倍。重判口径见 [docs/improvements.md](../improvements.md) IMP-010。

**解码口径**：本文的 D_val 与测试集数字是 `temperature 1.0`、每条采样一次的结果，种子间差未测（I9）。profile 与 `library.eval_final` 已改为 T=0 默认并支持 `--seeds`（IMP-012）；本文数字要按新解码重测后才能和新的 gate 判决并列。

---

## 1. 数据与目标

| 项 | 值 |
|---|---|
| S4 eligible（`D_tr \ D_probe`） | 960 |
| `sft_train` | 692（`target_ratio=0.7208`，对 `D_tr` 为 0.4806） |
| `blind_success` / `gt_rationalization` / `rejected` | 421 / 271 / 268 |
| `primary_blind_success_rate` | 0.4385 |
| `topk_pass_rate` | 0.7740 |
| `gt_fallback_rate` | 0.3833 |
| A 类校验拒绝率（blind / GT） | 0.5126 / 0.2582 |
| 分支（guard / abstain / routed） | 18 / 63 / 879 |

两条产量线用 eligible 分母：`0.7208 ≥ 0.6`、`0.3833 ≤ 0.6`，通过。`target_ratio_d_tr` 只作参考。

## 2. D_val

| 模型 / 形态 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP |
|---|---|---|---|---|---|---|
| 库版 r0，forced | 77.60pp | 77.22pp | 68.75pp | 72.77pp | 0.689 | 64 |
| 库版 r0，self | 71.93pp | 66.39pp | 70.63pp | 71.03pp | 0.572 | 116 |
| `baseline_1440`，self | **89.39pp** | **90.83pp** | **76.25pp** | **81.55pp** | 0.921 | 12 |

`self` 的 `select_agree` 只有 0.1201；模型在无预填时基本不按冻结路由选择 strategy。库版 self 比 forced 低 5.67pp ad_f1，同时 NORMAL 误报从 64 升到 116。

## 3. 外循环

第 1 轮 propose 的结果是 `no_candidate`：

- ADD：D_probe 的缺口簇没有一个同时满足 `coverage_share < 0.10`、`oracle_success_rate < 0.40` 和至少 5 条正确 rollouts；
- MERGE / PRUNE：没有合格项；
- `evolve_log.jsonl` 如实记录 `no_candidate`，没有制造编辑。

`ROUNDS=1`、`EVOLVE_MAX_CANDIDATES=1`，因此没有候选 SFT，也没有接受轮次。最终 checkpoint 仍是库版 r0。

## 4. 测试集（只评一次）

| 模型 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP |
|---|---|---|---|---|---|---|
| 库版 r0，self | 30.70pp | 50.31pp | 52.17pp | 52.01pp | 0.184 | 475 |
| `baseline_1440` | **67.39pp** | 90.74pp | 60.87pp | 65.59pp | 0.578 | 68 |

配对 bootstrap（库版 − baseline）：`Δad_f1 = −36.69pp`（95% CI 下界 −41.43pp）、`Δati_macro_f1 = −13.58pp`（下界 −23.10pp），`P(Δ>0)` 接近 0。Gate B 的非劣性门槛是 `Δ ≥ −2pp` 且 CI 下界 `≥ −5pp`，远未达到。

测试集第一次评测在 448/972 被 SIGKILL（batch 64 的峰值），记为失败尝试、不计 `test_eval_calls`；第二次用 batch 8 完成，`test_eval_calls=1`。两次的 `exp` 分别是 `lib_r0_test_self` 与 `lib_r0_b8_test_self`。

## 5. Gate B 清单

| 检查 | 结果 | 说明 |
|---|---|---|
| Gate A 前置 | pass | 原 Gate A 失败；E→D 级联 gate 通过并作为训练前置 |
| 至少一轮被接受 | **fail** | 第 1 轮 `no_candidate`，0 个接受轮次 |
| 产量线 | pass | eligible 0.7208、GT 兜底 0.3833 |
| 测试集只评一次 | pass | `test_eval_calls=1` |
| 最终 D_val 优于 r0 | **fail** | 无接受轮次，无法比较 |
| 测试结果存在 | pass | `test_metrics.json` |
| 最终 checkpoint 与测试一致 | pass | `checkpoint-132-merged` |
| 对 `baseline_1440` 非劣 | **fail** | 测试集 ad_f1 −36.69pp |
| 测试集冻结对照组 | not_run | A–E/R0/R_argmax/R_full/R_oracle 未在测试集实跑 |
| 规则审计结论 | pass | 9 条，4 条 misleading 被停用 |
| S4 趋势可解释 | not_run | 只有 1 轮 |
| 验证边界声明 | pass | `report.md` §12 |

这张表是旧口径的 12 项。当前代码新增第 13 项 `beats_baseline_with_digest`（I8）：D_val 上库版 `self` 对 `baseline_1440 + digest` 的加权 delta 与配对 bootstrap，两个 F1 的 delta 都为正且 `P(Δ>0) ≥ gates.min_prob_gain` 才通过；对照缺失记 `not_run`。对照数据与训练见 [../improvements.md](../improvements.md) IMP-014，三方表格由 `library.report` 渲染。

## 6. 误差分解

逐样本对齐后：

| split | 库版正确 | baseline 正确 | 两者都对 | 只有库版对 | 只有 baseline 对 | 两者都错 |
|---|---|---|---|---|---|---|
| D_val | 239/360 | 327/360 | 220 | 19 | 107 | 14 |
| test | 489/972 | 882/972 | 462 | 27 | 420 | 63 |

库版的异常召回不差，问题在 NORMAL：

| split | 库版 FP（NORMAL） | baseline FP | 库版 precision | baseline precision |
|---|---|---|---|---|
| D_val | 116/200 | 12/200 | 0.572 | 0.921 |
| test | 475/857 | 68/857 | 0.184 | 0.578 |

per-type recall：

| split | 模型 | CPU | MEMORY | NETWORK | DISK |
|---|---|---|---|---|---|
| D_val | 库版 | 0.575 | 0.825 | 0.975 | 0.450 |
| D_val | baseline | 0.725 | 0.775 | 0.850 | 0.700 |
| test | 库版 | 0.517 | 0.828 | 0.586 | 0.143 |
| test | baseline | 0.897 | 0.621 | 0.345 | 0.571 |

库版在 MEMORY/NETWORK 上更高，在 CPU/DISK 上明显退化；NORMAL 误报在 D_val 和测试集都稳定在 55–58%，baseline 只有 6–8%。这不是测试集漂移，而是决策边界整体偏“异常”。forced D_val 也有 FP 64（self 116），说明库块本身在抬高误报，不只是 `[Select]` 没学会。

## 7. I8 三方对照（D_val，加权口径）

本节是 S4 输入形态与解码修复（IMP-012、IMP-014）之后的重训，checkpoint 与 §2–§6 的归档轮不是同一批；本节数字是加权主口径（D_val `w_split=5.961739`），§2–§6 是不加权，不能混表比较。

同一批 1440 条 self_disc 目标、同一预算（bs 1 × grad_accum 8 × 2 卡、3 epochs、max_length 32768）、同一贪婪解码（T=0、`seed=20261207`，见 IMP-012），唯一变化是 prompt 里有没有 `digest-lite-4`，以及库版的库块与目标来源：

| 模型 | 目标 | 库块 | digest | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | precision | FP |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_1440` | 1440 全 GT | 无 | 无 | 81.21pp | 95.14pp | 81.88pp | 86.71pp | 0.749 | 8 |
| `baseline_1440 + digest` | 1440 全 GT | 无 | `digest-lite-4` | **82.96pp** | **95.66pp** | **84.38pp** | **89.10pp** | 0.774 | 7 |
| 库版 `self` | 596（盲解 348 + GT 248） | 有 | `digest-lite-4` | 56.10pp | 91.44pp | 31.25pp | 40.09pp | 0.713 | 5 |

checkpoint：库版 `checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_r0_fix/checkpoint-114-merged`，plain `.../aiops2022_ad_ati_self_disc_1440_2gpu/checkpoint-270-merged`，digest `.../aiops2022_ad_ati_self_disc_1440_digest_2gpu/checkpoint-270-merged`；两个 baseline 的 SFT 步数与库版同为 3 epochs、global batch 16。

库版对 `baseline_1440 + digest` 的配对分层 bootstrap（1000 次，主口径）：`Δad_f1 = −26.86pp`（95% CI 下界 −37.10pp，`P(Δ>0)=0.000`）、`Δati_macro_f1 = −49.00pp`（下界 −56.66pp，`P=0.000`）。`report.md` 的 `Three-way control (D_val, weighted)` 与 `gate_b_verdict.json:beats_baseline_with_digest` 记录同一组数，Gate B 该项为 **fail**。

逐样本计数（D_val 160 异常 / 200 正常）：

| 模型 | TP | FN | FP | TN | 召回 | 误报率 |
|---|---|---|---|---|---|---|
| `baseline_1440` | 142 | 18 | 8 | 192 | 0.888 | 0.040 |
| `baseline_1440 + digest` | 143 | 17 | 7 | 193 | 0.894 | 0.035 |
| 库版 `self` | 74 | 86 | 5 | 195 | 0.463 | 0.025 |

三件事可以直接读出：

1. **digest 是正的、但很小**：同数据同预算下 `+1.75pp ad_f1`、`+2.39pp ati_macro_f1`，FP 从 8 降到 7。旧 Gate B 的 7–10 倍 FP 差不能归给 digest。
2. **库版输在召回与类型，不在误报**：FP 5 比两个 baseline 都低，但漏掉 86/160 个异常、ATI 只有 31.25pp。earlier 的 `checkpoint-132` 是「边界偏异常」，修复 SFT 输入形态并改 T=0 后变成了「边界偏正常、类型错」。两个 checkpoint 的失败模式相反，不能混着解释。
3. **目标来源与样本量仍未隔离**：库版只有 596 条目标（盲解 + GT），两个 baseline 是 1440 条全 GT。这一项属于 I6；I8 的结论只到「digest 不能解释库版的差距」。

## 8. 结论

库版 SFT 在同预算下输给普通 `self_disc` 基线：D_val `−17.46pp ad_f1`（self vs baseline），测试集 `−36.69pp`。这与 Gate A 的 H3 一致——digest-only 很强，而 8 条 strategy 的库块在完整 prompt 里主要是干扰；外循环在 D_probe 上也没有找到可补的缺口。主因按影响排序是 NORMAL 误报/校准、库块 prompt 干扰、S4 目标数量（692 vs 1440）与 A 类拒绝率、以及 `[Select]` 内化和 CPU/DISK 类型覆盖。

P0 lite 到此结束。P1/P2 的 CPU 基础设施已经落地（`library/knowledge_rules.py`、`library/evolve_p2.py`），但规则 gate 与 P2 gate 都还没有通过。

## 9. 复现

```bash
# S4（已完成，产物在 results/lib/r0/sft_*）
python -m library.build_sft_targets --stage blind   --run-dir results/lib/r0 --model-path LLMs/Qwen3.5-9B --max-tokens 2048
python -m library.build_sft_targets --stage targets --run-dir results/lib/r0 --model-path LLMs/Qwen3.5-9B

# 库版 SFT 与 D_val
bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh pos1_neg6 aiops2022_ad_ati_lib_2gpu_r0
python -m library.eval_final --split val --mode both --run-dir results/lib/r0 \
    --model checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_r0/checkpoint-132-merged

# baseline_1440
python -m library.baseline_1440 --stage data
python -m library.baseline_1440 --stage eval --split val  --model <baseline-merged>
python -m library.baseline_1440 --stage eval --split test --model <baseline-merged>

# 外循环 1 轮
python -m library.build_sft_targets --stage rollouts --run-dir results/lib/r0 --model-path <pi_r>
python -m library.evolve --stage propose --run-dir results/lib/r0 --rollouts results/lib/r0/rollouts.jsonl --allow-merge-llm --max-candidates 1
python -m library.evolve --stage evaluate --run-dir results/lib/r0 --model-path <pi_r>
python -m library.evolve --stage select --run-dir results/lib/r0 --baseline-preds results/lib/r0/preds_val_self.jsonl

# Gate B + 测试集一次
python -m library.report --run-dir results/lib/r0
FINAL_TEST=1 python -m library.eval_final --split test --mode self --run-dir results/lib/r0 --model <final-merged> --batch-size 8
python -m library.report --run-dir results/lib/r0
```
