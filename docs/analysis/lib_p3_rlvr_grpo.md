# P3 RLVR（2 卡 `ms-swift 4.5.0 GRPO`）实测报告

本报告记录 `Implement.md` §8 规划的 P3 RLVR 完整实测：从 `p1b/checkpoint-258-merged` 出发，在 `p2_hybrid` 验证卡与多维守卫残差分布上执行两轮 2 卡 GRPO（`lam1` 与 `lam2_v2`），并对 `D_val`（360 行，全部 6 个 epoch checkpoint）与 `D_val` 唯一四维 Pareto 胜出点（`lam2v2_ckpt120`）的 `D_test`（972 行，诊断评测）做定量验收。

**核心结论**：两轮 6 个 checkpoint 均未通过 `Implement.md` §1/§8 的 `D_val` 显著性四元组 Gate（`n_cand=3` 校正门槛 `P(Δ>0) ≥ 0.933`），按纪律回滚保留 **`p2_hybrid + guard`** 为 `aiops2022` 现役配置。诊断 `D_test` 验证 `lam2v2_ckpt120 + guard` 与 `p2_hybrid + guard` 的 `TP/FP/FN/TN` 精确持平（`95 / 56 / 20 / 801`，`ad_f1 = 71.43pp`），其中 `2022-05-01` NORMAL 边界发生 `13 进 13 出` 零和互换，证明剩余误差源于上游遥测特征重叠而非 LLM 推理不稳。

---

## 1. P3.1 非守卫 `D_tr` 采样与训练池构建

严格限定在 `D_tr`（1440 行，`assert_no_val` / `assert_no_test` 硬检查）内部使用 `results/lib/p2_hybrid/router_fold{0,1}.json` 交叉拟合折路由过滤安静正常窗口：

- 折路由过滤 `767 / 1440 (53.3%)` 安静正常窗口，保留 **673 条非守卫残差样本**（`NORMAL 72 / CPU 148 / MEMORY 151 / NETWORK 159 / DISK 143`）。
- 使用 `mindlog` 环境 vLLM 对 `p1b/checkpoint-258-merged`（`thinking=True, T=1.0, k=4`）采样 `2,692` 条轨迹（`results/lib/p3_rlvr/rlvr_rollouts_train.jsonl`，均值 `r_ans=0.783, r_fmt=0.844, r_faith=0.840`）：

| 类别 | 非守卫总数 | `pass_0` | `pass_1` | `pass_2` | `pass_3` | `pass_4` | `r_ans_var > 0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NORMAL` | 72 | 19 | 7 | 5 | 5 | 36 | **18** |
| `CPU` | 148 | 29 | 7 | 3 | 13 | 96 | **28** |
| `MEMORY` | 151 | 23 | 2 | 1 | 13 | 112 | **17** |
| `NETWORK` | 159 | 5 | 0 | 0 | 5 | 149 | **6** |
| `DISK` | 143 | 14 | 3 | 1 | 14 | 111 | **23** |
| **合计** | **673** | **90** | **19** | **10** | **50** | **504** | **92** |

- 仅 `92 / 673 (13.7%)` 样本存在有效 `r_ans` 组内方差，`504 / 673 (74.9%)` 已稳定 `pass_4`。剔除 `77` 条零方差全错样本（避免 4/4 FP 组内被 `r_fmt` 差异正向强化），构建两版高方差训练集：
  - **V1（`results/lib/p3_rlvr/grpo_train.jsonl`，112 条）**：92 条 `r_ans_var > 0` + 20 条分层 `pass_4` 锚点（17.9%）；
  - **V2（`results/lib/p3_rlvr/grpo_train_v2.jsonl`，120 条）**：在 V1 基础上补入 8 条 `D_tr` 守卫内安静 NORMAL 锚点（抑制 `raw` 形态正常漂移）。

---

## 2. 两轮 GRPO 训练轨迹

共同配置：`ms-swift 4.5.0 GRPO`，`G=4`，`max_completion_length=2048`，`per_device_bs=1, grad_accum=4`（2 卡每步 2 prompts × 4 = 8 completions），`--enable_thinking true --no_add_non_thinking_prefix`，LoRA `rank=8 / alpha=16`，Liger Kernel，峰值显存 `35.4–36.0 GiB / 95 GiB`，`use_vllm=false`（约 `73.8 s/step`），奖励 `R = r_ans + 0.1·r_fmt + 0.2·r_faith·[r_ans > 0]`。

| 轮次与超参 | Epoch | `reward` | `r_ans` | `r_fmt` | `r_faith` | `zero_std` | `kl` | `mean_len` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **P3.2a `lam1`** (`λ_fp=1.0, wrong_ati=0.2, fn=0.0, lr=1e-5, β=0.02`, 168 步) | Ep 1 (1–56) | `0.819` | `0.574` | `0.967` | `0.741` | `0.55` | `0.0007` | `763` |
| | Ep 2 (57–112) | **`0.832`** | `0.583` | `0.965` | **`0.761`** | `0.48` | `0.0010` | `768` |
| | Ep 3 (113–168) | `0.824` | `0.584` | `0.961` | `0.723` | `0.42` | `0.0011` | `782` |
| **P3.2b `lam2_v2`** (`λ_fp=2.0, wrong_ati=0.4, fn=-0.2, lr=3e-5, β=0.005`, 180 步) | Ep 1 (1–60) | `0.705` | `0.461` | `0.963` | `0.738` | `0.58` | `0.0020` | `759` |
| | Ep 2 (61–120) | **`0.722`** | **`0.474`** | `0.976` | **`0.752`** | `0.53` | `0.0061` | `748` |
| | Ep 3 (121–180) | `0.682` | `0.435` | `0.985` | `0.744` | `0.66` | `0.0087` | `731` |

两轮均在 **Epoch 2** 达到 `reward` 与 `r_faith` 峰值，Epoch 3 出现轻度过拟合；全程格式合规率 `0.96–0.985`，无截断、无长度膨胀、无 KL 崩溃。

---

## 3. `D_val`（360 行）6 个 Checkpoint 验收与 §1 Gate 判决

主口径按测试先验加权（`w_test = 7.452174`），均配套 `results/lib/p2_hybrid/router.json` 验证卡与多维守卫（`thr=0.85`）；每轮 `n_cand = 3`，校正门槛 `P(Δ > 0) ≥ 0.933`：

| 方案（+ `p2_hybrid` 守卫） | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `TP / FP / FN` | `Δad_f1 (P)` | `Δati_f1 (P)` | §1 Gate |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **`p2_hybrid + guard`（B0 基线）** | `85.04pp` | `96.46pp` | `82.50pp` | `89.01pp` | `136 / 4 / 24` | — | — | 基线 |
| `lam1_ckpt56` (Ep 1) | `85.04pp` | `96.46pp` | `82.50pp` | `88.97pp` | `136 / 4 / 24` | `+0.00pp (0.485)` | `-0.04pp (0.486)` | REJECT |
| `lam1_ckpt112` (Ep 2) | **`86.29pp`** | **`96.83pp`** | `81.88pp` | `88.57pp` | `135 / 3 / 25` | `+1.25pp (0.707)` | `-0.43pp (0.349)` | REJECT |
| `lam1_ckpt168` (Ep 3) | `85.93pp` | `96.75pp` | `80.62pp` | `87.47pp` | `134 / 3 / 26` | `+0.89pp (0.624)` | `-1.53pp (0.121)` | REJECT |
| `lam2v2_ckpt60` (Ep 1) | `83.48pp` | `96.02pp` | `81.88pp` | `88.26pp` | `136 / 5 / 24` | `-1.56pp (0.158)` | `-0.75pp (0.290)` | REJECT |
| **`lam2v2_ckpt120` (Ep 2)** | **`85.40pp`** | **`96.54pp`** | **`83.12pp`** | **`89.42pp`** | **`137 / 4 / 23`** | **`+0.36pp (0.547)`** | **`+0.41pp (0.679)`** | **REJECT（四维 Pareto 支配 B0，未达显著门槛）** |
| `lam2v2_ckpt180` (Ep 3) | `84.32pp` | `96.31pp` | `81.88pp` | `88.90pp` | `134 / 4 / 26` | `-0.72pp (0.172)` | `-0.11pp (0.466)` | REJECT |

- `lam1_ckpt112` 将 `D_val` FP 由 4 压至 3（`ad_f1 +1.25pp`），但 `wrong_ati=0.2 / fn=0.0` 使不确定错类样本转向 NORMAL，造成 `ati_macro_f1 -0.43pp`；
- `lam2v2_ckpt120` 通过 `wrong_ati=0.4 / fn=-0.2` 修复了 ATI 权衡，在 `D_val` 上四维全超 B0（`CPU F1 82.2→84.9%`, `DISK F1 84.5→86.1%`, `NETWORK 97.4%`），但 360 行上仅变动 8 行，净增益低于显著性门槛。

---

## 4. `lam2v2_ckpt120` 的 `D_test`（972 行）诊断评测

为检验 `D_val` 唯一四维 Pareto 胜出点（`lam2v2_ckpt120`）在测试集上的行为，独立在 `results/lib/p3_rlvr/eval_lam2v2_ckpt120/` 执行 `D_test` 诊断评测（不修改 `results/lib/p2_hybrid/`）：

| 方案（`D_test` 972 行） | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | `P / R` | `TP / FP / FN / TN` | 省 LLM 调用 |
|---|---:|---:|---:|---:|---|---|---:|
| **`p2_hybrid + guard`（现役）** | **`71.43pp`** | **`92.18pp`** | **`73.91pp`** | **`80.47pp`** | `62.9 / 82.6%` | `95 / 56 / 20 / 801` | `68.1%` (`lost_tp=0`) |
| `lam2v2_ckpt120` raw | `69.57pp` | `91.36pp` | `73.91pp` | `79.95pp` | `59.6 / 83.5%` | `96 / 65 / 19 / 792` | `0.0%` |
| **`lam2v2_ckpt120 + guard`** | **`71.43pp`** | **`92.18pp`** | **`73.91pp`** | **`80.37pp`** | `62.9 / 82.6%` | `95 / 56 / 20 / 801` | `68.1%` (`lost_tp=1`) |

逐样本差异分析（`preds_test_self_guarded.jsonl` vs `p2_hybrid`）：

- 全量 972 行中仅 **32 行**发生变化，其中 **29 行全为 `2022-05-01` NORMAL 样本**：消掉 **13 条**原 FP（10 CPU / 2 DISK / 1 NETWORK），同时新产生 **13 条** FP（8 CPU / 2 DISK / 2 NETWORK / 1 MEMORY），形成精确 `13 进 13 出` 零和置换；
- 额外消除了 `p2_hybrid` 遗留的 1 条非法类型 `'...'`（`illegal_type: 1 → 0`），115 条真实异常上仅 3 行变化（`+1` CPU 召回、`-1` NETWORK 错类变漏报、`1` MEMORY→DISK）。

---

## 5. 结论与资产留存

1. **回滚判决**：按 `Implement.md` §1/§8 纪律，P3 两轮 GRPO 均未通过 `D_val` 显著性 Gate，`aiops2022` 现役配置回滚保持 **`p2_hybrid + guard`**（`p1b/checkpoint-258-merged` + `results/lib/p2_hybrid/router.json`）。
2. **科学定位**：在 `p1b` SFT + `p2_hybrid` 验证卡与多维守卫之后，单模型推理侧已接近上限（非守卫 `D_tr` 仅 92 条存在 `pass@4` 方差，`D_test` 剩余 56 条 `2022-05-01` FP 为上游特征重叠/高信号负样本边界）。
3. **留存产物**：
   - 可复现代码：`library/rlvr_reward.py`、`library/rlvr_data.py`、`scripts/lora/Qwen3.5-9B-swift-grpo.sh`、`config/lib_2gpu.yaml: rl`；
   - 评测指标与明细：`results/lib/p3_rlvr/{rlvr_rollouts_train.jsonl,grpo_train.jsonl,grpo_train_v2.jsonl,eval_*}`；
   - 峰值 LoRA adapter：`checkpoints/Qwen3.5-9B-swift/aiops2022_rlvr_p3_lam1/checkpoint-112` 与 `aiops2022_rlvr_p3_lam2_v2/checkpoint-120`（临时 18 GiB 合并权重与非峰值中间 adapter 已清理）。
