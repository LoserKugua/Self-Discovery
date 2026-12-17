# r1 重跑：I5/I6/I7 验收与 Gate A 重判

**口径**：全部四元组为加权主口径（NORMAL 行按 `D_val` 自己的负正比再乘 `w_test`），
`w_split=5.961739`。不加权值在 `metrics_*.json:unweighted` 与 `gate_a.md` 中并列。
文中每个数字来自 `results/lib/r1/`，命令在 §8。

本轮把 I5（假设路由）、I6（crossfit 与 S4 回收）、I7（digest 尺度与水平门）的代码
放进同一次运行，并在修正 `HYPOTHESIS_PLANS` 的步骤 modality 后重跑了阶段 2–4 与
Gate A。**结论：H1 通过，H2/H3 与 E→D 级联不通过；目标构建的两条产量线一条通过、
一条不通过。按预注册规则停在 lite，未进入 SFT 与 Gate B。**

| 项 | 结果 |
|---|---|
| 库 | `G` + `H_NORM/H_CPU/H_MEM/H_NET/H_DISK`，hash `96baba69…`，591 token |
| 路由 | 假设路由，五条 OOF AUC `0.891/0.876/0.887/0.946/0.873`，全过 0.65 门；`tau_route=0.65`；`normal_guard` 未入库 |
| R0 | `G`（D_probe 加权 `ad_f1=0.4950`） |
| Gate A | H1 **通过**（`+0.5570 / +0.4446`）；H2 **不通过**（`ad_acc −0.1826`）；H3 **不通过**（`ati_macro_f1 −0.2086`） |
| E→D 级联 | **不通过**：E `30.11pp` → 级联 `27.97pp`；H2c/H3c 均 FAIL |
| S4 目标 | `1345/1440 = 93.4%`（线 ≥90% 通过）；GT 目标占 `75.1%`（线 ≤60% 不通过） |
| 验收 | V1–V5 全过；`check_digest_scale --strict` 通过 |

---

## 1. 运行设置

profile `2gpu`（2 × RTX PRO 6000 96 GiB），`results/lib/r1`。

- EG：`digest-lite-4` + `eg.level_gate=true` + `metric_norm_stats.json`（102 个指标，
  只用 D_tr NORMAL 800 行拟合）。`signal_report` 按 manifest 限定 1440 行，V1 通过。
- 库：`build_initial_library --init-mode hypothesis`。本轮修正了计划表的步骤
  modality：`H_NORM.3`/`H_CPU.3`/`H_NET.1`/`H_MEM.3`/`H_DISK.3` 改为 `TM`，
  `H_MEM.2` 改为 `LM`。原写法把「实体影响 / 边缘时延」声明成单一模态，模型的正确引用
  被 A 类校验判为 `step ... has modality T but cites ['M..']`，是上一轮 306 条 GT 拒收
  的唯一原因。
- 路由：`route_target=hypothesis`、`--crossfit`；五折 OOF 覆盖全部 D_tr 1440 行，
  `router_fold{0,1}.json` 在另一折上拟合。`normal_guard` 在全部 D_tr 上按
  `P(NORMAL|trigger) ≥ 0.95` 拟合，未达标，因此不存在 guard 分支。
- S4：`--crossfit --fallback-policy gt_rationalize`，`gt_repair_max=2`。
  `blind` 2880 次（1440 样本 × top-2），`gt_rollouts.jsonl` 1485 行（含跨轮复用）。

## 2. I7：digest 尺度与水平门

D_val 360 行，同一 `eg.jsonl`，`python scripts/checks/check_digest_scale.py --run-dir
results/lib/r1 --split val --strict`：

| 口径 | AUC(max 幅度) | NORMAL ≥+100% | 异常 ≥+100% | 差值 |
|---|---|---|---|---|
| 未拟合尺度（复现旧行为） | 0.7927 | 77.0% | 90.0% | +13.0pp |
| 水平门 + `digest-lite-4` | 0.8236 | 57.0% | 83.8% | +26.8pp |
| 水平门 + `digest-lite-5` | 0.8111 | 51.5% | 81.2% | +29.8pp |

三条都过 `AUC ≥ 0.787`；NORMAL 强偏离率从 77% 降到 51–57%，与异常的差从 13pp 扩到
27–30pp。`digest-lite-5` 未切换为默认：E 组的加权 `ad_f1` 验收在本轮不成立（§5），
按 IMP-017 的预注册保持 4。

`signal_report` 的副作用：水平门后 `node.M.cpu` 对 NETWORK 的单变量 AUC 由 0.612
降到 0.493，被列入 `weak_univariate`；`node.M.latency` 对 NETWORK 由 0.716 升到 0.865，
`edge.latency` 由 0.809 升到 0.844。假设路由的 OOF AUC 未受影响（§3）。

## 3. I5：假设路由与 `[Select]` 理由

`router_summary.json`（fit scope = D_tr crossfit，1440 行）：

| 条目 | OOF OvR AUC | 适用条件覆盖率 | precision |
|---|---|---|---|
| `H_NORM` | 0.891 | 0.4215 | 0.615 |
| `H_CPU` | 0.876 | 0.0576 | 0.518 |
| `H_MEM` | 0.887 | 0.0910 | 0.649 |
| `H_NET` | 0.946 | 0.0729 | 0.895 |
| `H_DISK` | 0.873 | 0.0840 | 0.868 |

五条全部过 `min_oof_auc=0.65`，`degraded_to_r0=false`；`router_fold0/1` 各 720 行拟合、
720 行路由。`normal_guard` 未入库：`P(NORMAL|trigger)` 在 D_tr 上没有任何一维达到 0.95。
`tau_route=0.65` 是在 D_probe 覆盖矩阵上扫描得到的。

D_probe 查表模拟（不是 gate）：`R0(sim) 0.4950 / 0.4381`、`R_oracle(sim)
0.9510 / 0.8597`、`R_argmax(sim) 0.6851 / 0.6614`；oracle 覆盖 0.9167，正例子集 0.8131。

`[Select]` 理由由 `render_select_reason()` 从窗口信号生成；V4 在 1345 条目标上得到
1121 条去重理由，引用的 ID 全部存在，`select_reason_nonconstant` 与
`select_reason_ids_valid` 均通过。

## 4. Gate A（`digest-lite-4`，五组实跑）

五组 D_val 360 行，加权：

| 组 | 内容 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | R | FP |
|---|---|---|---|---|---|---|---|---|
| A | 只有 R0（=`G`），无 digest | 24.18pp | 89.80pp | 6.88pp | 12.22pp | 1.000 | 0.138 | 0 |
| B | 只有 R0，有 digest | 37.69pp | 78.73pp | 37.50pp | 50.98pp | 0.288 | 0.544 | 36 |
| C | 全库 + 路由，无 digest | 21.86pp | 81.50pp | 4.38pp | 8.09pp | 0.218 | 0.219 | 21 |
| D | 全库 + 路由，有 digest | 33.51pp | 71.54pp | 26.25pp | 37.98pp | 0.232 | 0.606 | 54 |
| E | 无库，有 digest | 30.11pp | 47.83pp | 58.75pp | 58.83pp | 0.179 | 0.950 | 117 |

| 假设 | 对比 | Δad_f1 | Δati_macro_f1 | Δad_acc | P(Δad_f1>0) | 结果 |
|---|---|---|---|---|---|---|
| H1 | `R_oracle(sim)` vs `R0(sim)` | **+0.5570** | **+0.4446** | +0.1187 | 1.000 | **通过** |
| H2 | 组 D vs 组 A | +0.0933 | +0.2576 | **−0.1826** | 0.976 | **不通过**（acc） |
| H3 | 组 D vs 组 E | +0.0340 | **−0.2086** | +0.2371 | 0.897 | **不通过**（ati_macro） |

归因（同一张表）：

| 差值 | Δad_f1 | Δati_macro_f1 | 含义 |
|---|---|---|---|
| `B − A` | +13.52pp | +38.76pp | digest 的净贡献 |
| `C − A` | −2.31pp | −4.13pp | 库（无 digest）的净贡献 |
| `D − E` | +3.40pp | −20.86pp | 库在 digest 之上的净贡献 |
| `E − A` | +5.94pp | +46.61pp | 只留 digest 的净收益 |

**H1 的意义与限制**：库的覆盖上界确实高（oracle 0.9577 vs R0 0.4006），但这是查表
上界，不是执行结果。H2 的 `ad_acc −18.26pp` 说明路由把大量 NORMAL 窗口送进了异常分支：
D 的 FP 54，A 只有 0。H3 的 `ati_macro_f1 −20.86pp` 说明库块让类型判断变差：E 的
`ati_acc` 58.75pp，D 只有 26.25pp，而 `ad_f1` 只差 3.40pp。失败模式与 r0 相同：
**NORMAL 误报与类型通道，不是覆盖不足**。

E→D 级联（独立预注册 gate）：E `30.11/47.83/58.75/58.83`，级联 `27.97/41.73/58.75/58.83`；
E 判 NORMAL 的 91 行里 D 改判 15 行，H2c（对 A）`ad_acc −0.4806`、H3c（对 E）
`ad_f1 −0.0214`，均不通过。原 Gate A 仍 FAIL。

`H1_vs_null` 未测（`NULL_CONTROL` 未开）；按默认它不阻断判决，本轮不计入通过。

## 5. I6：S4 目标产量与来源

`results/lib/r1/sft_stats.json`（1440 eligible，crossfit）：

| 指标 | 值 | 线 | 结果 |
|---|---|---|---|
| 目标数 | 1345/1440 = **93.4%** | ≥90% | **通过** |
| GT 兜底率 | **75.1%** | ≤60% | **不通过** |
| 来源 | blind 358、GT 987、rejected 95 | — | — |
| 分支 | guard 0、abstain 228、routed 1117 | — | — |
| 盲解通过率（primary） | 34.1% | — | — |
| 来源不平衡 | `|P(GT|异常) − P(GT|NORMAL)| = 0.4528` | ≤0.25 告警 | 超限 |

| 标签 | 盲解目标 | GT 目标 | 拒收 | 合计 |
|---|---|---|---|---|
| NORMAL | 63 | 728 | 9 | 800 |
| CPU | 61 | 74 | 25 | 160 |
| MEMORY | 59 | 84 | 17 | 160 |
| NETWORK | 90 | 54 | 16 | 160 |
| DISK | 85 | 47 | 28 | 160 |

与上一轮（596/1440 = 41.4%，GT 来源 63% 异常/78% NORMAL）相比，目标数由 crossfit
与 `gt_rationalize` 补到 93.4%，但 **NORMAL 目标 92% 来自 GT、异常目标 43% 来自 GT**，
来源与标签仍然强相关，风格泄漏风险比上一轮更大。原因是路由把 NORMAL 窗口送到
`H_NORM`（561 条），而 `H_NORM` 的强制盲解大多输出 `<class>A>` + `<type>None</type>`，
A 类校验判为标签不符，只能转 GT；GT 条件化后再由模型按参考标签写出 NORMAL 链。

95 条最终拒收全部是 GT 输出 `class=B` 而 GT 为异常（重试两次仍拒绝命名异常）；
盲解尝试的 A 类拒收率 69.6%，GT 拒收率 8.8%。`fallback_rationalized=431`：
primary 失败而 fallback 解对的窗口按 `gt_rationalize` 保留路由的 `[Select]` 并走 GT。

V4 全部通过：输入是部署形态（`input_mode=self`，0 行 forced）、无 GT 泄漏、
`[Select]` 与 `router_fold` 一致（0 条不一致）、理由非常量且 ID 合法、
`target_ratio_d_tr=0.934 ≥ 0.90`、`label_x_source` 与来源不平衡已记录。

## 6. I11：非法类型

离线（`handoff/results/lib_r0/preds/`）：`preds_val_self_system.jsonl` 2 条
`SERVICE`，`preds_val_self.jsonl` 1 条 `SERVICE`，`preds_val_self_top2.jsonl` 1 条
`LOAD`（NORMAL 误报行）。`library.metrics.evaluate(...).illegal_types` 返回
`{count: 2, by_label: {"SERVICE": 2}, on_anomaly_count: 2}`，与文档验收一致。
V5 的 `illegal_types_counted` / `illegal_types_not_a_label` 通过：非法类型按真实类的
FN 计，不进入 4 类分母，四元组不变。

端到端未测：本轮 Gate A 与级联都不通过，按规则没有进入 SFT，因此没有新 checkpoint 的
`metrics_*.json`。字段会在下一次评测时自动写入。

## 7. 结论

1. **I5 的准入门成立**：五条假设的 OOF AUC 0.87–0.95，适用条件覆盖率 5.8–42%，
   `[Select]` 理由由证据生成。路由目标从「哪条会成功」改成「先验证哪一层」是可学的。
2. **I7 的尺度修复成立**：NORMAL 强偏离行从 77% 降到 51–57%，最大幅度 AUC 仍在
   0.79–0.82；`digest-lite-5` 通过离线验收，但 E 组加权验收未通过，保持 4。
3. **I6 只修好了一半**：目标数 41.4% → 93.4%，但 GT 占比 75.1%、来源不平衡 0.45。
   根因是 `H_NORM` 的强制盲解在 NORMAL 窗口上输出 A+None，以及 `tau=0.65` 后
   abstain 从 505 降到 228。
4. **Gate A 仍失败**，失败模式没变：库的覆盖上界高（H1 通过），但执行后 NORMAL 误报
   增加（H2 acc）且类型通道被库块拖累（H3 ati_macro）。E 组单独就比 D 组高 20.86pp
   `ati_macro_f1`。按预注册规则停在 lite，未跑 SFT 与 Gate B。
5. 已报告结论的状态需要更新：`docs/analysis/lib_p0_lite_gate_a.md` 的 H1/H2/H3 数字
   属于 r0 的 mined 库；本轮 r1 的同名判定见 §4，两者不能拼表。

## 8. 复现

```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
RUN=results/lib/r1

# 阶段 0/1：划分、D_tr 尺度、EG、信号报告
$PY -m library.split --rollouts "<1800 rollouts.jsonl>" --out $RUN/split_manifest.json
$PY -m knowledge.eg_lite --fit-norm-stats --manifest $RUN/split_manifest.json \
    --out $RUN/metric_norm_stats.json
$PY -m knowledge.eg_lite --split train --out $RUN/eg.jsonl \
    --norm-stats $RUN/metric_norm_stats.json
$PY -m knowledge.signal_report 1 --eg $RUN/eg.jsonl --manifest $RUN/split_manifest.json \
    --out $RUN/signal_report.json

# 阶段 2/3：假设库、覆盖、路由（crossfit）
$PY -m library.build_initial_library --run-dir $RUN --init-mode hypothesis
$PY -m library.coverage_runner --stage cover --split probe --run-dir $RUN --library $RUN/library_it0.json
$PY -m library.router_fit --run-dir $RUN --library $RUN/library_it0.json --crossfit
$PY -m library.coverage_runner --stage cover --split val --run-dir $RUN --library $RUN/library_it0.json

# Gate A 与级联
$PY -m library.coverage_runner --stage ablation --run-dir $RUN --library $RUN/library_it0.json
$PY -m library.gate_a --run-dir $RUN --library $RUN/library_it0.json
$PY -m library.gate_cascade --run-dir $RUN

# S4
$PY -m library.build_sft_targets --stage blind --run-dir $RUN --crossfit --model-path LLMs/Qwen3.5-9B
$PY -m library.build_sft_targets --stage targets --run-dir $RUN --crossfit \
    --model-path LLMs/Qwen3.5-9B --fallback-policy gt_rationalize
$PY scripts/checks/lib_validation.py --stage v4 --run-dir $RUN
$PY scripts/checks/check_digest_scale.py --run-dir $RUN --split val --strict
```
