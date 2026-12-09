# P0 lite / Gate A 结果

两轮实验，同一个问题：**库 + 路由在训练之前是否已经有信息增量**。

| 轮次 | 库的构造 | H1 | H2 | H3 | Gate A |
|---|---|---|---|---|---|
| R1 | 五条策略由 `D_tr` 已做对目标抽象而来 | 不通过 | 不通过 | 不通过 | 失败 |
| R2 | 恢复 html 的 S0 通道：缺口样本上自拟计划 + ADD | **通过** | 不通过 | 不通过 | 失败 |

R2 的结论更清楚：**库有覆盖增量，但执行器拿不到**。真正在工作的是 digest，不是库。

profile：`2gpu`（2 × RTX PRO 6000 96 GiB）。所有数字绑定该 profile。产物在 `results/lib/r0/`，方法见 [library.md](../library.md)。

---

## 1. R2：Gate A 判定

| 假设 | 对比 | Δad_f1 | Δati_macro_f1 | 门槛 | 结果 |
|---|---|---|---|---|---|
| H1 库有增量 | `R_oracle(sim)` vs `R0(sim)`，D_val 全 360 行 | **+0.0789** | **+0.2114** | 两个都 ≥ +0.05 | **通过** |
| H2 路由可学 | 组 D vs 组 A，D_val 全 360 行 | **−0.1368** | −0.0899 | 两个都 ≥ +0.02，acc 降 ≤ 0.005 | **不通过** |
| H3 增益来自库 | 组 D vs 组 E，D_val 全 360 行 | **−0.3348** | **−0.4164** | 两个都 ≥ +0.02 | **不通过** |

五组四元组（D_val 360 行，实跑）：

| 组 | 内容 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 |
|---|---|---|---|---|---|
| A | 只有 R0（=S0 条目），无 digest | 47.17pp | 68.89pp | 18.75pp | 28.33pp |
| B | 只有 R0，有 digest | 63.64pp | 64.44pp | 46.25pp | 53.28pp |
| C | 全库 + 路由，无 digest | 26.73pp | 58.89pp | 5.62pp | 9.18pp |
| D | 全库 + 路由，有 digest | 33.49pp | 61.39pp | 11.25pp | 19.34pp |
| E | 无库，有 digest | **66.97pp** | 59.44pp | **60.00pp** | **60.98pp** |

归因：

| 差值 | Δad_f1 | Δati_macro_f1 | 含义 |
|---|---|---|---|
| `B − A` | **+16.47pp** | **+24.95pp** | digest 的净贡献 |
| `C − A` | −20.44pp | −19.15pp | 库（无 digest）的净贡献 |
| `D − E` | **−33.48pp** | **−41.64pp** | 库在 digest 之上的净贡献 |
| `E − A` | +19.80pp | +32.65pp | 只留 digest 的净收益 |

`D − A` = −13.68pp，按纪律不归因给任何单一因素。

---

## 2. H1 通过说明什么，H2 失败又否定什么

**H1 通过**：库的覆盖上界确实比最好的单条高。D_val 上 oracle 覆盖 87.5%（`positive_subset` 71.88%），把每条的 ad_f1 列出来更清楚：

| 条目 | ad_f1 | ati_macro_f1 |
|---|---|---|
| G（现有单条 meta-cot） | 25.00pp | 35.04pp |
| S1–S5（模态分组挖出的策略） | 29.93–39.82pp | 39.82–51.49pp |
| A1（S0 缺口计划挖出） | 33.33pp | 45.74pp |
| S0（自拟计划） | **45.77pp** | **62.19pp** |
| R_oracle | 53.66pp | 83.32pp |

按 R0 冻结规则在 `D_probe` 上选出的是 `S0`，它同时也是 D_val 上最强的一条。`R_oracle − R0 = +7.89pp`，说明「按样本挑对条目」这件事本身有价值。`G` 单列如上（纪律要求 `R0 ≠ G` 时必须给 `G` 单独一行）：`G` 是 D_val 上最弱的一条。

**H2 不通过**：但从组间结构看，失败原因不是路由学不会，而是 **8 条库整体渲染进 prompt 会拖垮执行器**：

- A（只有 S0 一块）47.17pp → C（8 块）26.73pp：同样的强制选择，多出来的 7 块让 ad_f1 掉了 20.44pp。
- 路由本身的质量不差：OOF top-1 一致率 0.80，guard 触发率 1.25% 且 `P(NORMAL|触发)=1.0`，`τ_route=0.75`。
- 所以 H2 的负值来自 prompt 里塞了 8 条几乎同质的路径，而不是来自选错。

**H3 不通过**：`D − E = −33.48pp`。E 组（只有 digest、完全没有策略块）是本轮最好的一组，`ati_macro_f1=60.98pp`。库在 digest 之上净损失 33.48pp。

结论写成一句：**覆盖上界存在，但没有可执行的形式**。库要么被稀释到无效（8 块一起给），要么被压缩到只剩一条（那就不叫库）。

---

## 3. R2 相对 R1 改了什么

R1 的 ADD 素材是「`D_tr` 上已做对目标的抽象」，挖出五条两两 Jaccard 0.976–1.000 的路径，H1 不成立。

R2 恢复 html 的原始设计：ADD 的素材是**模型自己在缺口样本上拟计划并解对**的轨迹，三件东西成套加回（`library.md` §8.1）：

1. `S0` 作为常驻库条目，参与路由与覆盖。
2. 缺口样本上自由生成自拟计划（`n=2`、`T=1.0`，不约束候选策略）。
3. 成功计划交给 GVM 挖一条，记 `source_operator=add`。

效果：

| 指标 | R1 | R2 |
|---|---|---|
| 库内两两 Jaccard（最不相似） | 0.976 | 0.81（S0 vs G） |
| D_probe oracle 覆盖 | 182/240 = 75.8% | 214/240 = 89.2% |
| 单条最好 ad_f1（D_val） | 58.45pp（G） | 45.77pp（S0，R0） |
| `R_oracle − R0`（D_val） | +1.53pp | **+7.89pp** |

自拟计划的探索本身是有效的：缺口样本上 43/98 条 rollout 判对（43.9%），其中 C0 这一簇（40 个 NORMAL 窗口，全部策略都判成异常）有 36/80 判对。**模型自己拟计划时能正确处理这些窗口，照着库里的路径反而不能**——这是本轮最直接的机制解释。

---

## 4. 缺口是什么

D_probe 上所有条目都解不对的样本共 49 个（20.4%）：

| 组成 | 数量 |
|---|---|
| NORMAL（被误报成异常） | 46 |
| CPU | 2 |
| DISK | 1 |

库的 NORMAL 误报率 22.0%，异常漏检率只有 9.7%。**缺口不是"漏检异常"，是"把 NORMAL 说成异常"**，而 R1 的五条策略全都以「逐模态找偏离」为主线，天然放大误报。S0 通道之所以有效，是因为它被允许在 NORMAL 缺口上拟一条**排除式**计划（比较基线稳定性、确认无实体级影响），A1 的七步就是这个形状。

---

## 5. 证据层结论

`D_tr` 上（1800 行，只读训练池）：

| 信号 | AUC CPU | AUC MEMORY | AUC NETWORK | AUC DISK |
|---|---|---|---|---|
| `node.M.cpu` | **0.832** | 0.806 | 0.607 | 0.845 |
| `node.M.mem` | 0.685 | **0.880** | 0.514 | 0.812 |
| `node.M.disk_io` | 0.490 | 0.580 | 0.489 | **0.777** |
| `node.M.latency` | 0.555 | 0.422 | 0.715 | 0.497 |
| `edge.latency` | 0.642 | 0.455 | **0.819** | 0.415 |
| `node.T.self_time` | 0.718 | 0.564 | 0.757 | 0.554 |
| `node.L.severity` | 0.539 | 0.541 | 0.729 | 0.546 |

每个类型都有可分信号。**NETWORK 可分**（`edge.latency` 0.819），与历史 0.548 相反：历史表用节点视角 `request_duration_*` 的 argmax，丢了 istio 边。按历史口径在 D_test 重跑复现出 CPU 0.973 / MEMORY 0.884 / DISK 0.788 / NETWORK 0.541，证明实现无误，D_tr 上 CPU 只有 0.832 来自划分差异（阳性占比 11.8% → 44.4%）。

digest 只用了这些信号中固定槽位的 6 行，就能把 E 组推到 `ati_macro_f1=60.98pp`。**证据层的收益远大于库层的收益**，且两者不在同一量级。

---

## 6. 实现正确性

| 验收 | 结果 |
|---|---|
| V1 证据 ID 存在、时间对齐、手算偏离一致 | 通过 |
| V2 模态标注（无引用 / 未知 ID → `X`） | 通过 |
| V3 0.5 打分、`CoverageRecord` 字段、缓存键、分支互斥、分层 bootstrap | 通过 |
| V4 SFT 目标（Gate A 未通过，按规则跳过并记录） | 通过 |
| V5 未加权四元组与 `utils.metrics` 逐位一致 | 通过 |
| V6 端到端（接受/拒绝路径、可复现 hash） | 通过 |
| smoke（禁标量目标、五组受控块、划分守卫、测试集守卫） | 11/11 |

被检查自身抓到的实现错误，全部已修并补了断言：

1. **指标行只解析分组格式**，静默丢弃全部 container CPU / system.load / disk 序列，占位符游标错位污染后续序列。
2. **digest 引用十六进制 `span_id`**，提示里渲染的是 `[T07]` 标签。
3. **`normal_guard` 尾部方向反了**，声称触发率 1% 实际命中 198/200。
4. **guard 阈值切在相同值中间**，`<=` 命中整组，实际触发率为名义值 10 倍。
5. **挖掘被思考块吃光预算**，4096 token 全花在 `Thinking Process:`。
6. **cover 形态的 prompt 丢掉了策略块**：切分点放在 `### Strategy Selection`（在库槽之后）导致 head 保留了槽位又被清空，1920 个格子测的是同一个 prompt。修复后各条目首次出现差异（S0 0.8167 → A1 0.9146）。
7. **D_probe 与受限消融按文件顺序取前 N**，D_probe 只有 13% 异常（应为 44%），120 行消融子集几乎全 NORMAL，一度让 E 组 ad_f1 在 28pp 与 67pp 之间摆动。两处都改为按层分层抽样。

---

## 7. 下一步

H2/H3 的失败指向一个具体机制：**8 条策略同时进 prompt 会稀释指令**。三条可走的路：

1. **只给路由选中的那一条**（而非整库）。H2 里 `A`（单块）比 `C`（8 块）高 20.44pp，而 oracle 上界比 `A` 高 7.89pp —— 单块 + 正确选择的理论值是 47.17+7.89=55.06pp，远高于 `E` 的 66.97pp 吗？不，还是低于 `E`。所以即使修好这一点，库仍不及纯 digest。
2. **转证据层**：`E` 组已经是本轮最强，把 digest 从 6 行扩到按类型定制、加 `edge.latency` 的路径证据，是当前性价比最高的方向。
3. **库不作为 prompt 内容，只作为 SFT 目标的结构**：即库决定 `<think>` 里的步骤骨架，但不渲染进推理 prompt。这样既有库的覆盖上界，又不稀释指令。

建议按 2 → 3 → 1 的顺序，且 2 与 3 可以并行。

---

## 8. 复现

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh

python -m library.split --rollouts "dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp"
python scripts/checks/check_split_manifest.py --markdown results/lib/r0/split_check.md
python -m knowledge.eg_lite --split train --out results/lib/r0/eg.jsonl
python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl --out results/lib/r0/signal_report.json

# R1: abstraction-only library, then the S0 channel (R2) on top of it
python -m library.typing_lite
python -m library.build_initial_library
python -m library.coverage_runner --stage cover --split probe
python -m library.router_fit
python -m library.explore --stage explore      # self-authored plans on gap samples
python -m library.explore --stage add          # ADD, fresh process
python -m library.coverage_runner --stage cover --split probe --library results/lib/r0/library_it1.json
python -m library.coverage_runner --stage cover --split val   --library results/lib/r0/library_it1.json
python -m library.router_fit --library results/lib/r0/library_it1.json
python -m library.coverage_runner --stage ablation --library results/lib/r0/library_it1.json
python -m library.gate_a --library results/lib/r0/library_it1.json
```
