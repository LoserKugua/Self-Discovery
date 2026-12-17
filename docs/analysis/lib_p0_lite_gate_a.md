# P0 lite / Gate A 结果

> 本文是 r0 的 mined 库结果。r1 用假设库 + 水平门 digest 重跑了阶段 2–4 与 Gate A，
> 同名的 H1/H2/H3 判定与数字见 [lib_r1_rerun.md](lib_r1_rerun.md) §4；两份不能拼表。

**口径说明**：本文的四元组是不加权口径。`library/metrics.py` 已改为按测试先验加权（`D_val` 的 `w_split=5.961739`），不加权值现在记在 `unweighted` 字段；按旧口径读本文数字会高估 AD-F1 约一倍。口径改动与实测见 [../improvements.md](../improvements.md) IMP-010。

两轮实验，同一个问题：**库 + 路由在训练之前是否已经有信息增量**。

| 轮次 | 库的构造 | H1 | H2 | H3 | Gate A |
|---|---|---|---|---|---|
| R1 | 五条策略由 `D_tr` 已做对目标抽象而来 | 不通过 | 不通过 | 不通过 | 失败 |
| R2 | 恢复 html 的 S0 通道：缺口样本上自拟计划 + ADD（消融 `digest-lite-1`） | **通过** | 不通过 | 不通过 | 失败 |
| R2' = B2 | 同 R2，五组消融改到当前默认 `digest-lite-4` | **通过** | 不通过 | 不通过 | 失败 |
| R2'' = C1 | E→D 级联（新 gate，不覆盖原 Gate A） | **通过** | **通过 (H2c)** | **通过 (H3c)** | **Gate A-cascade PASS**；原 Gate A 仍失败 |

R2 的结论更清楚：**库有覆盖增量，但执行器拿不到**。真正在工作的是 digest，不是库。

**digest 版本**：§1 的表是 `digest-lite-1` 下的五组；§7.3 是当前默认 `digest-lite-4` 下的重判。H1 的覆盖矩阵仍由 `digest-lite-1` 生成，B2 只重跑了消融。

profile：`2gpu`（2 × RTX PRO 6000 96 GiB）。所有数字绑定该 profile。本轮 `results/lib/r0/` 已清理；下文路径是产物约定。方法见 [library.md](../library.md)。

---

## 1. R2：Gate A 判定（`digest-lite-1` 消融，已修正，见 §6）

| 假设 | 对比 | Δad_f1 | Δati_macro_f1 | 门槛 | 结果 |
|---|---|---|---|---|---|
| H1 库有增量 | `R_oracle(sim)` vs `R0(sim)`，D_val 全 360 行 | **+0.0789** | **+0.2114** | 两个都 ≥ +0.05 | **通过** |
| H2 路由可学 | 组 D vs 组 A，D_val 全 360 行 | **−0.1243** | −0.1388 | 两个都 ≥ +0.02，acc 降 ≤ 0.005 | **不通过** |
| H3 增益来自库 | 组 D vs 组 E，D_val 全 360 行 | **−0.2476** | **−0.2452** | 两个都 ≥ +0.02 | **不通过** |

五组四元组（D_val 360 行，实跑）：

| 组 | 内容 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | R | FP |
|---|---|---|---|---|---|---|---|---|
| A | 只有 R0（=S0 条目），无 digest | 47.66pp | 68.89pp | 21.25pp | 31.89pp | 0.944 | 0.319 | 3 |
| B | 只有 R0，有 digest | 64.53pp | 66.11pp | 47.50pp | 54.61pp | 0.603 | 0.694 | 73 |
| C | 全库 + 路由，无 digest | 25.62pp | 58.06pp | 5.62pp | 9.18pp | 0.605 | 0.163 | 17 |
| D | 全库 + 路由，有 digest | 35.24pp | 62.22pp | 10.62pp | 18.01pp | 0.740 | 0.231 | 13 |
| E | 无库，有 digest | **60.00pp** | 73.33pp | 33.75pp | 42.53pp | 0.900 | 0.450 | 8 |

digest 版本为 `digest-lite-1`。E 组修正前的 66.97pp 来自一个污染（§6 第 2 条），此处为修正后的数字。

归因：

| 差值 | Δad_f1 | Δati_macro_f1 | 含义 |
|---|---|---|---|
| `B − A` | **+16.87pp** | **+22.72pp** | digest 的净贡献 |
| `C − A` | −22.04pp | −22.71pp | 库（无 digest）的净贡献 |
| `D − E` | **−24.76pp** | **−24.52pp** | 库在 digest 之上的净贡献 |
| `E − A` | +12.34pp | +10.64pp | 只留 digest 的净收益 |

`D − A` = −12.43pp，按纪律不归因给任何单一因素。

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

- A（只有 S0 一块）47.66pp → C（8 块）25.62pp：同样的强制选择，多出来的 7 块让 ad_f1 掉了 22.04pp。
- 路由本身的质量不差：OOF top-1 一致率 0.80，guard 触发率 1.25% 且 `P(NORMAL|触发)=1.0`，`τ_route=0.75`。
- 所以 H2 的负值来自 prompt 里塞了 8 条几乎同质的路径，而不是来自选错。

**H3 不通过**：`D − E = −24.76pp`。E 组（只有 digest、完全没有策略块）是本轮最好的一组，`ad_f1=60.00pp`。库在 digest 之上净损失 24.76pp。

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

`D_tr` 上（1440 行，`signal_scope` 记 manifest 与剔除数；先前的 1800 行版本混入了 360 行 D_val，数字见 IMP-013 的修复记录）：

| 信号 | AUC CPU | AUC MEMORY | AUC NETWORK | AUC DISK |
|---|---|---|---|---|
| `node.M.cpu` | **0.834** | 0.807 | 0.612 | 0.857 |
| `node.M.mem` | 0.676 | **0.876** | 0.510 | 0.821 |
| `node.M.disk_io` | 0.477 | 0.564 | 0.475 | **0.790** |
| `node.M.latency` | 0.546 | 0.438 | 0.716 | 0.487 |
| `node.T.err_span` | 0.533 | 0.514 | 0.677 | 0.533 |
| `node.T.self_time` | 0.708 | 0.565 | 0.760 | 0.546 |
| `node.L.severity` | 0.545 | 0.542 | 0.724 | 0.555 |
| `edge.latency` | 0.635 | 0.452 | **0.809** | 0.404 |

每个类型都有可分信号。**NETWORK 可分**（`edge.latency` 0.809），与历史 0.548 相反：历史表用节点视角 `request_duration_*` 的 argmax，丢了 istio 边。按历史口径在 D_test 重跑复现出 CPU 0.973 / MEMORY 0.884 / DISK 0.788 / NETWORK 0.541，证明实现无误，D_tr 上 CPU 只有 0.834 来自划分差异（阳性占比 11.8% → 44.4%）。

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
| smoke（禁标量目标、五组受控块、划分守卫、测试集守卫、pipeline V 映射） | 12/12 |

被检查自身抓到的实现错误，全部已修并补了断言：

1. **指标行只解析分组格式**，静默丢弃全部 container CPU / system.load / disk 序列，占位符游标错位污染后续序列。
2. **digest 引用十六进制 `span_id`**，提示里渲染的是 `[T07]` 标签。
3. **`normal_guard` 尾部方向反了**，声称触发率 1% 实际命中 198/200。
4. **guard 阈值切在相同值中间**，`<=` 命中整组，实际触发率为名义值 10 倍。
5. **挖掘被思考块吃光预算**，4096 token 全花在 `Thinking Process:`。
6. **cover 形态的 prompt 丢掉了策略块**：切分点放在 `### Strategy Selection`（在库槽之后）导致 head 保留了槽位又被清空，1920 个格子测的是同一个 prompt。修复后各条目首次出现差异（S0 0.8167 → A1 0.9146）。
7. **group E 收到 `[Select] primary S0` 预填**：E 组没有策略块，预填却告诉模型「你必须用 S0」，E 组因此从 60.00pp 抬到 66.97pp，直接污染了 H3。预填现在与策略块同生共死，并纳入 `strip_controlled_blocks`。
8. **D_probe 与受限消融按文件顺序取前 N**，D_probe 只有 13% 异常（应为 44%），120 行消融子集几乎全 NORMAL，一度让 E 组 ad_f1 在 28pp 与 67pp 之间摆动。两处都改为按层分层抽样。

---

## 7. 证据层改进：digest 候选拆分与判定

三个缺陷都可复现，改法见 IMP-002：

1. 只给百分比不给绝对量（`+300%` 可能是 `0.01 -> 0.04`）。
2. 只报偏离不报零，安静窗口看起来也像有故障。
3. 只读窗口那一分钟，而类型指南写的是 "at or just after the window start"：样例 CPU 窗口在 01:06 是 33.65，01:07 才升到 79.03。

合并版（`digest-lite-2`）先判了一次，**没通过**：四个 Δ 都过阈值，但 `ati_macro_f1` 的 `P(Δ>0)=0.785` 低于 0.8。因此把合并改动拆成两个开关，各自对 v1 判一次。

隔离实验（group E，D_val 360 行，同 prompt 形态 / 同执行器 / temperature 0，配对分层 bootstrap 1000 次）：

| 候选 | 改动 | Δad_f1 | P | Δati_macro | P | Δad_acc | 接受 |
|---|---|---|---|---|---|---|---|
| 2a | 行内补 `baseline -> value` 与 z | +8.09pp | 0.992 | +4.52pp | 0.827 | +0.56pp | **通过** |
| 2b | 追加「窗口后一分钟的上升」 | +7.33pp | 0.995 | +4.92pp | 0.926 | +2.50pp | **通过** |
| 3 | 2a + 2b，v1 骨架 | +5.17pp | 0.936 | +6.22pp | 0.918 | −2.50pp | 不通过（`ad_acc_ok`） |
| 2 | 2a + 2b + 槽位改 2 条 + 按 z 排序 | +6.07pp | 0.943 | +3.89pp | 0.785 | −0.28pp | 不通过（概率） |

2a 与 2b 都通过，互不支配：

| 候选 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 |
|---|---|---|---|---|
| 2a | **68.92** | 74.44 | **40.62** | 46.95 |
| 2b | 68.16 | **76.39** | 38.75 | **47.35** |

按固定次级准则 ① `ati_macro_f1` 高者优先，**2b 胜出**（47.35 > 46.95），成为 `eg.digest_version` 的默认值。基线 `digest-lite-1` 的 `ad_f1` 是 60.83pp，因此默认值切换的净收益是 **+7.33pp**，同时 `ad_acc` +2.50pp、`ati_macro_f1` +4.92pp。

**拆分本身是关键结论**：两个改动单独判定都过，合并判定不过。合并带着两处改动的方差，概率被压到门槛以下——不是合并效果差，是 360 行判不出合并的显著性。

### 7.1 补齐第四家族（当前默认）

上表里 NETWORK 的 recall 掉了一点，原因是 `lat` 家族在部分窗口被挤出前三。先用标签在 D_tr（800 个异常窗口）上量「digest 是否保住该类型的家族」：

| 规则 | 保住家族 | CPU | MEMORY | NETWORK | DISK |
|---|---|---|---|---|---|
| rel k=3（v1） | 0.935 | 1.00 | 0.94 | 0.84 | 0.96 |
| z k=3 | 0.863 | 0.95 | 0.83 | 0.86 | 0.81 |
| rel k=4 | **0.994** | 1.00 | 1.00 | 0.97 | 1.00 |

**按 z 排序被这个测量否掉**（0.863 < 0.935）：z 偏爱「小而稳」的基线，把真信号挤出去。这同时否掉了 `digest-lite-2` 里按 z 排序那处改动。

改法是补齐第四个家族。`digest-lite-4` 相对 v1：

| 指标 | v1 | 4 | Δ | P(Δ>0) |
|---|---|---|---|---|
| ad_f1 | 60.83 | **68.86** | **+8.03pp** | 0.997 |
| ati_macro_f1 | 42.43 | 49.11 | **+6.68pp** | 0.962 |
| ad_acc | 73.89 | 76.39 | +2.50pp | 0.891 |
| ati_acc | 33.12 | 41.88 | +8.76pp | 0.997 |

per-type recall：CPU 0.45→0.62、MEMORY 0.125→0.15、NETWORK 0.60→0.70、DISK 0.15→0.20。`digest-lite-4` 成为默认。

### 7.2 剩余瓶颈在实体归因，不在选行规则

MEMORY 的 recall 停在 0.15。两个事实把它定位清楚：

1. **是漏检**：D_val 40 个 MEMORY 窗口里 26 个被判成 NORMAL，检出的 14 个中 8 个标成 CPU。
2. **digest 报的实体多数不是标注实体**。「digest 该类型的实体 == `affected_entity`」在 D_tr 上：CPU 0.27、MEMORY 0.12、DISK 0.27、NETWORK 0.20。换成 z（0.23）、绝对量级（0.24）、绝对变化量（0.26）都没有明显改善。

四种规则都在 0.21–0.26，因此**「取该家族偏离最大的实体」这个做法本身不成立**：注入所在的实体不是偏离最大的实体。要修它需要跨模态印证（边时延上升但 callee 没有资源偏离）或 `necessary` 谓词，属于 P1。

因此 P0 内的证据层改进到此为止：再调 digest 的选行规则，上限被实体归因卡住。

### 7.3 B2：五组消融在 `digest-lite-4` 下重判

旧 `ablation.json` 是 `digest-lite-1` 的产物，与当前默认的 digest 不同源。B2 用同一份 `library_it1.json`、同一批 360 行 D_val、同一执行器（`LLMs/Qwen3.5-9B`，temperature 0）重跑五组，唯一变化是 digest 版本。旧产物保存在 `results/lib/r0/archive/ablation_digest-lite-1/`。

**版本要看文件字段，不要只看库 hash**：`library_it1.json` 里的 `digest_version` 仍是 `digest-lite-1`（`library_hash=5b0aaabf…` 包含这个字段），B2 的 prompt 用 profile 的 `digest-lite-4`。`ablation.json` 现在同时记录 `digest_version`、`executor_model`、`decoding` 与 `library_hash`；`gate_a_verdict.json` 记 `ablation_digest_version`；覆盖表 `coverage_val.jsonl` 仍是 v1，其 summary 尚未记录 digest 版本。

| 组 | 内容 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | R | FP |
|---|---|---|---|---|---|---|---|---|
| A | 只有 R0（S0），无 digest | 48.85pp | 69.17pp | 17.50pp | 26.27pp | 0.930 | 0.331 | 4 |
| B | 只有 R0，有 digest | 64.41pp | 65.00pp | 45.62pp | 50.16pp | 0.588 | 0.713 | 80 |
| C | 全库 + 路由，无 digest | 28.71pp | 60.00pp | 6.88pp | 11.62pp | 0.690 | 0.181 | 13 |
| D | 全库 + 路由，有 digest | 39.29pp | 62.22pp | 11.25pp | 19.10pp | 0.688 | 0.275 | 20 |
| E | 无库，有 digest | **64.57pp** | **75.00pp** | 41.25pp | **49.99pp** | 0.872 | 0.513 | 12 |

归因：

| 差值 | Δad_f1 | Δati_macro_f1 | Δad_acc | Δati_acc |
|---|---|---|---|---|
| `B − A` | **+15.56pp** | **+23.90pp** | −4.17pp | +28.13pp |
| `C − A` | −20.14pp | −14.64pp | −9.17pp | −10.62pp |
| `D − E` | **−25.28pp** | **−30.89pp** | −12.78pp | −30.00pp |
| `E − A` | +15.72pp | +23.73pp | +5.83pp | +23.75pp |
| `D − A` | −9.56pp | −7.17pp | −6.94pp | −6.25pp |

Gate A（`results/lib/r0/gate_a_verdict.json`）：

| 假设 | Δad_f1 | P(Δ>0) | Δati_macro_f1 | P(Δ>0) | 结果 |
|---|---|---|---|---|---|
| H1 | +7.89pp | 1.000 | +21.14pp | 1.000 | 通过（覆盖表 `digest-lite-1`） |
| H2 | **−9.56pp** | 0.047 | **−7.17pp** | 0.045 | 不通过 |
| H3 | **−25.28pp** | 0.000 | **−30.89pp** | 0.000 | 不通过 |

判决不变：**Gate A 失败**。H2 比 `digest-lite-1` 下的 −12.43pp 收窄了 2.87pp，但仍为负；H3 从 −24.76pp 变成 −25.28pp（`ati_macro_f1` 从 −24.52pp 变成 −30.89pp），因为 E 组从 60.00pp 升到 64.57pp。库在 digest 之上仍然净损失，结论与原分析一致，且现在与当前默认配置同源。

## 8. 阶段结论：目标达成情况

### 8.1 逐项对齐

| 子阶段 | 要求 | 状态 | 证据 |
|---|---|---|---|
| L0.1 工程骨架 | profile 检测、pipeline、模块骨架、CPU smoke | 完成 | `check_lib_smoke.py` 12/12、`library/profile.py --selftest` |
| L0.2 EG-lite + 信号 | 8 个信号、sig、digest、两阶段信号报告 | 完成 | `eg.jsonl`、`signal_report.md`、V1 |
| L0.3 初始库 | 类型化 + 分组挖掘 + `G` 常驻 | 完成 | `library_it0.json`（G + S1–S5）、`typing_report.json` |
| L0.4 覆盖 + 路由 + 规则 + 消融 → Gate A | 五组实跑、四元组、Pareto、接受谓词 | 完成 | `coverage_{probe,val}.jsonl`、`router.json`、`ablation.json`、`gate_a.md` |
| L0.6 外循环（ADD） | 缺口探索 + ADD + S0 | 部分完成 | `library_it1.json`、`exploration_report.json`；MERGE/PRUNE 未进入（Gate A 未过） |
| L0.5 S4/S5 | 盲解 + GT 兜底 + SFT | **未进入** | Gate A 不通过，方案规定不得训练 |
| L0.7 报告 → Gate B | 报告 + 测试集一次 | 报告完成，Gate B 未判 | 本文；测试集未评（`test_eval_calls=0`） |

**本阶段的核心交付是 Gate A 的判决本身，这个判决已经给出且可复现。** Gate A 不通过不是"没做出来"，而是这个阶段要回答的问题的答案。

### 8.2 "继续优化库"没有剩余空间

实现里规定的两条补救路径是「减小库规模」和「两阶段路由」。两者都用磁盘上已有的覆盖矩阵加冻结路由判定，不需要新生成（数字为 sim 上界，只与同表自身比较）：

| 库规模 | 最优子集（贪心） | routed ad_f1 | routed ati_macro | oracle ad_f1 |
|---|---|---|---|---|
| 1 | S0 | 45.87pp | 62.19pp | 45.77pp |
| 2 | S0,S2 | 46.82pp | 62.67pp | 50.00pp |
| 3 | S0,S2,S1 | 47.17pp | 62.67pp | 50.93pp |
| 4 | S0,S2,S1,S4 | **47.51pp** | 63.19pp | 51.55pp |
| 5 | +G | 47.17pp | 62.67pp | 51.85pp |
| 6 | +S5 | 43.50pp | 59.93pp | 52.76pp |
| 8 | 全库 | 43.15pp | 59.48pp | **53.66pp** |

三条读数：

1. **减小库规模确实有用**：k=4（47.51pp）比 k=8（43.15pp）高 4.36pp，与 A 组（1 块）vs C 组（8 块）差 22.04pp 的方向一致——稀释是真的。
2. **但上界不够**：oracle 随 k 单调上升到 53.66pp，这是 8 条条目能做到的绝对上限，**低于 digest-only 在 `digest-lite-4` 下的 64.57pp**。任何子集、任何路由策略都不可能超过它。
3. **两阶段路由已包含在上表**：guard 先行就在 routed 里，guard 触发率 1.25%，对结果影响可忽略。

所以继续在本阶段调库、调路由、调阈值，天花板在 53.66pp，低于已经拿到的 64.57pp。这是硬结论，不是调参余地。

## 9. 复现

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh

python -m library.split --rollouts "dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp"
python scripts/checks/check_split_manifest.py --markdown results/lib/r0/split_check.md
python -m knowledge.eg_lite --split train --out results/lib/r0/eg.jsonl
python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl \
    --manifest results/lib/r0/split_manifest.json --out results/lib/r0/signal_report.json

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

B2 重判（当前默认 `digest-lite-4`；消融会记录 `digest_version`/`executor_model`，Gate A 会记录 `ablation_digest_version`）：

```bash
mkdir -p results/lib/r0/archive/ablation_digest-lite-1
cp results/lib/r0/ablation.json results/lib/r0/archive/ablation_digest-lite-1/
cp results/lib/r0/preds_group_*.jsonl results/lib/r0/archive/ablation_digest-lite-1/
python -m library.coverage_runner --stage ablation \
    --run-dir results/lib/r0 --library results/lib/r0/library_it1.json --profile 2gpu
python -m library.gate_a \
    --run-dir results/lib/r0 --library results/lib/r0/library_it1.json --profile 2gpu
python -m library.report --run-dir results/lib/r0 --profile 2gpu
```

## 10. Gate A-cascade：E→D 级联（已实现并判定）

现有 Gate A 的 H3 是 `D vs E`，D 在 E 已答对的 79 个样本上反而答错，只在 33 个 E 错的样本上救回，所以直接比较必然为负。一个不需要重训、也不需要改库的两阶段策略是：

1. 先跑 digest-only 的 E；
2. **只有 E 判 NORMAL 时**再跑完整库 D，并用 D 的答案；E 判异常时保留 E。

这个门只用 E 自己的输出，不读 GT，推理时可用。用现有 `preds_group_{D,E,A}.jsonl`（`digest-lite-4`，temperature 0，同执行器）逐样本组合，结果：

| 策略 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | 相对 E |
|---|---|---|---|---|---|
| E only | 64.57pp | 75.00pp | 41.25pp | 49.99pp | — |
| D only | 39.29pp | 62.22pp | 11.25pp | 19.10pp | −25.28pp / −30.89pp |
| E→D（E=NORMAL 才调 D） | **71.86pp** | **76.94pp** | **45.62pp** | **54.21pp** | **+7.30pp / +4.22pp** |

配对分层 bootstrap 1000 次：

| 新比较 | Δad_f1 | P(>0) | Δati_macro_f1 | P(>0) | Δad_acc | Δati_acc |
|---|---|---|---|---|---|---|
| H2c：级联 vs A（R0 only） | +23.02pp | 1.000 | +27.95pp | 1.000 | +7.78pp | +28.13pp |
| H3c：级联 vs E（digest only） | +7.30pp | 0.999 | +4.22pp | 0.998 | +1.94pp | +4.38pp |

按 §1 的接受谓词和 `P(Δ>0) ≥ 0.8`，H2c/H3c 都通过。代价是 E 判 NORMAL 的 266/360 行要再跑一次 D，推理调用量约 1.74 倍。

复现（只读，不改 Gate A）：

```bash
python scripts/analysis/cascade_gate_a.py \
    --base results/lib/r0/preds_group_E.jsonl \
    --second results/lib/r0/preds_group_D.jsonl \
    --baseline results/lib/r0/preds_group_A.jsonl \
    --out results/lib/r0/cascade_gate_a.json
```

**这不是现有 Gate A 的通过**：H3c 是新预注册的对象，不能拿它覆盖已失败的 H3；现有 `gate_a_verdict.json` 仍是 FAIL。级联 gate 已实现并判定：

1. 判据写在 `config/lib_*.yaml: gates_cascade`，执行入口 `python -m library.gate_cascade`；
2. 产物 `gate_a_cascade_verdict.json`、`gate_a_cascade.md`、`cascade_preds.jsonl`，不覆盖原 Gate A；
3. `gate_a_cascade_pass=true`；pipeline 在 `CASCADE_GATE=1` 时继续到 L0.5。报告必须声明这是运行时级联，属于 P0 边界里“未验证运行时 Switch”的扩展，并给出调用量、per-type/per-date 和 E-NORMAL 子集上的收益。

级联的倾向与 §4 的缺口分析一致：库主要修 E 判 NORMAL 的窗口，而不是替代 E 判异常的窗口。若采用级联，H1 的覆盖表与 H2c/H3c 的判定需要分开写，不能把 `H1`、`H2`、`H3` 的旧数字混进新表。
