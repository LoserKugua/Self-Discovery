# P0 lite / Gate A 结果

本轮回答一个问题：**库 + 路由在训练之前是否已经有信息增量**。结论是**没有**，Gate A 的三个对比全部不通过。方法与参数见 [library.md](../library.md)，产物在 `results/lib/r0/`。

profile：`2gpu`（2 × RTX PRO 6000 96 GiB）。所有数字都绑定该 profile，2 卡与 4 卡的覆盖估计精度不同，不能混着读。

---

## 1. 判定

| 假设 | 对比 | Δad_f1 | Δati_macro_f1 | 门槛 | 结果 |
|---|---|---|---|---|---|
| H1 库有增量 | `R_oracle(sim)` vs `R0(sim)`，D_val 全 360 行 | **+0.0153** | +0.0680 | 两个都 ≥ +0.05 | **不通过** |
| H2 路由可学 | 组 D vs 组 A，D_val 120 行 | **+0.0107** | +0.1193 | 两个都 ≥ +0.02，且 acc 下降 ≤ 0.005 | **不通过**（ad_f1 不足，ad_acc −0.0833） |
| H3 增益来自库 | 组 D vs 组 E，D_val 120 行 | +0.0810 | **−0.1015** | 两个都 ≥ +0.02 | **不通过**（ati_macro_f1 反向） |

H1 用全部 360 行 D_val；H2/H3 只用 120 行，因为 H1 已经决定 Gate A 不通过，按方案停在训练之前。120 行的对比没有 bootstrap 门槛，只能看方向，不能当判定用。

**Gate A 不通过 → 不进入 S4/S5。** 按方案的分支，结论落在「H1 不成立 → 停，转证据层」。

---

## 2. 为什么 H1 不成立：库是冗余的

覆盖矩阵在 D_probe 上的两两 Jaccard（"两条 strategy 都能解对的样本"集合）：

| 对 | Jaccard |
|---|---|
| S2 / S3 | **1.000** |
| S1 / S2、S1 / S3 | 0.988 |
| S1 / S4、S1 / S5、S2 / S4、S2 / S5、S3 / S4、S3 / S5、S4 / S5 | 0.976 |
| G / S1…S5 | 0.817 – 0.827 |

六条条目几乎解对同一批样本。上界因此很小：

| 指标 | D_probe | D_val |
|---|---|---|
| 单条最好（G）解对数 | 164 / 240 | 278 / 360 |
| 全库 oracle 解对数 | 182 / 240 | 265 / 360 |
| 增量 | +18 | **−13** |

D_val 上 oracle 反而比单纯的 G 少解 13 个样本：库没有带来新覆盖，只是把 `G` 的位置换成了别的条目。

mined 出来的五条路径结构上也一样：都以「Verify window alignment」开头，然后依次看 trace、CPU、memory、network、disk，最后 correlate。它们不是五种推理策略，是同一条八步清单的五种长度。

**根因**：挖掘素材是 `D_tr` 上已经做对的实例化目标，而这些目标本身全都引用三种模态、都按「对齐 → 逐模态 → 归并」的固定顺序写。分组维度是第 1 步模态，但第 1 步几乎总是「Verify window alignment」，于是分组没有区分出推理方式，只区分了步数。

---

## 3. 顺带验到的两件事

**冻结 R0 是必要的，而且真的会吃亏。** `R0` 在 D_probe 上选出的 `S5`，在 D_val 上 `ad_f1=0.5714`，比 `G` 的 `0.5845` 低。如果在 D_val 上挑「看起来最好的那条」，就会选 `G`，H1 的分母随之改变，+0.05 的门槛也就失去意义。这次按规则冻结并承担了损失，是方案设计想要的行为。

**digest 在压低误报上明显有效，但代价是漏检。** 组 A（无 digest）`ad_acc=90.83pp`，组 E（只有 digest、无库）`ad_acc=45.00pp`、`ati_macro_f1=53.33pp`。digest 把模型推向「找到异常并说出类型」，同时把 NORMAL 判成异常的代价暴露出来。这正是 H3 里 `D − E` 的 `ati_macro_f1` 为负的原因：库在这批样本上没有补偿 digest 带来的误报。

---

## 4. 证据层结论（本轮的真正产出）

按 L0.2 的要求，在 L0.4 之前先把「证据层是否可分」写成结论。在 `D_tr` 上（1800 行，只读训练池）：

| 信号 | AUC CPU | AUC MEMORY | AUC NETWORK | AUC DISK |
|---|---|---|---|---|
| `node.M.cpu` | **0.832** | 0.806 | 0.607 | 0.845 |
| `node.M.mem` | 0.685 | **0.880** | 0.514 | 0.812 |
| `node.M.disk_io` | 0.490 | 0.580 | 0.489 | **0.777** |
| `node.M.latency` | 0.555 | 0.422 | 0.715 | 0.497 |
| `edge.latency` | 0.642 | 0.455 | **0.819** | 0.415 |
| `node.T.self_time` | 0.718 | 0.564 | 0.757 | 0.554 |
| `node.L.severity` | 0.539 | 0.541 | 0.729 | 0.546 |

每个类型都有自己的可分信号：CPU 0.832（`node.M.cpu`）、MEMORY 0.880（`node.M.mem`）、DISK 0.777（`node.M.disk_io`）、NETWORK 0.819（`edge.latency`）。

**NETWORK 在 D_tr 上可分**，与历史诊断里「NETWORK 相对变化 AUC 只有 0.548」不同。差别来自信号定义：历史表用的是节点视角 `request_duration_*` 的 argmax，本轮的 `edge.latency` 取的是 istio 边（`source`/`destination` 对）上偏离最大的那一条，AUC 0.819。这说明 NETWORK 不是证据层不可分，而是**旧的取数口径丢了边信息**。

与之相对，历史值 CPU `≈0.97` 在本轮只有 0.832。这一项落在 0.15 容差内，原因是划分与负样本构成不同：历史表在 D_test 上算（857 负 / 115 正），本轮在 D_tr 上算（800 负 / 640 正），阳性占比从 11.8% 提到 44.4%，AUC 必然被压缩。

按同一个口径在 D_test 上复现历史表（仅作量级校验，不进任何 gate）：CPU 0.973 / MEMORY 0.884 / DISK 0.788 / NETWORK 0.541（`node.M.latency`）。CPU 与历史 0.974 相差 0.001，说明实现是对的，D_tr 上的 0.832 是划分差异，不是 bug。

---

## 5. 实现正确性

| 验收 | 结果 | 位置 |
|---|---|---|
| V1 证据 ID 存在、时间对齐、手算偏离一致 | 通过 | `checks/v1.md` |
| V2 模态标注（含无引用 / 未知 ID → `X`） | 通过 | `checks/v2.md` |
| V3 0.5 打分、`CoverageRecord` 字段、缓存键、分支互斥、分层 bootstrap | 通过（除 `router.json` 之前未生成） | `checks/v3.md` |
| V5 未加权四元组与 `utils.metrics` 逐位一致 | 通过 | `checks/v5.md` |
| smoke 静态检查（禁止标量目标、受控块、划分守卫、测试集守卫） | 11/11 | `check_lib_smoke.py` |

过程中被检查自身抓到的实现错误，全部已修：

1. **指标行只解析了分组格式**。证据里单序列行是 `values=<ts><ts/>` 且前缀是 `timestamp=`，漏掉这些行会静默丢弃全部 container CPU / system.load / disk 序列，并让占位符游标错位，污染后面所有序列。修复后 CPU / MEMORY / DISK / NETWORK 的 AUC 与 `diagnose_self_disc_eval.py` 对齐到 0.001 以内。
2. **digest 引用十六进制 `span_id`**。提示里渲染出来的是 `[T07]` 标签，`span_id` 不可引用，引用它就是伪造 ID。V1 的 ID 存在性检查拦下了。
3. **`normal_guard` 尾部方向反了**，声称触发率 1% 实际命中 198/200。
4. **guard 阈值切在相同值中间**，`<=` 会命中整组，实际触发率是名义值的 10 倍。现在只取真实取值边界，触发率按谓词实测。
5. **挖掘提示词被思考块吃光预算**。9B 默认开思考，4096 token 全部花在「Thinking Process:」上，解析拿不到答案。改为启用模型自带模板的 `enable_thinking=false` 分支（预填已闭合的 think 块），输出降到约 1000 字符且可解析。

---

## 6. 下一步

按方案的分支，H1 不成立就转证据层。本轮已经定位到具体位置：**库的冗余来自挖掘素材同质，而不是分组维度不够**。`D_tr` 的目标全是「对齐 → 逐模态 → 归并」，任何按模态切分的分组都只能切出同一族路径。

三条可走的路，按代价排序：

1. **ADD 的素材改为失败样本上的成功探索**，而不是已做对目标的抽象。方案里 P0 把这条列为「方案 B / 后置」，现在看它是库能不能有多样性的前提，不是可选项。
2. **先做 P1 的 `discriminative`**：`edge.latency` 的 0.819 说明边信息对 NETWORK 有效，把「边时延上升但 callee 没有资源偏离」这类谓词写进路径，是目前唯一有证据支撑的差异化来源。
3. **把库降级为 digest 的附属**：组 E 的 `ati_macro_f1=53.33pp` 已经是本轮最高，如果目标只是类型识别，就集中做证据层与 digest，不要库。

---

## 7. 复现

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh

python -m library.split --rollouts "dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp"
python scripts/checks/check_split_manifest.py --markdown results/lib/r0/split_check.md
python -m knowledge.eg_lite --split train --out results/lib/r0/eg.jsonl
python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl --out results/lib/r0/signal_report.json
python -m library.typing_lite
python -m library.build_initial_library

python -m library.coverage_runner --stage cover --split probe    # 1440 cells, 29 min
python -m library.coverage_runner --stage cover --split val       # 2160 cells, 42 min
python -m library.router_fit
python -m library.coverage_runner --stage ablation --limit 120    # 600 prompts, 18 min
python -m library.gate_a                                          # Gate A 判定
```
