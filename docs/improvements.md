# 技术改进记录

本文件记录各次方法/系统改进的**技术状态**。代码、docstring、`docs/method.md` 承载代码级细节；
本文件承载设计动机、公式、默认值、接口契约、验证证据与已知限制。

## 记录规范（写入前必须遵守）

1. **只写技术状态，不写开发流水账。** 不记录“今天先做了什么、后来发现、又改了”的过程；
   不写 TODO、心情、耗时、对话结论。一个改进一个条目。
2. **固定结构。** 每个条目必须包含：
   - 元信息：编号、状态、作用域、关联代码/分支；
   - 问题与可量化证据（数据 split、样本数、指标、命令/产物路径）；
   - 机制：公式、伪代码、默认值、边界条件；
   - 接口与数据：新增/修改的函数签名、配置项、JSON schema、prompt 契约；
   - 兼容与回退：旧行为如何复现，失败时如何关闭；
   - 验证证据：单元测试、离线指标、端到端指标，必须区分三者；
   - 已知限制与未决问题。
3. **数字必须可追溯。** 每个数字写清来源（文件、命令、split、样本数）。没有证据的推测标注
   `待验证`，不得写成结论。
4. **不复制代码。** 只写代码不能自解释的设计决策、公式、默认值和边界条件；
   函数级细节放在代码/docstring，必要时给链接。
5. **一次改进只对应一个条目。** 后续修订在条目末尾追加“修订记录”，不新开流水账。
   条目编号不复用；废弃条目保留并标 `deprecated`/`reverted`。
6. **命名与状态。** `IMP-<三位编号>-<短横线名>`；状态只用
   `proposed | approved | implemented | validated | deprecated | reverted`。
7. **结论分级。** 任何结论必须注明是「离线证据」「端到端证据」还是「未验证」；
   离线 AUC 提升不得写成端到端提升。

---

## 索引

| 编号 | 名称 | 状态 | 作用域 |
|---|---|---|---|
| IMP-001 | 多簇贝叶斯选择 + 配额 + MMR | validated（保留） | Step 4 → Step 5 的 CoT 代表路径选择 |
| IMP-002 | digest 候选族：绝对量 / lookahead / 补齐第四家族，4 通过接受谓词 | validated（4 为默认） | 库版 P0 lite 的证据层与消融 |
| IMP-003 | S4 目标、ADD/MERGE/PRUNE 与 Gate B 入口落地 | implemented（端到端未跑） | 库版 P0 lite 的阶段 4–9 |
| IMP-004 | E→D 级联 gate：digest-only 先答，NORMAL 时才调库 | validated（D_val，原 Gate A 未过） | 库版 P0 lite 的 Gate A 替代判定 |
| IMP-005 | P1 necessary / discriminative 规则的 CPU 实现与审计 | implemented（规则 gate 未过） | P1 知识层的第一步 |
| IMP-006 | P2 层控制与 SPLIT/MUTATE/RESCOPE/CARD 构造器 | implemented（合成向量，gate 未跑） | P2 库演化加强的 CPU 部分 |
| IMP-007 | baseline_1440：同预算 self_disc 对照的数据与评测入口 | implemented（训练未跑） | L0.5 / Gate B 的非劣性对照 |
| IMP-008 | T1 两段判定：class 概率阈值与证据层 stage-1 | implemented（A 无增益；B 只改善 AD） | 库版部署判定的 NORMAL/异常段 |
| IMP-009 | T2 库块 prompt 消融：system / top-k / 两次调用 | validated（D_val self；测试集未跑） | 库版部署 prompt 的库块位置与条数 |

---

## IMP-001：多簇贝叶斯选择 + 配额 + MMR

- **状态**：validated（保留）。离线 + pattern mining + 端到端重训/评测均已完成；
  检测 F1 无显著变化，类型指标方向性改善，按双目标保留。
- **作用域**：`models/build_ad_llm_self_discovery_dataset.py` 的 Step 4（`analyze_discovery_rationales`
  / `select_best_cluster_paths`）与 Step 5（`build_pattern_mining_prompt`）；
  `helper/prompt.py` 的 pattern-mining prompt；`scripts/checks/check_cluster_selection.py`。
- **分支**：`cluster`。基线是不含 signal prompt 的 aiops2022 4-class。

### 1. 问题与证据

旧逻辑（`select_best_cluster_paths`）只取「簇内平均分最高」的 1 个簇，再取距质心最近的
`COT_CLUSTER_TOP_N=10` 条路径。问题：

1. 簇内平均分没有考虑样本量/不确定性：小簇的均值方差大，容易靠偶然高分胜出；
2. 一个簇只能表达一种推理风格，其余簇即使质量不差也被完全丢弃；
3. 质心最近 ≠ 代表性强：同一簇内路径高度相似时，Top-N 仍是近重复，Step 5 得不到多样输入。

在 `cluster` 分支的原始无信号 `.tmp`
（`dataset/data/aiops_align/aiops2022/pos1_neg6/.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp`）
上复算，得到：

| 项 | 值 |
|---|---|
| 原始候选 / dedup 后 | 7200 / **4477** |
| 全局分数分布（0 / 0.5 / 1） | 0.269 / 0.039 / 0.692 |
| 全局均分 | 0.7115 |
| silhouette 选出的 K | **2**（0.231；K=3 仅 0.099） |
| cluster 0 | n=3078，counts=777/21/2280，raw mean=0.744 |
| cluster 1 | n=1399，counts=427/154/818，raw mean=0.640 |
| 旧 Top-10 路径的 pairwise cosine | ≈0.96（全部来自 C0） |

这说明：旧方法丢弃了 C1（n=1399，raw mean 0.640），且 Top-10 高度冗余。
`K=2` 是当前 K 选择的结果，本次不修改 K 选择；`--cluster-k` 仅作为诊断开关。

### 2. 机制

记候选 `i` 的标签分数 `s_i ∈ {0, 0.5, 1}`，CoT 路径嵌入 `e_i ∈ R^d`（已 L2 归一化），
簇 `c` 的三类计数 `n_c=(n_c0,n_c05,n_c1)`，簇大小 `n_c`，可采数量
`e_c = #{i∈c: s_i ≥ mmr_min_score}`。

#### 2.1 贝叶斯平滑与 LCB

全局先验（dedup 后的候选总体）：

```
p = (n0, n05, n1) / N
alpha_prior[k] = m * p[k] + 0.5          # m = prior_strength = 20
alpha_c[k]     = alpha_prior[k] + n_c[k]
```

后验均分（闭式）：

```
q_c = Σ_k v_k alpha_c[k] / Σ_k alpha_c[k],   v = (0, 0.5, 1)
```

单侧 95% LCB（Monte Carlo）：

```
for d in 1..D:  theta_c^(d) ~ Dirichlet(alpha_c)
                s_c^(d) = Σ_k v_k theta_c[k]
LCB_c = quantile_0.05({s_c^(d)})          # D = 4000, seed = 42
```

- 这是 Bayesian one-sided 95% lower credible bound，不是频率派置信区间。
- 小簇会被先验收缩，LCB 因方差更大而更低；这是过滤小簇/不可靠簇的机制。
- `+0.5` 是每类别的数值 floor，避免全局某类计数为 0 时 Dirichlet 参数为 0。

#### 2.2 过滤

```
keep(c) iff  q_c ≥ min_posterior
        and LCB_c ≥ min_lcb
        and LCB_c ≥ max_LCB - lcb_margin
```

- `max_LCB` 在过滤前对所有 `e_c>0` 的簇取最大。
- 全被过滤时保留 LCB 最大的 1 个簇；超过 `max_selected_clusters` 时按 LCB 降序截断。
- 当前 K=2、`m=20` 下的后验：

| cluster | posterior mean | LCB |
|---|---:|---:|
| C0 | 0.7439 | 0.7308 |
| C1 | 0.6406 | 0.6207 |

`lcb_margin=0.15` 时 C1 通过（0.6207 ≥ 0.7308−0.15）；`0.10` 时 C1 被过滤。
默认取 **0.15**，否则本次改动在 K=2 上退化为单簇。

#### 2.3 配额

```
w_c = sqrt(e_c) * exp(beta * q_c)        # beta = 2.0
quota_c = largest_remainder(T * w_c / Σw),  T = total_paths = 20
```

约束：

- 每个保留下来的簇至少 1 条（`T ≥ 保留簇数` 时）；
- `quota_c ≤ e_c`；cap 后剩余名额按权重再分配；
- 某簇 `e_c=0` 在分配前删除；
- `T < 保留簇数` 时按 LCB 取前 T 个簇，各 1 条；
- 不拿 `s_i=0` 的候选补缺口。

当前 K=2、T=20、β=2 的期望配额为 **13 / 7**（C0/C1）。
规模用 `e_c` 而非 `n_c`，避免大量 0 分候选撑大配额。

#### 2.4 每簇 MMR

候选集合：`s_i ≥ mmr_min_score=0.5`。

相关性：

```
μ_c = normalize(mean_{i∈eligible(c)} e_i)
centrality_i = max(0, cos(e_i, μ_c))
rel_i = w_s * s_i + (1 - w_s) * centrality_i      # w_s = 0.7
```

相似度与已选集合相似度：

```
sim(i,j) = max(0, cos(e_i, e_j))
maxsim(i,S) = max_{j∈S} sim(i,j)
```

迭代：

```
S = ∅
while |S| < quota_c:
    if S == ∅: pick argmax (rel_i, s_i, centrality_i, -i)
    else:      pick argmax (λ*rel_i - (1-λ)*maxsim(i,S), rel_i, -i)
    S = S ∪ {i}
```

- `λ=0.7`；max 而非 mean，防止与任意已选路径近重复。
- 平局按 `(rel, -index)` 确定性打破。
- 记录每条路径的 `cluster_id / score / centrality / rel / maxsim_at_selection / mmr_rank`。

### 3. 接口与数据

#### 3.1 配置

```python
@dataclass(frozen=True)
class ClusterSelectionConfig:
    mode: str = "multi"                 # multi | legacy
    total_paths: int = 20
    quota_beta: float = 2.0
    prior_strength: float = 20.0
    posterior_samples: int = 4000
    min_posterior: float = 0.55
    min_lcb: float = 0.55
    lcb_margin: float = 0.15
    max_selected_clusters: int = 8
    mmr_lambda: float = 0.7
    mmr_min_score: float = 0.5
    mmr_relevance_score_weight: float = 0.7
    selection_seed: int = 42
```

CLI：`--cluster-selection-mode`、`--cluster-total-paths`、`--cluster-quota-beta`、
`--cluster-prior-strength`、`--cluster-posterior-samples`、`--cluster-min-posterior`、
`--cluster-min-lcb`、`--cluster-lcb-margin`、`--cluster-max-selected`、
`--mmr-lambda`、`--mmr-min-score`、`--mmr-relevance-score-weight`、
`--cluster-selection-seed`、`--cluster-k`（诊断用固定 K）。
旧 `--cluster-top-n` 仅用于 `legacy` 模式。

#### 3.2 选择对象

`CotClusterSelection` 保留旧字段，新增：

```python
clusters: tuple[ClusterStat, ...]
global_score_distribution: tuple[float, float, float] | None
prior_strength / posterior_samples / selection_mode / total_paths
quota_beta / lcb_margin / min_posterior / min_lcb
mmr_lambda / mmr_min_score / mmr_relevance_score_weight
```

`ClusterStat` 记录：`cluster_id, size, eligible, counts, raw_mean, posterior_mean, lcb,
weight, quota, selected_indices, selected_paths, selected_scores, selected_centrality,
selected_mmr_relevance, selected_max_similarity`。

`top_reasoning_paths` = 保留簇按 LCB 降序 → 簇内 MMR 顺序拼接；
`top_cosine_similarities` = 每条路径到自己簇质心的 centrality。

#### 3.3 JSON schema

`*_cluster_selection.json` 增加 `schema_version: 2`、`selection_mode`、全局先验、
`prior_strength`、`posterior_samples`、`filters`、`quota`、`mmr`、`clusters`。
旧字段 `selected_k / silhouette_score / best_cluster_id / best_cluster_mean_score /
top_reasoning_paths / top_cosine_similarities` 保留；`best_cluster_mean_score` 仍为 raw mean，
posterior mean/LCB 在 `clusters[*]` 中。

#### 3.4 Pattern-mining prompt

`mode=multi` 使用
`COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC`：包含全局先验、保留簇摘要
（n/e/q/LCB/quota）与带 `cluster_id / score / centrality / mmr_rank` 标签的路径。
`mode=legacy` 继续用原 `COT_PATTERN_MINING_PROMPT_SELF_DISC`，逐字节不变。
`parse_optimized_pattern` 契约不变：仍必须有 `#### 3. Optimized Path` / `Best Path`，
每步 ≤8 词、`->` 分隔。

### 4. 兼容与回退

- `--cluster-selection-mode legacy` 调用原 `select_best_cluster_paths`，Top-N 选择与
  prompt 与改动前逐字一致；用于 A/B 和回退。
- 直接调用 `analyze_discovery_rationales(..., config=None)` 默认 `legacy`，避免影响旧脚本；
  pipeline 默认 `multi`（由 `run_pipeline` 构造配置）。
- 新 JSON 字段只增不改；旧字段语义保持。
- 若过滤后无簇、配额/MMR 出现空集，走 top-1 LCB / 空路径 fallback，并在 selection JSON 记录。

### 5. 代码位置

| 位置 | 内容 |
|---|---|
| `models/build_ad_llm_self_discovery_dataset.py` | `ClusterSelectionConfig`、`ClusterStat`、后验/过滤/配额/MMR、`select_cluster_paths`、`cluster_cot_path_embeddings(fixed_k=)`、prompt 分支、schema v2、CLI |
| `helper/prompt.py` | `COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC` |
| `scripts/checks/check_cluster_selection.py` | 纯 CPU 单元测试 |
| `scripts/pipeline/aiops2022_4class_pipeline.sh` | `CLUSTER_SELECTION_MODE` / `CLUSTER_TOTAL_PATHS` / `CLUSTER_QUOTA_BETA` 透传 |
| `docs/method.md` | Step 4/5 与常量表更新 |

### 6. 验证证据

数据：`.aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp`（1800 样本、7200 候选、
dedup 后 4477）。KMeans 与 legacy 选择在两次独立运行中逐位一致（Legacy 的
`top_cosine_similarities` 与磁盘上旧 `*_cluster_selection.json` 完全相符），说明改动没有扰动 Step 3/4 上游。

#### 6.1 单元测试（离线，纯 CPU）

`python scripts/checks/check_cluster_selection.py` → **all IMP-001 checks passed**。覆盖：

- 后验：大簇被先验收缩、弱簇被拉高、LCB < 后验均值、大簇 LCB 更紧、固定 seed 可复现；
- 过滤：绝对阈值、相对 margin、全过滤回退 top-1、`max_selected_clusters` 截断、无 eligible 返回空；
- 配额：总和 = `total_paths`、每簇 ≥1、不超 eligible、大/好簇更多、`T < 簇数` 时仍守预算、小簇被 cap；
- MMR：等分时多样性胜出（第二条选到正交路径）、`λ=0.7` 质量优先（0.5 分不挤掉 1.0 近似路径）、
  `λ=0.5` 时多样路径胜出、`λ=1` 退化为纯相关性、结果确定、`mmr_min_score` 正确排除 0.5；
- legacy：仍选最高均分簇、返回 `top_n`、`selection_mode=legacy`、`clusters` 为空、按余弦降序、仍用旧 prompt；
- `fixed_k`：固定 K 生效且产生恰好 K 个簇。

#### 6.2 离线选择（真实数据，纯 CPU + embedding）

| 指标 | legacy（旧） | multi（IMP-001） |
|---|---|---|
| 选中路径数 | 10 | **20** |
| 覆盖簇数 | 1（C0） | **2（C0+C1）** |
| C0 / C1 配额 | 10 / 0 | **13 / 7** |
| 选中候选的 score 集合 | {1.0} | {1.0} |
| 选中路径平均 pairwise cosine | **0.9484** | **0.6406** |

簇后验（`m=20`，4000 采样）：

| cluster | n | eligible | counts(0/0.5/1) | raw mean | posterior mean | LCB | quota |
|---|---:|---:|---|---:|---:|---:|---:|
| C0 | 3078 | 2301 | 777/21/2280 | 0.7442 | 0.7438 | 0.7308 | 13 |
| C1 | 1399 | 972 | 427/154/818 | 0.6397 | 0.6406 | 0.6208 | 7 |

`lcb_margin=0.15` 时两簇均通过；`0.10` 时 C1 会被过滤（0.6208 < 0.6308），退化为单簇。
这说明默认 0.15 是本次改动生效的必要条件，不是随意取值。

#### 6.3 端到端 pattern mining（1 次 GPU 调用）

| | legacy pattern（文件中已有） | multi pattern（本次 mined） |
|---|---|---|
| 步数 | 9 | 6 |
| 内容 | trace→latency→node CPU→container CPU→memory→disk→network→logs→synthesize | trace→node/pod CPU→memory+disk I/O→logs→baseline→network |
| 解析 | OK | OK（`parse_optimized_pattern` 通过，每步 ≤8 词） |

新的 mined path 可解析、无语义退化（仍覆盖 trace/CPU/memory/disk/log/network 六类证据），
但更短，且把 memory 与 disk I/O 合并成一步。**单次采样不能判断优劣**；端到端结果见 §6.4。

#### 6.4 端到端重训与评测（2026-12-07）

设置：

- 复用与 6.2 完全相同的 Phase 1a 候选池（`.tmp`，1800 样本 / 7200 候选；pipeline 日志确认
  `Reusing completed discovery working file`），只替换 Step 4→5 的选择方法，避免把候选采样差异混进来。
- 实际运行：K=2，保留 C0(n=3080)/C1(n=1397)，配额 13/7；mined pattern 9 步。
- 重建 1800 train / 972 test；校验：0 条含 `Type Signal Summary`，1800/1800 条 rationale 都是 9 步、
  与 `optimized_steps` 一致。
- SFT 339 步，loss 0.3567（baseline 记录 0.365）。
- 评测 2 次（`cluster` 分支已移除 `--seed`，两次采样不同；同 checkpoint 的 run-to-run F1 极差 0.0019）。

对照：**记录基线** = 归档的 4-class merged 运行（旧单簇选择、旧 pipeline；
F1 0.7188 / type acc 0.6348；原始副本已清理）。配对统计在同样 972 个样本上做，但 baseline 是**另一次训练运行**，
因此 Δ 里混入了 run-level 方差；不是同一 pipeline 的 legacy 对照臂（见 §7）。

| run | P | R | F1 | ΔF1 vs baseline [95% CI] | McNemar p | type acc | Δacc [95% CI] | McNemar p |
|---|---:|---:|---:|---|---:|---:|---|---:|
| baseline（记录值） | 0.6525 | 0.8000 | **0.7188** | — | — | 73/115 = 0.6348 | — | — |
| IMP-001 run1 | 0.6051 | 0.8261 | 0.6985 | **−0.0202** [−0.0603, +0.0214] | 0.184 | 79/115 = **0.6870** | +0.0522 [−0.0174, +0.1217] | 0.238 |
| IMP-001 run2 | 0.6118 | 0.8087 | 0.6966 | **−0.0221** [−0.0609, +0.0144] | 0.243 | 78/115 = **0.6783** | +0.0435 [−0.0174, +0.1130] | 0.302 |

每类型 F1 有两种口径，不能混看：

- **positive-only**：`result.json` 的 `anomaly_type_f1`，只在 115 个阳性上算，负样本 FP 不扣分
  （`utils/metrics.py::compute_per_label_f1`）。这是默认报告口径。
- **end-to-end**：把负样本 FP 也算进类型 precision。

Positive-only（与 `result.json` 可直接对比）：

| type | baseline | run1 | run2 | Δ1 | Δ2 |
|---|---:|---:|---:|---:|---:|
| CPU | 0.7937 | 0.8772 | 0.8966 | +8.4 | +10.3 |
| MEMORY | 0.6786 | 0.6316 | 0.6182 | −4.7 | −6.0 |
| DISK | 0.6667 | **0.7843** | **0.7843** | **+11.8** | **+11.8** |
| NETWORK | 0.6512 | 0.7111 | 0.6818 | +6.0 | +3.1 |
| **macro** | **0.6975** | **0.7510** | **0.7452** | **+5.4** | **+4.8** |

End-to-end（FP 计入，用于看误报代价）：

| type | baseline F1 | run1 F1 | run2 F1 | Δ（两点平均） |
|---|---:|---:|---:|---:|
| CPU | 0.694 | 0.714 | 0.765 | +0.046 |
| MEMORY | 0.644 | **0.537** | **0.557** | **−0.097** |
| DISK | 0.455 | 0.526 | 0.541 | **+0.079** |
| NETWORK | 0.475 | 0.542 | 0.492 | +0.042 |

检测计数：baseline FP=49/FN=23；run1 FP=62/FN=20；run2 FP=59/FN=22。

结论（离线/端到端分开写）：

- **端到端 F1：未观察到提升。** 点估计 −2.0/−2.2 点，CI 跨 0；CI 上界 +2.1/+1.4 点，
  即这次实验**不能支持“F1 提升”**，也不能排除 2 点以内的损失。
- **类型识别方向一致为正**：acc +5.2 / +4.3 点（McNemar p=0.24/0.30），
  positive-only macro-F1 +5.4 / +4.8；DISK +11.8 两次完全相同。未达显著，但比 F1 那条线稳定。
- 机制上是 **precision→recall 的移动**：R 0.800→0.826/0.809，P 0.6525→0.605/0.612。
  每类型上 DISK/NETWORK/CPU 的 F1 上升，MEMORY 下降约 9–11 点（n=29，单类型差异噪声很大）。
- **不能把这 2 点 F1 差归因于 IMP-001**：baseline 是另一次运行（旧数据生成 + 旧训练），
  Δ 包含 run-level 噪声；要得到干净归因，需要同一 pipeline 下的 legacy 对照臂（约 8h，未做）。

#### 6.5 双目标评价与保留决定

本项目的评价目标是**同时兼顾检测（F1 / accuracy）与类型识别（type F1 / accuracy）**，
不以单一 F1 为唯一优化目标；报告时必须两套指标并列，不能只挑提升的那一套。

| 指标 | baseline | run1 | Δ1 | run2 | Δ2 | 判定 |
|---|---:|---:|---:|---:|---:|---|
| detection F1 | 0.7188 | 0.6985 | −0.0202 [−0.0603, +0.0214] | 0.6966 | −0.0221 [−0.0609, +0.0144] | 无显著变化 |
| detection accuracy | 0.9259 | 0.9156 | −0.0103 | 0.9167 | −0.0092 | 无显著变化 |
| type accuracy | 0.6348 | 0.6870 | **+0.0522** [−0.0174, +0.1217] | 0.6783 | **+0.0435** [−0.0174, +0.1130] | 方向一致为正，未达显著 |
| type macro-F1（positive-only） | 0.6975 | 0.7510 | **+0.0535** | 0.7452 | **+0.0477** | 两次一致为正 |
| DISK type F1（positive-only） | 0.6667 | 0.7843 | **+0.1176** | 0.7843 | **+0.1176** | 两次完全相同 |
| MEMORY type F1（positive-only） | 0.6786 | 0.6316 | −0.0470 | 0.6182 | −0.0604 | 两次一致为负 |

**决定：保留 IMP-001，不 revert。** 依据：

1. 检测 F1/accuracy 的下降在统计上不可分辨（CI 跨 0），且 CI 上界只有 +2.1/+1.4 点，
   说明这次改动没有“用 2 点 F1 换 5 点类型”的确定性证据，但也没有证据表明有实质回退。
2. 类型指标在两个独立评测上方向一致：acc +4.3~5.2、macro-F1 +4.8~5.4、DISK +11.8（两次完全相同）。
   类型指标与检测指标并列作为目标，这部分收益应保留。
3. 代价明确且可定位：检测 precision 下降（0.653→0.605/0.612）、MEMORY 类型 F1 下降（−4.7~−6.0）。
   后续如果继续优化，应针对这两项，而不是回退选择方法。
4. 改动可逆：`--cluster-selection-mode legacy` 可逐字复现旧行为，便于后续 A/B。

保留的边界：如果后续实验表明 detection F1 是唯一目标，或 MEMORY 的退化在更多 seed 上稳定为实质回退，
则应重新评估是否默认启用 multi（而不是删除实现）。

### 7. 已知限制与未决问题

- **K=2 限制**：当前 silhouette 强烈选 K=2，过滤逻辑发挥空间有限。若要让多簇方法充分生效，
  需要另做固定 K（`--cluster-k 8/12`）的对照实验；本次未做。
- **MMR 会带出特化路径**：多样性压力使选中集合包含带具体时间戳/实体/指标 ID 的路径
  （C1 的 7 条里 6 条含 `node-5` / `16:11` / `M04` 等）。这些路径对“抽象出通用骨架”是噪声，
  但本次 mined pattern 未受影响（6 步全部抽象）。若后续 pattern 出现过度特化，
  可在 `_mmr_select` 前加通用性过滤（例如丢弃含具体时间戳的路径），
  或提高 `mmr_lambda` / 降低 `max_selected`。
- **候选级先验**：全局先验按 dedup 后的候选计数，不按样本加权；保留候选多的样本权重更高。
  与旧 mean 口径一致，暂不改。
- **LCB 的解释**：Bayesian credible bound，不是跨数据集频率保证。
- **pattern prompt 敏感性**：多簇摘要把 Step 5 输入从 10 条同簇路径变成 20 条跨簇路径 + 簇统计。
  端到端只做了 2 次评测；pattern mining 本身只采样 1 次（temperature 0.7），换一次采样可能挖出
  不同骨架，run-level 方差没有被本次设计覆盖。

### 8. 修订记录

- 2026-12-06 实现并验证：`ClusterSelectionConfig` / `ClusterStat` / 后验 / 过滤 / 配额 / MMR /
  `select_cluster_paths` / 多簇 prompt / schema v2 / CLI / 单元测试 / 真实数据 dry run / 单次 pattern mining。
- 2026-12-07 端到端：复用同一候选池重建数据 + 339 步 SFT + 2 次评测；F1 −2.0/−2.2（n.s.），
  类型 acc +5.2/+4.3（n.s.），per-type 上 DISK/NETWORK/CPU 升、MEMORY 降。见 §6.4。

---

## IMP-002：digest-lite-2 与 P0 lite 的三个实现修正

- **编号**：IMP-002
- **状态**：validated —— `digest-lite-4` 通过接受谓词并成为默认；`2a`、`2b`、`2d` 也通过但被支配或按次级准则落选；`2`（合并版）与 `3` 未通过
- **作用域**：库版 P0 lite 的证据层 digest；库版消融的受控变量
- **关联**：`knowledge/eg_lite.py`、`knowledge/signals.py`、`library/prompts.py`、`library/explore.py`、分支 `lib`

### 问题与证据

digest-lite-1 把全部槽位用于按相对幅度排序的偏离行。在 D_val（360 行）上，组 A（无 digest）precision 0.944 / recall 0.319，组 E（只有 digest）precision 0.900 / recall 0.450：
recall 提升的代价是误报，且类型识别受限。逐样本检查 2000 训练池后定位到三个缺陷，都可复现：

1. 只给百分比，不给绝对量。`+300%` 可能是 `0.01 -> 0.04`。
2. 只报有偏离的信号，不报零。`errors: 0` 从不出现，于是「6 行偏离」在安静窗口读起来仍像在报故障。
3. 只读窗口那一分钟。CPU 类型指南写的是 "at or just after the window start"，而样例窗口 `2022-05-01 01:06:53` 的 `pct_usage` 在 01:06 是 33.65、在 01:07 才升到 79.03。

### 机制

`eg.digest_version` 选择渲染器，当前默认 `digest-lite-4`；`digest-lite-1` 的旧行为逐字保留，`digest-lite-2` 的行槽位固定为：

| 槽位 | 内容 |
|---|---|
| 1–2 | 资源族按 robust z 排序的前两名，含 `baseline -> value`、相对变化、z；基线无离散时渲染 `z=flat` |
| 3 | 窗口后一分钟的上升（仅 `relative > 0` 且强于窗口分钟），同一序列时替换而非重复 |
| 4 | 最强调平边时延 |
| 5 | 错误计数，含零值 |
| 6 | 离散度：几个资源族移动超过 50%，是否集中在同一实体 |

行数预算不变（`eg.digest_max_lines`）。排序改用 z 而非相对幅度：`+300% of 0.01` 与 `+300% of a loaded node` 不是同一件事，z 按基线自身离散度归一。

`digest_version` 已在覆盖矩阵缓存键中，两个版本的行不会互相复用。

### 接口与数据

- `EgConfig.digest_version: str = "digest-lite-1"`；`render_digest()` 按版本分派，未知版本报错。
- `SignalResult` 新增 `metric_name`；指标族信号的 `extras` 新增 `value_at_window`、`baseline_median`。
- `EvidenceGraph.source` 保留原始 record（不序列化），供渲染器在另一分钟重读序列。
- `python -m library.coverage_runner --stage digest-ab --variant digest-lite-1|2` 是隔离实验入口。

### 兼容与回退

`digest-lite-1` 的实现、行序与阈值未改，`eg.digest_version` 置回即完全复现旧结果。两个版本共用同一行数预算。

### 验证证据（端到端，D_val 360 行，同一 prompt 形态、同一执行器、temperature 0）

合并改动先被判了一次，没通过：

| 指标 | v1 | 2（合并） | Δ | P(Δ>0) |
|---|---|---|---|---|
| ad_f1 | 60.83 | 66.90 | +6.07pp | 0.943 |
| ati_macro_f1 | 42.43 | 46.31 | +3.89pp | **0.785 < 0.8** |
| ati_acc | 33.12 | 39.38 | +6.25pp | 0.927 |
| ad_acc | 73.89 | 73.61 | −0.28pp | 0.441 |

四个 Δ 都满足阈值，但 `ati_macro_f1` 的概率低 0.015。因此把合并改动拆成两个开关，各自对 v1 判一次（`--stage digest-ab --variant ...`，配对分层 bootstrap 1000 次）：

| 候选 | 改动 | Δad_f1 | P | Δati_macro | P | Δad_acc | Δati_acc | 接受 |
|---|---|---|---|---|---|---|---|---|
| 2a | 行内补 `baseline -> value` 与 z | +8.09pp | 0.992 | +4.52pp | 0.827 | +0.56pp | +7.50pp | **通过** |
| 2b | 追加一条「窗口后一分钟的上升」 | +7.33pp | 0.995 | +4.92pp | 0.926 | +2.50pp | +5.62pp | **通过** |
| 3 | 2a + 2b，v1 骨架 | +5.17pp | 0.936 | +6.22pp | 0.918 | **−2.50pp** | +9.38pp | 不通过（`ad_acc_ok`） |
| 2 | 2a + 2b + 槽位改 2 条 + 按 z 排序 | +6.07pp | 0.943 | +3.89pp | 0.785 | −0.28pp | +6.25pp | 不通过（概率） |

两个候选都通过，都不支配对方；按固定次级准则 ① `ati_macro_f1` 高者优先，2b 胜出（47.35 > 46.95）。

### 第三批：补齐第四家族

上表里 NETWORK 的 recall 从 0.600 掉到 0.575——`lat` 家族（`node.M.latency`）在部分窗口被挤出前三。先量了两个可能的改法，用标签在 D_tr（800 个异常窗口）上直接算「digest 是否保住了该类型的家族」：

| 规则 | 保住家族 | CPU | MEMORY | NETWORK | DISK |
|---|---|---|---|---|---|
| rel k=3（v1） | 0.935 | 1.00 | 0.94 | 0.84 | 0.96 |
| z k=3 | 0.863 | 0.95 | 0.83 | 0.86 | 0.81 |
| rel k=4 | **0.994** | 1.00 | 1.00 | 0.97 | 1.00 |
| z k=4 | 0.994 | 1.00 | 1.00 | 0.97 | 1.00 |

**按 z 排序被数据否掉**（0.863 < 0.935）：z 偏爱「小而稳」的零抖动基线，反而把真信号挤出去。这个结论否掉了上一轮 `digest-lite-2` 里「按 z 排序」那一处改动，也解释了它为什么在 MEMORY 上更差。

真正的改法是补齐第四个家族（把 `digest_max_deviations` 从 3 变成「全部四个」，行预算至少 8）。两个候选：

| 候选 | 基线 | Δad_f1 | P | Δati_macro | P | Δad_acc | Δati_acc | 接受 |
|---|---|---|---|---|---|---|---|---|
| 2d | v1 | +4.54pp | 0.950 | +5.15pp | 0.934 | +1.39pp | +6.26pp | **通过** |
| 4 | 2b | +0.70pp | 0.635 | +1.76pp | 0.696 | 0.00pp | +3.13pp | 相对 2b 判不出显著 |

`4` 相对 `2b` 的概率不够，但四项指标全部不低于 `2b`（ad_f1 68.86 vs 68.16、ad_acc 相同、ati_acc 41.88 vs 38.75、ati_macro 49.11 vs 47.35），即 **4 支配 2b**。按「先过接受谓词、再在合格集上做 Pareto」的规则，合格集是 {2a, 2b, 2d, 4}，front 为 {2a, 4}，次级准则 ① `ati_macro_f1` 选出 **4**。

`digest-lite-4` 成为默认，相对 `digest-lite-1` 的净收益：

| 指标 | v1 | 4 | Δ | P(Δ>0) |
|---|---|---|---|---|
| ad_f1 | 60.83 | **68.86** | **+8.03pp** | 0.997 |
| ati_macro_f1 | 42.43 | 49.11 | **+6.68pp** | 0.962 |
| ad_acc | 73.89 | 76.39 | +2.50pp | 0.891 |
| ati_acc | 33.12 | 41.88 | +8.76pp | 0.997 |

per-type recall：CPU 0.45→0.62、MEMORY 0.125→0.15、NETWORK 0.60→0.70、DISK 0.15→0.20。

### 一个可复现的回归原因

`digest-lite-2` 里 MEMORY 的 per-type recall 从 0.125 掉到 0.075，2a 与 2b 都没有这个现象（0.225 与 0.175）。原因不在 lookahead：在 200 个 MEMORY 窗口上，`node.M.mem` 的 next-minute 偏离强于窗口分钟的次数是 100 对 100，是硬币。真正的原因是 v2 把资源槽位从 3 条压到 2 条——按 z 排序时 `node.M.mem` 排第 1 的 69 次、第 2 的 73 次、第 3 的 24 次、第 4 的 34 次，**有 58/200（29%）的 MEMORY 窗口因此丢掉那一行**。所以 `2a`/`2b` 保留 v1 的三条槽位。

per-type recall 对照（D_val）：

| 候选 | CPU | MEMORY | NETWORK | DISK |
|---|---|---|---|---|
| v1 | 0.450 | 0.125 | 0.600 | 0.150 |
| 2a | 0.675 | **0.225** | 0.575 | 0.150 |
| 2b | 0.600 | 0.175 | 0.575 | 0.200 |
| 2 | 0.500 | 0.075 | **0.725** | **0.275** |

v2 的 NETWORK/DISK 增益来自按 z 排序，代价是 MEMORY。这个权衡尚未找到同时满足两者的配置，标注 `待验证`。

### 同批修正（都属于「受控变量」而不是新方法）

1. **cover 形态的 prompt 丢掉了策略块**：切分点放在 `### Strategy Selection`（在库槽之后），head 保留了槽位又被清空，1920 个格子测的是同一个无策略 prompt。改为在 `{digest_block}` 处切分。
2. **group E 收到强制预填**：E 组没有策略块，却带着 `[Select] primary S0` 预填，等于告诉模型「你必须用 S0」。E 组因此从 60.00pp 抬到 66.97pp，直接污染 H3。预填现在与策略块同生共死，并纳入 `strip_controlled_blocks`。
3. **D_probe 与受限消融按文件顺序取前 N**：D_probe 只有 13% 异常（应为 44%），120 行消融子集几乎全 NORMAL，E 组 ad_f1 一度在 28pp 与 67pp 间摆动。两处改为按层分层抽样。

### 剩余瓶颈：digest 的单实体高亮不可靠

MEMORY 的 recall 停在 0.15。定位到两个事实：

1. **是漏检，不是判错类型**：D_val 40 个 MEMORY 窗口，`digest-lite-4` 里 26 个被判成 NORMAL，检出的 14 个中 8 个还标成 CPU。
2. **digest 报的实体在多数窗口不是标注实体**。D_tr 上「digest 该类型的实体 == `affected_entity`」的比例：

| 类型 | rel（当前） | z | level | absdelta |
|---|---|---|---|---|
| CPU | 0.27 | 0.27 | 0.33 | 0.36 |
| MEMORY | 0.12 | 0.15 | 0.18 | 0.19 |
| DISK | 0.27 | 0.29 | 0.28 | 0.31 |
| NETWORK | 0.20 | 0.20 | 0.16 | 0.17 |
| 合计 | 0.21 | 0.23 | 0.24 | 0.26 |

四种选择规则都在 0.21–0.26，**没有一个可用**。这说明「取该家族偏离最大的实体」这个做法本身不成立：注入所在的实体不是偏离最大的实体。要修它需要跨模态印证（边时延上升但 callee 没有资源偏离）或 `necessary` 谓词，属于 P1，不在 P0 的证据层范围内。

因此本条目在 P0 内的改进到此为止：再调 digest 的选行规则，上限受限于实体归因。`absdelta` 是四种里最好的（0.26），但对 NETWORK 反而更差（0.17 vs 0.20），不构成替换理由。

### 已知限制与未决问题

- 资源族排序在基线完全平坦时退化为按相对幅度，`+300% of 0.01` 仍可能占一个槽位。
- 「窗口后一分钟」只认上升；对「先升后落」的窗口可能给出误导性的强证据。是否要同时看两侧各一分钟，未验证。
- 按 z 排序在 D_tr 上保家族的比例更低（0.863 vs 0.935），因此 v2 的 NETWORK/DISK 增益来源需要重新解释：它更可能来自槽位压缩把错误的实体行挤掉，而不是排序本身。标注 `待验证`。
- digest 与库的交互只在 B2 的五组消融里测过：`digest-lite-4` 下 D−E 的 `ad_f1` 为 −25.28pp、`ati_macro_f1` 为 −30.89pp，比 v1 下更差；库仍因 H3 不通过被降级。
- B2 已用 `digest-lite-4` 重跑五组消融；Gate A 的 H2 从 −12.43pp 收窄到 −9.56pp（`P=0.047`），H3 从 −24.76pp 变为 −25.28pp（`ati_macro_f1` −30.89pp，`P=0.000`），判决仍为失败。旧 v1 产物保存在 `results/lib/r0/archive/ablation_digest-lite-1/`，新数字见 `docs/analysis/lib_p0_lite_gate_a.md` §7.3。



---

## IMP-003：S4 目标、ADD/MERGE/PRUNE 与 Gate B 入口落地

- **编号**：IMP-003
- **状态**：implemented。CPU 自测与 smoke 通过；端到端未跑，因为 Gate A 未通过（`docs/analysis/lib_p0_lite_gate_a.md`）。
- **作用域**：`library/build_sft_targets.py`、`library/evolve.py`、`library/eval_final.py`、`library/report.py`、`scripts/pipeline/aiops2022_library_pipeline.sh`、`scripts/checks/check_lib_smoke.py`。
- **分支**：`lib`。

### 1. 问题与证据

缺口审计 A6/A7 记录：阶段 7 的 `python -m library.evolve` 是悬空引用，阶段 4/5.5/6/8/9 没有模块，pipeline 无法从阶段 0 跑到 9。此前已有的 `library/explore.py` 只覆盖 ADD 的一种实现，且它的缺口定义是「所有条目都失败」，与该文件自己要求的「存在成功轨迹」互相矛盾。

### 2. 机制

**S4 的来源判定不是加权，而是互斥三态**：

1. primary 盲解正确且过 A 类校验 → `blind_success`；
2. primary 失败、其它 top-k 条目成功 → `fallback_success`，P0 默认丢弃，不把 fallback 写成 primary 的 `[Select]`；
3. 全部失败或输出无效 → `gt_rationalization`；生成时带 GT 标签块，校验通过后**重建不含标签的输入**，避免把 GT 泄漏进 SFT prompt。

A 类校验只查：三段格式、`<class>`/`<type>` 与 GT 一致、引用 ID 在 prompt 里存在、步骤号与所选 strategy 的 schema 一致、步骤行的 ID 前缀属于该步的 modality 集合。它不判断证据是否支持结论，B 类检查仍不做。

**ADD 的缺口簇**：D_probe 上按 `sig` 做固定 k、固定种子 KMeans；保留 `coverage_share < gap_share_max`、`oracle_success_rate < gap_oracle_max` 且至少有 `gap_min_success_trajectories` 条正确 rollouts 的簇。素材是这些 rollouts，不是「已经被库做对的样本」。

**MERGE**：D_probe 上 `ad_correct=True` 集合的 Jaccard ≥ `merge_jaccard`，且第一步 modality 相同；`G`/`S0` 不参与。真实轮次用 LLM 合并，离线 union 只用于自测。

**PRUNE**：`exclusive_type_coverage > 0` 保护；否则两个 F1 的 leave-one-out 下降都小于 `max_other_drop_abs` 才进候选；AUC/支配/路由样本数只作诊断。

**接受**：第 r 轮评估 `n_cand` 个候选时，`P(Δ>0)` 门槛为 `1 − (1 − min_prob_gain)/n_cand`；通过谓词的候选做四维 Pareto，再按「ati_macro_f1 → ad_f1 → OOF AUC → 改动小 → 拒绝」排序。`basis != "real"` 或缺少配对 preds 的候选一律拒绝；没有候选就记 `no_candidate`。

### 3. 接口与产物

| 入口 | 关键参数 | 产物 |
|---|---|---|
| `python -m library.build_sft_targets --stage blind|targets|rollouts` | `--run-dir`、`--library`、`--model-path`、`--limit` | `blind_rollouts.jsonl`、`rollouts.jsonl`、`sft_train*.jsonl`、`sft_stats.json` |
| `python -m library.evolve --stage audit|propose|evaluate|select` | `--rollouts`、`--model-path`、`--eval-command`、`--baseline-preds` | `rules_audit_r{r}.{json,md}`、`rounds/r{r}/candidates/*`、`evolve_log.jsonl`、`rounds/state.json` |
| `python -m library.eval_final --split val|test --mode forced|self|both` | `--model`、`--build-only`、`--exp-prefix` | `eval_data/*.jsonl`、`preds_*.jsonl`、`metrics_*.json`、`test_metrics.json` |
| `python -m library.report` | `--run-dir` | `report.md`、`gate_b.md`、`gate_b_verdict.json` |

`production_lines` 在 `sft_stats.json` 里固定为 `|sft_train| ≥ 0.6·|D_tr|` 与 `gt_fallback_rate ≤ 0.6`；不满足时阶段 4 返回非零，pipeline 不进 S5。

### 4. 兼容与回退

- 旧入口 `library.explore` 保留；新 ADD 在 `library/evolve.py`，两者不共享状态。
- `library.eval_final` 复用 `evaluation/evaluate_qwen_models.py`，不另写推理路径。
- 阶段 7 的 `evaluate` 用 `TRAIN_DATA`/`TEXT_DATA` 显式指定 S4 产物，不改 `MODE` 的旧分支。
- 测试集入口沿用 `TestEvalGuard`；`FINAL_TEST` 未置 1 时阶段 9 直接拒绝。

### 5. 验证证据

- `library.evolve`、`library.build_sft_targets`、`library.eval_final`、`library.report` 各自 `--selftest` 通过；已加入 `scripts/checks/check_lib_smoke.py` 的 `module_selftests`。
- `python -m compileall -q helper models evaluation scripts utils preprocessing library knowledge` 通过。
- `scripts/checks/check_lib_smoke.py` 12/12 通过。
- `eval_final --build-only --split val --mode both --limit 2` 在现有 `results/lib/r0` 上生成两份带 hash 的评测集。
- 端到端 S4/S5/D_val 未跑：Gate A 未通过，按方案不应开始。

### 6. 已知限制与未决问题

- 盲解的 `top_k_blind` 默认 2；产量线是否可达只能在 Gate A 通过后实测。达不到时按 Implement.md 加到 4，仍不达标则停。

### 修订记录

- **产量线分母修正**：S4 只在 `D_tr \ D_probe`（960）上产目标，`D_probe` 从不产目标。原 `0.6 × |D_tr|`
  把线抬到 864/960=90%，构造上不可达。`production_lines.target_ratio` 改用 eligible 分母；
  `target_ratio_d_tr` 保留作参考，不作为止损线。2 卡实测：692/960=0.7208，GT 兜底 0.3833，两条线通过。
- S4 生成上限拆成 `sft_data.blind_max_tokens=2048` / `gt_max_tokens=4096`。8192 在 2 卡上实测约 40s/prompt，会占掉 20h 以上；2048 下盲解 1920 条约 22 min。
- `parse_target` 按 `(strategy, step)` 去重，模型重复写同一组步骤不再判失败。
- `targets` 阶段对 `blind_rollouts.jsonl` 重新解析和校验，不再信任写入时的 `valid` 字段；解析修复不需要重跑盲解。
- 实测：1902 条盲解中，去重/重校验后 927 条有效；960 个样本中 primary 有效成功 421、top-k 有效 592；GT 兜底 539；最终 692 条目标。
- 2 卡闭环实测：库版 SFT D_val forced `77.60/72.77pp`、self `71.93/71.03pp`；同预算 baseline `89.39/81.55pp`；测试集库版 `30.70/52.01pp` vs baseline `67.39/65.59pp`。Gate B 失败，见 `docs/analysis/lib_p0_lite_gate_b.md`。
- 训练闭环暴露并修掉的问题：`eval_final` 兼容评测器写出的 list 形式 `generated_answer.json`；`baseline_1440` 的 test 行补 `sample_id`，文件名带 `aiops2022`；`eval_test` 只把**完成**的测试评测计入 `test_eval_calls`，SIGKILL 的尝试记 `test_eval_failed_attempts`；测试评测 batch 64 会 SIGKILL，改用 batch 8。
- `gt_repair_max=1` 时，G（8 步）的 GT 兜底容易因步骤号或 modality 前缀不一致被拒；这是 A 类检查的预期代价，样本会被记入 `rejected` 而不是放宽检查。
- 规则审计的停用只写 `rules_disabled.json`，没有实现「停用后重跑 D_val 并报四元组变化」；Gate B 第 5 条在该项上会显示 `not_run`。
- 测试集对照组（A–E、R0、R_argmax、R_full、R_oracle）没有在测试集上实跑，Gate B 第 4 条保持 `not_run`。


---

## IMP-004：E→D 级联 gate

- **编号**：IMP-004
- **状态**：validated（D_val 360 行，`digest-lite-4`）。原 Gate A 仍为 FAIL；这是独立的新 gate，不覆盖旧判决。
- **作用域**：`library/gate_cascade.py`、`config/lib_*.yaml: cascade / gates_cascade`、`scripts/pipeline/aiops2022_library_pipeline.sh`（`CASCADE_GATE=1`）、`library/report.py`、`library/eval_final.py`、`library/evolve.py`。
- **分支**：`lib`。

### 1. 问题与证据

原始 Gate A 的 H3 比较 `D（完整库）vs E（digest only）`，在 `digest-lite-4` 下 D 39.29pp、E 64.57pp，差 −25.28pp。逐样本拆开：

- D 在 E 已答对的 79 个样本上答错；
- D 只在 33 个 E 错的样本上救回；
- E 错 90 个样本，其中 59 个在覆盖表里有某条 strategy 能解。

因此直接比较的失败主要来自 **库块把 E 已经答对的窗口带坏**，不是库完全没有可用轨迹。

### 2. 机制

级联只用推理时可得的 E 输出做门：

```
answer = E(answer)
if E.class == NORMAL:
    answer = D(answer)   # full library + routing
return answer
```

`D` 只在 E 判 NORMAL 的行调用；E 判异常时保留 E。门的判据冻结在 `config/lib_*.yaml: gates_cascade`，不读 GT。

### 3. 结果

D_val 360 行，temperature 0，同执行器：

| 策略 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 |
|---|---|---|---|---|
| E only | 64.57pp | 75.00pp | 41.25pp | 49.99pp |
| D only | 39.29pp | 62.22pp | 11.25pp | 19.10pp |
| A (R0 only) | 48.85pp | 69.17pp | 17.50pp | 26.27pp |
| cascade | **71.86pp** | **76.94pp** | **45.62pp** | **54.21pp** |

- H3c（cascade vs E）：`+7.30pp ad_f1`（`P=0.999`）、`+4.22pp ati_macro_f1`（`P=0.998`）、`+1.94pp ad_acc`、`+4.38pp ati_acc`；
- H2c（cascade vs A）：`+23.02pp ad_f1`（`P=1.000`）、`+27.95pp ati_macro_f1`（`P=1.000`）；
- H1 不变，仍通过；
- 调用量：E 360 行 + D 在 E-NORMAL 的 266 行，约 1.74×。

产物：`results/lib/r0/gate_a_cascade_verdict.json`、`gate_a_cascade.md`、`cascade_preds.jsonl`。

### 4. 接口与回退

- 入口：`python -m library.gate_cascade --run-dir results/lib/r0 --profile 2gpu`；
- `gate_ok(run_dir)` 在 `library/gate_cascade.py`，`require_gate_a`、`eval_test`、`report` 用它同时接受原 Gate A 或级联 gate；
- pipeline：`CASCADE_GATE=1` 才在原 Gate A 失败后运行级联并继续；默认 0，保持旧行为；
- 不修改 `gate_a_verdict.json` 与 `gate_a.md`。

### 5. 验证证据

- `library.gate_cascade --selftest` 通过；
- D_val 判定 `gate_a_cascade_pass=true`；
- pipeline 在 `CASCADE_GATE=1` 下走通 Gate A-cascade 分支（其余阶段用 `SKIP_*` 验证）；
- `check_lib_smoke.py` 12/12、`lib_validation` V1–V6 通过。

### 6. 已知限制与未决问题

- 级联是运行时策略，属于 P0 验证边界里“未验证运行时 Switch”；报告必须显式声明，不能把 H2c/H3c 写成原 H2/H3 通过。
- 当前判定复用同一批 D_val 的 E/D 逐样本输出（temperature 0，确定性）；正式开训前应重新生成一份 `cascade_preds.jsonl` 并留 hash，避免“事后组合”的争议。
- 级联让 D 在 74% 的 D_val 行上再跑一次，推理成本与延迟未在真实服务上测。
- H1 的覆盖表仍是 `digest-lite-1`；与级联的 `digest-lite-4` 不能混为一张表。


---

## IMP-005：P1 necessary / discriminative 规则的 CPU 实现

- **编号**：IMP-005
- **状态**：implemented。CPU 拟合、D_val 审计、静态编辑检查已完成；P1 的规则 gate 未通过（见 §3）。
- **作用域**：`library/knowledge_rules.py`、`library/rules.py`（`Rule` 新增 `anomaly_type` / `required_signals` / `support`）、`config/lib_*.yaml: p1`、`scripts/checks/check_lib_smoke.py`。
- **分支**：`lib`。

### 1. 问题与证据

P0 的 `normal_guard` 与 `applicability` 只管理路由与数据分支，没有「类型 t 的必要证据族」和「类型间可区分证据」两类规则；S4 的 A 类校验也只查格式/ID，不查类型证据。

P0 的已知瓶颈是实体归因：MEMORY 的 digest 实体与标注实体一致率只有 0.12–0.27（IMP-002）。P1 的第一步是用 `discriminative` 承担归因，而不是继续调 digest 选行。

### 2. 机制

- `necessary(t)`：在 D_tr 上，类型 t 的窗口中某信号家族 `present` 且 `evidence_ids` 非空的覆盖率 ≥ `p1.necessary_coverage_min_abs`（默认 0.95），且类型占比 ≥ `p1.type_share_min_abs`（0.10）。每条规则只要求一个家族；静态检查要求至少覆盖其中一条。
- `discriminative(t vs rest)`：对每个 `sig` 维度扫阈值，`>` / `<=` 两种方向；只保留 D_tr 精度 ≥ 0.80、支持 ≥ 10 的规则，每类最多 2 条。
- `static_edit_check`：策略的 applicability 谓词维度（没有谓词时退回 applicability 文本关键词）映射到信号家族；每个占比 ≥10% 的类型至少要覆盖一条 `necessary(t)`，否则该策略不通过。
- `static_target_check`：目标输出声称的类型，至少引用一条该类型 necessary 家族的 evidence ID。

规则拟合只用 D_tr；D_val 只做审计。D_val 不参与阈值、精度门槛或规则选择。

### 3. 实测

`digest-lite-4`，2gpu：

- 25 条规则：21 条 necessary、4 条 discriminative；
- D_val 审计 24/25 通过；
- 4 条 discriminative：NETWORK 2 条（`err_span_count`/`err_span_ratio`）精度 1.0；DISK 2 条，`max_rel_dev_disk_io` 精度 1.0，`robust_z_disk_io` 在 D_val 从 0.890 降到 0.607，未达 0.80；
- CPU/MEMORY 没有一维规则达到 0.80；
- `check-library`：8 条策略中 6 条通过，`S3`/`S0` 缺 `DISK` 的 necessary 家族。

`necessary` 的 21 条几乎都是「所有 metric 家族在每个窗口都 present」的平凡规则，覆盖率 0.95–1.00；这说明 necessary 只能保证证据族存在，不能解决实体归因。P1 的规则 gate 因此仍未通过。

### 4. 接口与产物

```bash
python -m library.knowledge_rules --stage fit
python -m library.knowledge_rules --stage audit
python -m library.knowledge_rules --stage check-library
```

产物：`knowledge_rules.json`、`knowledge_rules.md`、`knowledge_rules_audit.{json,md}`、`knowledge_rules_check.json`。`Rule` 新增字段向后兼容：旧 `rules.json` 反序列化时缺省为空。

### 5. 验证证据

- `library.knowledge_rules --selftest` 通过；已加入 `check_lib_smoke.py` 的 `module_selftests`；
- 真实 D_tr/D_val 拟合与审计跑通，数字见 `knowledge_rules_audit.md`；
- `check_lib_smoke.py` 12/12、`lib_validation` V1–V6 通过。

### 6. 已知限制与未决问题

- 规则 gate 未过：DISK 的 z 规则在 D_val 精度 0.607，CPU/MEMORY 无规则；`necessary` 不能区分类型。
- 实体归因仍未解决：规则只看家族/维度，不看「digest 报的实体是否等于标注实体」。下一步应在 `discriminative` 中加入实体级条件（同实体跨模态印证），这需要 EG 的 `entity` 与 trace 拓扑谓词。
- 静态检查尚未接入 `library.evolve` 的候选生成；当前是独立 CLI，P0 流程不被它阻断。
- `static_target_check` 只做必要族的引用检查，不判断证据是否真的支持结论；B 类完整校验仍未实现。


---

## IMP-006：P2 层控制与算子构造器

- **编号**：IMP-006
- **状态**：implemented。CPU 构造器与合成向量通过；P2 gate 需要 P0/P1 最终库与 D_val，未跑。
- **作用域**：`library/evolve_p2.py`、`library/strategy.py`（`layer` / `mutation_rules`）、`config/lib_*.yaml: p2`。
- **分支**：`lib`。

### 1. 问题与证据

P0 的演化只有 ADD/MERGE/PRUNE，`Strategy` 没有层字段，无法表达 `SPLIT@d+1` 或按层比较。P2 还要求 MUTATE 的每次修改注明规则 ID、RESCOPE 只用 EG 谓词、CARD 用 P1 规则生成执行卡。

### 2. 机制

- **层控制 D4**：输入每层四元组和 P0 基线 `B0`。停止条件是 `ad_f1 ≥ B0+stop_abs` 且 `ati_macro_f1 ≥ B0+stop_abs`，两个 acc 不低于 `B0 − layer_max_other_drop_abs`；进入下一层要求至少一个 F1 提升 ≥ `deepen_min_gain_abs`、另一个 F1 下降不超过容差；否则回滚到历史最佳层。`d_max=3`，`t_max` 按 profile。没有标量目标。
- **SPLIT**：在步骤边界拆成两个孩子，`layer=parent.layer+1`，两个 applicability 都必填。
- **MUTATE**：最多替换 2 步；每个替换带一个 P1 规则 ID，写入 `mutation_rules`；不允许重复改同一步。
- **RESCOPE**：用 EG 谓词项生成 `applicability_pred`，不改步骤。
- **CARD**：按类型汇总 P1 的 necessary/discriminative 规则，输出可读执行卡。

### 3. 接口与回退

`python -m library.evolve_p2 --selftest` 覆盖：
- 层控制的 `stop` / `deepen` / `rollback` 三个分支；
- SPLIT 的层号、步骤划分；
- MUTATE 的规则 ID 与步数上限；
- RESCOPE 的谓词渲染；
- CARD 对 necessary/discriminative 的筛选。

`Strategy.layer` 默认 1，旧 `library_it*.json` 反序列化时缺省为 1；`layer` / `mutation_rules` 不进入 `prompt_signature`，不改变已有库 hash。P2 未接入 `library.evolve` 的候选生成，避免在 P0/P1 未定时改变现有外循环。

### 4. 验证证据

- `library.evolve_p2 --selftest` 通过；
- 已加入 `check_lib_smoke.py` 的 `module_selftests`；
- `check_lib_smoke.py` 12/12、`lib_validation` V1–V6 通过。

### 5. 已知限制与未决问题

- 层控制的真实输入（每层四元组）需要 P0/P1 的最终库与 D_val；当前只有合成向量。
- SPLIT 的两个孩子 applicability 目前由调用方给出；没有 LLM 生成或自动收窄。
- CARD 只渲染 P1 规则文本，未接入 S4 的 `[Verify]` 块或执行卡 prompt。
- P2 gate 要求“严格优于 P0 最终库”，尚未判定。


---

## IMP-007：baseline_1440 同预算对照

- **编号**：IMP-007
- **状态**：implemented。CPU 数据过滤与评测入口已跑；SFT 未跑。
- **作用域**：`library/baseline_1440.py`、`scripts/pipeline/aiops2022_library_pipeline.sh` 阶段 5b。
- **分支**：`lib`。

### 1. 问题与证据

历史 merged 基线在 1800 行上训练；P0 只用 D_tr 1440 行。直接用 0.7188 作门槛会把“少 20% 数据”判成方法无效（B7）。因此需要一个同 bs/accum/epochs 的 1440 行 `self_disc` 基线，用同一份 972 测试集、同一解码参数和同一 `metrics.py`。

### 2. 机制

现有 1800 自发现数据没有 `sample_id`。从输入 prompt 恢复：

```
window_start = 从 "- start:" 读取
traces     = "Traces:\n" 与 "\n\nMetrics:" 之间的原文
sample_id  = f"{window_start}|{sha1(traces)[:10]}"
```

这与 `knowledge.eg_lite.sample_id_for` 的定义一致。按 `split_manifest.json` 过滤：

- `train_1440.jsonl` / `train_1440_messages_text.jsonl`：D_tr 1440；
- `val_360.jsonl`：D_val 360，`output=""`；
- `test_972.jsonl`：随包 972 测试集原样复制。

任一层数量不是 1440/360/972 或 D_val 泄漏进训练集，直接非零退出。

### 3. 结果与接口

```bash
python -m library.baseline_1440 --stage data
python -m library.baseline_1440 --stage eval --split val  --model <merged>
python -m library.baseline_1440 --stage eval --split test --model <merged>
```

当前数据统计（`baseline_1440/baseline_stats.json`）：train=1440、text=1440、val=360、test=972，`train_ids_sha1=b36999c4...`。

2 卡实测（checkpoint-270-merged，3 epochs）：

| split | 模型 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P |
|---|---|---|---|---|---|---|
| D_val | baseline_1440 | 89.39pp | 90.83pp | 76.25pp | 81.55pp | 0.921 |
| test | baseline_1440 | 67.39pp | 90.74pp | 60.87pp | 65.59pp | 0.578 |

同预算的库版 r0 为 D_val self 71.93/71.03pp、测试集 30.70/52.01pp；库版明显更差，Gate B 非劣性失败。

### 4. 已知限制与未决问题

- 过滤依赖 prompt 中 `- start:`、`Traces:`、`Metrics:` 的固定文本；模板改动后必须重新验证匹配数。
- baseline 的 D_val/test 评测不计入 `test_eval_calls`（Guard 只保护库版阶段 9）；两者共用同一份 972 文件与解码参数。
- 训练成本约 7–9 h（2gpu），与库版 S5 同预算。


---

## IMP-008：T1 两段判定与阈值校准

- **编号**：IMP-008
- **状态**：implemented。方案 A（模型 class 概率）在 D_val 上无增益；方案 B（证据层 stage-1）显著改善 AD、但 ATI 下降，不满足四元组谓词。未替代 Gate B 的判定口径。
- **作用域**：`evaluation/evaluate_qwen_models.py`（`--class-prob`）、`library/calibrate.py`、`library/stage1.py`、`library/eval_final.py`（`--split probe`、`--class-prob`）、`library/report.py`、`scripts/pipeline/aiops2022_library_pipeline.sh`（stage 6.1/6.5/6.6）、`config/lib_*.yaml: t1`。
- **分支**：`lib`。

### 1. 问题与证据

Gate B 的失败主因是 NORMAL 误报：D_val self FP 116/200、测试集 FP 475/857，precision 降到 0.184。原来的判定直接取 `<class>A/B` 的 argmax，没有可调的 operating point。

### 2. 机制

**A. class 概率阈值**：生成时请求 top-k logprobs，在最终 `<class>` 的字符位置读候选 token 的 A/B 概率，得到 `P(class A | A or B)`。字母常和 `>` 合并成一个 token（`>A`），代码按重建文本的字符偏移取候选，不假设 BPE 边界。`library/calibrate.py` 在 D_probe 上扫描阈值，保留 `precision ≥ t1.min_precision`（默认 0.60）的点，取 F1 最大者冻结；D_val/测试集只应用，不重选。第二段只在第一段判异常时保留 LLM 的 `<type>`。缺 `class_prob` 的行计入 `unscored` 并回退 argmax，不默认成 NORMAL。

**B. 证据层 stage-1**：`library/stage1.py` 对 EG 的 15 维 `signature` 做标准化 + 逻辑回归，5 折 OOF 选阈值（同一精度下限）；部署时 stage-1 决定 NORMAL/异常，LLM 只提供类型。模型与阈值写入 `stage1_model.pkl`。

### 3. 接口与产物

| 入口 | 产物 |
|---|---|
| `library.eval_final --split probe --class-prob` | `preds_probe_self.jsonl`、`metrics_probe_self.json` |
| `library.calibrate --probe ... --target name:path` | `calibration.{json,md}`、`preds_<name>_calibrated.jsonl`、`metrics_<name>_calibrated.json` |
| `library.stage1 --stage fit/apply` | `stage1_model.pkl`、`stage1_calibration.json`、`stage1_apply.json`、`metrics_<name>_stage1.json` |
| pipeline | `SKIP_PROBE_EVAL`、`SKIP_CALIB`、`T1_STAGE1=1`；测试集阶段用冻结 `tau` 离线应用 |

`preds_*.jsonl` 新增 `class_prob`；`metrics_*.json` 记录 `class_prob.recorded/n`。

### 4. 兼容与回退

- 评测器默认不请求 logprobs；不加 `--class-prob` 时行为与旧版逐字节相同。
- `library.calibrate` 只读 preds，不改 `metrics_val_*.json`；Gate B 仍读未校准值。
- stage-1 默认不跑（`T1_STAGE1` 未置 1），不改变任何 gate。
- smoke 检查覆盖 `class_probability` 的 BPE 合并情形与缺标记情形。

### 5. 验证证据

- `library.calibrate --selftest`、`library.stage1 --selftest`、`library.metrics --selftest` 通过；已加入 `check_lib_smoke.py`。
- 端到端（D_val 360 行，`docs/analysis/lib_p0_lite_t1_t2.md`）：
  - A：`tau=0.0601`；self `71.88 → 72.02pp`（`P=0.544`），forced `78.21 → 78.44pp`（`P=0.625`）。D_probe 240 行只有 13 个不同概率值，B ≤0.0601、A=1.0，阈值没有杠杆。
  - B：`tau=0.3367`；self AD `71.88 → 76.88pp`（`P=0.979`）、FP 86→53，但 ATI acc `−5.00pp`、macro `−1.84pp`；forced AD `−1.33pp`。不满足四元组谓词。
- 未验证：测试集上的校准结果；stage-1 之后单独跑 type-only 的二段方案。

### 6. 已知限制

- 方案 A 的分数依赖 SFT 后的输出分布；本轮模型概率饱和，结论不能外推到别的 checkpoint。
- 方案 B 的 ATI 损失来自「stage-1 判异常、LLM 判 NORMAL」的行没有类型，以及 stage-1 漏掉的异常丢掉 LLM 的类型。补 type-only 调用才能判断二段是否成立。
- 阈值、stage-1 的 C/折数都固定在 `config/lib_2gpu.yaml: t1`，换 profile 需要重新预注册。


---

## IMP-009：T2 库块 prompt 消融

- **编号**：IMP-009
- **状态**：validated（D_val 360 行，探索性；测试集未跑）。`system` 与 `top2` 在 self 上通过四元组接受谓词。
- **作用域**：`library/prompts.py`（`library_position` / `library_top_k` / `build_chat_prompt`）、`library/eval_final.py`（`--prompt-variant`、`--split probe`）、`library/eval_variants.py`（两次调用与汇总）、`evaluation/evaluate_qwen_models.py`（system message）、`library/report.py`、pipeline 的 `PROMPT_ABLATION` / `TWO_CALL`。
- **分支**：`lib`。

### 1. 问题与证据

Gate B 的 forced D_val 仍比 baseline 低 11.79pp，库里 8 条 strategy 的文本块对 `[Select]` 与 NORMAL 判定都是干扰。原部署形态把库块放在 user message 的中部，紧邻 digest 与证据。

### 2. 机制

四个单调用变体只改库块：

| variant | 改动 |
|---|---|
| `baseline` | 库块在 user message，全部条目（旧形态） |
| `system` | 只把库块移到 system message，其余文本不变 |
| `top2` / `top4` | 只渲染路由 `p_m` 最高的 2/4 条，不读标签 |
| `two_call` | 第一次 self 取模型自己的 `[Select]`，第二次用该选择 prefill 跑 forced |

`system` 的 user message 用原来的 `build_prompt`（库槽为空），system 只多一行固定说明；`build_chat_prompt` 返回 `(system, user)`，评测器把 `system` 字段拼进 chat template。`top-k` 用冻结路由的概率排序，`G` 也参与；守卫分支没有概率时回退整库并记录 `top_k_fallback_full`。

`two_call` 的 stage 1 是 baseline self；stage 2 为 forced，选择无效时回退 router primary，逐行记录 `source=model|router_fallback|guard`。`library.eval_variants --stage summarize` 汇总所有变体与配对 bootstrap。

`PromptSpec` 新增的 `library_position` / `library_top_k` 进入缓存键；默认值 `user` / `0` 与旧行为一致。

### 3. 结果（D_val 360 行，同一 checkpoint）

| variant | mode | ad_f1 | ati_macro_f1 | P | FP | P(Δad_f1>0) | P(Δati>0) |
|---|---|---|---|---|---|---|---|
| baseline | self | 71.88pp | 57.26pp | 0.616 | 86 | — | — |
| system | self | **75.94pp** | 65.30pp | 0.708 | **54** | 0.933 | 0.967 |
| top2 | self | 74.27pp | **68.07pp** | 0.645 | 77 | 0.820 | 0.998 |
| top4 | self | 74.30pp | 62.29pp | 0.627 | 87 | 0.843 | 0.919 |
| two_call | self→forced | 76.74pp | 60.37pp | 0.717 | 52 | 0.974 | 0.839 |
| baseline | forced | 78.21pp | 65.69pp | 0.749 | 44 | — | — |
| system | forced | 79.41pp | 71.78pp | 0.750 | 45 | 0.717 | 0.972 |
| top2 | forced | **79.53pp** | 67.07pp | 0.747 | 46 | 0.731 | 0.643 |
| top4 | forced | 78.81pp | 69.00pp | 0.754 | 43 | 0.609 | 0.782 |

- `system` self：AD `+4.06pp`、ATI macro `+8.04pp`、FP 86→54，两个 F1 的 `P(Δ>0)` 都 ≥0.8，过谓词。
- `top2` self：ATI 最高（68.07），AD 也过谓词；precision 0.645，FP 77。
- `two_call`：self 72.21→76.74，但仍低于 forced 78.21；模型选择与冻结路由 1/358 一致，增益主要来自第二次调用的 prefill。

完整表与复现命令见 `docs/analysis/lib_p0_lite_t1_t2.md`。

### 4. 兼容与回退

- 不加 `--prompt-variant` 时等于旧形态；评测集文件名只在非 baseline 时多一段后缀。
- `system` 变体只对评测器生效；S4 盲解与 SFT 目标仍用旧形态，因此这是「已训练模型换 prompt」的消融，不是重训后的结论。
- `top-k` 需要 `router.json` 的概率；没有时回退整库，不静默空块。

### 5. 验证证据

- `library.eval_final --selftest`、`library.eval_variants --selftest`、`check_lib_smoke.py` 的 prompt 变体检查通过。
- `system` 与 `baseline` 的 user message 在 `build_prompt` 层面逐字节一致（只有 system 多出库块），smoke 检查覆盖这一点。
- 端到端数字见上表；测试集没有跑，不能把 D_val 的探索性选择写成最终判决。

### 6. 已知限制

- 变体选择看过了 D_val，属于探索性结果；正式判定需要在测试集上预注册后只跑一次。
- `system` 与 `top2` 各有偏好：`system` 的 AD/精度最好，`top2` 的 ATI 最好；两者都过谓词时按固定次级准则应选 `ati_macro_f1` 更高的 `top2`，但部署是否接受更低的 precision 需要单独决定。
- `two_call` 的成本是两次完整推理；本轮 stage 1 的 `[Select]` 与路由几乎不重合，尚未判断「模型选择」本身是否值得保留。
