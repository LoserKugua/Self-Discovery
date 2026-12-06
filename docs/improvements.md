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
| IMP-001 | 多簇贝叶斯选择 + 配额 + MMR | approved | Step 4 → Step 5 的 CoT 代表路径选择 |

---

## IMP-001：多簇贝叶斯选择 + 配额 + MMR

- **状态**：approved（实现与验证结果回填到 §6）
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
| `models/build_ad_llm_self_discovery_dataset.py` | `ClusterSelectionConfig`、`ClusterStat`、后验/过滤/配额/MMR、`select_cluster_paths`、prompt 分支、schema、CLI |
| `helper/prompt.py` | `COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC` |
| `scripts/checks/check_cluster_selection.py` | 纯 CPU 单元测试 |
| `docs/method.md` | Step 4/5 与常量表更新 |

### 6. 验证证据

> 实现后回填。必须区分：单元测试 / 离线选择 / 端到端 pattern mining / 端到端训练评测。

- 单元测试：后验、过滤、配额总和、MMR 去重、确定性、legacy 逐字一致。
- 离线选择：在无信号 `.tmp` 上跑 `analyze_discovery_rationales(mode="multi")`，
  预期 K=2、保留 2 簇、配额 13/7、selected score ≥0.5、pairwise cosine 低于旧 Top-10。
- 端到端：Step 5 单次 pattern mining 可解析；完整数据重建/训练仅在单独实验中进行。

### 7. 已知限制与未决问题

- **K=2 限制**：当前 silhouette 强烈选 K=2，过滤逻辑发挥空间有限；若要让多簇方法充分生效，
  需要另做固定 K（如 8/12）的对照实验（`--cluster-k` 仅诊断）。
- **候选级先验**：全局先验按 dedup 后的候选计数，不按样本加权；保留候选多的样本权重更高。
  与旧 mean 口径一致，暂不改。
- **LCB 的解释**：Bayesian credible bound，不是跨数据集频率保证。
- **MMR 相关性**：`0.7*score + 0.3*centrality` 是设计选择；若过度偏好中心路径，可把
  `mmr_relevance_score_weight` 调到 0.8–1.0。
- **pattern prompt 敏感性**：多簇摘要会改变 Step 5 的输入分布；需对比 mined pattern，
  不能仅凭选中路径判断。

### 8. 修订记录

- （待实现后追加）
