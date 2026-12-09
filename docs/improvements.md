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

对照：**记录基线** = `analysis/aiops2022_4class/merged/`（旧单簇选择、旧 pipeline、2026-12-04；
F1 0.7188 / type acc 0.6348）。配对统计在同样 972 个样本上做，但 baseline 是**另一次训练运行**，
因此 Δ 里混入了 run-level 方差；不是同一 pipeline 的 legacy 对照臂（见 §7）。

| run | P | R | F1 | ΔF1 vs baseline [95% CI] | McNemar p | type acc | Δacc [95% CI] | McNemar p |
|---|---:|---:|---:|---|---:|---:|---|---:|
| baseline（记录值） | 0.6525 | 0.8000 | **0.7188** | — | — | 73/115 = 0.6348 | — | — |
| IMP-001 run1 | 0.6051 | 0.8261 | 0.6985 | **−0.0202** [−0.0603, +0.0214] | 0.184 | 79/115 = **0.6870** | +0.0522 [−0.0174, +0.1217] | 0.238 |
| IMP-001 run2 | 0.6118 | 0.8087 | 0.6966 | **−0.0221** [−0.0609, +0.0144] | 0.243 | 78/115 = **0.6783** | +0.0435 [−0.0174, +0.1130] | 0.302 |

每类型 F1 有两种口径，不能混看：

- **positive-only**：`result.json` 的 `anomaly_type_f1`，只在 115 个阳性上算，负样本 FP 不扣分
  （`utils/metrics.py::compute_per_label_f1`）。这是默认报告口径。
- **end-to-end**：把负样本 FP 也算进类型 precision（`docs/analysis/aiops2022_4class_deep_analysis.md` §4.2）。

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

`eg.digest_version` 选择渲染器，默认 `digest-lite-1`（旧行为逐字保留），`digest-lite-2` 的行槽位固定为：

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
- digest 与库的交互未测：所有候选都只在 group E（无库）上做了隔离实验。库已经因为 H3 不通过被降级，因此这是有意的取舍。
- `digest-lite-2b` 的默认值切换后，`ablation.json` 仍是 v1 下的产物；重新判定 Gate A 必须重跑消融（预计 H3 只会更差，因为 E 组变强）。

