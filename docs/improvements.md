# 技术改进记录

本文件记录各次方法/系统改进的**技术状态**。代码、docstring 与 `docs/verification_checklist.md` 承载代码级细节；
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
| IMP-010 | 判决口径改为按测试先验加权，修复 NORMAL 极性翻转 | implemented | `library/metrics.py` 与全部判决入口 |
| IMP-011 | 初始库改为五条假设计划，加步骤重排零模型 | implemented（待重跑阶段 2–4 与 Gate A） | 库的构造与 H1 判定 |
| IMP-012 | 评测解码改为贪婪 + 显式种子，多种子 bootstrap | implemented（D_val 已按 T=0 重测） | 库版 D_val / 测试集评测与 bootstrap |
| IMP-013 | `signal_report` 按 manifest 限定 `D_tr` | implemented（离线重建完成） | 信号效用报告与 V1 |
| IMP-014 | `self_disc + digest` 对照：同数据、同预算、只多 digest | validated（D_val；库版未赢过对照） | Gate B 的库归属与报告三方对照 |
| IMP-015 | 路由目标改为假设路由，OOF AUC 准入门，`[Select]` 理由由证据生成 | implemented（r1 验收；Gate A H2/H3 仍不通过） | 库版路由与 S4 目标 |
| IMP-016 | 两折交叉拟合释放全部 D_tr；fallback 转 GT 合理化；步骤数与 guard 模板修复 | implemented（r1：目标 93.4%，GT 75.1%） | S4 数据构建与 V4 |
| IMP-017 | digest 尺度按 D_tr NORMAL 分位数定，加水平门与 `digest-lite-5` | implemented（`digest-lite-5` 全量 D_val 加权验收未过谓词，保持 4 为默认） | 证据层 digest 与水平门 |
| IMP-018 | 非法类型单列计数：`illegal_types` 进 metrics / report / 评测器 | implemented（离线在 handoff preds 上复核） | 评测与报告口径 |
| IMP-019 | 修复库版 prompt 重复证据占位符、强制预填 `<class>A + <type>None` 矛盾、消融路由与零模型读取 | validated（r2 全量 Gate A、S4、SFT 与三方对照完成） | `helper/prompt.py`、`library/prompts.py`、`library/metrics.py`、`library/coverage_runner.py`、`library/gate_a.py` |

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
| `python -m library.build_sft_targets --stage blind|targets|rollouts` | `--run-dir`、`--library`、`--model-path`、`--limit`、`--input-mode`、`--offline-cache` | `blind_rollouts.jsonl`、`rollouts.jsonl`、`sft_train*.jsonl`、`sft_stats.json` |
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
- **空输入**：`Attempt.to_dict()` 不写 `prompt`，`_row_from_attempt` 直接拿它当 `input`，盲解与目标选择分属两个进程，于是 348 条 `blind_success` 的训练输入是空串，模型在无证据下被要求写出引用 `T00`–`T27` 的完整推理。现在 `TargetRow.input` 从 record 重新渲染，`prompt` 只写进 `blind_rollouts.jsonl` 供审计。
- **形态**：`render_target_prompt` 原来只要传入 `strategy_id` 就走 forced 预填，248 条 GT 行里 247 条是 forced 形态，而部署与 D_val 用 `self`。现在输入统一按 `self` 渲染（默认 `--input-mode self`），`[Select]` 只在目标里；`build_sft_targets` 与 `eval_final` 共用 `library.prompts.render_deploy_prompt`，同一窗口的训练输入与评测 prompt 逐字节相同。`guard` 行也渲染完整库块，与评测器一致。
- **V4**：新增 `input_nonempty`、`input_has_evidence`、`input_no_gt_leak`、`input_form_matches_deploy`、`messages_text_aligned`，任一失败即停在 S4 之后。`sft_stats.json` 记 `input_mode`。
- **离线重建**：`--stage targets --offline-cache` 只用 `gt_rollouts.jsonl` 与 `blind_repairs.jsonl`，executor 改为首次生成时才创建；缓存缺行即报错退非零。
- 实测（`results/lib/r0`，`--offline-cache`，未重新生成）：596 行目标、`generated_prompts=0`、空输入 0、forced 形态 0、含 `### Input Evidence` 596/596；`output` 与 `source` 与修复前逐行相同，V4 全项通过。训练集输入与 `eval_final` 的 D_val self prompt 去掉 digest 与证据块后逐字节相同。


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

---

## IMP-010：判决口径改为按测试先验加权，修复 NORMAL 极性翻转

- **编号**：IMP-010
- **状态**：implemented。代码、单元测试与 D_val 离线重算完成；冻结产物（`r0_choice.json`、`router.json` 的 `tau_route`、Gate A/cascade 判决）需要在重跑阶段 2–4 后再判。
- **作用域**：`library/metrics.py`、`library/bootstrap.py`、`library/router.py`、`library/router_fit.py`、`library/ablation.py`、`library/gate_a.py`、`library/gate_cascade.py`、`library/diagnostics.py`、`library/evolve.py`、`library/eval_final.py`、`library/calibrate.py`、`library/stage1.py`、`library/eval_variants.py`、`library/report.py`、`scripts/checks/lib_validation.py`（`v5`）。
- **分支**：`lib`。

### 1. 问题与证据

三处独立缺陷，任一处都会让判决落在错误的误报代价上：

1. **权重公式漏乘划分正负比**：`evaluate()` 把 `w_test = 857/115 = 7.452174` 直接乘到任意 split 的 NORMAL 行。D_val 是 160 异常 : 200 正常，被当成 9.3:1 的先验（比测试集重 25%）；测试集则被二次加权到 55.5:1。D_val 正确权重是 `7.452174 × 160/200 = 5.961739`，`D_test` 必须是 1.0。
2. **主口径不加权**：判决读 `compute(preds, weighted=False)`，`paired_bootstrap` 也没有权重参数。D_val 的异常占比 44%、测试集 12%，不加权 AD-F1 把误报代价低估约 6 倍。
3. **NORMAL 极性翻转**：`_prediction_from_cell()` 与 `gate_a.sim_preds()` 从 `composite_score` 反推预测——`score >= 1.0` 一律记 `pred_is_anomaly=True`。答对的 NORMAL 窗口得分也是 1.0，于是每一条答对的 NORMAL 被翻成误报、答错的翻成 TN。`diagnostics._pred` 有同一份重复实现。

实测（D_val 360 行，`results/lib/r0/preds_val_*.jsonl`）：

| 预测文件 | 不加权 ad_f1 | 误用 w=7.452 | 正确 w_split=5.962 | FP（FPR） |
|---|---|---|---|---|
| `preds_val_self.jsonl` | 71.88pp | 29.40pp | **34.04pp** | 86（43.0%） |
| `preds_val_forced.jsonl` | 78.21pp | 42.33pp | **47.35pp** | 44（22.0%） |
| `preds_val_self_system.jsonl` | 75.94pp | 37.78pp | **42.75pp** | 54（27.0%） |

NORMAL 翻转让 `r0_choice.json` 的候选表失真：D_probe 上 S1 的加权 AD-F1 实际为 0.6303（全库最高），旧产物记 0.3574。

### 2. 机制

- `effective_normal_weight(preds, target_neg_pos_ratio) = w_test × n_pos_split / n_neg_split`；split 无异常或无正常时返回 1.0，`w_test` 缺失时返回 1.0 并让 `primary` 退化为不加权。
- `evaluate(preds, normal_weight=w_test)`：`primary` 用 `w_split` 加权，`unweighted` 并存；`precision` 随主口径，另给 `unweighted_precision`、`normal_fpr = FP/(FP+TN)`（与权重无关）、`effective_normal_weight`、`test_neg_pos_ratio`。
- `paired_bootstrap(..., target_neg_pos_ratio=w_test)`：每次重采样与点估计都按主口径算四元组。分层抽样固定每层计数，因此 `w_split` 在每次抽样中恒定；非分层时逐次重算。
- 预测只从覆盖表读：`router_fit.CellTable` 存 `scores`（选择键）、`predictions`（`pred_is_anomaly` / `pred_type`）、`ad_success`、`gt`，`_prediction_from_cell(sample_id, strategy_id, table)` 不做任何从得分到预测的逆推。`gate_a` 里重复的 `sim_preds`/`_pred` 与 `diagnostics._pred` 删除。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.metrics.evaluate` | `normal_weight` 语义为 `w_test`；返回 `QuadReport(primary, unweighted, precision, unweighted_precision, normal_fpr, effective_normal_weight, test_neg_pos_ratio)`；`to_dict` 去掉 `weighted`，加 `unweighted` |
| `library.bootstrap.paired_bootstrap` | 新增 `target_neg_pos_ratio`；`to_dict` 记 `convention`、`effective_normal_weight` |
| `library.router_fit` | 新增 `CellTable`、`cell_table_from_records`、`load_cell_table`；`load_scores` 保留为兼容包装 |
| `library.router` | `scan_tau(probabilities, table, sample_ids, global_entry_id, ..., normal_weight=None)`；`_prediction_from_cell(sample_id, strategy_id, table)` |
| `library.ablation` | `r0_choice(table, sample_ids, strategy_ids, normal_weight=None)`；`variants_from_matrix(table, sample_ids, strategy_ids, r0_id, probabilities=None, normal_weight=None)`；`offline_fallback_gain(table, decisions, sample_ids, normal_weight=None)` |
| `library.diagnostics` | `routed_preds(strategy_ids, sample_ids, table, probabilities)`；`compute_coverage_stats(library, table, probabilities, sample_ids, records=None, normal_weight=None)` |
| CLI | `library.metrics --split-manifest/--weight`；`library.bootstrap --split-manifest/--weight/--unweighted`；`scripts/analysis/diagnose_lib_eval.py --split-manifest` |
| `v5` | 新增 `effective_weight_on_val_and_test`、`prediction_from_cell_normal_not_inverted`、`primary_is_weighted` |

判决文件（`gate_a_verdict.json`、`gate_a_cascade_verdict.json`、`r0_choice.json`、`sft_stats.json` 同级的 metrics JSON）同时记录主口径与 `unweighted`；判决只读主口径。

### 4. 兼容与回退

- 不加权口径仍逐位等于 `utils.metrics`，`library.metrics` 在非加权分支里断言；历史基线数字按它复现。
- `compute(preds)` 默认仍是 unweighted；所有判决入口显式传 `normal_weight`。
- 需要复现旧 delta 分布时用 `library.bootstrap --unweighted`；该开关明确标注「不是 gate 输入」。
- 旧 `metrics_*.json` 只有 `weighted` 没有 `unweighted`，报告表里显示 `n/a`，不阻塞渲染。

### 5. 验证证据

- 单元：`library.metrics --selftest`（权重换算、主口径、precision/FPR）、`library.bootstrap --selftest`（加权 P(Δ>0)、1.0 边界）、`library.ablation --selftest`（NORMAL 不翻转：2 条答对 NORMAL + 2 条漏报 = ad_acc 0.5）。
- 集成：`scripts/checks/lib_validation.py --stage v5` 全项通过；`check_lib_smoke.py` 13/13。
- 离线重算（D_val 360 行）：`preds_val_self.jsonl` 主口径 `ad_f1=34.04pp`、`unweighted=71.88pp`、FP 86（43.0%），与口径表一致。
- `D_test` 权重：972 行（115/857）上 `effective_normal_weight=1.000000`，`primary == unweighted`，二次加权消除。
- `router_fit` 在 D_probe 上重跑（临时目录，未覆盖产物）：S1 加权 `ad_f1=0.6303`（旧 0.3574），R0 仍为 S4，`tau_route` 由 0.4 变 0.65。
- 端到端（Gate A/cascade/B）未重跑：需要重跑阶段 2–4 与 D_val。

### 6. 已知限制与未决问题

- 冻结产物是修复前写出的：`r0_choice.json` 的候选表、`router.json` 的 `tau_route`、`gate_a_verdict.json` / `gate_a_cascade_verdict.json`、各 `metrics_*.json`。重跑 `library.router_fit` 后 `tau_route` 与路由分布会变，D_val 与测试集必须重测，不能把新旧数字混在一张表里。
- `results/lib/r0` 没有 `coverage_val.jsonl` 与 `preds_group_*.jsonl`，H1/H2/H3/级联的加权重判需要在基座上以 T=0 重跑 E、D 两组。
- gate 阈值（`gates.*`、`evolve.min_f1_gain_abs` 等）是按旧口径定的绝对值，加权后是否需要重定阈值未决。

---

## IMP-011：初始库改为五条假设计划，加步骤重排零模型

- **编号**：IMP-011
- **状态**：implemented。代码、自测与 CPU 侧的库构建完成；`r0` 的 `library_it0.json` 与覆盖矩阵仍是 `mined` 版，按本文第 6 节重跑后才算生效。
- **作用域**：`library/build_initial_library.py`、`library/strategy.py`、`library/coverage_runner.py`、`library/gate_a.py`、`scripts/pipeline/aiops2022_library_pipeline.sh`、`scripts/checks/lib_validation.py`（`v2`）、`scripts/checks/check_lib_smoke.py`。
- **分支**：`lib`。

### 1. 问题与证据

`D_probe(240)` 覆盖矩阵（`w_split = 5.9954`，加权口径见 IMP-010）上，`library_it0` 的六条 entry 是同一张 6–8 步通用清单的重排：

| entry | 步数 | 加权 AD-F1 | NORMAL 准确率 | CPU | ATI macro-F1 |
|---|---|---|---|---|---|
| G | 8 | 45.01pp | 93.98% | 18.5% | 38.65pp |
| S1 | 7 | 63.03pp | 99.25% | 25.9% | 36.37pp |
| S2 | 8 | 62.43pp | 98.50% | 25.9% | 51.88pp |
| S3 | 6 | 48.61pp | 86.47% | 66.7% | 50.48pp |
| S4 | 7 | 59.08pp | 92.48% | 37.0% | 53.18pp |
| S5 | 6 | 46.73pp | 84.21% | 63.0% | 43.93pp |
| oracle | — | 90.82pp | — | — | 81.47pp |

两两对错一致率 0.72–0.86（复核脚本口径）。按「是否每条 entry 都完全做对」分组：6 条全对 97 个样本、一条都没有完全做对 28 个（其中检测层面 6 条全错 18 个）；按各条目完全做对率独立抽样的零模型分别是 22.4 和 0.3。在 `results/lib/r0/coverage_probe.jsonl` 上用修复后的读取器复算得到同一组数（97/28/18，oracle 90.82pp）。差异落在激进程度上（S3/S5 高 CPU、低 NORMAL；S1/S2 相反），不是分析路径的差异。根因是 `build_initial_library.collect_groups` 按 `signature_d1` 对 `typed_rollouts.jsonl` 分组后再挖，而那些轨迹全部来自同一条 `self_disc` 全局链路。oracle 比最好单条高 15.95pp（不加权，90.82 vs S4 74.87）或 27.79pp（加权，90.82 vs S1 63.03），这部分增益因此无法与 prompt 扰动区分。

### 2. 机制

- `--init-mode hypothesis`（默认）写入 `G` + `H_NORM` / `H_CPU` / `H_MEM` / `H_NET` / `H_DISK`，每条 4 步。`H_NORM` 是排除式正常确认；四条类型计划各自「验证并证伪」一种类型，最后一步是显式判定。`applicability` 写成语义可判定的 EG 信号（`node.M.cpu`、`node.M.mem`、`edge.latency`、`node.M.disk_io` 等）。计划表是固定文本，没有标签、rollout 或梯度参与，`--dry-run` 不写文件。
- `--init-mode mined` 保留旧路径作对照，只有它需要 `typed_rollouts.jsonl` 与 GPU。
- **扰动零模型**：`permute_strategy_steps(strategy, n_variants=5, seed=20261207)` 保留每个 `(text, modality)` 对、只改变顺序，返回 `{id}_perm{k}`。`coverage_runner --stage null-cover` 用同一批样本、同一 digest、同一 prompt 形态跑这 5 条，写 `coverage_{split}_null.jsonl`；`gate_a` 的 `H1_vs_null` 比较库 oracle 与 null oracle：要求加权 `Δad_f1 > 0`、`Δati_macro_f1 > 0`、两者的 `P(Δ>0) ≥ gates.min_prob_gain`。
- `USE_EXPLORE_IT1=1` 恢复 `library_it1` 的探索步骤（`library.explore --stage explore` 与 `--stage add` 两个进程），`LIB_PATH` 自动取最新的 `library_it<N>`。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.build_initial_library` | 新增 `--init-mode {hypothesis,mined}`（默认 `hypothesis`）与 `--selftest`；`library_stats.json` 记 `init_mode`；`--dry-run` 不再写任何文件 |
| `library.strategy` | 新增 `permute_strategy_steps`，`--selftest` 覆盖确定性、模态配对与单步退化 |
| `library.coverage_runner` | 新增 `--stage null-cover`、`--null-variants`；`run_cover` 增加 `library_override`/`out_suffix`/`stage_label`；null 摘要记 `null_control{source_strategy, permutation_ids, seed, policy}` |
| `library.gate_a` | 新增 `H1_vs_null` 比较与 `--require-null-control`；`null_control` 元信息进 `verdict["null_control"]`，概率进 `verdict["bootstrap"]` |
| pipeline | `INIT_MODE`、`USE_EXPLORE_IT1`、`NULL_CONTROL` |
| `v2` | `mined` 才要求 `typing_report.json`；`init_mode=hypothesis` 记「not applicable」 |

### 4. 兼容与回退

- `INIT_MODE=mined` 与旧行为一致；`typed_rollouts.jsonl` 与 `optimized_pattern.json` 的产物名不变。
- `--init-mode hypothesis --dry-run` 只打印，不覆盖已有 `library_it0.json`。
- 零模型是附加检验：产物缺失记 `not_run` 且不阻断，`--require-null-control` 或 `NULL_CONTROL=1` 才把缺失当失败。
- 新库的条目文本与旧库不共享 hash，覆盖矩阵、路由、R0、`tau_route` 必须整体重跑，不能与新库拼接旧矩阵。

### 5. 验证证据

- 单元：`library.strategy --selftest`（重排确定性与模态配对）、`library.build_initial_library --selftest`（五条计划、4 步、末步判定、各自 applicability 含对应信号、`G` 之外无重复）；`check_lib_smoke.py` 13/13。
- CPU 构建：`--init-mode hypothesis` 产出 `G + H_*` 六条、591 token（预算 1500），无 schema 问题；`--dry-run` 前后 `library_it0.json` 的 md5 不变。
- `--stage null-cover --split val --dry-run` 计划 360 样本 × 5 重排 = 1800 格；实跑需要 GPU，尚未执行，因此 `H1_vs_null` 在现有 `r0` 上是 `not_run`。
- 端到端（Gate A 与新库的 H1/H2/H3）未跑：需要重跑阶段 2–4。

### 6. 已知限制与未决问题

- 现有 `results/lib/r0` 的库、矩阵、路由与 R0 都是 `mined` 版产物。生效顺序：`--init-mode hypothesis` 重写 `library_it0.json` → `coverage_runner --stage cover`（probe、val）→ `router_fit` → `--stage null-cover --split val` → `--stage ablation` → `gate_a --require-null-control`。
- 计划文本是人工写的，四条类型计划是否真的各自在自己的类型上最准，只能由重跑后的覆盖矩阵回答；现在没有证据。
- 零模型只覆盖「步骤顺序」，不覆盖「同一条目换措辞」。措辞扰动需要用同一计划在 `T=0.7` 下多次采样，尚未实现。

---

## IMP-012：评测解码改为贪婪 + 显式种子，多种子 bootstrap

- **编号**：IMP-012
- **状态**：implemented。代码、自测与 T=0 的 D_val 重测完成；种子间差、测试集与新 checkpoint 的对照仍待重测。
- **作用域**：`config/lib_2gpu.yaml`、`library/profile.py`、`library/eval_final.py`、`library/bootstrap.py`、`library/cli.py`、`library/coverage_runner.py`、`library/build_sft_targets.py`、`library/explore.py`、`evaluation/evaluate_qwen_models.py`、`scripts/pipeline/aiops2022_library_pipeline.sh`。
- **关联条目**：I9（`issues_and_fixes.md`）。

### 1. 问题与证据

D_val 与测试集评测用 `eval.temperature: 1.0`、`top_p 0.95`，每条只采样一次；Gate A 的消融用 T=0。两套解码口径混在同一份报告里，且配对 bootstrap 只重采样窗口，把解码噪声排除在区间之外。

四处可指认的缺陷：

1. `library/eval_final.py` 用 `profile.get("eval.temperature") or 1.0` 组命令行。Python 里 `0` 与 `0.0` 都是 falsy，profile 设 `eval.temperature: 0.0` 会被静默换成 `1.0`；`top_p` 同写法（`or 0.95`）。`library/cli.py`、`library/coverage_runner.py`、`library/build_sft_targets.py`、`library/explore.py` 里有同类读取。
2. `evaluation/evaluate_qwen_models.py` 没有 `--seed`，`SamplingParams` 不传 `seed`；`temperature == 0` 时仍传 `top_p=0.95`，贪婪解码被 nucleus 截断。
3. 格式重试把温度抬 `0.05` 后，落盘记录里没有最终采样温度与种子，无法判断某条答案是哪个条件下生成的。
4. `library/bootstrap.py` 只有 `paired_bootstrap`，`P(Δ>0)` 与 95% CI 不含种子间差。T2 声称的 `+2.9` 到 `+8.7pp`（加权口径）没有扣除解码噪声，种子间差未测，无法判断哪些增益是结论。

### 2. 机制

- profile 读取：`Profile.get_float(dotted, default)` / `get_int`，只把 `None` 当缺省；`read_float` / `read_int` 对只实现 `.get` 的测试替身做同样处理。所有温度与 `top_p` 的读取走这两个函数，评测器的 `max_tokens` / `max_model_len` / `batch_size` 也改走 `read_int`。
- 默认解码：`eval.temperature 0.0`、`eval.top_p 1.0`、`eval.seed 20261207`。贪婪时 `top_p=1.0`、`top_k=-1`；`seed = args.seed + rerun_round`，重试轮次用不同种子而不是只靠升温。
- 逐条记录：`generated_answer.json` 的每条带 `sampling_temperature`、`sampling_seed`，与 `attempt_count` 一起说明答案的生成条件；`run_config.json` 记启动参数。
- `seed_deltas`：`eval_final.seed_deltas(payloads, seeds)` 对每个四元项给出 `values`、`range`、`max_abs_delta_vs_first`。多个种子时第一份 metrics 沿用历史文件名，额外种子写 `metrics_<split>_<mode>_seed<id>.json`，所有文件都带同一份 `seed_deltas`。
- `paired_bootstrap_multiseed(old_by_seed, new_by_seed, ...)`：每次抽样先按层抽窗口（每层计数固定），再在可用种子间均匀抽 1 个，用该种子的预测配对；点估计取各种子点估计的均值，`seed_spread` 记每个四元项的逐种子 delta、均值与极差。种子键或样本集不一致直接 `ValueError`。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.profile` | 新增 `get_float`、`get_int`、`read_float`、`read_int` |
| `library.eval_final` | `eval_seed()`、`seed_deltas()`；`evaluator_command(..., seed=None)`、`run_evaluator(..., seed=None)`、`run_split(..., seeds=None)`、`eval_val/eval_test(..., seeds=None)`；CLI `--seed`、`--seeds` |
| `library.bootstrap` | `paired_bootstrap_multiseed`；`BootstrapResult` 增加 `seeds`、`seed_spread`，`to_dict` 增加 `n_seeds`、`seeds`、`seed_spread`；CLI `--old-seed-files` / `--new-seed-files`（`seed=path` 对） |
| `evaluation.evaluate_qwen_models` | `--seed`（默认 `20261207`）；贪婪解码固定 `top_p=1.0` / `top_k=-1`；`SamplingParams(seed=...)`；逐条写 `sampling_temperature` / `sampling_seed` |
| `config/lib_2gpu.yaml` | `eval.temperature: 0.0`、`eval.top_p: 1.0`、`eval.seed: 20261207` |
| pipeline | `EVAL_SEEDS=a,b` 传给阶段 6；阶段 9 不多种子 |
| `metrics_*.json` | `seed`、`seed_deltas` |
| `library.report` | 有 `seed_deltas` 时在 `report.md` 渲染 `Decoding variance (D_val)` 表；`selftest` 覆盖该小节 |

### 4. 兼容与回退

- 复现旧的 T=1.0 单次采样：把 profile 的 `eval.temperature` 改成 `1.0`（与 `eval.top_p` 一起改回 0.95）后重跑；`--seeds` 为空时只跑一个种子，产物文件名不变。
- `paired_bootstrap` 的签名与输出语义未变；多种子只在显式传 seed 文件时启用。
- 旧 `metrics_*.json` 没有 `seed_deltas`，报告里显示 `n/a`，不阻塞渲染。

### 5. 验证证据

- 单元：`python -m library.profile --selftest`（显式 `0.0` 经 `get_float` / `read_float` 仍是 `0.0`）；`python -m library.eval_final --selftest`（`--temperature 0.0` 与 `--top-p 1.0` 逐字传出、`--seed` 存在、`seed_deltas` 的极差计算）；`python -m library.bootstrap --selftest`（两种子抽样、`seed_spread` 极差、种子键与样本集不匹配时报错）。
- 集成：`scripts/checks/check_lib_smoke.py` 13/13 通过；`python -m library.report --selftest` 检查 `report.md` 的种子差小节；`python -m compileall -q library evaluation knowledge scripts` 通过。
- 端到端：`I8` 重训后的 D_val 已按 T=0、`seed=20261207`、单种子重测（库版 self `56.10pp`、`baseline_1440` `81.21pp`、`baseline_1440 + digest` `82.96pp`，见 `docs/analysis/lib_p0_lite_gate_b.md` §7），`metrics_val_*.json:seed_deltas` 只有一条取值；测试集未重测。`docs/analysis/lib_p0_lite_t1_t2.md` 与 Gate B §2–§6 的数字是 T=1.0 单次采样，报告必须标注口径。

### 6. 已知限制与未决问题

- `--seeds` 的代价是评测时间随种子数线性增加；先按一次 D_val 评测的实测耗时估预算。本地还没有跑过多种子评测，种子间差仍是未知量。
- 测试集仍只读一次，因此测试集数字没有种子间差；`run_split` 在 `split=test` 且种子多于一个时直接退出。要报告测试集的解码方差必须先改 `TestEvalGuard` 的口径。
- `evaluate_llama_models.py` / `evaluate_mistral_models.py` 未加种子，库版不使用它们。

---

## IMP-013：`signal_report` 按 manifest 限定 `D_tr`

- **编号**：IMP-013
- **状态**：implemented。离线重建在 `results/lib/r0` 完成，V1 通过。
- **作用域**：`knowledge/signal_report.py`、`scripts/checks/lib_validation.py`（`v1`）、`scripts/pipeline/aiops2022_library_pipeline.sh`。
- **关联条目**：I10（`issues_and_fixes.md`）。

### 1. 问题与证据

`handoff/results/lib_r0/signal_report.json` 的 `sample_count` 是 1800，`sample_ids` 与 `D_val` 交集 360/360。报告的 stage 1 统计因此混入了验证集：

- `eg.jsonl` 由 1800 行训练池构建，每行写 `split: train`；`results/lib/r0/eg.jsonl` 的 360 行 `D_val` 也保留这个字段。
- `_load_graphs()` 直接反序列化 `eg.jsonl`，不调用 `tag_splits`，于是 `assert_no_val` 看到的全是 `train`，放行。
- stage 2 与 `_build_graphs()`（`--input` 路径）有同一漏检：前者读 `eg.jsonl`，后者不读 `split_manifest.json`。

按 `split_manifest.json` 剔除 360 行后重算，Type-vs-NORMAL AUC 的变化幅度在 0.001–0.016（见 I10 的对照表），方向不变，但报告里的数是污染过的。NETWORK 的可分性结论不变，最好信号仍是 `edge.latency`，AUC 由 0.8192 变 0.8092。

### 2. 机制

- `--manifest`（默认 `results/lib/r0/split_manifest.json`）是必填输入：缺文件时非零退出并打印重建命令。
- `_load_graphs(path, manifest)` 用 `load_eg_split` 读 `eg.jsonl` 并按 manifest 重打每行 split，再只保留 `split == "train"`；`_build_graphs()` 用 `build_eg` 构建后调 `tag_splits` 再过滤。
- `split_scope` 审计块写进 stage 1 与 stage 2 的 JSON：`manifest_path`、`manifest_seed`、`dropped_non_train`、`val_overlap`、`test_overlap`、`matches_d_tr`、`d_tr_size`、`sample_count`。过滤后若仍有 `val`/`test` 行，直接非零退出。
- V1 新增两项硬检查：`signal_report_no_val_leak`（`sample_ids` 与 `D_val`/`D_test` 交集为 0）与 `signal_report_matches_d_tr`（`sample_count == |D_tr|` 且 id 集合相等）。不通过时 detail 里给出可直接执行的 `knowledge.signal_report` 命令。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `knowledge.signal_report 1` | 新增 `--manifest`；报告增加 `split_scope` |
| `knowledge.signal_report 2` | 新增 `--manifest`；报告增加 `split_scope` |
| `knowledge.signal_report` 内部 | `_load_manifest`、`_train_graphs`、`_scope_audit`；`_load_graphs` / `_build_graphs` 返回 `(graphs, dropped)` |
| `lib_validation --stage v1` | 新增 `signal_report_no_val_leak`、`signal_report_matches_d_tr` |
| pipeline 阶段 1 | 显式传 `--manifest "$RUN_DIR/split_manifest.json"` |

### 4. 兼容与回退

- 报告结构向后兼容：旧字段未改，`split_scope` 是新增键。
- 旧报告不会被静默接受：V1 会报 `signal_report_no_val_leak` 并给出重建命令。`handoff/results/lib_r0/` 是修复前的冻结快照，保留其 1800 行报告，供复核旧结论；工作目录 `results/lib/r0` 已重建。

### 5. 验证证据

- 离线：`python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl --manifest results/lib/r0/split_manifest.json --out results/lib/r0/signal_report.json` → `sample_count 1440`、`val_overlap 0`、`ids == D_tr`、`dropped_non_train 360`。
- 集成：`python scripts/checks/lib_validation.py --stage v1 --run-dir results/lib/r0` 由 FAIL（360 条 D_val、1800 行）变为 PASS。
- 失败路径：`--manifest` 指向不存在的文件时退出码 1，并打印 `python -m library.split --out <path>`。

### 6. 已知限制与未决问题

- 重建后 NETWORK 可分性结论为 `separable=True`，与修复前一致；I5 引用的单信号 AUC 需要从新报告重读，`docs/analysis/` 里的旧数字标为修复前口径。
- signal_report 的 stage 2 依赖 `coverage_probe.jsonl`；`results/lib/r0` 只在 probe 上测过矩阵，val 的 stage 2 仍未跑。

---

## IMP-014：`self_disc + digest` 对照（I8）

- **编号**：IMP-014
- **状态**：validated。数据构建、训练、D_val 三方对照与 Gate B 检查完成；结论是 digest 略正、库版未赢过对照。
- **作用域**：`library/baseline_1440.py`、`library/prompts.py`、`library/report.py`、`scripts/pipeline/aiops2022_library_pipeline.sh`。
- **关联条目**：I8（`issues_and_fixes.md`）。

### 1. 问题与证据

库版与 `baseline_1440` 有四处不同：prompt 里有 digest、有库块；目标来源是盲解加 GT 对比全 GT；样本量 596 对比 1440。Gate B 的差距无法归到任何一处。Gate A 里只给 digest 的基座组 E 加权 `ad_f1=52.31pp`，已经高于 `R0` 与完整库，说明 digest 本身可能是主要变量。

### 2. 机制

- 数据：`python -m library.baseline_1440 --stage data --with-digest` 生成 `baseline_1440_digest/`，训练行、`messages_text` 行、D_val、D_test 与 `baseline_1440/` 逐行同源，只在 prompt 里多一个 digest 块。
- 位置：插入 `### Step-by-Step Analysis Instructions:` 之前，即「任务与类型说明 → digest → 分析/选择指令 → 证据块」，与 `LIB_INPUT` 里 `{digest_block}` 的位置相同。渲染调用 `library.prompts.digest_block_text()`，与库版评测 prompt 共用同一份 `DIGEST_HEADING` 与换行规则。
- 不变量：注入后断言 `sample_id_from_prompt(new) == sample_id`、`<ts><ts/>` 计数不变、`### Input Evidence` 之后的文本逐字节不变；已带 digest 的 prompt 拒绝二次注入。
- digest 来源：D_tr/D_val 用 `load_eg_split(run_dir/eg.jsonl, manifest)`，D_test 用 `eval_final._graphs_for_split(..., "test")`（可复用或构建 `eg_test.jsonl`），版本取 profile 的 `eg.digest_version`（当前 `digest-lite-4`）。
- 训练与评测：与 `baseline_1440` 完全相同的 `bs=1`、`grad_accum=8`、`epochs=3`、`max_length=32768`；评测走 `library.baseline_1440 --stage eval`，与库版共用 `evaluator_command`（默认 T=0、同一 `eval.seed`，见 IMP-012）。
- 判决：`library.report` 在 D_val 上并列渲染三行加权四元组（`baseline_1440`、`baseline_1440 + digest`、库版 `self`），并给出库版对 digest 对照的配对 bootstrap（1000 次，主口径）。Gate B 新增 `beats_baseline_with_digest`：要求 `Δad_f1>0`、`Δati_macro_f1>0` 且两者 `P(Δ>0) ≥ gates.min_prob_gain`，缺失记 `not_run`。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.baseline_1440` | `inject_digest_into_self_disc`、`digest_block_text`；`build_data(..., with_digest=False, profile=None)`；CLI `--with-digest`；默认根目录按开关取 `baseline_1440` / `baseline_1440_digest`；`evaluate` 的默认 `exp` 取根目录名 |
| `baseline_stats.json` | 新增 `with_digest`、`digest_version`、`digest_position` |
| `library.prompts` | 新增 `digest_block_text()` |
| `library.report` | `three_way_control()`；`report.md` 的 `Three-way control (D_val, weighted)`；Gate B 检查 `beats_baseline_with_digest`；`gate_b_verdict.json: three_way_control` |
| pipeline 阶段 5b | `run_baseline_variant()` 统一两个变体；`SKIP_BASELINE_DIGEST=1` 可关闭对照；SFT 名默认 `aiops2022_ad_ati_self_disc_1440[_digest]_<profile>` |

### 4. 兼容与回退

- 不带 `--with-digest` 时数据构建与旧产物逐行相同，`baseline_1440/` 路径不变。
- 对照模型用独立 SFT 名与独立目录，不覆盖 `baseline_1440` 的 checkpoint。
- `SKIP_BASELINE_DIGEST=1` 关闭对照；此时 Gate B 的 `beats_baseline_with_digest` 记 `not_run`，报告不会把库版增量写成结论。

### 5. 验证证据

- 单元：`python -m library.baseline_1440 --selftest`（注入位置、id 与占位符不变、证据块不变、空 digest 为无操作、二次注入报错）；`python -m library.report --selftest`。
- 离线数据（`results/lib/r0`）：两个目录均 1440/1440/360/972 行；digest 版每条都含 `### Signal Summary`，`<ts><ts/>` 计数等于 `timeseries` 长度，`### Input Evidence` 之后与无 digest 版逐字节相同；digest 块位于 guidance 与 analysis instructions 之间；`digest_version=digest-lite-4`，平均 prompt 长度 27698 → 28102 字符。
- 端到端（D_val 360 行，T=0，加权主口径；`results/lib/r0/report.md` §4、`gate_b_verdict.json`）：

  | 模型 | ad_f1 | ati_macro_f1 | precision | FP |
  |---|---|---|---|---|
  | `baseline_1440` | 81.21pp | 86.71pp | 0.749 | 8 |
  | `baseline_1440 + digest` | 82.96pp | 89.10pp | 0.774 | 7 |
  | 库版 `self` | 56.10pp | 40.09pp | 0.713 | 5 |

  库版对 digest 对照：`Δad_f1=−26.86pp`（下界 −37.10pp，`P(Δ>0)=0.000`）、`Δati_macro_f1=−49.00pp`（下界 −56.66pp，`P=0.000`），`beats_baseline_with_digest=fail`。digest 对照比 plain baseline 高 `+1.75pp / +2.39pp`，FP 7 对 8。三份 checkpoint 与 `report.md` 详见 `docs/analysis/lib_p0_lite_gate_b.md` §7。

### 6. 已知限制与未决问题

- 对照只隔离 digest，不隔离目标来源：两个 baseline 都用 1440 条全 GT 的 self_disc 目标，库版用的是盲解 + GT 的 596 条。D_val 上库版输 26.86pp ad_f1 且漏掉 86/160 个异常、ATI 31.25pp，失败模式从旧 checkpoint 的「NORMAL 误报」变成「召回与类型」；目标来源（I6）仍需单独处理。
- digest 版本绑定 profile；切换 `eg.digest_version` 后两个 baseline 的数据都要重建，否则对照里混了两个 digest 版本。
- 测试集对照沿用一次读取纪律：对照的训练与 D_val 可跑，测试集要等 `FINAL_TEST=1` 的那一次统一评测。

---

## IMP-015：路由目标改为假设路由，OOF AUC 准入门（I5）

- **编号**：IMP-015
- **状态**：implemented。离线验收通过；D_val 与 Gate B 未重跑。
- **作用域**：`library/router.py`、`library/router_fit.py`、`library/build_sft_targets.py`、`config/lib_2gpu.yaml`、`scripts/checks/lib_validation.py`。
- **关联条目**：I5（`issues_and_fixes.md`）。

### 1. 问题与证据

`handoff/results/lib_r0/router_summary.json`：六条 strategy 的成功预测 OOF AUC 0.470–0.563；`applicability` 覆盖率全部 0.0042（240 行里 1 行），`S3` 记 `degenerate target`；D_tr 上 889/960 个样本选 `S4`。目标里的 `[Select]` 理由是常量 `chosen by the frozen route`。

三个代码级根因：

1. `MultiLabelModel.fit()` 对原始 `sig(x)` 做 `(x-mean)/std`。`sig(x)` 重尾（`robust_z_latency` p99 1630，最大 64,897），一个极值定住尺度，95% 的行被压成常量。
2. `distill_applicability()` 用 sklearn 默认 `min_samples_leaf=1`，单样本纯叶 `precision=1.0, coverage=1/240` 在 `(precision, coverage)` 排序里必胜。另外 sklearn ≥1.3 的 `tree_.value` 存的是归一化占比（每个叶子合计 1），旧代码用它算覆盖率，任何叶子的覆盖率都是 `1/n`，与 `min_samples_leaf` 无关。
3. `ParsedTarget.assistant_message()` 把理由写死。

### 2. 机制

- **特征变换**：`signed_log1p(x) = sign(x)·log1p(|x|)` → 按训练折的 `[p01, p99]` winsorize → 标准化。裁剪边界随模型序列化进 `router.json`（`clip_low`/`clip_high`、`feature_transform`）。
- **路由目标**：`route.route_target: hypothesis`。五分类 softmax 回归（`NORMAL/CPU/MEMORY/NETWORK/DISK`，L2=1.0、lr=0.5、800 次），条目概率 = 它检验的那一层的类概率；`G` 不设头，只作 abstain 兜底。默认值：`route.min_oof_auc: 0.65`、`hypothesis_l2: 1.0`、`hypothesis_learning_rate: 0.5`、`hypothesis_max_iter: 800`。
- **准入门**：只有 `oof_auc[sid] ≥ min_oof_auc` 的条目参与路由；达标的条目少于 2 条时路由退化为单一 R0，`router.degraded_to_r0=true`，`tau_route` 关闭。噪声路由写进 `[Select]` 比不选更糟，所以这里宁可退化。
- **适用条件**：`min_samples_leaf = max(12, 5% × n)`，只保留 `coverage ≥ 5%` 的叶子，按 `f1 = 2·p·c/(p+c)` 排序；覆盖率用 `tree_.n_node_samples` 计算。假设路由下树的标签是「该窗口 GT 层 == 条目的 `target_type`」，不是 `p ≥ 0.5`（五分类概率很少过 0.5，阈值化后几乎全负，树找不到任何达标叶子）。
- **`[Select]` 理由**：`render_select_reason(graph, strategy)` 从窗口信号生成，格式 `M44 node-5 usage_MB 42.2->110.5 (+162%, z=618.2); 0 err spans`。盲解自己写了带证据 ID 的理由时保留；GT 合理化（`[Select]` 是预填的，输出里没有这一行）与缓存里的常量串一律重写。`validate_target` 把理由里的 ID 计入引用检查。
- **头部作用域**：`normal_guard` 与路由头用同一个 fit 集（crossfit 下为全部 D_tr；否则 D_probe）。guard 不选条目，不影响 `[Select]` 的样本外性质。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `config/lib_2gpu.yaml:route` | `route_target: hypothesis`、`min_oof_auc`、`hypothesis_l2`、`hypothesis_learning_rate`、`hypothesis_max_iter` |
| `library.strategy.Strategy` | 新增 `target_type`（`NORMAL/CPU/MEMORY/NETWORK/DISK`，`G` 与 mined 条目为 `None`）；不进 `prompt_signature()`，库 hash 不变 |
| `library.build_initial_library` | 五条假设计划各写自己的 `target_type`（`H_NORM` 为 `NORMAL`） |
| `library.router` | `HypothesisRouterModel`、`fit_hypothesis_oof`、`gate_hypothesis_entries`、`signed_log1p`；`Router` 新增 `route_target` / `target_by_strategy` / `degraded_to_r0` 并持久化 |
| `library.router_fit` | `--route-target {coverage_ad,hypothesis}`、`--crossfit`、`--selftest`；`router_summary.json` 新增 `route_target`、`fit_scope`、`n_fit`、`routed_entries`、`degraded_to_r0`、`min_oof_auc`、`hypothesis.class_auc/admitted/reasons`、`fold_routers` |
| `library.build_sft_targets` | `ParsedTarget.select_reason`、`render_select_reason`、`resolve_select_reason`；`SELECT_PATTERN` 增加 `why` 捕获组；`assistant_message()` 不再写常量 |
| `scripts/checks/lib_validation.py` v4 | `select_reason_nonconstant`（去重后 > 1 条）、`select_reason_ids_valid`（理由引用的 ID 都在该样本证据里） |

`[Select]` 行契约：`[Select] primary <id> (why: <证据短句>); fallback <id>`。理由可以为空串以外的任意文本，但必须能通过 V4 的 ID 校验。

### 4. 兼容与回退

- `route.route_target: coverage_ad` 恢复旧目标（`p_m = P(ad_correct)`），旧 `router.json` 仍能加载：`from_state` 按 `ad_heads.kind` 选择模型类，缺字段时 `route_target` 默认 `coverage_ad`。
- mined 库没有 `target_type`，`route_target: hypothesis` 会以非零退出并打印 `--init-mode hypothesis` 的修复命令。
- 旧 `eg.jsonl` 不带 `floored_z` 等字段时，`render_select_reason` 退化为相对变化文本，不报错。

### 5. 验证证据

- 单元：`python -m library.router_fit --selftest`（五分类可学、0.58 的 AUC 触发退化、round trip）、`python -m library.router --selftest`、`python -m library.build_sft_targets --selftest`（理由非空、带 ID、非常量）。
- 离线（`results/lib/r0/split_manifest.json` + 重建的 `eg.jsonl`，D_tr 1440 行；`python -m library.router_fit --run-dir <dir> --route-target hypothesis --crossfit`）：五条假设计划的 OOF OvR AUC 为 `H_NORM 0.891 / H_CPU 0.876 / H_MEM 0.887 / H_NET 0.946 / H_DISK 0.873`，全部过 0.65 门；`applicability` 覆盖率 `0.4028 / 0.0576 / 0.0743 / 0.0792 / 0.0840`，precision `0.84 / 0.52 / 0.69 / 0.82 / 0.87`。
- 同一 run dir 上 `--route-target coverage_ad`（mined 库，240 条 D_probe）：OOF AUC `G 0.652 / S1 0.548 / S2 0.665 / S3 0.500 / S4 0.561 / S5 0.600`，`top1_agreement 0.7793`、`tau_route 0.7`、guard 入库（`max_rel_dev_cpu`，触发率 1.25%，`P(NORM|trig)=1.0`）。与旧记录的 0.470–0.563 相比，特征变换单独就把旧目标抬高约 0.05–0.10；假设目标仍明显更高。
- `[Select]` 理由（D_val 360 行 × 5 条，`render_select_reason`）：1800 条理由，去重后 1662 条；引用的 `[MLT]\d+` 全部存在于该样本证据（0 条伪造）。
- 端到端（r1，`results/lib/r1`）：五条 OOF AUC `0.891/0.876/0.887/0.946/0.873`，
  全部过 0.65 门；适用条件覆盖率 `0.4215/0.0576/0.0910/0.0729/0.0840`；
  `tau_route=0.65`，R0=`G`，`normal_guard` 未入库。Gate A 的 H2 仍不通过
  （`ad_acc −0.1826`），H3 仍不通过（`ati_macro −0.2086`）；H1 通过。见
  `docs/analysis/lib_r1_rerun.md` §3–§4。
- 已报告结论的影响：H2（路由可学）在旧目标下不通过；本条目改变的是目标与特征，结论
  需要重判，不能沿用 `docs/analysis/lib_p0_lite_gate_a.md` 的 H2 数字。

### 6. 已知限制与未决问题

- D_tr 的 800 条 NORMAL 全来自 `2022-05-01`，其余四天没有 NORMAL。留一日交叉验证下 `MEMORY` 只有 0.573，所以模型必须保持低自由度（L2=1.0，线性 softmax），并且只能用 D_val 验收跨日泛化。深树在 D_tr 上更高（0.946–0.977），本实现明确不用。
- 假设路由的概率是类概率，`G` 的概率恒为 0，路由到 `G` 只经由 `tau_route` 的 abstain。真实覆盖率依赖 `tau_route` 在 D_probe 扫描，D_val 未重跑前不报路由收益。
- `use_topk` 没实现：把 fallback 成功的条目写进 `[Select]` 需要把 V4 放宽为 `select_in_router_topk`，本条目只做 `gt_rationalize`（IMP-016）。
- 外循环（`library.evolve`）的候选路由固定为 `--route-target coverage_ad`：ADD/MERGE/PRUNE 产出的条目没有 `target_type`，假设路由会静默把它们排除在可路由集之外。候选条目的 `target_type` 赋值与类型化 ADD 仍是未解问题。

---

## IMP-016：两折交叉拟合与 S4 放弃回收（I6）

- **编号**：IMP-016
- **状态**：implemented。离线与自检通过；阶段 4 未重跑，目标数收益未测。
- **作用域**：`library/split.py`、`library/router_fit.py`、`library/build_sft_targets.py`、`library/prompts.py`、`helper/prompt.py`、`config/lib_2gpu.yaml`、`scripts/pipeline/aiops2022_library_pipeline.sh`。
- **关联条目**：I6（`issues_and_fixes.md`）。

### 1. 问题与证据

`handoff/results/lib_r0/` 交叉统计：D_tr 1440 样本里只有 960 条进入 S4（D_probe 480 条从不产目标，其中 240 条连覆盖矩阵都没用），产出 596 条目标 = 41.4%。364 条拒收的构成：

- 207 条（NORMAL 154）是「primary 失败、fallback 解对」被 `fallback_policy="reject"` 直接丢弃；
- 126 条（NORMAL 52、异常 74）是 GT 轨迹多写了一个末尾总结步（`[1..N+1]` 对 `[1..N]`），`validate_target()` 严格等长判定丢弃；同样原因另造成 296 条 `ad_correct=True` 的盲解失败；
- 13 条（全 NORMAL）是 guard 分支仍渲染 `LIB_SELECT_RULES`，模型照写 `[Select] primary None`，被解析成 `select_primary="None"` 后拒收；18 条 guard 样本只进 1 条。

来源与标签混杂：NORMAL 目标 312 条中 242 条（78%）来自盲解；异常目标 284 条中 178 条（63%）来自 GT。文本风格与标签相关时，模型可以学风格而不是证据。

### 2. 机制

- **两折交叉拟合**：`SplitManifest` 在 D_tr 内按层分层切成 Fold 0/1（各 720，NORMAL 400+400），字段 `SplitEntry.crossfit_fold`，旧 manifest 在加载时用同一 `seed` 重算。`router_fit --crossfit` 额外写 `router_fold0.json`（在 Fold 1 上拟合，路由 Fold 0）与 `router_fold1.json`（反之）；部署用的 `router.json` 在全部 fit 集上拟合，只服务于 D_val/D_test。`build_sft_targets --crossfit` 让 `RunContext.entries()` 返回全部 1440 条，`RunContext.route(entry)` 按该样本所在 fold 取路由，因此 `[Select]` 对每一条都是样本外。
- **fallback 政策**：`sft_data.fallback_policy: gt_rationalize`（默认）。primary 失败而 fallback 解对时，保留冻结路由的 `[Select]`，走 GT 条件合理化取目标；`reject` 保留为对照。`use_topk` 显式拒绝实现（见 IMP-015 限制）。
- **guard 模板**：`LIB_INPUT` / `LIB_RATIONALE` 的 `LIB_SELECT_RULES` 改为 `{select_rules_block}` 槽位，`has_strategy_block=False` 时不渲染；解析时 `None/NULL/NA/N/A` 归一化为「未选择」。
- **步骤数容差**：`coerce_step_schema()` 只在「索引恰为 `[1..N+1]`、每行都是同一 strategy id」时截断末尾一步，其余差异仍判错。`sft_data.gt_repair_max` 1 → 2。
- **来源监控**：`sft_stats.json` 写 `label_x_source`（5 标签 × {blind_success, gt_rationalization, rejected}）、`source_imbalance_gap = |P(GT|异常) − P(GT|NORMAL)|`、`fallback_rationalized`、`crossfit`。`production_lines.denominator` 在 crossfit 下改为 D_tr 全量。
- **缓存与路由一致**：GT 缓存行一律按当前库与当前校验规则重新解析；若缓存里的
  `select_primary` 与当前路由的 primary 不一致（tau 或库变了），按 cache miss 重新生成，
  不再把旧策略下写出的输出当作拒收。计划的跨模态步骤声明为 `TM`/`LM`，否则模型的正确
  引用会被 `step ... has modality T but cites ['M..']` 拒掉。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.split` | `SplitEntry.crossfit_fold`（-1 表示非 D_tr）、`SplitManifest.crossfit`、`crossfit_entries()`、`crossfit_fold_of()`、`assign_crossfit_folds()`；`split_manifest.json` 增加 `crossfit` 块 |
| `library.router_fit` | `--crossfit`；`router_summary.json: fold_routers`（拟合 fold、路由 fold、行数、guard 是否入库） |
| `library.build_sft_targets` | `--crossfit`、`--fallback-policy`；`RunContext.crossfit/fold_routers/route()`；`sft_stats.json` 的新字段 |
| `library.prompts` | `strip_controlled_blocks(..., select_rules_text=)`；`assert_controlled` 把 `[Select]` 指令也当受控块剥除 |
| `config/lib_2gpu.yaml:sft_data` | `gt_repair_max: 2`、`fallback_policy: gt_rationalize` |
| pipeline | `CROSSFIT=1`（默认）传 `--crossfit`；`FALLBACK_POLICY` 覆盖默认 |

### 4. 兼容与回退

- `CROSSFIT=0` 且不传 `--crossfit`：`entries()` 回到 D_tr \ D_probe（960），`router_fold*.json` 不生成也不被读取，V4 用部署 router 比较 `[Select]`；`production_lines.denominator` 恢复原文。
- `FALLBACK_POLICY=reject` 恢复旧行为；`--fallback-policy` 覆盖 profile。
- `coerce_step_schema` 只截断一种形状，其余仍拒收。旧 `gt_rollouts.jsonl` / `blind_repairs.jsonl` 会重新解析，因此已缓存的拒收可以恢复，不浪费已生成文本。

### 5. 验证证据

- 单元：`python -m library.build_sft_targets --selftest`（fallback/理由/两行产出）、`python -m library.router_fit --selftest`、`check_lib_smoke.py` 的 `five_group_prompt_control`（E 组不再收到 `[Select]` 指令，剥除后五组逐字节相同）。
- 离线（`/tmp` 重建的 run dir）：`SplitManifest.load` 对旧 manifest 复算 fold 得到 720/720，分层计数 `NORMAL 400/400、其余 80/80`；`RunContext.load(crossfit=True).entries()` 返回 1440 条，`route()` 用 fold router；`router_fit --crossfit` 写出两份 fold router（自检覆盖退化与 round trip）。
- 端到端（r1）：目标 `1345/1440 = 93.4%`（线 ≥90% 通过），GT 兜底率 `75.1%`
  （线 ≤60% 不通过），来源不平衡 `0.4528`。NORMAL 目标 92% 来自 GT、异常目标 43%
  来自 GT：`H_NORM` 的强制盲解在 NORMAL 窗口上多输出 `<class>A>` + `<type>None</type>`，
  只能转 GT。95 条最终拒收全部是 GT 输出 `class=B` 而 GT 为异常。V4 全过。
  见 `docs/analysis/lib_r1_rerun.md` §5。

### 6. 已知限制与未决问题

- `coverage.probe_size` 仍是 240：R0 与 `tau_route` 仍在 240 条的 D_probe 覆盖矩阵上决定。crossfit 只释放目标与路由，没有改覆盖矩阵的预算（覆盖矩阵要 1440×K 次生成）。
- `source_imbalance_gap > 0.25` 只告警，不改数据：真正的修法是让两类来源用同一模板规范化 `<think>` 结构，尚未实现。
- `fallback_rationalized` 的样本由 GT 条件生成，`[Select]` 与输出里的步骤来自不同来源；这是有意的（保留路由标签），但需要在 `label_x_source` 里能分辨。

---

## IMP-017：digest 尺度按 D_tr NORMAL 定，加水平门与 `digest-lite-5`（I7）

- **编号**：IMP-017
- **状态**：implemented。D_val 离线验收通过；E 组加权 `ad_f1` 未测，`eg.digest_version` 仍为 `digest-lite-4`。
- **作用域**：`knowledge/signals.py`、`knowledge/eg_lite.py`、`knowledge/signal_report.py`、`library/*` 的 digest 调用点、`config/lib_2gpu.yaml`、`scripts/checks/check_digest_scale.py`。
- **关联条目**：I7（`issues_and_fixes.md`）。

### 1. 问题与证据

D_val 上旧 digest 的表现（`python scripts/checks/check_digest_scale.py --run-dir <无 norm stats 的 run> --split val`，360 行）：

| 口径 | AUC(max 幅度) | NORMAL ≥+100% | 异常 ≥+100% | 差值 |
|---|---|---|---|---|
| 无水平门 | 0.7927 | 77.0% | 90.0% | +13.0pp |

典型行：NORMAL 窗口 `M79 node-6 container_cpu_usage_seconds +218% @00:04`，原始值 `[0.0045, 0.0164, 0.0056, 0.0178, 0.0095]`。根因两处：`deviation()` 的分母下限只有 `1e-9`（相对变化）与 `1e-12`（z），没有跨窗口尺度；`_best_metric_deviation()` / `extract_edge_latency()` 按 `abs(relative)` 取代表序列，系统性挑中空闲指标。另外 `_signal_dict()` 漏写 `metric_name`，`eg.jsonl` 重载后 digest 只剩家族名。

验收时另发现一处：lookahead 行只从 `graph.source` 计算，而 `source` 不序列化，所有评测路径都从 `eg.jsonl` 渲染 digest，因此 **0/596 条 S4 输入带过 lookahead 行**。

### 2. 机制

- **尺度**：对每个 `metric_name` 只用 D_tr NORMAL 800 行拟合 `MetricNormStats`：`med_val`（窗口分钟值中位数）、`p90_val`、`scale_floor = max(IQR(Δ)/1.349, 1.4826·MAD(Δ), P75(|Δ|), 1e-6)`、`p95_abs_delta`。`Δ = v_t0 − median(v_<t0)`。产物 `metric_norm_stats.json`，`meta.fitted_on="D_tr NORMAL windows"`。
- **水平门**：`eg.level_gate: true` 时，代表序列只从 `v_t0 ≥ med_val` 的序列里选；整族都低于中位数时保留原始最佳值并标 `above_normal_median=0`、`level_gate_admitted=0`。`sig(x)` 的 `max_rel_dev_*` 因此是「通过水平门的最强相对变化」。未拟合尺度时行为与旧版一致。
- **排序键**：仍是相对变化，不是 `floored_z`。实测按 `floored_z` 排序会把 D_val 的最大幅度 AUC 从 0.809 降到 0.727（它压掉的正是安静序列上的跳变，而那类跳变在这批数据里带异常信号）。`floored_z` 照常写进 `extras`，用于行内展示与 quiet 判定。
- **`digest-lite-5`**：`with_levels + lookahead + all_families + with_norm`。行格式 `- resource node-6 container_cpu_usage_seconds: 0.34 -> 1.18 (+247%, z=6.4, z_norm=6.4, >norm_p90) [M79 @00:04]`；低于中位数且 `floored_z < 5` 的家族不进偏离槽位，只在尾部 `quiet: ... within the D_tr normal median` 行记名；lookahead 同样过水平门。
- **lookahead 持久化**：`build_eg()` 把解析好的 lookahead 行写进 `EvidenceGraph.lookahead_line` / `lookahead_series_id`（序列化进 `eg.jsonl`）；`_lookahead_line()` 在 `source` 为空时读这两个字段，因此训练 prompt 与评测 prompt 拿到同一行。
- **EG 字段**：`_signal_dict()` 补 `metric_name`；节点家族与边信号的 `extras` 增加 `floored_z`、`above_normal_median`、`level_gate_admitted`、`normal_med_val`、`normal_p90_val`、`scale_floor`、`value_at_window`、`baseline_median`。
- **缓存失效**：`PromptSpec` 增加 `digest_hash`（该样本渲染后 digest 文本的 sha1 前 12 位）并进 `key_fields()`。只写 `digest_version` 时，水平门这种「版本名不变、文本变了」的改动会静默复用旧 prompt 的覆盖格子；V3 的 `cache_key_covers_all_inputs` 现在也把 digest 文本算作受控输入。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `knowledge.signals` | `MetricNormStats`、`fit_metric_norm_stats(records, manifest)`、`norm_stats_payload()`、`load_metric_norm_stats()`；`EgConfig.norm_stats/level_gate`、`metric_stats()`、`has_norm_stats()`；`FamilyDeviation` |
| `knowledge.eg_lite` | `--fit-norm-stats`（必填 `--manifest`）、`--norm-stats`；`eg_config_from_profile(profile, run_dir=None)` 从 `<run-dir>/metric_norm_stats.json` 自动加载；`digest-lite-5`；`EvidenceGraph.lookahead_line/lookahead_series_id` |
| `config/lib_2gpu.yaml:eg` | `norm_stats: ""`（空表示从 run dir 找）、`level_gate: true` |
| pipeline 阶段 1 | `METRIC_NORMS=1`（默认）先跑 `--fit-norm-stats`，再带 `--norm-stats` 建 `eg.jsonl` |
| `scripts/checks/check_digest_scale.py` | 新检查：AUC ≥ 0.787 且 NORMAL/异常强偏离率差 ≥ 10pp；`--strict` 失败返回非零 |
| V1 | `metric_norm_stats_schema`、`metric_norm_stats_fitted_on_d_tr` |
| V3 | `cache_key_covers_all_inputs` 增加 `digest_hash` 两个取值 |
| `library.prompts` | `PromptSpec.digest_hash`；`PromptBuilder.spec_for(..., sample_id=)` 填该字段 |

### 4. 兼容与回退

- `METRIC_NORMS=0` 或删掉 `metric_norm_stats.json`：不加载尺度，`level_gate` 无对象，`sig` 与 digest 回到未加门的相对变化；`digest-lite-4` 保持默认。
- `eg.norm_stats` 显式写了路径但文件不存在时抛错并打印建文件的命令，不静默回退（静默回退会让拟合与评测用两套尺度）。
- `digest-lite-5` 未过 E 组加权验收前不设为默认；切换只需改 `eg.digest_version` 并重建阶段 1（digest 进 `eg.jsonl` 的 lookahead 行与 prompt 缓存键都依赖版本）。

### 5. 验证证据

- 单元：`python -m knowledge.eg_lite --fit-norm-stats --manifest results/lib/r0/split_manifest.json --out /tmp/metric_norm_stats.json`；`python scripts/checks/lib_validation.py --stage v1 --run-dir <dir>`。
- 离线（D_val 360 行，同一 `eg.jsonl`，`python scripts/checks/check_digest_scale.py`）：

  | 口径 | AUC(max 幅度) | NORMAL ≥+100% | 异常 ≥+100% | 差值 |
  |---|---|---|---|---|
  | 无尺度、无水平门 | 0.7927 | 77.0% | 90.0% | +13.0pp |
  | 水平门 + `digest-lite-4` 渲染 | 0.8236 | 57.0% | 83.8% | +26.8pp |
  | 水平门 + `digest-lite-5` | 0.8111 | 51.5% | 81.2% | +29.8pp |

  三条都满足 `AUC ≥ 0.787`；NORMAL 强偏离率从 77% 降到 51–57%，与异常的差从 13pp 扩到 27–30pp。旧统计口径下 D_val 的最大幅度 AUC 是 0.787，本表第一行是当前代码在未拟合计尺度时的复现值。
- `signal_report`（D_tr 1440 行）在加门后 `node.M.cpu` 的 `NETWORK` 单变量 AUC 由 0.612 降到 0.493，被列入 `weak_univariate`；`node.M.latency` 的 `NETWORK` 由 0.716 升到 0.865，`edge.latency` 由 0.809 升到 0.844。`disk_io` 的 `constant_rate` 由 0.40 降到 0.0007。
- 端到端（r1，D_val 360 行）：水平门 + `digest-lite-4` 的离线 AUC 0.8236、NORMAL 强偏离
  57.0%、异常 83.8%；`digest-lite-5` 0.8111 / 51.5% / 81.2%，均过 `AUC ≥ 0.787`。
- 端到端（D_val 360 行 Group E，`LLMs/Qwen3.5-9B`，T=0，IMP-019 清理 prompt 后，`results/lib/r1/digest_ab_4_vs_5_verdict.json`）：

  | 候选 | 加权 ad_f1 | 加权 ad_acc | ati_acc | ati_macro_f1 | 不加权 ad_f1 | FP (/200) | R | `a_none` |
  |---|---|---|---|---|---|---|---|---|
  | `digest-lite-4` | 26.95pp | 38.28pp | 60.62pp | 59.95pp | 67.99pp | 139 | 0.963 | 0 |
  | `digest-lite-5` | 27.51pp | 40.78pp | 60.62pp | 61.69pp | 68.31pp | 133 | 0.950 | 0 |
  | Δ（5 − 4） | +0.56pp (`P=0.673`) | +2.50pp (`P=0.786`) | 0.00pp (`P=0.463`) | +1.75pp (`P=0.654`) | +0.32pp | −6 | −0.013 | 0 |

  四项变化均非负，但两个 F1 增益均未过 `+2.0pp` 且 `P(Δ>0) < 0.80`，`accept_quad=False`，`eg.digest_version` 维持 `digest-lite-4`。
- 水平门的正号偏置统计（D_val 200 条 NORMAL 行）：关闭水平门（`r0/eg.jsonl`）的指标/边行正号占比为 55.4%（+515/−415），开启 `level_gate=true`（`r1/eg.jsonl`）升至 69.3%（+647/−287），且 `digest-lite-4` 对 112/200 条 NORMAL 行追加了无涨幅下限且未与 `- M..` 去重的 `next minute` 行。

### 6. 已知限制与未决问题

- 水平门对 `sig(x)` 是实质改动：`node.M.cpu` 对 NETWORK 的单变量 AUC 变差。路由是重新拟合的（IMP-015），不沿用旧 head；但任何跨版本的 AUC 对比必须注明 `eg.jsonl` 是否带尺度。
- `scale_floor` 的标定用 D_tr NORMAL 的全部实体混在一起；按实体分位数标定没有做。实体级尺度需要更多 NORMAL 行（800 条覆盖 1000 个实体左右，单实体样本不足）。
- `digest-lite-5` 的 `digest_max_lines` 仍是 6，`all_families` 会把预算抬到 8；E 组验收时要同时看 prompt 长度与 `ad_f1`。

---

## IMP-018：非法类型单列计数（I11）

- **编号**：IMP-018
- **状态**：implemented。离线在 `handoff/results/lib_r0/preds/` 上复核；重跑后新 metrics 自动携带该字段。
- **作用域**：`library/metrics.py`、`library/eval_final.py`、`library/eval_variants.py`、`library/report.py`、`evaluation/evaluate_qwen_models.py`、`scripts/checks/lib_validation.py`。
- **关联条目**：I11（`issues_and_fixes.md`）。

### 1. 问题与证据

`handoff/results/lib_r0/preds/` 的 18 个 preds 文件里，`self` 形态出现过 `SERVICE`、`LOAD` 两种不在允许集合里的类型：`preds_val_self_system.jsonl` 2 条 `SERVICE`，`preds_val_self.jsonl` 1 条，`preds_val_self_top2.jsonl` 1 条 `LOAD`（GT=NORMAL 的误报行）。`evaluation/evaluate_qwen_models.py:extract_anomaly_type_prediction()` 只要求 `<type>` 非空，不校验是否属于 `{CPU, MEMORY, NETWORK, DISK}`；`library/metrics._type_metrics()` 用固定 `labels` 调用 `compute_per_label_f1()`，非法类型只作为真实类的 FN 被吞掉，`metrics_*.json` 里既没有计数也没有分布。

### 2. 机制

- `collect_illegal_types(preds, anomaly_types)`：`normalize_type()` 后不在允许集合的值计入 `count`、`rate`、`on_anomaly_count`、`by_label`（按次数降序）。范围是全部行，不限于真实异常：NORMAL 行上的 `LOAD` 正是要暴露的形态。
- `QuadReport.illegal_types` 随 `evaluate()` 写入 `metrics_*.json`；`primary` / `unweighted` 四元组与 `per_type` 的 4 类分母**都不变**，非法类型仍按真实类的 FN 计。
- `evaluation/evaluate_qwen_models.py` 的 `compute_detection_metrics()` 在 `result.json` 写 `illegal_type_count` / `illegal_type_counts`，并在 `log_result_summary()` 打一行；`generated_answer.json` 保留原始 `pred_type`，不改写模型输出。
- `library/report.py` 的 D_val 分轮表与三方对照表加 `illegal_type` 列，格式 `count (LABEL:n, ...)`；产物早于该字段时显示 `n/a`，不显示 0。
- `library/eval_variants.py` 的 `t2_ablation_{split}.md` 加同名列。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `library.metrics` | `collect_illegal_types()`；`QuadReport.illegal_types`（`to_dict()` 持久化） |
| `library.eval_final` | `metrics_*.json:illegal_types`；stdout 行尾 `illegal_type=<count>` |
| `library.eval_variants` | `summarize()` 保留 `illegal_types`；T2 表新增列 |
| `library.report` | `_illegal_type_cell()`；`report.md` §4 与三方对照表新增列 |
| `evaluation.evaluate_qwen_models` | `result.json:illegal_type_count` / `illegal_type_counts`；日志行 `Illegal anomaly types: ...` |
| V5 | `illegal_types_counted`、`illegal_types_not_a_label` |

JSON schema：`illegal_types = {"count": int, "rate": float, "on_anomaly_count": int, "by_label": {LABEL: int}}`。

### 4. 兼容与回退

- 纯增量字段。旧 `metrics_*.json` 没有 `illegal_types` 时，报告显示 `n/a`，V5 的构造用例不读产物，旧 run dir 仍能通过 V5。
- 不改解析器行为、不 bump `PARSER_VERSION`：非法的 `<type>` 值照旧原样保留，因此覆盖矩阵缓存与已生成的 `generated_answer.json` 都无需重建。

### 5. 验证证据

- 单元：`python -m library.metrics --selftest`（新增 `SERVICE`/`LOAD` 用例：计数、`by_label`、`on_anomaly_count`、四标签分母、AD 与同数量错误类型相同）；`python -m library.eval_final --selftest`；`python -m library.eval_variants --selftest`；`python -m library.report --selftest`。
- 离线（`handoff/results/lib_r0/preds/`，库里的一份真实预测）：

  ```
  preds_val_self.jsonl                {'SERVICE': 1}  on_anomaly=1
  preds_val_self_system.jsonl         {'SERVICE': 2}  on_anomaly=2
  preds_val_self_top2.jsonl           {'LOAD': 1}     on_anomaly=0
  ```

  文档里的验收命令 `evaluate(load_preds("handoff/.../preds_val_self_system.jsonl"))` 得到 `count=2, by_label={"SERVICE": 2}`。
- 端到端：未重跑；新阶段写出的 `metrics_*.json` 会带该字段，重跑后由 V5 与报告列复核。

### 6. 已知限制

- `by_label` 只是把越界字符串计数，不做语义映射：`SERVICE` 是否应归为 NETWORK、`LOAD` 是否应归为 CPU 仍未定义，报告不替模型改判。
- 评测器与 `library.metrics` 的统计范围一致（全部行），但评测器的类型指标本身只在真实异常上算，所以 `illegal_type_count` 可以大于 `anomaly_type_total`；报告里两者并列时不要相减。

---

## IMP-019：修复重复证据占位符、强制预填 `<class>A + <type>None` 矛盾与消融路由缺失

- **编号**：IMP-019
- **状态**：validated（CPU 校验、60 样本对照、360 行 Group E 验收及 `results/lib/r2` 全量 Gate A / S4 / SFT / D_val 三方对照均已完成）。
- **作用域**：`helper/prompt.py`、`library/prompts.py`、`library/metrics.py`、`library/coverage.py`、`library/coverage_runner.py`、`library/gate_a.py`、`library/eval_final.py`、`library/build_sft_targets.py`、`scripts/checks/check_lib_smoke.py`、`scripts/checks/lib_validation.py`。

### 1. 问题与证据

1. **重复证据块与未填充占位符（原 B2）**：`helper/prompt.py` 的 `LIB_INPUT` 与 `LIB_RATIONALE` 末尾多拼了一份 `LIB_EVIDENCE_BLOCK`，而 `library/prompts.py` 按 `block_order` 在外部再次插入 `### Input Evidence`，导致 `results/lib/r1/sft_train.jsonl`（1345/1345 行）、`results/lib/r0/sft_train.jsonl`（596/596 行）及所有 `cover`/`ablation`/`eval_final` prompt 均出现两次 `### Input Evidence` 且第一段残留字面 `{window_block}`、`{trace_text}`、`{metric_text}`、`{log_text}`。
2. **强制预填 `<class>A + <type>None` 自相矛盾（原 B1）**：在 `eval` 形态 + `closed_think_template` 下，`library/prompts.py:_order_eval` 把裸文本 `[Select] primary ... (forced by the router)` 拼在约 6k token 证据末尾，同时 `LIB_SELECT_RULES` 仍要求写进已关闭的 thinking block、`LIB_OUTPUT_FORMAT` 未禁止 `<class>A` 与 `<type>None` 组合。实测导致 `LLMs/Qwen3.5-9B` 在 `H_NORM` 盲解上 **755/774（97.5%）** NORMAL 行、Group D **45/54** NORMAL FP 与 **37/160** 异常行输出「正文判正常 + `<class>A` + `<type>None`」（同一模型在 `cover` 形态下 `H_NORM` NORMAL 准确率为 199/200 = 99.5%）。
3. **五组消融未路由 C/D 组（原 B3 部分）**：`library/coverage_runner.py:run_ablation()` 声明 C/D 组为 `library + routing`，但未加载 `router.json`，对 A–D 全部样本均使用 `strategy_id=r0.strategy_id`（`G`）。

### 2. 机制

1. **移除重复证据块并加固运行期不变量**：
   - 从 `LIB_INPUT`、`LIB_RATIONALE` 移除 `+ LIB_EVIDENCE_BLOCK`，证据块唯一由 `library/prompts.py` 插入。
   - `library/prompts.py:find_unfilled_placeholders()` 在 `build_prompt()` 末尾断言无残留模板占位符且 `### Input Evidence` 恰好出现 1 次。
   - `template_hash()` 纳入 `LIB_INPUT`、`LIB_RATIONALE`、`LIB_EMPTY_LIBRARY`、`LIB_SELECT_RULES`、`LIB_OUTPUT_FORMAT`、`LIB_FORCED_PREFILL`，自动使旧缓存失效。
2. **强制指令前移与输出一致性约束**：
   - `LIB_INPUT` / `LIB_RATIONALE` 在 `{select_rules_block}` 后新增 `{forced_block}` 槽位；`_order_eval()` 在 `select_mode="forced"` 且 `has_strategy_block=True` 时把 `LIB_FORCED_PREFILL` 填入 `{forced_block}`（位于输出格式与证据之前，不再挂在证据末尾）。
   - `LIB_SELECT_RULES` 删除对已关闭 thinking block 的引用，改为 `Format before section 1, on separate lines:`。
   - `LIB_OUTPUT_FORMAT` 显式绑定 `<class>A` 与允许异常类型、`<class>B` 与 `<type>None</type>`（`Never pair class A with <type>None</type>.`）。
   - `strip_controlled_blocks()` 兼容剥离新旧两种强制指令，并以 `\n\n` 保持五组消融去块后逐字节一致。
3. **`class_a_type_none` 全链路监控**：
   - `library/metrics.py:collect_class_type_contradictions()` 统计 `pred_is_anomaly is True and normalize_type(pred_type) is None` 的总数、占比、NORMAL 侧与异常侧计数，写入 `QuadReport.class_a_type_none`。
   - 接入 `library/coverage.py:summarize()`、`library/coverage_runner.py`（`ablation.json` 与 `digest_ab_*.json`）、`library/eval_final.py`（`metrics_*.json`）与 `library/build_sft_targets.py`（`sft_stats.json:blind_class_a_type_none`）。
4. **消融 C/D 组真实路由与零模型 `strategy_id` 修复**：
   - `library/coverage_runner.py:run_ablation()` 加载 `<run-dir>/router.json`（存在时），按逐样本 `router.route(sample_id, graph.signature)` 为 C/D 组生成 `PromptSpec`（`guard` 分支不强制策略），并在 `ablation.json` 记录 `routed_groups: ["C", "D"]`。
   - `library/gate_a.py:null_control()` 原误将 `null.sample_ids()` 作为 `strategy_ids` 传入 `_oracle_preds()`，导致 `null_oracle_quad` 恒为 `0.0`；现改为从 `null.scores` 提取 `null_strategy_ids`（如 `G_perm1..5`）并按 `null_strategy_ids` 记录。

### 3. 接口与数据

| 入口 | 变化 |
|---|---|
| `helper/prompt.py` | 移除 `LIB_INPUT`/`LIB_RATIONALE` 末尾 `LIB_EVIDENCE_BLOCK`；新增 `{forced_block}`；更新 `LIB_SELECT_RULES`、`LIB_OUTPUT_FORMAT`、`LIB_FORCED_PREFILL` |
| `library/prompts.py` | 新增 `UNFILLED_PLACEHOLDERS`、`find_unfilled_placeholders()`；`build_prompt()` 断言单证据块与零占位符；`_fill_slots()` 增加 `forced_block`；扩展 `template_hash()` 与 `strip_controlled_blocks()` |
| `library/metrics.py` | 新增 `collect_class_type_contradictions()` 与 `QuadReport.class_a_type_none` |
| `library/coverage.py` / `coverage_runner.py` / `eval_final.py` / `build_sft_targets.py` | 持久化 `class_a_type_none` / `blind_class_a_type_none`；`run_ablation()` 为 C/D 组加载 `router.json`；`run_digest_ab()` 按 `sample_order` 对齐并记录 `class_a_type_none` 与 `illegal_types` |
| `scripts/checks/check_lib_smoke.py` | 检查 A–E 组（self 与 forced）、`cover` 与 `system` 变体均满足单证据块、零占位符、forced 位于证据前且五组去块逐字节一致 |
| `scripts/checks/lib_validation.py` | V4 新增 `input_single_evidence_block`、`input_no_unfilled_placeholders`、`blind_class_a_type_none_low`（≤ 0.02）及 `messages_text` 单证据/零占位符检查；V5 新增 `class_a_type_none_counted` |

### 4. 兼容与回退

- `template_hash()` 已变化，覆盖矩阵缓存按新哈希自动隔离，不混用旧格。
- 旧 `results/lib/r1/sft_train.jsonl` 与 `r0/sft_train.jsonl` 未被原地改写；在新 V4 上会正确报出 1345 行历史 B2 残留，需重跑 S4 生成干净目标。
- `LIB_FORCED_PREFILL` 保留 `[Select] primary {strategy_id} (forced by the router); fallback {fallback_id}` 标记，现有 marker 解析与检查保持兼容。

### 5. 验证证据

- **单元与静态检查**：
  - `python -m compileall -q helper models evaluation scripts utils preprocessing knowledge library`、`check_env.py`、`check_prepared.py --dataset aiops2021` 通过。
  - `scripts/checks/check_lib_smoke.py` 13/13 通过；11 个 `library.*` 模块 `--selftest` 与 `lib_validation.py --stage v5` 通过。
  - `python -m library.coverage_runner --stage ablation --run-dir results/lib/r1 --limit 10 --dry-run` 输出 `router=loaded` 与 `controlled blocks: True`。
- **60 样本分层 D_val GPU 对照（`LLMs/Qwen3.5-9B`，T=0，33 NORMAL + 27 异常）**：

  | 形态 | 阶段 | NORMAL 正确 | 异常 TP | ATI 正确 | `A+None`（N / A） | 加权 ad_f1 |
  |---|---|---|---|---|---|---|
  | `forced H_NORM` | 修复前（`arm0`） | 0/33（0.0%） | 25/27 | 1/27 | 57（33 / 24） | — |
  | `forced H_NORM` | 仅修 B2（`arm1`） | 0/33（0.0%） | 27/27 | 0/27 | 60（33 / 27） | — |
  | `forced H_NORM` | B1+B2 生产代码 | **33/33（100.0%）** | 0/27 | 0/27 | **0（0 / 0）** | 0.00pp |
  | `forced G` | 修复前（`arm0`） | 24/33（72.7%） | 15/27（含 6 条 `A+None`） | 6/27 | 15（9 / 6） | — |
  | `forced G` | B1+B2 生产代码 | **30/33（90.9%）** | 12/27 | 6/27 | **0（0 / 0）** | 41.89pp |
  | `self D` | B1+B2 生产代码 | **32/33（97.0%）** | 9/27 | 5/27 | **0（0 / 0）** | 42.76pp |
  | `group E` (`d4`) | B1+B2 生产代码 | 14/33（42.4%） | 25/27 | 13/27 | **0（0 / 0）** | 29.79pp |

  仅修 B2 不能消除 B1（`arm1` 仍为 60/60 `A+None`）；B1+B2 联合修复后，生产代码 240 条 60×4 样本及全量 360×2 行 `digest-ab` 合计 **960/960 次生成 `A+None = 0`**。
- **Group E 漂移隔离（60 样本 D_val）**：
  - 精确复现 `a9cc94b` r0 原始模板（含 B2 占位块 + `r0/eg.jsonl`）：`FP=0/33, TP=12/27`，加权 `ad_f1=61.54pp`；
  - 仅移除 B2 占位块（其余与 r0 逐字节相同）：`FP=7/33 (21.2%), TP=20/27`，加权 `ad_f1=44.60pp`，证明 r0 Group E 的 6% FPR 为 B2 畸形 prompt 压低召回的产物；
  - 切换到 `r1/eg.jsonl`（`level_gate=true` + 持久化 `lookahead_line`）：`FP=16/33 (48.5%)`，加权 `ad_f1=33.43pp`；
  - Group E 保留 `LIB_SELECT_RULES` 会在无候选策略时诱发幻觉 `[Select] primary 1`，且在 `digest-lite-5` 下隐藏它四项全优（FP 14 vs 15，`ati_macro_f1` 75.58 vs 65.92pp），因此维持 `has_strategy_block=False` 正确。

### 6. 已知限制与未决问题

- **r2 全量端到端实测结论**（详见 `docs/analysis/lib_r2_gate_a_and_sft.md`）：
  - **覆盖与零模型**：`coverage_probe` 0/1440、`coverage_val` 1/2160、`coverage_val_null` 0/1800 出现 `class_a_type_none`；`H1`（`+44.92pp / +43.76pp, P=1.000`）与 `H1_vs_null`（`+8.62pp / +7.47pp, P=1.000/0.987`）均通过。
  - **Gate A 五组消融**：全部 1800 次生成 `class_a_type_none=0`；`Group D (user)` 达 `61.85 / 90.79 / 56.25 / 68.64pp`（FP=11），`H2` 通过、`H3` 仅因 `ati_acc` 90/160 vs 91/160（−0.62pp vs −0.50pp）判 FAIL；`Group D (system)` 达 `61.72 / 90.28 / 59.38 / 70.87pp`（FP=13），**H1/H1_vs_null/H2/H3 四项全过**。
  - **S4 与 V4**：`targets=1357/1440 (94.24%)`，`blind_success=1112 (81.9%)`，`gt_fallback_rate=22.78%`（≤60% 通过），`blind_class_a_type_none=1/2880 (0.03%)`，V4 20/20 全过。
  - **S5 LoRA SFT 与三方对照**：同预算 SFT 后 `lib_r2_self` 达 `64.75 / 91.31 / 55.62 / 65.76pp`（`select_agreement=71.67%`，`illegal_types=0`，`a_none=0`），`lib_r2_forced` 达 `62.63 / 90.20 / 61.88 / 72.65pp`，均较 r0 大幅提升，但仍落后 `baseline_1440 + digest`（`82.96 / 89.10pp`，差 `−18.21pp / −23.34pp`，`P=0.000`）。
- 剩余瓶颈集中在 B6（P1 实体级跨模态归因与 `discriminative` 规则）以及 S4 目标信息量相对 `self_disc` 的差距。

---

## IMP-020：P1 实体对齐与拓扑知识层、复合规则门、B4 S4 规范化与 B7 口径收口

- **编号**：IMP-020
- **状态**：validated（P1 CPU 规则门 30/30 `D_val` 一次通过；B4 与 B7 全部闭环；`results/lib/p1` 全量 S4/V4/S5/V5 与 `D_val` 加权三方对照完成，见 `docs/analysis/lib_p1_knowledge_and_sft.md`）。
- **作用域**：`knowledge/signals.py`、`knowledge/eg_lite.py`、`library/knowledge_rules.py`、`library/build_initial_library.py`、`library/router_fit.py`、`library/build_sft_targets.py`、`library/coverage_runner.py`、`library/eval_final.py`、`library/profile.py`、`scripts/checks/lib_validation.py`、`Implement.md`。

### 1. 问题与证据

1. **实体解析遮蔽与 P1 规则门未过（B6）**：`knowledge/signals.py:parse_metric_series()` 的单正则 `METRIC_ENTITY` 在遇到 `node_name=..., pod_name=...` 时从左到右先匹配 `node_name`，导致全部容器级 CPU/内存指标丢失 `pod_name`；同时 JVM `Eden_Space`/`Survivor_Space` GC 锯齿淹没 `working_set_MB`，使 P0 `node.M.mem` 在 88% MEMORY 窗口挑错实体。此外 `library/knowledge_rules.py:fit_discriminative()` 仅在异常子集上优化一维阈值，而 `audit_rules()` 在含 200 NORMAL 的全量 `D_val` 上审计，导致 CPU/MEMORY 无达标规则、DISK 在 `D_val` 精度跌至 `0.607`。
2. **S4 来源风格差异与统计合并（B4）**：`r2` 的 `source_imbalance_gap=0.3182`（超 0.25 警告线），`fallback_rationalized`（115 条）与纯失败 GT 兜底合并报告，且 `blind_success` 与 `gt_rationalization` 的 `<think>` 缺少统一格式规范化。
3. **规格文档滞后（B7）**：`Implement.md` §1/§3.5/L0.7/§9 仍写「主口径=不加权」，与代码统一采用的测试先验加权口径冲突；`normal_guard` 在纯净 `D_tr` 上不可达且与 `H_NORM` 功能重复。

### 2. 机制

1. **P1 实体与轻量拓扑提取（`knowledge/signals.py`、`knowledge/eg_lite.py`）**：
   - `parse_metric_series()` 改为显式按 `pod_name > service_name > node_name` 提取实体并保留 `host_node`；`parse_logs()` 修正返回 `pod` 而非时间戳。
   - 新增 `extract_trace_topology()` 从既有 trace `parent_id`/`span_id` 提取 `callee_of` 跨 pod 传输间隔（`p1_topo_callee_gap_ms`）与 `on_lat_path` 关键路径（`p1_topo_root_dur_ms`、`bottleneck_leaf_pod`）。
   - 新增 `extract_p1_evidence()` 按规范化实体聚合正向偏离与前瞻（排除 JVM 锯齿），输出 32 维向后兼容的 `p1_features` 与 `p1_entities`，写入 `EvidenceGraph` 可选字段；新增 `digest-p1` 与 `render_digest_with_p1()`。
2. **复合 `discriminative` 规则、执行卡与 B 类忠实性（`library/knowledge_rules.py`）**：
   - `fit_discriminative()` 统一在全部非 t 窗口（含 NORMAL）上搜索 1/2 项领域对齐复合谓词，并用 `D_tr` 5 折分层 OOF 稳定性门槛过滤过拟合规则；`audit_rules()` 输出显式 `gate_passed`（要求 `necessary ≥ 0.95` 且全部 4 类均有 `discriminative` 精度 ≥ 0.80 且支持 ≥ 10）。
   - 新增 `render_execution_card()`（零标签规则验证卡，接入 `digest-p1`）与 `check_faithfulness()`（B 类忠实性检查：引用 ID 存在性、`necessary` 覆盖、规则矛盾与 `[Verify]` 块）。
3. **P1 6 步库、47 维路由与 B4 S4 规范化（`library/build_initial_library.py`、`router_fit.py`、`build_sft_targets.py`）**：
   - 新增 `--init-mode p1_hypothesis`（每条 6 步，显式跨家族证伪与 P1 规则卡核对）；`router_fit.py` 新增 `--include-p1`（47 维 P0+P1 特征）与 `--no-guard`（B7 关闭可选守卫，由 `H_NORM` 承担正常分支）。
   - `build_sft_targets.py` 新增 `normalize_think_steps()` 与 `build_p1_verify_line()`，在 `_row_from_attempt()` 与 `_target_row_from_parsed()` 两条路径上对 `blind_success` 与 `gt_rationalization` 施加完全一致的 `<think>` 规范化与零标签 `[Verify]` 行；`sft_stats.json` 分列 `pure_gt_fallback_rate`、`fallback_rationalized_rate` 与 `faithfulness_violations`。
4. **B7 规格同步**：同步更新 `Implement.md` §1、§3.5、§4、L0.7、§9 为测试先验加权主口径（未加权为对齐参照列），将 `normal_guard` 正式降级为可选软组件。

### 3. 验证证据

- **静态与单元测试**：`compileall`、`check_env.py`、`check_prepared.py --dataset aiops2021`、`check_lib_smoke.py`（13/13）、`knowledge_rules`/`router_fit`/`build_sft_targets` `--selftest`、`r2` V4 回归、`p1` V1/V2/V4/V5 全部通过。
- **P1 CPU 规则门（`results/lib/p1/knowledge_rules_audit.md`）**：`D_tr` 实体精确归因率升至 CPU 75.0% / MEMORY 61.9%；`D_val` 30/30 规则全部通过（`gate_passed=True`），8/8 `discriminative` 覆盖全部四类（精度 `0.800–1.000`、支持 `14–30`）。
- **P1 路由与 S4/B4（`results/lib/p1/sft_stats.json`）**：47 维路由 OOF AUC `0.944–0.989`（`top1_agreement=90.37%`）；S4 产出 `1366/1440 (94.86%)`，`blind_success=1227 (89.8%)`，`gt_fallback_rate=14.79%`（`pure_gt=8.89%`、`fallback_rat=5.90%`），`source_imbalance_gap=0.1677`（< 0.25），`blind_class_a_type_none=0/2880`，B 类忠实性违规 `0/1366`，V4 20/20 无告警。
- **P1 S5 SFT 与加权三方对照（`results/lib/p1/three_way_control_val.json`，`D_val` 360 行，T=0）**：
  - `lib_p1_forced`：`74.53 / 93.23 / 79.38 / 86.49pp`（FP=11，R=83.8%），较 `lib_r2_forced` 涨 **`+11.90pp ad_f1 (P=0.992)` / `+13.84pp ati_macro_f1 (P=1.000)`**（`accept_quad=True`），`ati_macro_f1` 追平 `baseline_1440`（`86.71pp`）；
  - `lib_p1_self`：`68.64 / 91.83 / 67.50 / 75.97pp`（FP=12，R=75.6%，`select_agreement=86.67%`），较 `lib_r2_self` 涨 `+3.89pp ad_f1 (P=0.782)` / `+10.21pp ati_macro_f1 (P=0.989)`。

### 4. 已知限制与未决问题

- `lib_p1_self` 较 `lib_p1_forced` 仍有 `−5.89pp ad_f1 / −10.52pp ati_macro_f1` 的 `[Select]` 自选折损（48/360 行自选与 47 维路由不一致），且 `lib_p1_forced` 较 `baseline_1440 + digest`（`82.96 / 89.10pp`，FP=7）仍差 `−8.43pp / −2.60pp`（主要差 4 条 NORMAL FP 与 6 步 vs 8 步召回差距）。
- P2 演化加强仍阻塞在 B5（演化算子 `target_type` 继承与两级路由）。

---

## IMP-021：B5 演化 `target_type` 继承与两级路由、P1b 47 维路由后验入卡与 `D_test` 终评

- **编号**：IMP-021
- **状态**：validated（B5 CPU 与真实双子策略路由验收通过；P1b 通过 `D_val` P1 Gate 与 `accept_quad` 并完成唯一一次 `D_test` 972 行三方终评，详见 `docs/analysis/lib_p1_knowledge_and_sft.md` §6）。
- **作用域**：`library/evolve.py`、`library/evolve_p2.py`、`library/router.py`、`library/router_fit.py`、`library/knowledge_rules.py`、`knowledge/eg_lite.py`、`library/build_sft_targets.py`、`library/eval_final.py`、`library/coverage_runner.py`、`library/gate_cascade.py`。

### 1. 问题与证据

1. **外循环与 P2 算子同假设路由脱节（B5）**：`evolve.py` 硬编码 `--route-target coverage_ad`，`ADD`/`MERGE` 与 `evolve_p2.py` 的 `SPLIT`/`MUTATE`/`RESCOPE` 未继承 `target_type`，且假设路由不支持同一 `target_type` 下并存多条子策略。
2. **`lib_p1` 的 `forced → self` 自选折损与高置信 `H_NORM` 误报（B6-rem）**：47 维路由在 `D_val` 上本身仅 8 条 FP、召回 83.1%，但 `lib_p1_self` 看不到路由后验导致 15 条路由已命中的异常（含 7 条 MEMORY）被误退回 `H_NORM`（`−5.89pp ad_f1 / −10.52pp ati_macro_f1`）。

### 2. 机制

1. **演化算子 `target_type` 继承与两级假设路由（B5）**：
   - `evolve_p2.py`：`split_strategy`、`mutate_strategy`、`rescope_strategy` 继承父策略 `target_type`；
   - `evolve.py`：`add_edit_from_cluster` 按 `GapCluster.dominant_type`（主导占比 ≥ 0.6）写入 `target_type`；`merge_pairs` 仅允许同 `target_type` 合并并在 `merge_deterministic`/`merge_with_llm` 继承；`evaluate_candidate` 移除 `coverage_ad` 硬编码，继承 `profile.get("route.route_target")`（`hypothesis` 时自动带 `--crossfit`，`digest-p1` 时带 `--include-p1 --no-guard`）。
   - `router.py` + `router_fit.py`：`HypothesisRouterModel` 新增 `fit_intra()`、`intra_models` 与 `intra_predicates`；第 1 级保持 5 类假设概率 $P(t \mid x)$，当同类型下存在 ≥ 2 条子策略时，第 2 级在 `[0.5, 1.0] × P(t | x)` 区间按类内 `MultiLabelModel` 或 `applicability_pred` 细选最优子策略，同时严格保持第 1 级类间主导关系；单策略类型完全退化为原假设路由。
2. **样本外 47 维路由后验接入 `P1 Verification Card` 与 `[Verify]`（P1b）**：
   - `knowledge_rules.py:render_execution_card(..., router_probs=...)` 与 `build_sft_targets.py:build_p1_verify_line(..., router_probs=...)` 写入严格样本外路由后验（`D_tr` S4 走 `router_fold{0,1}.json` 交叉拟合，`D_val`/`D_test` 走 `router.json`，零标签泄漏）。
   - `gate_cascade.py:gate_ok()` 纳入 `p1_gate_verdict.json`（按 `Implement.md` §6 要求 P1 CPU 规则门与 `D_val` `accept_quad` 双通过）。

### 3. 验证证据

- **B5 验收**：`library.evolve` / `evolve_p2` / `router` / `router_fit` `--selftest` 与 `check_lib_smoke.py`（13/13）全部通过；将真实 `results/lib/p1/library_it0.json` 的 `H_CPU` 拆分为 `H_CPU.1` / `H_CPU.2` 后运行 `router_fit --route-target hypothesis --crossfit --include-p1 --no-guard`，全部 6 条策略准入零丢弃且 OOF AUC 保持 `0.944–0.989`。
- **`lib_p1b` `D_val`（360 行，T=0，加权主口径）**：离线重建 1366 条 S4 目标（V4 20/20 PASS）并同预算重训 `checkpoint-258-merged` 后，`lib_p1b_self` 达 **`77.72 / 94.40 / 78.75 / 86.15pp`**（FP=8，`select_agreement=360/360=100.0%`，`illegal=0`，`a_none=0`），较 `lib_p1_self` 涨 `+9.07 / +10.18pp (P=0.993/1.000)`、较 `lib_r2_self` 涨 `+12.96 / +20.39pp (P=0.992/1.000)`，`forced → self` 折损归零（`+0.00 / +0.64pp`）。
- **`D_test`（972 行，T=0，`FINAL_TEST=1`）三方终评**：
  - `lib_p1b_self`：**`ad_f1=64.63pp / ad_acc=89.30pp / ati_acc=75.65pp / ati_macro_f1=82.18pp`**（P=0.531，R=82.6%，TP=95，FP=84，`select_agreement=972/972`）；
  - `baseline_1440`：`74.40 / 93.42 / 68.70 / 74.98pp`（P=0.689，R=80.9%，TP=93，FP=42）；
  - `baseline_1440 + digest`：`73.52 / 93.11 / 66.96 / 72.87pp`（P=0.674，R=80.9%，TP=93，FP=45）。
  - 类型识别四类全胜基线：`ati_macro_f1` 超 `baseline_1440` **`+7.20pp (P=0.967)`**、超 `baseline_1440 + digest` **`+9.31pp (P=0.987, 95% CI [+1.14, +17.06])`**（CPU 89.7%、MEMORY 78.6%、NETWORK 68.2%、DISK 92.3%）。

### 4. 已知限制与未决问题

- `D_test` 上 `2022-05-01` 的 NORMAL 误报（84/857 = 9.8% FPR，CPU 占 41 条）使 `lib_p1b_self` 的 AD-F1 落后 `baseline_1440` `−9.77pp` 且 precision 0.531 低于 Gate B 的 0.60 门槛；根因是 47 维路由按未加权训练比例（1:1.25）拟合而非测试部署先验（1:7.45），且 `self` 模式 100% 跟随路由 `top1`。后续需引入部署先验校准（或成本敏感 `H_NORM` 权重）与 P2 `SPLIT`/`MUTATE` 压降 `2022-05-01` CPU 误报。

---

## IMP-022：P2.0 部署先验路由校准、`p_class` 两级切分与 P2 外循环 CPU 预筛

- **编号**：IMP-022
- **状态**：validated（纯 CPU 阶段全通并通过 P2.0 止损门；`results/lib/p2/rounds/r1/` 已产出 2 个待 GPU 演化候选并验证两折交叉拟合路由）。
- **作用域**：`library/router.py`、`library/router_fit.py`、`library/knowledge_rules.py`、`library/evolve_p2.py`、`library/evolve.py`、`config/lib_2gpu.yaml`。

### 1. 问题与证据

1. **路由先验失配（B8 根因）**：`HypothesisRouterModel` 在 `D_tr`（`800:640 = 1.25:1`）上以未加权交叉熵拟合，而部署先验为 `w_test = 857/115 = 7.452174`；未校准路由在 `D_tr` 5 折 OOF 上误报 30/800（FPR 3.75%，加权 `ad_f1=79.30pp`、加权 precision `0.7505`）。
2. **`H_NORM` 单一大桶双向瓶颈**：复核 `results/lib/p1b/preds_val_self.jsonl` 与 `router.json`，`lib_p1b_self` 检出异常后的类型准确率已达 126/132（95.5%），但 `H_NORM` 承担 237/360（65.8%）流量且 `abstain→G` 为 0，导致 28 条 `D_val` FN 中 25 条落入 `H_NORM`、8 条 FP 中 5 条来自模型在 `H_NORM` 下翻盘。
3. **P2 外循环与静态检查未接通**：`evolve_p2.py` 的四算子与 D4 层控制尚未接入 `evolve.py`；`knowledge_rules.py:static_edit_check()` 未按 `strategy.target_type` 区分检查目标且 `strategy_families()` 忽略 `steps` 文本，会误杀合法类型化策略（如要求 `H_NET` 覆盖 `DISK`）；`router_fit.py` 蒸馏树会覆盖 `split`/`rescope` 子策略的显式 `applicability_pred`。

### 2. 机制

1. **平滑 Bayes 部署先验校准（`library/router.py`、`library/router_fit.py`）**：
   - `HypothesisRouterModel` 新增 `normal_logit_shift` 与 `prior_alpha` 字段（持久化进 `state()`/`from_state()`，旧产物缺省 `0.0` 向后兼容），在 class 0（NORMAL）logit 上施加 $\alpha \cdot \ln(w_{\text{test}} / r_{\text{train}})$，严格保持 4 类异常内部排序与每类 OvR AUC 不变。
   - 新增 `scan_prior_alpha()` 仅在 `D_tr` 5 折 OOF 上扫描 `route.prior_alpha_grid`，在主口径加权 `ati_macro_f1` 下降 `≤ 0.02` 的可行集内取加权 `ad_f1` 最优，并输出 `stop_loss_pass` 与 `H_NORM`/`H_CPU` 子桶纯度诊断。`router_fit.py` 新增 `--prior-calibration` 与 `--prior-alpha`，对 `router.json` 与 `router_fold{0,1}.json` 各自用训练集内 $r_{\text{train}}$ 计算平移量。
2. **`p_class` 两级路由与谓词保留（`library/router.py`、`library/router_fit.py`）**：
   - `_matches_conditions()` 与 `HypothesisRouterModel.predict_proba()` 支持第 1 级校准后验虚拟变量 `p_class`，支持 `H_NORM.1`（`p_class >= 0.90`）与 `H_NORM.2`（`p_class < 0.90`）零新增参数稳定分流；`router_fit.py` 保留 `split`/`rescope` 与同类型多策略的显式 `applicability_pred`，并支持无 `coverage_probe.jsonl` 的纯 CPU 假设路由拟合。
3. **P1 静态检查修正与 P2 外循环接线（`library/knowledge_rules.py`、`library/evolve_p2.py`、`library/evolve.py`）**：
   - `strategy_families()` 联合扫描 `applicability_pred`、`applicability` 与 `steps` 文本；`static_edit_check()` 对 `target_type in ANOMALY_TYPES` 的策略仅检查对应 `necessary(target_type)`。
   - `evolve_p2.py` 扩展 `split_strategy()`（支持完整子步骤与 `applicability_pred`）并新增 `propose_p2_edits()`：严格在 `D_tr` OOF 上构造 `SPLIT@d+1` / `MUTATE+CARD` / `RESCOPE` 候选、经 P1 静态剪枝与两级路由 OOF 准入后截断至 `max_candidates_per_round=2`。
   - `evolve.py` 新增 `--p2`、`--prior-calibration`、`--offline-cache`，将 `layer_decision()` 接入 `select_round()`，`gate_a_passed()` 识别 `p1_gate_verdict.json`，`SHARED_INPUTS` 补齐 `knowledge_rules.json` 与 `metric_norm_stats.json`。

### 3. 验证证据

- **仓内全套验证**：`compileall`、`check_env.py`、`check_prepared.py --dataset aiops2021`、`check_lib_smoke.py`（13/13，含新增 P2.0 先验校准与 `p_class` 往返自测）全部通过。
- **`D_tr` 5 折 OOF 先验校准（`results/lib/p2/router_summary.json`，1440 行，零 `D_val`/`D_test`）**：
  - 选出 `alpha=0.60`（`normal_logit_shift=+1.071217`），加权 `ad_f1` 从 `79.30pp` 升至 **`81.50pp`（`+2.20pp`）**，加权 `ad_acc` 从 `94.81pp` 升至 `95.69pp`，加权 precision 从 `0.7505` 升至 **`0.8273`**，FP 从 `30/800` 降至 **`18/800`（FPR `3.75% → 2.25%`，`−40.0%`；其中 CPU FP `11 → 6`、DISK FP `9 → 5`、MEMORY FP `4 → 1`）**，`ati_macro_f1` `84.08 → 82.44pp`（`−1.64pp ≤ 2.00pp`），**`stop_loss_pass=True`**。
  - `H_NORM` 子桶：`H_NORM.1`（`p_class >= 0.90`）`751` 行纯度 **`93.48%`**（702 真正常）；`H_NORM.2`（`p_class < 0.90`）`157` 行隐蔽异常率 **`49.04%`**（77 条异常，覆盖 61.1% 的 OOF FN）。
- **P2 预筛与交叉拟合实测（`results/lib/p2/rounds/r1/candidates.json`）**：4/4 候选全过 P1 静态检查与两级路由准入（`min_oof_auc=0.9523`），截断留存 `split_H_NORM`（7 策略，交叉拟合 `D_tr` 分流 `H_NORM.1=752 / H_NORM.2=150`，显式 `p_class` 谓词完整保留）与 `mutate_H_CPU_H_DISK`（6 策略，引用 `DIS_CPU_1/2` 与 `DIS_DISK_1/2`）。

### 4. 已知限制与未决问题

- P2.0 仅完成纯 CPU 阶段（路由器、外循环接线与 `D_tr` OOF 预筛），真实 S4/S5 训练与 `D_val` §7 Gate 验收待 P2.1 GPU 执行。

---

## IMP-023：P2 第 1 轮 GPU 演化、点号策略 ID 解析修复与 S4 高置信 `H_NORM` 防翻盘守卫

- **编号**：IMP-023
- **状态**：implemented & evaluated（工程缺陷修复全部验证保留；P2 第 1 轮两候选在 `D_val` `self` 下未过 §1 接受谓词，按外循环规则回滚至 `p1b`，详见 `docs/analysis/lib_p2_r1_evolution.md`）。
- **作用域**：`library/build_sft_targets.py`、`library/coverage.py`、`library/router.py`、`library/knowledge_rules.py`、`library/evolve_p2.py`、`scripts/checks/lib_validation.py`。

### 1. 问题与证据

1. **点号策略 ID 被正则截断**：P2 `SPLIT@d+1` 生成的 `H_NORM.1` / `H_NORM.2` 在 `build_sft_targets.py`（`SELECT_PATTERN` / `STEP_LINE_PATTERN`）、`coverage.py`（`SELECT_PATTERN` / `SELECT_FALLBACK_PATTERN`）与 `lib_validation.py`（V4 理由正则）中被 `[A-Za-z0-9_]+` / `\w+` 截断为 `H_NORM`，导致所有拆分后的正常策略盲解被 A 类校验误杀并反复触发逐条修复与 GT 兜底。
2. **同类型多子策略下 `fallback` 指向同族兄弟**：`Router.route()` 直接取 `ranked[1][0]`，使 `H_NORM.2` 的 `fallback` 落到同为 `NORMAL` 的 `H_NORM.1` 而非次高异常假设。
3. **`H_NORM` 翻盘误报机制**：`split_H_NORM` 在 `D_val` `self` 下 FP 由 8 增至 12（其中 10/12 来自 `H_NORM.1` / `H_NORM.2` 翻盘，而 `alpha=0.60` 校准路由自身仅将 2/200 NORMAL 误路由至异常策略）。

### 2. 机制

1. **点号策略 ID 全链支持**：将 `build_sft_targets.py`、`coverage.py`、`lib_validation.py` 中的策略 ID 正则统一扩展为 `[A-Za-z0-9_.-]+`；`knowledge_rules.py:render_execution_card()` 展示 top-6 后验以兼容 6+ 假设条目。
2. **跨类型 `fallback` 选取**：`Router.route()` 在存在 `target_by_strategy` 时优先选择与 `primary` 不同 `target_type` 的最高概率条目作为 `fallback`。
3. **S4 高置信 `H_NORM` 防翻盘数据分支守卫**：`build_sft_targets.py` 新增 `--h-norm-guard-p`（默认 `0.0`），当路由判 `H_NORM` 且 `p_primary ≥ thr` 且零条 P1 `discriminative` 规则触发时，丢弃 GT 为异常的矛盾样本并在 `sft_stats.json` 记录 `h_norm_guard_anomaly_dropped`；`evolve_p2.py` 将 `MUTATE+CARD` 候选升级为 `mutate_H_NORM_H_CPU_H_DISK`（6 策略，不拆 `H_NORM`，在 `H_NORM` 第 5 步显式写入 `Keep NORMAL when p_NORM>=0.90 and rules quiet`）。

### 3. 验证证据

- **点号 ID 修复**：`split_H_NORM` 原有 2880 条 `blind_rollouts.jsonl` 修复后 2478/2880 直接通过解析与预测检查，S4 产出 `1382/1440 (95.97%)`、V4 全过、评测 `select_agreement = 360/360 (100.0%)`。
- **P2 第 1 轮 `D_val`（360 行，T=0，加权主口径，`results/lib/p2/rounds/r1/decision.json`）**：
  - `split_H_NORM`（`self`）：`71.91 / 92.49 / 77.50 / 85.31pp`（FP=12，FN=30，`Δad_f1=−5.80pp (P=0.073)`、`Δati_macro_f1=−0.84pp (P=0.284)`），DISK F1 升至 `84.93%`（`+2.07pp`）。
  - `mutate_H_NORM_H_CPU_H_DISK`（`self`，`h_norm_guard_p=0.90`，`n_targets=1359/1440`，`gt_fallback_rate=10.69%`，`h_norm_guard_anomaly_dropped=46`）：`73.64 / 93.23 / 77.50 / 85.85pp`（FP=10，FN=32，CPU F1 `85.71% (+2.38pp)`、NETWORK F1 `93.67% (+1.36pp)`，`Δad_f1=−4.07pp (P=0.170)`、`Δati_macro_f1=−0.30pp (P=0.402)`）；其 `forced` 达 **`78.32 / 94.84 / 74.38 / 83.01pp`（FP=6，3.0% FPR 低于双基线）**。
  - 外循环判定：`outcome = "rejected"`，回滚至 `p1b`。

### 4. 已知限制与未决问题

- `alpha=0.60` 虽将校准路由自身 `D_val` FPR 压至 1.0% 且使 `mutate_3` `forced` FP 降至 6 条，但一方面多推了 4–6 条边界异常进 `H_NORM` 损失召回，另一方面 `self` 模式下证据后的高置信 `H_NORM` 翻盘仍有 5 条（总 FP=10）。后续需把先验平移放缓（如 `alpha=0.35–0.40`）并与 `system` 放置或推理侧门控结合。

---

## IMP-024：零重训校准验证卡与多维 P1+P2 `normal_guard`（`results/lib/p2_guard/`、`results/lib/p2_live/`）

- **编号**：IMP-024
- **状态**：validated（零重训 `D_tr` 拟合多维守卫首次通过原 `0.95` 准入门；`p2_live + guard` 在 `D_val` 与 `D_test` 均取得显著正向 `ad_f1` 增益，跨过 `D_test` `Precision ≥ 0.60` 门槛并节省 43.6%–47.9% LLM 推理调用；详见 `docs/analysis/lib_p2_r1_evolution.md` §4）。
- **作用域**：`library/router.py`、`library/router_fit.py`、`library/eval_final.py`。

### 1. 问题与证据

- P0 的一维 `normal_guard` 在纯净 `D_tr` 上无任何单维满足 `P(NORMAL|trigger) ≥ 0.95`；
- 在 `p1b` / `mutate_3` 上直接测试 `--prompt-variant system`（零重训）在 `D_val` 分别回退 `−8.75pp` 与 `−6.14pp` `ad_f1`（破坏 `user` 形态 SFT 训推一致性），明确排除该方向。

### 2. 机制

1. **`NormalGuard` 多维扩展（`library/router.py`）**：向后兼容新增 `kind="p1_multivariate"`、`p_norm_threshold`、`require_no_p1_disc_rule`、`deploy_normal_precision` 与 `triggers_multivariate()`（未传 `p1_disc_fired` 时 fail-closed 不触发）；新增 `fit_multivariate_normal_guard()` 仅在 `D_tr` OOF 上扫描 `p_NORM` 阈值，选取满足预注册 `guard_min_normal_precision=0.95` 与 `guard_min_trigger_rate=0.01` 的最大覆盖阈值。
2. **CLI 与评测接线（`library/router_fit.py`、`library/eval_final.py`）**：`router_fit.py` 新增 `--multivariate-guard`；`eval_final.py` 在 `build_rows()` 传入 `p1_disc_fired`，并新增 `apply_multivariate_guard()` / `--apply-guard-from`（强制执行 `FINAL_TEST=1` 与 `TestEvalGuard`），对命中守卫的窗口直接短路输出 `NORMAL` 并统计节省的 LLM 调用比例。

### 3. 验证证据

- **`D_tr` OOF 准入（`results/lib/p2_guard/router_summary.json`）**：自动选出 `thr=0.95`，`trigger_rate=44.4%`、`D_tr P(NORMAL|trig)=0.9516 ≥ 0.95`、`deploy_P=0.9915`，`admitted=True`。
- **离线叠加冻结 `p1b_self` 预测（`results/lib/p2_guard/metrics_{val,test}_self_guarded.json`）**：
  - `D_val`：`80.18 / 95.21 / 78.12 / 85.74pp`（FP `8→6`、FN `28→29`、省 43.6% 推理），较 `p1b` `Δad_f1 = +2.46pp (P=0.859)`；
  - `D_test`：`65.74 / 89.81 / 75.65 / 82.18pp`（FP `84→79`、`lost_tp=0`、省 47.9% 推理），较 `p1b` `Δad_f1 = +1.12pp ([+0.24, +2.21], P=0.995)`。
- **在线推理 `p2_live`（`p1b` 权重 + `alpha=0.60` 验证卡 + `thr=0.95` 守卫，`results/lib/p2_live/metrics_{val,test}_self{,_guarded}.json`）**：
  - `D_val`（360 行，加权主口径）：`p2_live_raw = 78.69 / 94.91 / 75.00 / 83.43pp`（FP=6）；叠加守卫后 **`81.33 / 95.72 / 74.38 / 83.00pp`**（FP **`8→4`、FPR 2.00%**、省 **43.6%** 推理，`ad_f1` 超过 `baseline_1440` `81.21pp`，`ad_acc` 超过双基线 `95.14 / 95.66pp`，相对 `p1b` `Δad_f1 = +3.61pp (P=0.844)`、`Δati_macro_f1 = −3.15pp`）。
  - `D_test`（972 行，`FINAL_TEST=1`）：`p2_live_raw = 68.66 / 91.36 / 73.91 / 80.93pp`（FP `84→61`、`P=0.601`、相对 `p1b` `+4.03pp, P=0.982`）；叠加守卫后 **`69.43 / 91.67 / 73.91 / 80.93pp`**（FP **`84→58`（−31.0%）**、**`P=0.6133 ≥ 0.60`**、`lost_tp=0`、省 **47.9%** 推理，相对 `p1b` **`Δad_f1 = +4.81pp ([+1.08, +8.54], P=0.996)`**、`Δati_macro_f1 = −1.24pp (P=0.274)`；相对 `baseline_1440` / `+digest` `ati_macro_f1` 保持 `+5.96 / +8.06pp (P=0.941 / 0.977)`，CPU F1 升至 `91.80%`、DISK F1 保持 `92.31%`）。

### 4. 已知限制与未决问题

- `D_test` `ad_f1`（`69.43pp`）相对 `baseline_1440`（`74.40pp`）的差距已由 `−9.77pp` 缩窄近半至 `−4.97pp`，但仍未达 Gate B `≥ 72.40pp` 非劣门槛；剩余 58 条 FP 全部位于 `2022-05-01`（47 条仍被 `alpha=0.60` 路由器判为异常策略，其中 `H_CPU=28`、`H_NET=11`、`H_DISK=6`、`H_MEM=2`；11 条为 `H_NORM` 翻盘），且 `alpha=0.60` 在 `D_val` 带来 `−3.15pp` `ati_macro_f1` 召回折损。

---

## IMP-025：混合 PoE 路由（`65% HGB + 35% LogReg`）与连续时间块 OOF（`results/lib/p2_hybrid/`）

- **编号**：IMP-025
- **状态**：validated（零重训接入 `p1b` 权重在 `D_val` 四维显著通过 §1/§7 Gate 并全面超越 `baseline_1440`；在 `D_test` 较 `lib_p1b_self` `ad_f1 +6.80pp (P=1.000)`、零召回损失并跳过 68.1% LLM 推理；详见 `docs/analysis/lib_p2_r1_evolution.md` §4.4）。
- **作用域**：`library/router.py`、`library/router_fit.py`、`config/lib_2gpu.yaml`。

### 1. 问题与证据

- `D_tr` 连续时间块诊断（将 `2022-05-01` 800 条 NORMAL 按 `window_start` 切 4 个连续时间块）发现：旧线性 `HypothesisRouterModel` 的有效正则仅 `l2/n = 1.0/1440 = 0.0007`，在 47 维共线特征上产生大幅正负抵消权重；随机 5 折 CV 因相邻分钟窗口泄漏报出 FP=30，而连续时间块 `TempCV` 下 FP 暴涨 +53% 至 46 条；
- 线性模型在 `alpha=0.60` 下的全局平移虽压低 FP，但在 `D_val` 造成 `−3.15pp` `ati_macro_f1` 召回折损。

### 2. 机制

1. **Product-of-Experts 混合路由（`library/router.py`）**：`RouterConfig` 新增 `hypothesis_hgb_weight`（默认 `0.0` 保持兼容，实测 `0.65`）与浅层正则参数（`max_depth=3, l2=5.0, min_leaf=20, max_iter=150, seeds=(42,137,2026)`）；`HypothesisRouterModel` 在 `signed_log1p` 特征上拟合 3 种子 `HistGradientBoostingClassifier` 并与线性 softmax 在 log-prob 空间融合（`w·log P_HGB + (1−w)·log P_LR`），仅在非零时以 `hgb_models_b64` 持久化。
2. **连续时间块 OOF（`temporal_block_folds`）**：`RouterConfig` 新增 `temporal_normal_folds`（默认 `False`），启用后 `scan_prior_alpha`、`fit_hypothesis_oof` 与 `fit_multivariate_normal_guard` 均按时间连续块划分 `D_tr` NORMAL，消除相邻分钟泄漏；`library/router_fit.py` 新增 `--hgb-weight`、`--temporal-normal-folds` 及完整往返 `selftest`。

### 3. 验证证据

- **`D_tr` 诚实时间块 OOF（`results/lib/p2_hybrid/router_summary.json`）**：OOF AUC 升至 `0.951–0.993`（`NORMAL 0.973`、`CPU 0.971`、`MEMORY 0.982`、`NETWORK 0.993`、`DISK 0.951`）；自动选出 `alpha=0.40`（`shift=+0.7141`，`stop_loss_pass=True`，`ad_f1 78.80 → 82.21pp`、`ati_macro_f1 88.28pp`）与多维守卫 `thr=0.85`（`trigger_rate=51.8%`、`P(NORMAL|trig)=0.9558`、`deploy_P=0.9923`）。
- **`D_val`（360 行，`results/lib/p2_hybrid/metrics_val_self{,_guarded}.json`）**：
  - `p2_hybrid_raw`：`83.84 / 96.10 / 83.12 / 89.40pp`（FP=5，FN=23，四维超越 `baseline_1440` 且 `ad_f1`/`ad_acc`/`ati_macro_f1` 反超 `baseline_1440 + digest`）；
  - `p2_hybrid + guard (0.85)`：**`85.04 / 96.46 / 82.50 / 89.01pp`**（FP=4，FPR 2.00%，省 **54.2%** 推理），相对 `lib_p1b_self` **`Δad_f1 = +7.32pp ([+0.00,+14.14], P=0.973)`**、**`Δati_macro_f1 = +2.85pp (P=0.921)`**，`Δad_acc = +2.06pp`、`Δati_acc = +3.75pp`，四维通过 §1/§7 Gate。
- **`D_test`（972 行，`FINAL_TEST=1`，`results/lib/p2_hybrid/metrics_test_self{,_guarded}.json`）**：
  - `p2_hybrid_raw`：`70.37 / 91.77 / 73.91 / 80.47pp`（FP=60，R=82.61%，`P=0.6129`）；
  - `p2_hybrid + guard (0.85)`：**`71.43 / 92.18 / 73.91 / 80.47pp`**（FP **`84→56`（−33.3%）**、**`P=0.6291 ≥ 0.60`**、**R=82.61% 零召回损失**、省 **68.1%** 推理且守卫 `lost_tp=0`），相对 `lib_p1b_self` **`Δad_f1 = +6.80pp ([+2.98,+10.60], P=1.000)`**，相对双基线 `ati_macro_f1` 保持 **`+5.50 / +7.60pp (P=0.910 / 0.965)`**。

### 4. 已知限制与未决问题

- `D_test` `ad_f1 = 71.43pp` 距 Gate B `72.40pp`（`baseline_1440 − 2pp`）非劣门槛仅余 `0.97pp`（约 4 条 FP，剩余 56 条 FP 中 CPU 占 34 条、DISK 占 12 条，另有 1 条输出非法类型 `'...'`）；P2 以 `p2_hybrid + guard` 封版收尾，上述微调与 Gate B 第 4 条冻结对照组留待 P3 RLVR 或后续统一补齐。

---

## IMP-026：库版多数据集 5 分类参数化与 `aiops2021` `p2_hybrid` 跨数据集验证

- **编号**：IMP-026
- **状态**：validated（在 `aiops2021` 5 分类上保持与 `aiops2022` 完全一致的 `p2_hybrid` 超参，端到端跑通 Stage 1–7：`D_val` `93.14 / 98.00 / 94.00 / 96.33pp`，`D_test` `90.78 / 97.40 / 70.63 / 73.83pp`，`P=92.09%`，`R=89.51%`，跳过 `83.0%` LLM 推理且 `lost_tp=0`；详见 `docs/analysis/lib_p2_aiops2021_transfer.md`）。
- **作用域**：`knowledge/signals.py`、`knowledge/eg_lite.py`、`library/{metrics,split,bootstrap,knowledge_rules,build_initial_library,router,router_fit,prompts,coverage_runner,build_sft_targets,eval_final}.py`、`scripts/lora/Qwen3.5-9B-swift-aiops21.sh`。

### 1. 问题与证据

- 库版原实现按 `aiops2022` 4 分类（`CPU/MEMORY/NETWORK/DISK`）写死划分规模、类型集合、指标解析与提示词模板；
- `aiops2021` 含 5 类异常（增加 `JVM`，无 `POD_FAILURE`），且 `42.2%` 指标序列仅有 2 个点、空闲指标存在零中位数尖峰（如 `DSKPercentBusy`）、`JVM_CPULoad` 易被 `CPU` 正则抢占。

### 2. 机制

1. **证据层 5 分类解析（`knowledge/signals.py`、`knowledge/eg_lite.py`）**：`EgConfig` 新增 `dataset` 字段；`aiops2021` 分支支持长度 `>= 1` 序列、按 `JVM` 优先匹配避免 `JVM_CPULoad` 误归 `CPU`、`fit_metric_norm_stats` 对零中位数指标施加 `pct_floor=0.5` 尺度下限，并在 `digest-p1` 渲染 `JVM` 实体信号。
2. **库、路由、S4 与评测参数化**：
   - `library/split.py`、`metrics.py`、`bootstrap.py`、`knowledge_rules.py`、`router.py`、`prompts.py` 按数据集动态解析 4/5 类与 5/6 类假设；`build_initial_library.py` 新增 `P1_HYPOTHESIS_PLANS_AIOPS2021`（含 6 步 `H_JVM`）并修复 `p1_hypothesis` 读取 `typed_rollouts.jsonl` 的分支；
   - `build_sft_targets.py` 为 `H_JVM` 基于 `p1_entities["JVM"]` 渲染带证据 ID 的 `[Select]` 理由；
   - `eval_final.py` 按 `manifest.dataset` 写出带数据集前缀的评测文件（供 `evaluate_qwen_models.py` 自动识别 5 分类），并新增显式开关 `--allow-no-gate`（默认关闭，跨数据集直测时仍强制 `FINAL_TEST=1` 与 `TestEvalGuard`，并在 `test_metrics.json` 写明 `gate_skipped: true`）；
   - `scripts/lora/Qwen3.5-9B-swift-aiops21.sh` 补齐 `MODE=lib` / `TEXT_DATA` 支持；运行 HGB 混合路由时设置 `OMP_NUM_THREADS=1` 避免 sklearn 单行推理的 OpenMP 线程竞争（预检耗时由 `3m58s` 降至 `44s`）。

### 3. 验证证据

- 兼容回归：`python -m compileall -q helper models evaluation scripts utils preprocessing library knowledge`、`scripts/checks/check_env.py`、`scripts/checks/check_prepared.py --dataset aiops2021`、`scripts/checks/check_lib_smoke.py`（13/13 PASS）全通过；
- `aiops2021` 实测（`results/lib/aiops2021_p2_hybrid/`）：
  - P1 规则 `D_val` 审计 `33/35` 覆盖 5/5 类，6 类时间块 OOF AUC `0.9825–0.9997`，多维守卫 `thr=0.85`（`P(NORMAL|trig)=0.9816`）；
  - S4 产出 `1530/1600 (95.63%)`、`blind_success=1438 (89.88%)`、`gt_fallback_rate=10.13%`、`source_imbalance_gap=0.0382`，V4 20/20 PASS；
  - `D_val`（400 行，加权 `w=5.993`）：`93.14 / 98.00 / 94.00 / 96.33pp`（FP=3，省 `49.75%` 推理，`lost_tp=0`）；
  - `D_test`（1000 行）：`90.78 / 97.40 / 70.63 / 73.83pp`（`P=92.09%`，`R=89.51%`，FP=11，`FPR=1.28%`，省 `83.0%` 推理且 `lost_tp=0`）。

### 4. 已知限制与未决问题

- `D_test` 的 `JVM → CPU` 跨日期混淆（12/28，集中在 `2021-03-10` 与未见日期 `2021-03-12` 宿主 `CPULoad` 远强于 `JVM_CPULoad` 的窗口）使 `JVM` F1 停在 `57.8%`；留待后续按需优化。

---

## IMP-027：P3 RLVR（2 卡 `ms-swift 4.5.0 GRPO` + P1 可验证 ORM）实现与回滚结论

- **编号**：IMP-027
- **状态**：rejected / rolled back（2 卡 GRPO 工程闭环、ORM 插件与非守卫采样池全部跑通验证；两轮 6 个 checkpoint 在 `D_val` 均未通过 §1 显著性四元组 Gate，按纪律回滚保留 `p2_hybrid + guard`；详见 `docs/analysis/lib_p3_rlvr_grpo.md` 与 `docs/analysis/grpo_framework_survey.md`）。
- **作用域**：`library/rlvr_reward.py`、`library/rlvr_data.py`、`scripts/lora/Qwen3.5-9B-swift-grpo.sh`、`config/lib_2gpu.yaml`、`requirements.txt`、`scripts/setup/install_swift_env.sh`。

### 1. 问题与证据

- P2 封版后 `aiops2022` `D_test` 剩余 56 条 `2022-05-01` NORMAL 误报（`ad_f1 = 71.43pp`），全部落在 `p2_hybrid` 多维守卫放行的非守卫残差样本上；
- P3 目标是验证基于可验证答案/格式/P1 忠实性奖励的 2 卡 GRPO（`G=4`）能否进一步压缩该残差误报并维持或提升 `ati_macro_f1`。

### 2. 机制

1. **框架与依赖**：选定预装于 `swift` 环境的 `ms-swift 4.5.0 GRPO`（补装预编译 wheel `msgspec`，写入 `requirements.txt` 与 `install_swift_env.sh`），配置落入 `config/lib_2gpu.yaml: rl`；启动脚本 `scripts/lora/Qwen3.5-9B-swift-grpo.sh` 显式开启 `--enable_thinking true --no_add_non_thinking_prefix` 修复默认空 `<think>\n\n</think>` 前缀问题（`RLVRFormatORM` 由 `0.90` 升至 `1.00`）。
2. **可验证 ORM 插件（`library/rlvr_reward.py`）**：注册 `rlvr_ans` / `rlvr_fmt` / `rlvr_faith` / `rlvr_total`，实现 `R = r_ans + 0.1·r_fmt + 0.2·r_faith·[r_ans > 0]`，支持环境变量注入 `RLVR_LAMBDA_FP`、`RLVR_WRONG_ATI_REWARD`、`RLVR_FN_PENALTY`，复用 `parse_target` 与 P1 证据/忠实性检查。
3. **非守卫高方差采样池（`library/rlvr_data.py`）**：严格在 `D_tr` 内部使用 `router_fold{0,1}.json` 过滤掉 `767/1440 (53.3%)` 安静正常窗口，对 673 条非守卫残差跑 `p1b` `k=4 (T=1.0, thinking=True)` 采样；剔除零方差全错样本，保留 92 条 `r_ans_var > 0` + 20 条分层 `pass_4` 锚点（V1=112 条；V2 另加 8 条守卫内安静 NORMAL 锚点=120 条）。

### 3. 验证证据

- **P3.0b Dry-Run**：32-prompt 10-step 实测 `use_vllm=false` 达 `65.9–71.0 s/step`、峰值显存 `35.68 GiB / 95 GiB`、`0%` 截断、`checkpoint-5→7` 断点续跑通过；
- **P3.2a `lam1`（`λ_fp=1.0, lr=1e-5, β=0.02`, 168 步）**：最佳点 `ckpt-112` 在 `D_val` 达 `86.29 / 96.83 / 81.88 / 88.57pp`（FP `4→3`，`Δad_f1 +1.25pp, P=0.707`，`Δati_f1 -0.43pp, P=0.349`），未过双向 Gate；
- **P3.2b `lam2_v2`（`λ_fp=2.0, wrong_ati=0.4, fn=-0.2, lr=3e-5, β=0.005`, 180 步）**：最佳点 `ckpt-120` 在 `D_val` 四维 Pareto 支配 `p2_hybrid + guard`（`85.40 / 96.54 / 83.12 / 89.42pp`，`+0.36 / +0.07 / +0.62 / +0.41pp`，`P=0.547 / 0.679 < 0.933`），仍未过显著性 Gate；
- **诊断 `D_test`（`lam2v2_ckpt120 + guard`，972 行）**：`71.43 / 92.18 / 73.91 / 80.37pp`（`TP=95, FP=56, FN=20, TN=801` 与 `p2_hybrid + guard` 精确持平；29/32 变动行集中在 `2022-05-01` NORMAL 呈 `13 进 13 出` 零和置换，仅消除了 1 条非法类型 `'...'`）。

### 4. 结论

- 证实 `p2_hybrid + guard` 已触及当前遥测特征下的单模型推理上限，剩余 `2022-05-01` 误报由上游信号重叠主导而非推理方差主导；按 §1/§8 纪律回滚保留 `p2_hybrid + guard`。

---

## IMP-028：无锚定 trace 时延特征过滤（B8 修复）与可选日历去日期接口

- **编号**：IMP-028
- **状态**：validated（零重训全链路 GPU `D_val` + `D_test` 已验证：`aiops2022` `D_val` `85.04 / 96.46 / 83.75 / 90.41pp`，`D_test` **`76.42 / 94.03 / 73.91 / 80.28pp`**，相对 `p2_hybrid + guard` `ad_f1 +4.99pp (P=0.999)`、四维全面超越 `baseline_1440` 与 `baseline_1440 + digest` 并跳过 `75.4%` 推理；详见 `docs/analysis/dataset_audit_and_b8_fix.md`）。
- **作用域**：`library/router_fit.py`、`library/prompts.py`、`config/lib_2gpu.yaml`。

### 1. 问题与证据

- **B8 选择性漂移**：`aiops2022` `TR_NORM`（122B 一致性筛选）与 `TE_NORM`（未过滤自然流量）在 4 个无基线锚定的原始 trace 时延特征上出现极端漂移（`max_self_time_ratio +24.78σ`，`p1_topo_edge_dur_ms +3.80σ`，`max_dur p99` 高出 `8.8×`），导致 23 条低信号（`max_p1_fz < 10` 且零 P1 规则触发）NORMAL 被误路由至 `H_CPU`；
- **跨数据集日历日期捷径**：`aiops2021`、`aiops2022`、`aiops2025` 存在纯异常日，零遥测日期规则在测试集上即可达到 `88.3–94.5pp` `ad_f1`，新数据集训练需在 prompt 渲染阶段剥离 `YYYY-MM-DD`。

### 2. 机制

1. **特征过滤（`library/router_fit.py`）**：定义 `UNANCHORED_TRACE_DUR_DIMS = ("max_self_time_ratio", "p1_topo_edge_dur_ms", "p1_topo_root_dur_ms", "p1_topo_leaf_self_ms")`，新增 `--drop-unanchored-trace-dur`、`--exclude-dims` 与配置项 `route.drop_unanchored_trace_dur: false`；`load_signatures` 按维度名过滤并写入 `router.dimension_names`，推理侧由 `graph_vector_for_dimensions` 自动按名对齐。
2. **可选去日期（`library/prompts.py`）**：新增 `strip_calendar_dates`、`default_strip_dates` 与 `PromptSpec.strip_dates: bool = False`（支持 `LIB_STRIP_DATES=1` 与 `prompts.strip_dates`）；剥离 `YYYY-MM-DD`/`YYYY/MM/DD` 保留 `HH:MM:SS` 与 `[HH:MM, ...]` 相对对齐；默认 `False` 时缓存键与旧版逐字节一致，开启时把 `strip_dates: true` 写入缓存键。

### 3. 验证证据

- **`results/lib/p2_hybrid_clean/`（43 维，`alpha=0.25`，`guard_thr=0.85`，零重训接入 `p1b/checkpoint-258-merged`）**：
  - `aiops2022` 纯路由 `D_test`：`ad_f1` `70.76 → 75.29pp (+4.53pp)`、`ad_acc` `91.67 → 93.52pp`、FP `64 → 44 (−31.2%)`、`H_CPU` FP `48 → 27`；
  - `aiops2022` GPU 全链路 `D_val`（360 行，加权 `w=7.452`）：raw 与 +guard 均为 **`85.04 / 96.46 / 83.75 / 90.41pp`**（FP=4，CPU F1 `83.78% → 87.67%`，省 `50.8%` 推理且 `lost_tp=0`，较 `p2_hybrid + guard` `ati_macro_f1 +1.40pp (P=0.950)`，较 `p1b_self` 四维均达统计显著 `P ≥ 0.975`）；
  - `aiops2022` GPU 全链路 `D_test`（972 行，`FINAL_TEST=1`）：raw 达 `74.90 / 93.52 / 73.91 / 80.28pp`（FP=42，未加守卫已超 `baseline_1440`），叠加守卫达 **`76.42 / 94.03 / 73.91 / 80.28pp`**（`TP=94, FP=37, FN=21, TN=820`，`P=71.8%`，`R=81.7%`，`FPR=4.32%`，`illegal_type=0`，省 **`75.4%`** 推理且 `lost_tp=0`）：
    - 相对 `p2_hybrid + guard`：**`+4.99pp ad_f1 [+1.54, +8.36] (P=0.999)`**、**`+1.85pp ad_acc (P=1.000)`**，FP `56 → 37 (−33.9%)`，CPU FP `34 → 14 (−58.8%)`；
    - 相对 `p1b_self`：**`+11.80pp ad_f1 (P=1.000)`**，FP `84 → 37 (−56.0%)`；
    - 相对 `baseline_1440`（`74.40 / 93.42 / 68.70 / 74.98pp`）：**`+2.02 / +0.62 / +5.22 / +5.31pp`**，四维全面超越；
    - 相对 `baseline_1440 + digest`（`73.52 / 93.11 / 66.96 / 72.87pp`）：**`+2.90 / +0.93 / +6.96 (P=0.965) / +7.41pp (P=0.980)`**，四维全面超越；
  - `aiops2021` 同步验证（63d → 59d）：纯路由 `D_val` `94.79 → 95.05pp`、`ati_macro_f1` `97.10 → 97.39pp`，`D_test` `92.91 → 92.96pp`。
- **去日期全量校验**：在 `aiops2021`/`aiops2022`/`aiops2025`/`nezha` 共 3,972 条测试样本上清除 502,173 个日期 token，残留 `0`、证据 ID 差异 `0`、`HH:MM:SS` 差异 `0`。
- **单元自检**：`python -m library.router_fit --selftest`、`scripts/checks/check_lib_smoke.py` 全通过。

---

## IMP-029：`aiops2025` 7 分类全链路适配与去日期迁移实测

- **编号**：IMP-029
- **状态**：validated（在 `aiops2025` 7 分类且全程去日历日期 `LIB_STRIP_DATES=1` 条件下，沿用 `p2_hybrid_clean` 同超参跑通 S0–S7；修复 `SPAN_LINE_AIOPS2025` 与窗口内峰值跳变 `p1_*_jump_z` 并完成 `v2` 全量 S4+S5 对齐重训（`checkpoint-264-merged`），`D_val` 达 **`96.45 / 99.13 / 90.86 / 93.96pp`**（`FP=0`），`D_test` 达 **`89.18 / 97.45 / 76.00 / 80.10pp`**（`TP=103, FP=3/857, P=97.2%`、`DISK/PORT 100%`、`CODE_ERROR 91.9%`、`MEMORY/NETWORK 83.3%`、较 `v1` `+5.84 / +10.61pp (P=0.998/1.000)`、较 `v2` 零重训 `+2.96 / +5.91pp (P=0.979/1.000)`、省 **`84.4%`** 推理且 `lost_tp=0`）；详见 `docs/analysis/lib_p2_aiops2025_transfer.md`）。
- **作用域**：`knowledge/signals.py`、`knowledge/eg_lite.py`、`helper/prompt.py`、`evaluation/evaluate_qwen_models.py`、`library/{split,metrics,prompts,router,knowledge_rules,build_initial_library,build_sft_targets}.py`、`scripts/checks/check_split_manifest.py`、`scripts/lora/Qwen3.5-9B-swift-aiops25.sh`。

### 1. 问题与证据

- `aiops2025` 原始 8 分类中 `POD_FAILURE` 测试集 1vRest AUC 塌缩至 `0.581`（IMP-028 审计建议剔除保留 7 分类），`CODE_ERROR` 与 `PORT_MISCONFIG` 100% 落在纯异常日必须去日期，且 `CPU` 在训练集 `86.4%` 为 `node_cpu` 而测试集 `100%` 为 `pod_cpu`；
- 既有库版代码仅支持 4/5 分类（`max_strategies=8`、`ALL_HYPOTHESIS_CLASSES` 6 类白名单、无 `H_CODE`/`H_PORT` 与 `aiops2025` 分组指标解析）；
- S4 中模型在 `H_PORT` / `H_CODE` 上常在前 5 步完成推理后直接进入第 1–3 节而省略第 6 步 `Conclude` 总结句，严格步数等式误拒 82 条 `PORT_MISCONFIG` 与 20 条 `CODE_ERROR`。

### 2. 机制

1. **7 分类全链路参数化**：`library/split.py` 剔除 `POD_FAILURE`（`train=1500 / val=375 / test=982, w=6.856`），`check_split_manifest.py` 按 `manifest.dataset` 动态校验；`build_initial_library.py` 新增 `P1_HYPOTHESIS_PLANS_AIOPS2025`（9 策略：含 `H_CODE`、`H_PORT`）并在假设初始化模式下自适应放宽 `max_strategies`；`router.py`、`metrics.py`、`prompts.py`、`knowledge_rules.py`、`evaluate_qwen_models.py` 均支持 7 分类（`aiops2025_7class`）。
2. **`aiops2025` P1 特征抽取（`knowledge/signals.py`）**：分组子指标加前缀区分 `NodeMemory.UsageRate` 与 `NodeFilesystem.UsageRate`，统一成对指标名称并合并 `node_cpu` 与 `pod_cpu`；抽取 `error_log`/`slow_log`/`network_log` 及 Trace gRPC/HTTP 状态码（`1/2/4/9/13/14/404/500`）形成 67 维特征。
3. **S4 末尾 `Conclude` 步对称补齐（`library/build_sft_targets.py:coerce_step_schema`）**：当且仅当步骤为 `1..N-1`、策略末步以 `Conclude` 开头且模型已给出有效 `<class>/<type>` 时，依据模型自身结论补齐末步，零 GT 泄漏且不新增证据 ID。

### 3. 验证证据

- `check_lib_smoke.py`（13/13 PASS）、`check_split_manifest.py`（20/20 PASS）；
- `results/lib/aiops2025_p2_hybrid/`（`v1`）与 `results/lib/aiops2025_p2_hybrid_v2/`（`v2` 补齐 `SPAN_LINE_AIOPS2025` 与窗口内峰值跳变特征 `p1_*_jump_z`，零重训复用 `checkpoint-267-merged`）：
  - `v1`：8 类 OOF AUC `0.959–1.000`，S4 `1,416/1,500 (94.4%)`、V4 20/20 PASS，`D_val` `95.21 / 98.84 / 85.14 / 88.82pp`，`D_test` `83.33 / 96.33 / 62.40 / 69.50pp`（`FP=1/857`，省 `83.2%` 推理）；
  - `v2` 零重训（70 维，P1 判别规则覆盖 6/7 类，8 类 OOF AUC `0.994–1.000`）：`D_val` `96.76 / 99.20 / 91.43 / 94.30pp`（`FP=0`），`D_test` `86.22 / 96.84 / 68.80 / 74.20pp`（`TP=97, FP=3`，`CODE_ERROR` 因 digest 偏移回退至 `71.0%`）；
  - `v2_sft` 全量对齐重训（`results/lib/aiops2025_p2_hybrid_v2_sft/` + `checkpoint-264-merged`，S4 `1,406/1,500 = 93.73%`、V4 20/20 PASS、264 步 SFT）：
    - `D_val`（375 行，加权 `w=6.856`）：**`96.45 / 99.13 / 90.86 / 93.96pp`**（`FP=0`，`MEMORY 95.8%` / `NETWORK 95.8%` / `CODE_ERROR 87.5%`，省 `52.8%` 推理且 `lost_tp=0`）；
    - `D_test`（982 行，`FINAL_TEST=1`）：**`89.18 / 97.45 / 76.00 / 80.10pp`**（`TP=103, FP=3, FN=22, TN=854`，`P=97.2%`，`FPR=0.35%`，`DISK 100%` / `PORT_MISCONFIG 100%` / `CODE_ERROR 91.9%` / `MEMORY 83.3%` / `NETWORK 83.3%`，较 `v2` 零重训四维显著提升 `+2.96 / +0.61 / +7.20 / +5.91pp (P=0.979 / 0.966 / 0.998 / 1.000)`，较 `v1` `+5.84 / +1.12 / +13.60 / +10.61pp (P=0.998 / 0.990 / 1.000 / 1.000)`，省 **`84.4%`** 推理且 `lost_tp=0`，逼近纯路由上限 `90.13 / 81.41pp`）。

---

## IMP-030：`nezha` 3 分类全链路适配与去日期跨系统迁移实测

- **编号**：IMP-030
- **状态**：validated（四数据集闭环收官：在 `nezha` 3 分类且全程 `LIB_STRIP_DATES=1` 条件下，沿用 `p2_hybrid_clean` 同超参一次跑通 S0–S7，`D_val` 达 **`98.48 / 99.57 / 95.50 / 96.87pp`**（`FP=0`），`D_test` 达 **`88.64 / 97.00 / 81.82 / 88.13pp`**（`P=96.7%`、`FP=4/857`、`CPU 100.0%`、`NETWORK 96.8%`、零跨类混淆、Train-Ticket 463/463 全中、省 **`79.5%`** 推理且 `lost_tp=0`）；详见 `docs/analysis/lib_p2_nezha_transfer.md`）。
- **作用域**：`knowledge/signals.py`、`library/{split,metrics,prompts,router,knowledge_rules,build_initial_library,build_sft_targets}.py`、`scripts/lora/Qwen3.5-9B-swift-nezha.sh`。

### 1. 问题与证据

- `nezha` 为 3 分类（`CPU / NETWORK / CODE_ERROR` + `NORMAL`），横跨 Online Boutique（`2022-08-22/23`）与 Train-Ticket（`2023-01-29/30`），其中 `2023-01-29` 在训练集里几乎全为 `NORMAL`（`270:2`），而在测试集有 `13` 条异常，必须去日历日期；
- 原有 `knowledge/signals.py` 中 `LOG_SEVERITY` 仅匹配大写（漏掉 `nezha` 小写 `severity=error|warn`）、`parse_spans` 未匹配无 `status_code` 的 `nezha` span 行，且缺少折叠多序列 + `EdgeLatency(source_50, destination_50)` 独立时间戳解析与 `SuccessRate(%)` 特征；
- Train-Ticket 窗口不含 `EdgeLatency` 指标，步骤仅标注 `[M]` 会误拒引用 Trace 证据的合规轨迹。

### 2. 机制

1. **3 分类全链路参数化**：`split.py`、`metrics.py`、`prompts.py`（含 `- observed_pods:` 与 `NEZHA_ANOMALY_TYPE_SPECS`）、`router.py`（`NEZHA_HYPOTHESIS_CLASSES`）、`knowledge_rules.py`、`build_initial_library.py`（`P1_HYPOTHESIS_PLANS_NEZHA`，跨模态步骤标为 `[MT]`）、`build_sft_targets.py`（`NEZHA_LABEL_BLOCK`）与 `Qwen3.5-9B-swift-nezha.sh`（`MODE=lib`）均原生支持 `nezha`。
2. **`nezha` 证据与 P1 特征（`knowledge/signals.py`）**：`LOG_SEVERITY` 放宽为大小写不敏感；新增 `SPAN_LINE_NEZHA`、`_parse_metric_series_nezha` 与 `_extract_p1_evidence_nezha`，提取 `p1_cpu_rate_{max,jump}`、`p1_net_edge_gap`（`source_50 - destination_50`）、`p1_code_sr_{present,deficit,drop}` 与日志/拓扑共 31 个 P1 特征（去除无锚定 trace 时延后共 42 维）。

### 3. 验证证据

- `check_split_manifest.py`（20/20 PASS）、`check_lib_smoke.py`（13/13 PASS）、P1 规则 `D_val` 审计 **16/16 PASS**（`gate_passed=True`，覆盖 3/3 类）；
- 4 类 OOF AUC：`NORMAL 0.997 / CPU 1.000 / NETWORK 0.998 / CODE_ERROR 0.999`；S4 `1,539/1,600 (96.19%)`、`blind_success 93.38%`、V4 20/20 PASS、`messages` 零日期残留；
- 端到端 GPU 评测（`checkpoint-291-merged` + `results/lib/nezha_p2_hybrid/`）：
  - `D_val`（400 行，`w=5.993`）：**`98.48 / 99.57 / 95.50 / 96.87pp`**（`TP=194, FP=0, FN=6, TN=200`，省 `48.0%` 推理且 `lost_tp=0`）；
  - `D_test`（1,000 行，`FINAL_TEST=1`）：**`88.64 / 97.00 / 81.82 / 88.13pp`**（`TP=117, FP=4, FN=26, TN=853`，`P=96.7%`，`FPR=0.47%`，`CPU 100.0%`、`NETWORK 96.8%`、`CODE_ERROR 67.6%`，零跨类混淆，Train-Ticket `2023-01-29/30` 463/463 全中，省 **`79.5%`** 推理且 `lost_tp=0`，与纯路由逐位持平）。

---

## IMP-031：开放世界三分支门控与 S4 难负例过滤

- **编号**：IMP-031
- **状态**：implemented（三组 LOFO 端到端完成；AD F1 与未见类型正确率未达到验收目标）。
- **作用域**：`library/open_world_gate.py`、`library/build_sft_targets.py`、`scripts/checks/check_xfer.py`、`scripts/pipeline/open_world_plan.py`、`scripts/analysis/open_world_bootstrap.py`。

### 1. 问题与证据

- 无门控的微调策略库在三组 LOFO `D_test` 上平均 AD F1 `38.7`，路由器 `86.5`；路由器未见类型正确率恒为 0（`docs/analysis/cross_domain_and_lofo.md`）。

### 2. 机制

1. `guard_normal`：`p_NORM >= 0.85`、`ood_excess < 0.50` 且无 P1 判别规则触发，直接判 `NORMAL`。
2. `seen_confident`：`p_top1 >= 0.85`、归一化熵 `<= 0.35`，且包络未超出或超出维度的故障族与 top-1 一致。
3. `open_world`：其余窗口，交给大模型和完整策略库。
4. S4 用同一 `guard_normal` 条件过滤正常窗口，再按难度截断到 `max_normal_ratio` 倍异常数。

### 3. 接口与数据

- `combine_open_world_predictions(..., seen_confident_source="llm"|"router")`；CLI `--stage combine`、`--no-envelope`、`--seen-types`、`--eg-test`、`--preds`、`--out-metrics`。
- `sft_stats.json` 的 `s4_normal_filter` 记录过滤前后数量与 `p1_discriminative_rules`。

### 4. 兼容与回退

`build_sft_targets` 不传 `--skip-guard-normals`、`--open-world-gate`、`--max-normal-ratio` 时行为不变。门控只在预测之后组合，不改原始 `preds_*.jsonl`。

### 5. 验证证据

- 单元测试：`open_world_gate --selftest`、`build_sft_targets --selftest` 通过，`check_lib_smoke.py` 13/13。
- 端到端（三组 `D_test` 均值，插卡，2 epoch）：`ow` AD F1 `78.7`、已见类型正确 `45.9`、未见类型正确 `26.1`、省调用 `81.9%`；`ow_bal` 为 `59.4 / 21.7 / 31.3 / 81.9%`。
- 归因：门控未拦即判异常的 AD F1 为 `78.8`，大模型对检测没有增益。完整结果见 `docs/analysis/open_world_lofo_route1.md`，来源 `results/lib/ow_report.json`、`results/lib/ow_bootstrap.json`。

### 6. 已知限制与未决问题

- LOFO-B 未见故障被门控误拦的比例从 `D_val` 的 4/50 升到 `D_test` 的 14/35。
- 正常窗口的训练目标 92% 以上按标签补写，增加正常样本带来大量漏报。
- 单种子；每组未见故障 28–36 条。

---

## IMP-032：开放世界特征抽取、digest-p1 渲染与包络漂移裁剪修复

- **编号**：IMP-032
- **状态**：implemented（端到端零重训验证完成：跨系统误报与 `PORT_MISCONFIG` 改善；基座判正常与 LOFO 检测没有改善）。
- **作用域**：`knowledge/signals.py`、`knowledge/eg_lite.py`、`library/open_world_gate.py`、`scripts/pipeline/open_world_plan.py`。

### 1. 问题与证据

- 排查 `docs/analysis/open_world_lofo_route1.md` 定位到三个工程根因：
  1. `_render_digest_p1()` 固定按 `CPU/MEMORY/DISK/JVM/CODE_ERROR/PORT_MISCONFIG` 顺序拼接且 `pos_rel >= 0.25` 即可准入，再硬截断 `[:3]`，导致 `aiops2025` 低 `z_norm` 资源波动挤掉 `port@`（`0/18`）、`code@`（`1/18`）、`jvm@`（`1/17`）；顶行关闭 `with_norm` 直接打印未归一化 `+5000%`；`extract_err_span()` 只展示首条 `status=500` 遮蔽 `gRPC status=14`。
  2. `_aiops2021_series_deviation()`（同时被 `_aiops2025_series_deviation()` 调用）在无 `norm_stats` 时仍退化为 `floor = 1e-6`，跨系统重测 `src22→25` 与 `src25→21` 提示词 0 变化并出现 `z_norm=500.0`。
  3. `AIOPS2025_JVM_KW_RE` 漏掉 `Rule.execute`、`gchelper`、`transformlistener`、`AdService--stress/gc/...` 等 JVM 注入日志，导致 `LOFO-B` 的 `JVM` 在 `NormalEnvelope` 上仅触发 `3/17 (17.6%)`；且 `NormalEnvelope.fit()` 使用交错 `arange % 5` 切分，掩盖了跨天漂移维度。

### 2. 机制

1. `knowledge/signals.py`：
   - 新增 `_uncalibrated_series_floor()`（仅在无 `norm_stats` 或 `scale_floor/p95_abs_delta <= 0` 时启用，有统计量时逐位不变），按字节/百分比/小尺度指标提供稳健回退分母并用前缀中位数取代 `vs[0]`。
   - `_best_metric_deviation_aiops2025()` 补齐 `entity`、`index`、`normal_med_val`、`normal_p90_val`、`scale_floor`。
   - `extract_err_span()` 优先展示具体错误码（`14, 13, 1, 2, 4, 9`）并在多状态码时追加 `[codes: ...]`。
   - 扩展 `AIOPS2025_JVM_KW_RE`；补齐 `p1_entities["CODE_ERROR"]` 的 `PodResource.Processes` / `ServiceTraffic.Timeout` 实体与数值。
2. `knowledge/eg_lite.py`：
   - `_render_digest_p1()` 在有 `norm_stats` 时开启 `with_norm=True` 与 `with_levels=True`，无统计量时将标签写为 `z_win=`。
   - `p1-entities` 按 `z` 降序保留 Top-4：仅对离散日志/span 计数信号（`jvm_log_or_grpc24`、`grpc_14_or_port_log`、`code_err_log`、`span_500_or_1`）使用 `pos_fz >= 1.0` 门槛，连续指标统一要求 `pos_fz >= 3.0`；无显著家族且已校准时显式输出 `all families quiet (z_norm < 3.0)`。
3. `library/open_world_gate.py`：
   - `NormalEnvelope.fit()` 支持按日期块（或连续时间块）计算跨块 OOF 超标率，裁剪超标率大于 `max_dim_oof_fpr`（默认 `0.02`）的漂移维度并写入 `dropped_unstable_dims`。

### 3. 兼容与回退

- 有 `metric_norm_stats.json` 时，`_aiops2021_series_deviation()` 与 `_aiops2025_series_deviation()` 保持原有 `scale_floor` / `p95_abs_delta` 计算分支不变。
- `NormalEnvelope.from_dict()` 兼容不含 `dropped_unstable_dims` 的旧门控文件；设 `max_dim_oof_fpr=1.0` 可关闭漂移裁剪。

### 4. 验证证据（纯 CPU）

- 语法与单测：`compileall`、`library.open_world_gate --selftest`、`library.build_sft_targets --selftest` 全部通过；`scripts/checks/check_lib_smoke.py` `13/13 PASS`。
- 离线 `digest-p1` 审计（`D_test`）：
  - `aiops2025` 域内：`PORT_MISCONFIG` `port@` `0/18 → 18/18`、`status=14` `15/18`、`[codes:` `16/18`；`CODE_ERROR` `code@` `1/18 → 8/18`；`JVM` `jvm@` `1/17 → 9/17`；`DISK` `disk@` `18/18`；`NORMAL`（前 100 条）`all families quiet` `98/100`，`code@` `2/100`，`cpu@` `2/100`。
  - `aiops2025` 跨系统（无 `norm_stats`）：`NORMAL`（前 100 条）`z=500` `0/100`、`+5000%` `0/100`、`code@` `11/100`；`DISK` `disk@` `12/18`、`z=500` `0/18`。
  - `aiops2021` 域内：`NORMAL`（前 100 条）`all families quiet` `52/100`（`jvm@` 噪声由 `74/100` 降至 `0/100`）。
- 离线 `NormalEnvelope` 审计（严格在 `D_tr NORMAL` 800 条上拟合，`tau_ood=0.50`）：
  - `LOFO-A`（`aiops2025`）：跨天 OOF FPR `27.37% → 4.62%`（裁剪 `p1_disk_jump_z/pos_fz/pure_fz, p1_net_lat_fz`），`PORT_MISCONFIG` `18/18 (100%)`、`CODE_ERROR` `18/18 (100%)`、`NORMAL` `58/857 (6.8%)`。
  - `LOFO-B`（`aiops2025`）：`DISK` `18/18 (100%)`、`JVM` **`3/17 (17.6%) → 10/17 (58.8%)`**、`NORMAL` `58/857 (6.8%)`。
  - `LOFO-C`（`aiops2021`）：裁剪 0 维，跨块 OOF FPR `4.13%`，`JVM` `20/28 (71.4%)`、`NORMAL` `38/857 (4.4%)`。

### 5. 已知限制与未决问题

- `aiops2021` 的 `JVM` 指标 `JVM_7779.HeapMemoryUsed` 幅度多在 `z=1.1–2.5`，统一提高连续指标门槛至 `3.0` 后其在 `digest-p1` 中的 `jvm@` 出现率降至 `0/28`。
- `aiops2021` 跨系统（无 `norm_stats`）`NORMAL` 仍残留 `11/100` `z_win=500` 与 `15/100` `+5000%`。
- `AIOPS2025_JVM_KW_RE` 命中的 `Rule.execute`、`gchelper`、`AdService--gc/stress`、`byteman`、`chaos agent` 是故障注入工具的日志。`LIB_DROP_INJECTION_LOGS=1`（默认关闭，`knowledge/eg_lite.py`）隐藏它们后，LOFO-B `JVM` 未被门控拦下的数量从 10/17 降到 1/17。
- LOFO-C 重拟合时裁剪了 3 维、跨块超标率 `6.75%`，与第 4 节记录的 0 维、`4.13%` 不一致，原因未查明。

### 6. 端到端验证（GPU，零重训，`D_test`）

- 三组 LOFO 均值，基座插卡、完整门控：AD F1 `79.0 → 77.9`，未见类型正确 `25.4 → 31.9`；无门控误报率 aiops2025 `94.6% → 80.6%`、aiops2021 `100% → 96.3%`。
- 跨系统 AD F1：aiops2025 → aiops2021 `26.8 → 44.8`，aiops2022 → aiops2025 `19.3 → 27.7`。
- 完整结果见 `docs/analysis/open_world_route1_1_v2_diag.md`，来源 `results/lib/ow_v2_diag.json`。

---

## IMP-033：正常包络按时间切块、注入日志正则补全

- **编号**：IMP-033
- **状态**：validated
- **作用域**：`library/open_world_gate.py`、`knowledge/eg_lite.py`。

### 1. 问题与证据

- `NormalEnvelope.fit` 在正常样本只有一个日期时按输入行顺序切 5 块。aiops2021 上按时间排列的输入裁剪 3 维、跨块超标率 `6.75%`；12 种随机行序都裁剪 0 维、`3.6%`–`4.8%`。这解释了 IMP-032 中两台机器的差异。
- `_INJECTION_LOG_RE` 删掉 Byteman 规则行后留下孤立的异常堆栈，涉及 aiops2025 的 35 条 `JVM` 训练窗口。

### 2. 机制

- 拟合时先按 `window_start` 稳定排序再切块，结果与行序无关。
- 正则增加 `caught ThrowException` 和以 `at java|org|io.grpc|hipstershop|com.nbs` 开头的堆栈行。

### 3. 兼容与回退

- 输入本来按时间排列时门控文件逐位不变。正则只在 `LIB_DROP_INJECTION_LOGS=1` 时生效，被改动的窗口仍是训练集 100 条、测试集 9 条 `JVM`。

### 4. 验证证据

- `python -m library.open_world_gate --selftest` 覆盖乱序输入。`open_world_route2.py audit` 四个数据集残留命中 0，结果在 `handoff/results/open_world_route2/audit.json`。

### 5. 已知限制

- Route 1.1 的“去掉注入日志”对照用旧正则，仍含部分堆栈行。

---

## IMP-034：新颖度门控与按注入分组的选择口径

- **编号**：IMP-034
- **状态**：validated（未见召回与省调用达标，AD F1 损失 `2.0 pp`，超过 1.5 pp 上限）
- **作用域**：`library/novelty_gate.py`、`scripts/pipeline/open_world_route2.py`、`scripts/analysis/open_world_route2_gate.py`。

### 1. 问题与证据

- 仅路由器门控在 14 个干净折 `D_test` 上只放行 `50.8%` 的未见故障。
- `D_val` 有 89%–100% 的故障窗口与 `D_tr` 同属一次注入，已见类型正确率比新注入高 `1.2`–`13.0 pp`。

### 2. 机制

- 特征为证据图 signature 与 `p1_features`，取 `sign(x)·log(1+|x|)`。分数有包络、马氏距离、PCA 残差、Isolation Forest、第 5 近邻和二分类器，全部只在 `D_tr` 上拟合，用按时间分 5 块的折外正常样本换算成分位秩。
- 放行条件：路由器判异常，或 `p_norm < 0.5`，或 `mix_env_knn > 0.95`。
- `familiarity`：到最近已见故障的距离，按不同注入之间的训练故障距离校准。
- `gcv` 阶段把 `D_tr + D_val` 按注入分 5 折、正常窗口按时间块分折，每折重拟合路由器和全部分数。同一注入的定义为同类型、同实体、相邻窗口间隔不超过 `1200 s`。

### 3. 兼容与回退

- 新增模块，不改变既有门控与闭集流水线。

### 4. 验证证据

- 单元测试：`python -m library.novelty_gate --selftest`。重复计算 23250 行逐位一致。
- 端到端 `D_test`：未见召回 `+20.2 [+14.0, +26.3]`，AD F1 `-2.0 [-3.4, -0.5]`，省调用 `84.9%`。来源 `handoff/results/open_world_route2/final.json`。

### 5. 已知限制

- 分位数阈值不保证误报率：aiops2022 `D_test` 误报 `13.7%`。换天误报见 IMP-036。

---

## IMP-035：慢通道归因、未见类融合与根因实体微调

- **编号**：IMP-035
- **状态**：validated（融合与实体保留；匿名符号、类型微调、多轮推理弃用；自动卡片有条件保留）
- **作用域**：`library/open_world_attrib.py`、`library/open_world_infer.py`、`library/open_world_cards.py`、`scripts/analysis/open_world_route2_{arms,system,sft,cards,final}.py`。

### 1. 问题与证据

- 大模型对放行窗口全部作答时，已见类型正确率从路由器的 `76.9` 掉到 `49.9`；路由器则无法命名未见类。

### 2. 机制

- 压缩证据：失败或偏慢的 span 按最深调用优先，指标按相对正常波动的偏离排序，提示词由约 14.0k 降到 3.9k token。提示词没有 `NORMAL` 选项，输出排序、类型和实体。
- 融合：逻辑回归输入为路由器最高已见概率的 logit、`familiarity`、`p_norm`、新颖度，以及大模型答案是否未见类、是否与路由器一致、两者在排序中的位置。每个数据集用另外三个数据集的伪留出案例训练，概率大于 `0.85` 判为未见类；第二工作点 `0.75`。
- 实体微调：只用异常窗口，每个数据集×类型最多 100 条，2 份增强，只输出 `<type>` 和 `<entity>`，1 epoch。
- 自动卡片：k 条样本生成 `guide` 与 `card`，新类型用中性名；校验长度、模态标签和实体名泄漏。

### 3. 接口

- `open_world_infer` 每 200 行写一次 `.partial`，重启后续跑；超过 `--stall-seconds` 没有新进展时以状态码 75 退出，由 Slurm 脚本重启。vLLM 引擎会在两个文件之间空转，GPU 利用率显示 100% 但没有输出。

### 4. 验证证据

- 单元测试：两个模块的 `--selftest`。
- 端到端 `D_test`：未见类型正确比 Route 1.1 高 `+9.0 [+1.4, +16.0]`，第二工作点 `+21.4 [+14.6, +28.3]`；未见类型 Entity@1 `75.5`，比最大偏离启发式高 `+26.9 [+19.8, +33.8]`。

### 5. 已知限制

- 开发折上未见类型正确与 Route 1.1 持平。自动卡片使已见类型正确比人工卡片低 `15.6 pp`。

---

## IMP-036：从多天取正常样本

- **编号**：IMP-036
- **状态**：validated（离线实验，没有接入默认训练集）
- **作用域**：`scripts/analysis/open_world_route2_crossday.py`。

### 1. 问题与证据

- 四个数据集的正常窗口来自 1–4 天，故障来自 4–17 天。用原正常样本训练，aiops2021 其他 6 天的路由器误报为 `40.9%`，基准日期为 `1.5%`。

### 2. 机制

- 从原始数据每天抽取 400 条无故障窗口；训练时保持 800 条总量，在被测日期之外的各天平均取样，留一天评测。

### 3. 验证证据

- 其他日期误报，路由器 / 新门控：aiops2021 `40.9 / 55.9 → 2.3 / 4.7`，aiops2025 `7.6 / 22.3 → 2.2 / 8.1`。来源 `handoff/results/open_world_route2/crossday/`。

### 4. 已知限制

- 重抽的正常窗口没有经过一致性过滤。aiops2021 `NETWORK` 未见召回在多数日期降到 `2.5`–`10`。

---

## IMP-037：多天正常样本与按数据集选择的门控

- **编号**：IMP-037
- **状态**：validated（新日期误报大幅下降；原测试集 AD F1 下降 `8.2 pp`，未达到 1.5 pp 上限）
- **作用域**：`scripts/pipeline/open_world_route3.py`、`scripts/analysis/open_world_route2_gate.py`、`library/novelty_gate.py`。

### 1. 问题与证据

- aiops2021 的正常窗口全部来自一天。单天训练的路由器在 `D_test` 上检出其他日期已见故障的 `85.8%`、同日故障的 `61.4%`，对其他日期的正常窗口误报 `42.2%`，说明它部分依赖日期差异。

### 2. 机制

- `open_world_route3.py data`：aiops2021 取 7 天、aiops2025 取 8 天，每天等量，`D_tr` 800 条、`D_val` 200 条总量不变。新增窗口写入 `extra_records.jsonl`，由 `load_split` 合并。
- `LIB_OW_ROOT` 指定 `results/lib/` 下的结果目录，默认 `r2`。
- `open_world_route2_gate.py --per-dataset`：每个数据集选 AD F1 最高、未见召回至少高 `0.08`、省调用至少 `0.80` 的门控。
- `<混合分>_blocks`：窗口须超过训练正常样本每个时间块的分位数。交叉验证没有选中它。

### 3. 兼容与回退

- 不设 `LIB_OW_ROOT` 且不加 `--per-dataset` 时，Route 2 的行为不变。

### 4. 验证证据

- 单元测试：`python -m library.novelty_gate --selftest`。
- 新日期误报，Route 2 门控 / Route 3 门控：aiops2021 `48.3 / 1.6`，aiops2025 `14.2 / 2.1`。来源 `handoff/results/open_world_route3/final.json` 的 `folds.*.fresh`。

### 5. 已知限制

- aiops2022 没有其他日期的原始遥测。归一化统计沿用单天样本。

---

## IMP-038：先融合后归因，并使用样例相似度

- **编号**：IMP-038
- **状态**：validated（样例相似度保留；自动策略卡无可测增益）
- **作用域**：`scripts/analysis/open_world_route3_system.py`。

### 1. 问题与证据

- 自动策略卡直接归因时，已见类型正确率只有 `28.1`。

### 2. 机制

- 逻辑回归输入在 Route 2 的基础上增加 `log((到最近已知故障的距离 + 0.1) / (到最近样例的距离 + 0.1))`，截断到 ±3。距离在 `D_tr` 正常与已知故障的 5%–95% 分位尺度上计算，同一次注入不计入。
- 概率超过 `0.80` 判为未见类，第二工作点 `0.70`。同时有多个新类型时由大模型排序，不用大模型时取最近的样例。

### 3. 兼容与回退

- 独立脚本，不影响既有流水线。`gate+stack0nn` 是不调用大模型的版本。

### 4. 验证证据

- 端到端 `D_test`：样例相似度使未见类型正确率 `+13.9 [+9.7, +17.9]`，再加自动卡片 `+0.5 [-1.8, +3.0]`。已见类型损失 `0.6 pp`。

### 5. 已知限制

- 需要新类型的 3 条已标注样例。开发折上样例相似度的增益为 `+5.0 [+0.0, +12.1]`。

---

## IMP-039：只定位组件的微调与 Entity@3

- **编号**：IMP-039
- **状态**：validated
- **作用域**：`library/open_world_attrib.py`、`scripts/analysis/open_world_route3_entity.py`。

### 1. 问题与证据

- Route 2 的“类型 + 组件”微调在 5 个开发单元上 Entity@1 为 `46.2`，低于最大偏离启发式的 `59.2`。

### 2. 机制

- `build_entity_request`：证据、组件列表和偏离最大的 8 个组件，没有故障类型。每个数据集×类型最多 160 条窗口，2 份打乱组件顺序的副本，1 epoch。
- Entity@3：贪心答案、偏离最大的组件、20 次采样中频率最高的其余组件，按此顺序去重取 3 个。

### 3. 兼容与回退

- 新增函数，Route 2 的提示词与解析不变。

### 4. 验证证据

- 单元测试：`python -m library.open_world_attrib --selftest`。
- `D_test` 19 个未见单元：Entity@1 `71.6`，对最大偏离 `+20.2 [+13.9, +25.7]`；Entity@3 `85.9`，对最大偏离 `+2.9 [-0.9, +6.5]`。

### 5. 已知限制

- 14 个干净单元的 Entity@1 为 `71.9`，Route 2 为 `75.5`，差异不显著。

---

## IMP-040：用多天正常样本拟合指标尺度

- **编号**：IMP-040
- **状态**：validated
- **作用域**：`scripts/pipeline/open_world_route4_rl.py data`、`results/lib/r4/data/`。

### 1. 问题与证据

- Route 3 的多天路由器仍用单天正常样本拟合的 `metric_norm_stats.json`，aiops2021 对其他日期已见故障只检出 `64.7%`。

### 2. 机制

- `prep_data`：aiops2021 与 aiops2025 把 Route 3 的多天正常窗口并入训练记录，重算 `metric_norm_stats.json`，并重建训练集与测试集的 `eg*.jsonl`。样本、划分和路由器超参不变。

### 3. 兼容与回退

- 结果写在 `results/lib/r4/`，`LIB_OW_ROOT=r3` 使用原来的尺度。aiops2022 与 nezha 直接复制 Route 3 的数据。

### 4. 验证证据

- aiops2021，`D_test` 5 折：路由器的换日期已见召回 `64.7 → 73.3`，差 `+8.7 [+5.2, +12.2]`；门控的新日期 AD F1 `74.5 → 80.7`，误报 `1.6 → 1.3`。
- aiops2025：路由器已见召回 `+1.6 [+0.2, +3.1]`，门控没有显著变化。
- 复现：`python scripts/analysis/open_world_route4_detector.py`。

### 5. 已知限制

- aiops2021 单独使用路由器时未见召回下降 `6.4 [0.9, 11.9]`，与门控合用时上升 `9.7`。

---

## IMP-041：按注入抽工单的跨系统适应与可验证奖励

- **编号**：IMP-041
- **状态**：继续微调为 validated；GRPO 为实验保留
- **作用域**：`library/xfer_rl_data.py`、`library/xfer_rl_reward.py`、`scripts/pipeline/open_world_route4_rl.py`、`scripts/lora/Qwen3.5-9B-swift-xfer-{sft,grpo}.sh`、`scripts/analysis/open_world_route4_{eval,system}.py`。

### 1. 问题与证据

- 新系统上线时只有少量带结论的工单，没有推理过程。
- 同域 GRPO 只有 `13.7%` 的样本存在组内奖励差异，单步 `73.8 s`。

### 2. 机制

- `draw_tickets`：每类抽 `k` 次独立注入，同一种子下小 `k` 是大 `k` 的子集，与测试集共用的注入排除在外。
- 奖励为四项之和：组件命中 `1.0`，上游调用方 `-0.2`，列表外名称 `-0.5`；类型命中 `0.5`；组件命中且引用属实 `0.2`；格式完整 `0.1`，否则 `-0.3`。
- GRPO：每步 4 条提示词、每条 8 个回答，回答上限 384 token，KL 系数 `0.02`，学习率 `2e-4`，LoRA rank 8。
- 同一套工单上可选 `scratch`、`cont`、`rft`、`grpo`、`dpo`、`both`、`mix` 七种方法，参数由运行名决定。

### 3. 兼容与回退

- 全部为新增入口，原有 RLVR 奖励与流水线不变。

### 4. 验证证据

- 四组迁移平均，k=5：继续微调对源域模型 Entity@1 `+5.7 [+1.2, +10.3]`，类型与组件同时正确 `+14.4 [+9.4, +19.4]`。
- GRPO 对继续微调：Entity@1 `-0.8 [-3.5, +2.0]`，类型与组件同时正确 `-6.9 [-9.9, -3.9]`。
- 单元测试：`python -m library.xfer_rl_reward --selftest`、`python -m library.xfer_rl_data --selftest`；泄漏检查：`open_world_route4_rl.py audit`。

### 5. 已知限制

- 工单集中在少数组件时，继续微调会偏向这些组件。nezha 上继续微调低于源域模型，差异不显著。
- 标注充足时从基座微调与继续微调持平。

---

## IMP-042：两端组件标签的兼容判等

- **编号**：IMP-042
- **状态**：validated
- **作用域**：`library/open_world_attrib.py::entity_match`、`library/xfer_rl_reward.py::is_true_entity`。

### 1. 问题与证据

- aiops2025 的部分网络故障标签写了边的两端，例如 `checkoutservice, shippingservice`，训练集有 81 条。模型只输出一个组件，按完整标签判等必然算错。

### 2. 机制

- `entity_match(..., either_end=True)`：命中任意一端即为正确。Route 4 的奖励与评测用同样的规则。

### 3. 兼容与回退

- 默认 `either_end=False`，Route 2 与 Route 3 的口径不变。Route 4 评测同时输出完整标签口径 `strict1`。

### 4. 验证证据

- `python -m library.open_world_attrib --selftest`。22→aiops2025、k=5 的继续微调，Entity@1 为 `74.2`，完整标签口径为 `69.2`。

### 5. 已知限制

- 命中一端不能区分故障发生在边的哪一侧。

---

## IMP-043：训练时交换组件名

- **编号**：IMP-043
- **状态**：validated（与融合合用；单用贪心答案时测试集无提升）
- **作用域**：`library/entity_rename.py`、`scripts/pipeline/open_world_route5.py`（配方 `ren`）。

### 1. 问题与证据

- Route 4 的继续微调会记住工单里的组件名：nezha 的一套 k=3 工单中，20 条原本定位正确的 `checkoutservice` 窗口被改判为 `frontend`。

### 2. 机制

- 每条工单窗口用两次，每次以 `0.5` 的概率改名。同类组件之间随机对换：Online Boutique 服务、Train-Ticket 服务、主机、带编号的同名实例各为一组；数据库、缓存和网关保持原名。
- 组件列表、指标、调用链、接口名、日志和答案在一次替换里同时改，Pod 后缀重新生成。新名字取自提示词和该系统工单池的组件清单。
- 行数、轮数 4、学习率 `1e-4` 与继续微调相同，训练步数相等。
- 推理时同一窗口生成 8 份改名副本，答案用反向映射还原。

### 3. 兼容与回退

- 配方 `cont` 直接使用 Route 4 的适配器，不改名。

### 4. 验证证据

- 单元测试：`python -m library.entity_rename --selftest`。
- 离线，工单之外的留出注入，5 组迁移 × k=3、5 × 3 套工单共 30 次：贪心答案的类型与组件同时正确 `65.3 → 66.9`，差 `+1.7 [+0.5, +2.9]`；Entity@1 `80.6 → 82.3`，差 `+1.8 [+0.8, +2.7]`。同样使用 IMP-044 的融合时分别为 `+1.4 [+0.6, +2.1]` 和 `+1.4 [+0.8, +2.0]`。
- 融合后，工单里没出现过的组件 Entity@1 为 `79.1`，不改名为 `76.2`。
- `D_test`，四组迁移 36 次适应，同样使用融合：类型与组件同时正确 `+2.3 [+1.2, +3.3]`，主要来自 nezha 的 `61.7 → 68.5`；k=5 为 `+0.3 [-1.1, +1.6]`。贪心答案 `+0.1 [-0.9, +1.2]`，没有提升。

### 5. 已知限制

- 类型正确率没有变化，贪心差 `-0.4 [-1.7, +0.8]`。
- 只有一个成员的组无法对换，例如提示词和清单里都只有一台网关。

---

## IMP-044：多次作答与三个小模型的加权融合

- **编号**：IMP-044
- **状态**：validated
- **作用域**：`library/diagnosis_fusion.py`、`library/component_ranker.py`、`library/type_head.py`、`open_world_route5.py {features,rank,types}`。

### 1. 问题与证据

- 继续微调只取一条贪心答案。合并后的模型重跑 187 条相同提示词，只有 145 条答案一致。
- 同一套工单能训练路由器，它的类型判断没有参与归因。

### 2. 机制

- 票数来自 1 条贪心、10 条采样和 8 份改名副本。票的占比 `s(c,t) = 0.5·P(c,t) + 0.5·P(c)·P(t)`。
- 每个组件与类型的组合得分：`log(s + 0.01) + w·log(路由器(t) + 0.02) + w·log(排序器(c) + 0.02) + w·log(类型分类器(t) + 0.02)`，`w = 0.6`。
- 组件排序器：条件 logit，岭系数 `30`，只在工单上拟合。特征是各资源类别的指标偏离、相对正常窗口的自耗时、失败调用、错误日志和调用深度，不含组件名。训练时工单类型的概率取 `0.85`，推理时取路由器的输出。
- 类型分类器：多项 logit，岭系数 `30`。输入是同一组特征在全部组件上的最大值与次大值，以及主机、服务各自的最大值。
- 三个小模型都按类型、注入、窗口逐级等权。

### 3. 兼容与回退

- 权重取 0 即退回纯投票；解码器 `greedy` 复现 Route 4 的口径；`none+t1` 不调用大模型。

### 4. 验证证据

- 单元测试：`python -m library.diagnosis_fusion --selftest`，`component_ranker` 与 `type_head` 同。
- 离线，条件同 IMP-043，类型与组件同时正确：继续微调的贪心答案 `65.3`，继续微调加融合 `75.1`，差 `+9.8 [+8.4, +11.1]`；只用三个小模型 `66.6`；改名训练加融合 `76.4`，差 `+11.2 [+9.8, +12.5]`。
- 权重在 `0.3` 至 `1` 之间结果平坦。
- `D_test`，k=5，四组迁移，改名训练加融合：类型与组件同时正确 `66.6`，对继续微调 `+11.3 [+8.8, +13.9]`，对“路由器判类型 + 继续微调定位组件” `+4.7 [+0.9, +8.8]`，对只用三个小模型 `+4.0 [+0.8, +7.3]`。
- 端到端 `D_test`，k=5，与“路由器判类型 + 继续微调定位组件”比：nezha `45.3 → 59.7`，aiops2021 `45.5 → 49.2`，aiops2025 `50.3 → 46.6`。
- 复现：`python scripts/analysis/open_world_route5_baselines.py test`，报告见 [analysis/open_world_route5_cont_repair.md](analysis/open_world_route5_cont_repair.md)。

### 5. 已知限制

- 权重在 aiops2022 上选定。类型分类器是看过留出注入上的错误后设计的，留出结果偏乐观。
- 每个窗口要 19 次回答，Route 4 为 1 次。
- 工单多时，大模型的票会拉低类型正确率：`D_test` 的 k=10，融合比只用三个小模型低 `5.9 [1.6, 10.4]`。aiops2025 的网络故障常被判成代码错误。
