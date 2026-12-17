# 方法原理与代码导览

本文讲清楚 Self-Discovery 每一步在做什么、代码在哪、为什么这么设计，方便在此基础上做扩展。运行命令见 [run.md](run.md)，数据格式见 [data.md](data.md)。

主文件：`models/build_ad_llm_self_discovery_dataset.py`（约 2100 行）。

---

## 0. 一句话概括

**不做全参数微调，也不做 RL。** 做法是：

> 让模型自己采样多条推理链 → 按标签打分 → 去重聚类 → 挑出最好的那条抽象成全局推理路径 → 再用这条路径约束着重新生成训练目标 → LoRA SFT。

这就是 self-distillation / self-discovery：**教师和学生是同一个模型**，目的是把“偶发的好推理”固化成“稳定的好推理”，同时统一输出格式。

| | 普通蒸馏 | 本方法 |
|---|---|---|
| 教师 | 更大的模型 | **同一个模型（Qwen3.5-9B）** |
| 训练数据 | 教师直接生成 | 先采样 N 条 → 打分/聚类筛选 → 用筛选结果**重写** |
| 额外产物 | 无 | 一条可读的全局推理路径（`optimized_pattern.json`） |

---

## 0.9 库版方法的代码位置

库版是一条并行方法，不替代本文的七步，而是把「一条全局 meta-cot」换成「一个策略库 + 路由」。推导与参数见 [library.md](library.md)，实测见 [analysis/lib_p0_lite_gate_a.md](analysis/lib_p0_lite_gate_a.md)。

| 环节 | 代码 | 说明 |
|---|---|---|
| 证据图与签名 | `knowledge/signals.py`、`knowledge/eg_lite.py` | 8 个可开关信号；`sig` 15 维；digest 五个版本（默认 `digest-lite-4`） |
| 信号效用 | `knowledge/signal_report.py` | 两阶段；stage 1 只读 `D_tr`，按 `split_manifest.json` 重打 `eg.jsonl` 的 split 并剔除 360 行 `D_val` |
| 步骤模态 | `library/typing_lite.py` | 只看引用的证据 ID 前缀，判不了落 `X` |
| 挖掘核心 | `library/gvm.py` | IMP-001 的多簇后验/LCB + 配额 + MMR，从构建器逐字搬来 |
| 库 schema | `library/strategy.py` | 条目上限、8 步、8 词、1.5k token；截断顺序 |
| 初始库 | `library/build_initial_library.py` | 默认 `--init-mode hypothesis`：`G` + `H_NORM`/`H_{CPU,MEM,NET,DISK}` 五条 4 步正交计划，CPU 可建；`mined` 保留 GVM 路径作对照 |
| 覆盖矩阵 | `library/coverage.py`、`library/coverage_runner.py` | `CoverageRecord`；`S[m,x]` 只是 `composite_score` 视图；`--stage null-cover` 生成步骤重排对照 |
| 路由 | `library/router.py`、`library/router_fit.py` | K 个独立 sigmoid head（不是 softmax）；guard/abstain/routed 三分支 |
| 规则 | `library/rules.py` | `normal_guard` + `applicability(m)`，树优先于文本 |
| 消融与判定 | `library/ablation.py`、`library/gate_a.py` | 五组实跑；H1/H2/H3 + `H1_vs_null` 四元组 + `P(Δ>0)` |
| S4 目标 | `library/build_sft_targets.py` | 盲解优先 + GT 兜底 + A 类校验 + 产量两条线；训练输入按部署形态 `self` 重建，与 `eval_final` 共用 `render_deploy_prompt` |
| 外循环 | `library/evolve.py` | ADD/MERGE/PRUNE、规则审计、候选数校正的接受谓词、Pareto；每轮 S4/S5 在候选目录内重跑 |
| 评测入口 | `library/eval_final.py` | `eval_val` 可重复；`eval_test` 要求 `FINAL_TEST=1` 且只跑一次；默认 T=0、`--seeds` 量解码方差 |
| 对照 | `library/baseline_1440.py --with-digest` | 同批 self_disc 目标、同预算，只在部署位置多一个 digest；`report.md` 出力三方可比 |
| 报告 | `library/report.py` | 四元组、消融、路由、覆盖、S4 趋势、边界声明与 Gate B 清单 |
| S0 探索 | `library/explore.py` | S0 自拟计划与 ADD 通道；P0 的 ADD 缺口定义在 `library/evolve.py` |
| 阶段入口 | `data/build_lib_eval_dataset.py`、`models/build_ad_llm_library_dataset.py`、`evaluation/collect_preds.py`、`scripts/analysis/diagnose_lib_eval.py` | 评测集/S4/preds/诊断的独立 CLI，薄封装；`MODE=lib` 与 `--prompt-mode lib` 在 SFT 与拼装侧 |
| P1 规则 | `library/knowledge_rules.py` | `necessary` / `discriminative` 拟合、D_val 审计、静态编辑检查；纯 CPU |
| P2 构造器 | `library/evolve_p2.py` | 层控制 D4、SPLIT/MUTATE/RESCOPE/CARD；纯 CPU，正式 gate 未跑 |

关键约定：库条目不进 `models/`，指标只有 `library/metrics.py` 一份。主口径按 `w_split = w_test × n_pos_split / n_neg_split` 给 NORMAL 行加权（`D_val` 5.9617、`D_test` 1.0），判决只读它；不加权口径留在 `unweighted`，与 `utils/metrics` 逐位一致，只作对照。

---

## 1. 全流程七步

主入口 `run_pipeline()`（`:1968`），按顺序：

```text
load_context_records(SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH)      :1597
        │
        ├─ Phase 1a  write_discovery_dataset                     :1770
        │            每条训练样本自由生成 4 条 CoT 候选
        │
        ├─ Phase 1b  analyze_discovery_rationales                :1198
        │            打分 → 去重 → 全局聚类 → 多簇后验/LCB 过滤 → 配额 → MMR 选路径
        │
        ├─ Phase 1c  mine_optimized_pattern                      :1483
        │            把 top-N 路径抽象成 1 条“全局最优路径”
        │
        ├─ Phase 2   write_final_split_dataset("train", ...)     :1860
        │            用全局路径作约束，重新生成每条样本的训练目标
        │
        └─ Phase 2b  write_final_split_dataset("test", ...)
                     测试集只拼 prompt，不生成 rationale
```

### Step 0 — 证据层（不在主文件里）

`load_context_records()`（`:1597`）读的是第 ② 阶段的产物，一行一个时间窗：

```text
{label, metrics, logs, traces, timeseries, window_start, window_end, ...}
```

`metrics` 里是 `<ts><ts/>` 占位符，`timeseries` 是对应的数值数组，两者按顺序一一对应（`fill_timeseries_placeholders` `:438` 负责填充）。这样存一份数据可以换不同数值格式而不用重跑合成。

> 证据独立成一层的原因：第 ③ ④ 步的 prompt 每次都要重拼。如果证据和 prompt 混在一起，改个模板就得重跑上游几小时。

### Step 1 — 自由采样候选（Phase 1a）

| 项 | 内容 |
|---|---|
| 入口 | `write_discovery_dataset()` `:1770` |
| 逐条生成 | `attach_discovery_rationales_to_batch()` `:1381` |
| prompt | `INPUT_PROMPT_CANDIDATE_SELF_DISC`（`helper/prompt.py:897`） |
| 候选数 | `RATIONALE_CANDIDATE_COUNT = 4` |
| 采样参数 | `build_sampling_params()` `:1339`，temperature 0.7 / top_p 0.9 |
| 解析校验 | `parse_and_validate_rationale_candidate()` `:1367` → `parse_rationale_text()` `:743` → `validate_rationale()` `:771` |
| 输出 | `.aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_discovery_work.jsonl.tmp` |

这个 prompt 明确要求“自适应推理、不遵循固定步骤”：

```text
Reason step by step ... Develop the reasoning process adaptively based on the current
sample, without following any predefined analytical structure or fixed number of steps.
```

输出必须含四段：

1. `CoT Path`（`Step A -> Step B -> ...`）
2. `Step-by-step Analysis`
3. `Anomaly Detection`（`<class>A/B</class>`）
4. `Anomaly Type Identification`（`<type>...</type>`）

**设计意图**：先让模型自由发挥，覆盖多种推理风格；质量参差没关系，后面会筛。

**这里是重试热点**：格式不合格就重新生成，最多 `MAX_GENERATION_ATTEMPTS = 10` 轮（原版是 `while True` 无上限，会无限烧卡）。

### Step 2 — 打分

`score_rationale_candidate()` `:933`：

```python
if parsed.predicted_class != expected_class:   return 0.0   # 检测错
if parsed.predicted_type  != expected_type:    return 0.5   # 检测对、类型错
return 1.0                                                  # 全对
```

注意这是**用 groundtruth 标签打分**，所以这一步是有监督的筛选，不是自我博弈。

### Step 3 — 去重（Phase 1b 前半）

| 项 | 内容 |
|---|---|
| 入口 | `deduplicate_rationale_candidates()` `:1026` |
| 嵌入模型 | `RationaleEmbedder` `:966`（`LLMs/Qwen3-Embedding-8B`，last-token pooling `:952`） |
| 相似度 | cosine，阈值 `RATIONALE_SIMILARITY_THRESHOLD = 0.85` |
| 嵌入文本 | `build_rationale_embedding_text()` `:913`（**只用 CoT Path，不含分析正文**） |
| 策略 | 相似就保留分数更高的那条；同分随机（`COT_CLUSTER_RANDOM_STATE`） |

**为什么只嵌 CoT Path**：分析方法文字千差万别，但“推理骨架”才是要聚的东西。用 path 嵌入能让“说法不同、思路相同”的候选归到一起。

### Step 4 — 全局聚类与多簇代表路径选择（Phase 1b 后半）

| 项 | 内容 |
|---|---|
| 入口 | `cluster_cot_path_embeddings()` + `select_cluster_paths()`（multi）/ `select_best_cluster_paths()`（legacy） |
| 算法 | KMeans + silhouette 扫 K ∈ [`COT_CLUSTER_MIN_K=2`, `COT_CLUSTER_MAX_K=20`]；`--cluster-k` 可固定 K 做诊断 |
| 采样 | silhouette 最多用 `COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE = 2000` 个点（KMeans 是 O(n·k·d)，全量慢） |
| 打分 | 每簇用全局分数分布作 Dirichlet 先验，算后验均分 `q_c` 与单侧 95% LCB |
| 过滤 | `q_c ≥ min_posterior`、`LCB_c ≥ min_lcb`、`LCB_c ≥ max_LCB - lcb_margin`；空集回退 top-1 |
| 配额 | `w_c = sqrt(eligible_c) * exp(beta*q_c)`；总预算 `COT_CLUSTER_TOTAL_PATHS=20`；整数最大余数 + 每簇至少 1 |
| 取路径 | 每簇内用 MMR（λ=0.7）选 `quota_c` 条；相关性 = `0.7*score + 0.3*centroid_similarity`，去重惩罚 = 与已选集合的最大 cosine |
| 产物 | `CotClusterSelection` → `save_cluster_selection()` 写 schema v2 的 `*_cluster_selection.json` |

**关键设计**：这里是**全局一次性聚类**（跨所有样本），不是每条样本各自聚类。
多簇版本不再只取「簇均分最高」的 1 个簇，而是用后验质量 + 规模分配预算，
再用 MMR 抑制簇内近重复。完整公式、默认值和边界条件见
[`docs/improvements.md`](improvements.md) 的 IMP-001。

```python
@dataclass(frozen=True)
class CotClusterSelection:
    selected_k: int
    silhouette_score: float | None
    best_cluster_id: int                 # LCB 最大的簇
    best_cluster_mean_score: float       # 该簇 raw mean（旧字段语义）
    top_reasoning_paths: tuple[str, ...]
    top_cosine_similarities: tuple[float, ...]
    clusters: tuple[ClusterStat, ...]    # 每簇 posterior/LCB/weight/quota/MMR 明细
```

### Step 5 — 挖出全局最优路径（Phase 1c）

| 项 | 内容 |
|---|---|
| 入口 | `mine_optimized_pattern()` |
| prompt | multi：`COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC`；legacy：`COT_PATTERN_MINING_PROMPT_SELF_DISC`；由 `build_pattern_mining_prompt()` 填充 |
| 输入 | Step 4 的多簇代表路径（总数 `COT_CLUSTER_TOTAL_PATHS=20`）+ 每簇 posterior/LCB/quota + 路径的 cluster/score/MMR 标签 |
| 输出 | `Best Path`（`Step 1 -> Step 2 -> ...`）+ `Improvement Logic` |
| 解析 | `parse_optimized_pattern()` `:795`，**严格**：每步 ≤ 8 词、必须 `->` 分隔、不能含最终结论 |
| 重试 | 上限 10 次 |
| 产物 | `*_optimized_pattern.json`（`save_optimized_pattern()` `:1664`） |

prompt 要求它做**抽象**而不是复述：

```text
- Core Logic: 一句话描述代表路径的共同推理方式
- Key Steps: 最重要的重复步骤
- Why it works / Limitations
- Best Path: 每步 ≤8 词
```

**这是整条方法的核心产物**：一条人类可读、从数据里自己长出来的推理路径，后续所有训练目标都以它为骨架。

### Step 6 — 用路径约束重新生成训练目标（Phase 2）

| 项 | 内容 |
|---|---|
| 入口 | `write_final_split_dataset()` `:1860` → `attach_final_sft_rationales_to_batch()` `:1526` |
| 拼样本 | `build_final_sft_sample()` `:606` → `build_final_input_prompt()` `:549` / `build_final_rationale_prompt()` `:565` |
| 输入 prompt | `INPUT_PROMPT_OPTIMIZED_SELF_DISC`（`helper/prompt.py:968`）——把 `{optimized_analysis_steps}` 展开成固定步骤 |
| 生成 prompt | `RATIONALE_PROMPT_OPTIMIZED_SELF_DISC`（`helper/prompt.py:1004`）——**给出 groundtruth 标签**，要求重建一条从证据推断出该结论的分析链 |
| 解析校验 | `parse_final_sft_rationale()` `:840` → `validate_final_sft_rationale()` `:866` |
| 重试温度 | `FINAL_RATIONALE_RETRY_TEMPERATURES = (0.7, 0.8, 0.9, 1.0, 1.0, 1.0)`（失败就升温） |

`validate_final_sft_rationale()` `:866` 的校验规则保证训练目标“看起来像盲推理”：

1. 分析步骤必须和 `optimized_steps` **数量一致、顺序一致**（不许增删合并）
2. 每步必须引用证据 ID
3. `<class>` 必须与标签一致
4. `<type>` 必须与 `anomaly_type` 一致
5. **不许在推理正文里直接说出标签字段**（防止标签泄漏）

**这一步是本方法与普通 SFT 的分水岭**：普通做法是“教师说啥我学啥”，这里是“教师被强制沿一条筛选出来的骨架重写一遍”，所以最终数据风格统一、格式规范。实测评测时 `format_retry_samples = 0`（1000 条零重试）。

### Step 7 — 测试集（Phase 2b）

同一函数，`include_rationale=False`（`:1860`）：只拼 `INPUT_PROMPT_OPTIMIZED_SELF_DISC` 的 prompt，`output` 留空。

测试集**不参与**任何采样/聚类/挖掘，避免信息泄漏。

---

## 2. 关键常量

全部在 `models/build_ad_llm_self_discovery_dataset.py:145-175`：

| 常量 | 当前值 | 作用 | 调整影响 |
|---|---|---|---|
| `RATIONALE_CANDIDATE_COUNT` | 4 | 每条样本采样几个候选 | 越多越好但 ② 成本线性增加；去掉会失去筛选空间 |
| `DISCOVERY_GENERATION_BATCH_SIZE` | 48 | 单次 vLLM 的 prompt 数 | n=4 时是 192 条序列抢 KV cache，调小更稳 |
| `DISCOVERY_MAX_NEW_TOKENS` | 16384 | Step 1 输出上限 | **thinking 模式必需**：8192 会在 `</think>` 前截断 |
| `FINAL_RATIONALE_MAX_NEW_TOKENS` | 8192 | Step 6 输出上限 | 同上 |
| `PATTERN_MINING_MAX_NEW_TOKENS` | 4096 | Step 5 输出上限 | 只需一段 Best Path，够用 |
| `MAX_GENERATION_ATTEMPTS` | 10 | 任一步的重试上限 | 原版无上限；小值会误杀 |
| `DISCOVERY_COT_MAX_WORDS` | 8 | 发现阶段每步词数上限 | 实体名长时放宽到 12–16 可减少重采；Step 5 仍按 8 词校验 |
| `DISCOVERY_ON_FAIL` | `auto` | 重试用尽后的行为 | `auto` 按失败占比决策 / `abort` 总是中止 / `partial` 总是继续 |
| `DISCOVERY_MAX_FAILED_RATIO` | 0.02 | `auto` 阈值 | 2000 条允许 40 条拿不满候选 |
| `RATIONALE_EMBEDDING_MODEL_PATH` | `LLMs/Qwen3-Embedding-8B` | 去重/聚类嵌入 | 换小模型可省显存 |
| `RATIONALE_SIMILARITY_THRESHOLD` | 0.85 | 判“重复”的 cosine 阈值 | 调高保留更多；调低去重更狠 |
| `RATIONALE_EMBEDDING_MAX_LENGTH` | 8192 | 嵌入截断长度 | CoT Path 通常远短于它 |
| `COT_CLUSTER_MIN_K` / `MAX_K` | 2 / 20 | silhouette 扫描范围 | 上限太大会慢（O(K) 次 KMeans） |
| `COT_CLUSTER_SELECTION_MODE` | `multi` | `multi` / `legacy`（旧单簇行为） | 回退与 A/B |
| `COT_CLUSTER_TOTAL_PATHS` | 20 | multi 模式喂给 Step 5 的总路径数 | 越多 Step 5 prompt 越长；多簇时每簇至少 1 |
| `COT_CLUSTER_QUOTA_BETA` | 2.0 | 配额质量权重 β | 越大越偏向高质量簇 |
| `COT_CLUSTER_PRIOR_STRENGTH` / `COT_CLUSTER_POSTERIOR_SAMPLES` | 20 / 4000 | Dirichlet 先验强度 / LCB 采样数 | 小簇收缩强度；采样数影响 LCB 稳定性 |
| `COT_CLUSTER_MIN_POSTERIOR` / `MIN_LCB` / `LCB_MARGIN` | 0.55 / 0.55 / 0.15 | 簇过滤阈值 | 越小保留越多；margin 相对 max LCB |
| `COT_MMR_LAMBDA` / `MMR_MIN_SCORE` / `MMR_RELEVANCE_SCORE_WEIGHT` | 0.7 / 0.5 / 0.7 | MMR 多样性 / 候选门槛 / 相关性权重 | λ 越小越多样；0 分候选默认不参与 |
| `COT_CLUSTER_TOP_N` | 10 | **legacy** 模式的路径数 | multi 模式改用 `COT_CLUSTER_TOTAL_PATHS` |
| `RATIONALE_GENERATION_TEMPERATURE` | 0.7 | Step 1/5 温度 | 太低 → 4 个候选几乎一样，去重后只剩 1 条 |
| `FINAL_RATIONALE_RETRY_TEMPERATURES` | (0.7…1.0) | Step 6 失败后升温 | — |

---

## 3. 扩展指南

### 3.1 加一个新数据集

要改 3 个地方：

```python
# ① models/build_ad_llm_self_discovery_dataset.py:45 附近，BUILD_SPECS 加一项
"mydata": DatasetBuildSpec(
    dataset_tag="mydata",
    anomaly_type_specs=MYDATA_ANOMALY_TYPE_SPECS,
    label_block=MYDATA_LABEL_BLOCK,
    window_block=MYDATA_WINDOW_BLOCK,
    label_fields=("affected_entity_level", "affected_entity"),
    observed_source_key="services",
    observed_prompt_key="observed_services",
)
```

```python
# ② helper/prompt.py 定义上面用到的 4 个字符串常量
MYDATA_WINDOW_BLOCK / MYDATA_LABEL_BLOCK / MYDATA_ANOMALY_TYPE_SPECS
```

```text
③ preprocessing/ 新增 <mydata>_extract_context_evidence.py，产出第 ② 阶段的证据文件
   （builder 只吃第 ② 阶段的产物，不碰原始数据）
```

再补 `config/llm_context_limits.yaml` 的模型条目（如果要换生成模型），以及 `evaluation/evaluate_qwen_models.py:54` 的 `ANOMALY_TYPES_BY_DATASET`。

`ad` / `full` / `free` 三种模式共用 `models/build_ad_llm_dataset.py` 的 `BUILD_SPECS`，但它是**另一份副本**。加数据集时两边都要加（当前代码的重复点；想重构可以抽到 `helper/dataset_specs.py`）。

### 3.2 换生成模型 / 校验模型

```bash
# 生成（Step 1/5/6）
DATASET_LLM_PATH=LLMs/Qwen3.5-27B ...

# 校验（第 ② 阶段）
VALIDATION_LLM_PATH=LLMs/Qwen3.5-27B ...
```

两者都读 `config/datagen_config.yaml` 的对应字段，但支持环境变量覆盖（`models/build_ad_llm_self_discovery_dataset.py:138`）。

注意：换生成模型后 `DISTILL_MODEL_NAME` 变了，输出文件名也会变（`build_model_name_slug()` `:179`），不会覆盖旧数据。

### 3.3 只改 prompt

四个模板职责边界很清楚：

| 模板 | 位置 | 改它会影响 |
|---|---|---|
| `INPUT_PROMPT_CANDIDATE_SELF_DISC` | `helper/prompt.py:897` | Step 1 的采样多样性、候选格式 |
| `COT_PATTERN_MINING_PROMPT_SELF_DISC` | `helper/prompt.py:938` | Step 5 抽出的路径粒度（每步 8 词限制也在这里） |
| `INPUT_PROMPT_OPTIMIZED_SELF_DISC` | `helper/prompt.py:968` | **推理时的 prompt**（评测也用对应版本） |
| `RATIONALE_PROMPT_OPTIMIZED_SELF_DISC` | `helper/prompt.py:1004` | Step 6 生成训练目标的方式、是否泄漏标签 |

改完模板**必须同步改解析器**，否则重试风暴：

| 模板改动 | 同步改 |
|---|---|
| 输出分节标题 | `RATIONALE_SECTION_PATTERN` `:199` / `FINAL_SECTION_PATTERN` |
| 步骤编号格式 | `RATIONALE_STEP_PATTERN` `:205` / `parse_analysis_steps` `:720` |
| `<class>` / `<type>` 写法 | `parse_class_output` `:666` / `parse_type_output` `:685` |
| 路径分隔符（`->`） | `parse_cot_path` `:640` |

### 3.4 加一个新阶段

`run_pipeline()`（`:1968`）是直白的顺序流程，插入新阶段很直接：

```python
selection = analyze_discovery_rationales(discovery_path, ...)   # Step 4
+ my_new_stage(selection, llm_client)                           # ← 插这里
optimized_pattern = mine_optimized_pattern(selection, llm_client)
```

需要持久化的阶段参考 `save_cluster_selection()` `:1643` 的写法（`build_discovery_result_path()` `:1636` 负责命名，带 sample_count 和 encoding，换配置重跑不会互相覆盖）。

### 3.5 换成 RL（PPO/GRPO）

`score_rationale_candidate()` `:933` 已经是一个可以当 reward 的打分器（0/0.5/1）。`sample_n=4` 的采样机制（`build_sampling_params` `:1339`）就是 group sampling。从 SFT 转 GRPO 的改造点很小：把 Step 6/7 换成 RL rollout 循环，reward 直接用这个函数。

---

## 4. 四种数据模式

同一个第 ② 阶段数据层，可以走四种训练目标构造：

| 模式 | 构建脚本 | 分析步骤 | 输出 | 相对成本 |
|---|---|---|---|---|
| `ad` | `build_ad_llm_dataset --prompt-mode ad` | 人工写死 5 步 | Explanation + `<class>`（**无类型识别**） | 1× |
| `full` | `... --prompt-mode full` | 人工写死 5 步（trace→metric→log→归并→核查） | + `<type>` | 1× |
| `free` | `... --prompt-mode free` | 不写死，自适应 | + `<type>` | 1× |
| **`self_disc`** | `build_ad_llm_self_discovery_dataset` | **从数据里挖出来** | Step-by-step + Explanation + class + type | **~3–5×** |

`self_disc` 的额外成本换来的是**风格统一 + 格式零违例**。完整模式矩阵和文件命名见 [data.md](data.md)。

---

## 5. 失败模式与定位

更完整的排错（环境、GPU、磁盘）见 [operations.md](operations.md)。

| 日志/现象 | 原因 | 改哪里 |
|---|---|---|
| `Discovery generation failed ... after 10 retries` | Step 1 输出格式不匹配解析器 | 看 `discovery_failures_*.jsonl`；或 `DISCOVERY_ON_FAIL=partial` 先跳过 |
| 同一条样本无限重采 | 类型名写法与 `ALLOWED_ANOMALY_TYPES` 不精确相等（`Pod Failure` vs `POD_FAILURE`） | 已修：`canonicalize_anomaly_type()` `:706` 做大小写/空格/连字符归一 |
| `truncated thinking (hit DISCOVERY_MAX_NEW_TOKENS before </think>)` | 思考太长被截断 | 调大 `DISCOVERY_MAX_NEW_TOKENS`（默认 16384） |
| `invalid section structure: []` 且输出 25k 字符、结尾断在半句 | 同上，thinking 截断的旧表现 | 同上 |
| `each CoT Path step must contain at most 8 words` | 实体名长时一句话超过 8 词 | `DISCOVERY_COT_MAX_WORDS=12` |
| `CoT Path and Step-by-step Analysis must have the same number of steps` | 模型两处步骤数不一致 | 多给重试或跳过该样本 |
| `Final SFT rationale validation failed ...` | Step 6 的步骤数/顺序与 `optimized_steps` 不一致 | 检查 Step 5 路径是否步骤过多、prompt 约束是否被忽略 |
| `Could not mine a valid optimized CoT path` | Step 5 输出没通过 `parse_optimized_pattern` | 每步 8 词限制太严时放宽正则 |
| 聚类只选出 K=1 | 候选去重太狠，`distinct_path_count < 2` | 降 `RATIONALE_SIMILARITY_THRESHOLD`（0.85 → 0.80） |
| 4 个候选几乎一模一样 | 采样温度太低 | 升 `RATIONALE_GENERATION_TEMPERATURE` |
| 训练 loss 极低（<0.3） | 正常：自蒸馏，目标就是模型自己生成的 | 不是 bug |
| OOM during discovery | n=4 × batch 48 = 192 序列 | 降 `DISCOVERY_GENERATION_BATCH_SIZE` |
| 长任务被单条坏样本整轮中止 | 重试用尽后的行为由 `DISCOVERY_ON_FAIL` 决定 | 默认 `auto`；个别样本失败时用 `partial` |
| 评测 `format_retry_samples` 很高 | SFT 的 `MAX_LENGTH` 截断了 assistant 尾部 | 用 `measure_prompt_tokens.py` 量长度，抬 `MAX_LENGTH` |
| 想确认某一步的产物 | 见 [data.md](data.md) 的文件表 | `.tmp` 可以 `wc -l` 看进度 |
