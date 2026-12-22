# 系统设计

本文给出代码与实验的整体设计：有哪些层、数据怎么流、两条训练流水线怎么共用证据层、哪些判定是预注册的。参数与命令见 [run.md](run.md)，数据格式见 [data.md](data.md)，库版的细节见 [library.md](library.md)，逐条核验点见 [verification_checklist.md](verification_checklist.md)。

## 1. 问题与范围

- 任务：给定一个时间窗口的 traces / metrics / logs，判断是否异常；异常时给出 `CPU / MEMORY / NETWORK / DISK` 之一。
- 数据：aiops2022 4 分类。`train_pool` 1800（1000 NORMAL + 4×200），`D_test` 972（857 负 / 115 正）。`POD_FAILURE` 不进入训练与评测。
- 输出形态固定为三段：`1. Explanation`、`2. Anomaly Detection`（`<class>A/B`）、`3. Anomaly Type Identification`（`<type>...`）。评测器只读这两个标签。
- 核心做法：让同一个 LLM 先自由采样推理链，从成功轨迹中挖出可复用的推理路径，再用路径重写 LoRA SFT 的训练目标。库版把路径显式存成 strategy，并加路由、覆盖矩阵与演化。

## 2. 分层

| 层 | 代码 | 职责 |
|---|---|---|
| 证据层 | `preprocessing/`、`helper/*_extract_context_evidence.py` | 从原始数据抽窗口、span、指标序列、日志，写 `context_evidence` |
| 图与信号层 | `knowledge/` | 证据图 EG、8 个信号、`digest` 渲染、划分断言 |
| 监督层 A：self_disc | `models/build_ad_llm_self_discovery_dataset.py`、`helper/prompt.py` | 自由采样 → 打分 → 去重 → 聚类 → 挖全局路径 → 重写 SFT 目标 |
| 监督层 B：库版 | `library/` | strategy 库、覆盖矩阵、路由、S4 目标、S5 训练、外循环演化 |
| 训练层 | `scripts/lora/`、ms-swift | LoRA SFT 与 merge |
| 评测层 | `evaluation/`、`library/metrics.py`、`library/gate_*.py` | vLLM 推理、四元组、bootstrap、Gate A/B、测试集守卫 |

两条流水线共用证据层与评测层；库版不重跑数据准备，只从已有的 `context_evidence` 与 rollouts 开始。

## 3. 数据与划分

```text
train_pool 1800 ─┬─ D_tr 1440 ─┬─ D_probe 480（2 卡取 240）
                 │             └─ S4 目标只用 D_tr \ D_probe（960）
                 └─ D_val 360
D_test 972（与 train_pool 整体互斥）
```

- `sample_id = hash(window_start, traces)`；现有数据没有 id 字段，渲染后的 trace 块把重复窗口分开。
- 加权 `w = n_neg / n_pos = 857/115 = 7.452174`，只由 `D_test` 实测标签算一次，写进 `split_manifest.json`；被评集合的权重是 `w_split = w × n_pos_split / n_neg_split`，测试集为 1.0。
- 拟合路由、校准阈值、规则、选 R0 只能用 `D_probe`；`D_val` 只作接受/拒绝；测试集只在最终 checkpoint 定稿后评一次。代码里由 `knowledge.eg_lite.assert_no_val/assert_no_test`、`library.coverage.load_coverage(allow_val=)`、`library.enforce.TestEvalGuard` 强制。
- 划分硬门由 `scripts/checks/check_split_manifest.py` 检查：互斥、包含、每层数量、rollouts 归位、`w` 唯一、无 `POD_FAILURE`。

## 4. 证据层

证据文件每条样本包含 `window_start/end`、`traces`、`metrics`、`logs`、`timeseries`、`label`、`services`。指标行有两种格式（分组行与单行），解析时必须都覆盖，否则会静默丢 container CPU / system.load / disk 行。

EG-lite 从证据中算 8 个信号：

| 信号 | 来源 | 用途 |
|---|---|---|
| `node.M.cpu/mem/disk_io/latency` | 指标时序 | 资源偏离 |
| `node.T.err_span` | trace status | 错误 span 占比 |
| `node.T.self_time` | span 自身耗时 | 服务自身变慢 |
| `node.L.severity` | 日志级别/关键词 | 错误日志 |
| `edge.latency` | istio 边时延 | 路径级延迟 |

`digest` 把偏离压成 6 行以内的可引用文本（`digest-lite-4`：top-3 指标偏离 + lookahead + 四个资源家族 + 边时延 + 错误计数）。库版的覆盖矩阵、路由、S4 和所有评测都用同一个 digest 版本；换版本要重跑覆盖矩阵，因为它进缓存键。

## 5. 监督层 A：self_disc

`models/build_ad_llm_self_discovery_dataset.py` 的七步：

1. **自由采样**：模型在只含证据的 prompt 上生成多条 CoT 候选。
2. **打分**：按预测与 GT 的一致程度给 0 / 0.5 / 1。
3. **去重**：按文本与步骤集合去重。
4. **聚类选代表**：句向量 + 轮廓系数选 K；多簇贝叶斯选择 + 配额 + MMR 取代表路径（IMP-001）。
5. **挖全局路径**：把代表路径与分数交给模型，产出一条全局推理路径。
6. **重写训练目标**：用路径约束模型重新生成 rationale，作为 SFT 目标。
7. **测试集**：最终 checkpoint 只评一次。

产物是 `*_no_train*.jsonl` / `*_no_test*.jsonl` 与 `optimized_pattern.json`；格式见 [data.md](data.md) §1。

## 6. 监督层 B：库版 P0 lite

库版把“全局路径”拆成可组合的 strategy：

```text
strategy = id + name + applicability + steps[]（每步带 modality）
G = 常驻的全局路径（S0 自拟计划在 lite 中只登记，不作为数据源）
```

**覆盖矩阵**：在 `D_probe` 上对每条 strategy × 每个样本实跑 forced，记录 `ad_correct / ati_correct / composite`。它回答“这条路径能否解对这个样本”，不当作盲解结果。

**路由**：K 个 sigmoid head 预测 `p_m(x) = P(ad_correct | x, m)`，5 折 OOF 在 `D_probe` 上拟合；`normal_guard` 先判 NORMAL，否则 `p* < τ_route` 走 abstain（兜底 G），其余走 argmax primary / 次高 fallback。`τ_route` 只在 D_probe 上扫。

**S4 目标**：`D_tr \ D_probe` 上盲解；primary 正确且过 A 类校验 → `blind_success`；其它 top-k 成功 → `fallback_success`（默认丢弃）；都失败 → 带 GT 标签块生成 `gt_rationalization`，校验后重建无标签输入。产量线：`target_ratio ≥ 0.6`、`gt_fallback_rate ≤ 0.6`。

**S5**：库版 prompt 从基座重训 LoRA，merge 后评测。

**外循环**：ADD / MERGE / PRUNE，候选做四元组接受谓词 + 候选数校正 + Pareto；只在 D_val 上判，测试集不参与。

**评测侧（T1/T2）**：
- T1-A：`<class>` token 的 `P(A|A or B)` 在 D_probe 上选阈值；T1-B：证据层 stage-1 分类器决定 NORMAL/异常，LLM 只给类型。
- T2：库块在 user / system、压缩到 top-2/4、或两次调用（先选后解）。

## 7. 指标与判定

固定四元组 `(ad_f1, ad_acc, ati_acc, ati_macro_f1)`，0–1 存储，报告展示为 pp。主口径把 NORMAL 行按 `w_split = w × n_pos_split / n_neg_split` 加权，`ad_f1` 与测试集先验一致；不加权口径留在 `unweighted` 里作对照，与 `utils/metrics` 逐位一致，不参与判决。

- Gate A：H1 库有增量、H2 路由可学、H3 增益来自库；阈值预注册在 `config/lib_*.yaml: gates`。
- Gate A-cascade：E→D 级联（E 判 NORMAL 才调完整库），独立判决，不覆盖 Gate A。
- Gate B：训练闭环、产量线、测试集一次、最终 checkpoint 一致、对 `baseline_1440` 非劣。
- 接受谓词：两个 F1 的 `P(Δ>0) ≥ min_prob_gain`，另外两个指标下降不超过容差；多候选做 Pareto，不做加权和。
- 测试集：`FINAL_TEST=1` 且只允许一次；失败的 SIGKILL 尝试不计入次数。

## 8. 当前状态

| 项 | 结果 |
|---|---|
| Gate A | 失败（H2/H3 未过） |
| Gate A-cascade | 通过：`ad_f1 71.86pp`、`ati_macro_f1 54.21pp` |
| Gate B | 失败：测试集库版 `30.70pp` vs baseline `67.39pp` |
| T1-A | 无增益：`tau=0.0601`，self `+0.15pp`（`P=0.544`） |
| T1-B | AD `+5.00pp`（`P=0.979`），ATI `−5.00pp`，未过四元组谓词 |
| T2 | `system`/`top2`/`top4` 在 D_val self 过四元组谓词；`system +4.06/+8.04pp`，`top2 +2.39/+10.81pp` |
| baseline_1440 | D_val self `89.39pp`；测试集 `67.39pp` |

证据：`docs/analysis/lib_p0_lite_gate_a.md`、`lib_p0_lite_gate_b.md`、`lib_p0_lite_t1_t2.md`；可复算的逐样本结果包在 `handoff/results/lib_r0/`。

## 9. 代码地图

| 路径 | 职责 |
|---|---|
| `preprocessing/<ds>_extract_context_evidence.py` | 原始数据 → 证据 |
| `helper/<ds>_io.py` / `<ds>_evidence.py` / `<ds>_sampling.py` | 数据集字段、证据渲染、采样 |
| `knowledge/eg_lite.py` / `signals.py` | EG、8 信号、digest |
| `models/build_ad_llm_**.py` | self_disc / full / free 数据合成 |
| `models/rationalization_assemble.py` | SFT 消息拼装（含库版 `[Select]`） |
| `library/strategy.py` / `coverage*.py` / `router*.py` | 库、覆盖、路由 |
| `library/build_sft_targets.py` / `evolve*.py` | S4 目标、外循环 |
| `library/eval_final.py` / `eval_variants.py` / `calibrate.py` / `stage1.py` | D_val/测试集评测、T1/T2 |
| `library/metrics.py` / `bootstrap.py` / `gate_*.py` | 四元组、bootstrap、Gate A/B/cascade |
| `evaluation/evaluate_qwen_models.py` | vLLM 推理与标签解析 |
| `scripts/pipeline/` | 端到端入口 |
| `scripts/checks/` | 环境、数据、划分、smoke、V1–V6 |

## 10. 边界

P0 只验证“库 + 路由 + 数据闭环能否提升预测指标”。不验证：推理忠实性、深度/层、知识约束的价值、运行时 Switch、S0 自拟计划、contam 两版。报告必须逐条写明这些边界；详见 [library.md](library.md) §10。

## 11. 复现入口

```bash
# 环境
bash scripts/setup/autodl_setup.sh && source scripts/env.sh

# self_disc 七阶段
bash scripts/pipeline/aiops2022_pipeline.sh

# 库版 P0 lite（阶段 0 → Gate A → 训练 → D_val → 报告）
bash scripts/pipeline/aiops2022_library_pipeline.sh
```

完整参数、开关与单阶段命令见 [run.md](run.md)。
