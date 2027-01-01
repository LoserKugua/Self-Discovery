# Route 6 四大类典型外部 Baseline 同台对比与 Route 5 效率/解耦补全计划

本计划只规定实验内容、数据与公平性协议、各 Baseline 的对接要求、冒烟断言与交付标准。全部代码实现、外部仓库适配与环境隔离由远端执行方自主设计完成。所有命令在仓库根 `/root/autodl-tmp/proj/Self-Discovery` 执行。

---

## 1. 任务定位与核心目标

Route 4 与 Route 5 已完成内部方法演进与消融（`max-z` → `source` → `scratch` → `cont` → `rft / dpo / grpo / both` → `ren + 19 次多视角与三小模型融合`）。在 `D_test` 四组跨系统迁移（`25→aiops2021`、`22→aiops2021`、`25→nezha`、`22→aiops2025`）的 `k=5` 工单下，`ren|all+r0.6+e0.6+t0.6` 达到 `Entity@1 = 83.6`、`Entity@3 = 96.3`、`Type = 78.2`、`Joint = 66.6`。

Route 6 完成两件事：
1. **用已有预测补齐 Route 5 留下的两项关键分析（Stage 0，零重训 CPU 复算）**：采样次数–精度折中曲线（`N = 1, 3, 5, 9, 19` + 门控后全量平均调用次数）、“LLM 仅排组件 + 统计头定类型”解耦融合，以及按 `injection_id` 聚合的事件级（Incident-level）评估基准。
2. **完成四大类典型外部 Baseline 在完全相同协议下的同台对比（Stage 1 – Stage 4）**：
   - **Baseline 1（多模态事件图对比定位，必做）**：**`Nezha`**（ESEC/FSE 2023，`https://github.com/IntelligentDDS/Nezha`）。
   - **Baseline 2（有监督多模态深度 / GNN 联合诊断，必做）**：**`DiagFusion`**（IEEE TSC 2023，`https://github.com/AIOps-Lab-NKU/DiagFusion`）或 **`Eadro`**（ICSE 2023，`https://github.com/BEbillionaireUSD/Eadro`）；可选增补或替换 **`FAMOS`**（ICSE 2025，`https://github.com/alibabacloud-observability/famos`）。
   - **Baseline 3（统计变点与调用链谱分析无监督定位组，必做）**：**`BARO`**（FSE 2024 Best Artifact，`https://github.com/phamquiluan/baro` / `RCAEval`）+ **`TraceRCA`**（IWQoS 2021）或 **`MicroRank`**（WWW 2021）。
   - **Baseline 4（免微调大模型 `Few-Shot RAG + SOP Agent`，必做）**：对标 `RCACopilot`（EuroSys 2024）与 `Flow-of-Action`（WWW 2025）范式，用同一未微调 `LLMs/Qwen3.5-9B` 在目标域 `k-shot` 工单库上做检索增强 + SOP 策略卡推理。

---

## 2. 统一公平性协议与数据口径（所有 Baseline 必须逐项对齐）

1. **原始窗口数据源**：统一通过 `knowledge.eg_lite._default_evidence_path(dataset, split)` 读取对齐后的窗口 JSONL：
   - `dataset/data/context_evidence/<ds>_sampled/pos1_neg6/<ds>_trace_evidence_sample_2000_train.jsonl`
   - `dataset/data/context_evidence/<ds>_sampled/pos1_neg6/<ds>_trace_evidence_sample_1000_test.jsonl`
   - 记录字段包含 `trace_id, window_start, window_end, services/pods, traces, metrics, logs, timeseries, label, trace_topology_signature, trace_topology_name, split`。
   - 三模态解析统一复用 `knowledge/signals.py` 的 `parse_metric_series`、`parse_spans`、`parse_logs`。
2. **数据清洗与防捷径**：所有送入外部 Baseline 或 RAG-SOP 的数据必须先经 `knowledge.eg_lite.strip_injection_logs`（清除 `aiops2025 JVM` Chaos Mesh Byteman 注入日志）与 `library.prompts.strip_calendar_dates`（清除 `YYYY-MM-DD` 日历日期字符串，保留窗口内 `HH:MM:SS` 相对时序），禁止把 `window_start` 的日历日期作为特征。
3. **测试集、留出选参集与 `k-shot` 工单池逐 ID 对齐**：
   - 全部超参选择、聚合规则选择与提示词变体选择**只能在 `aiops2022` 留出注入（`held` / `dev`）上完成**，冻结写入 `results/lib/r6/frozen.json`。
   - 三个目标域 `D_test`（`aiops2021` 143 异常窗 / 35 次注入、`nezha` 143 异常窗 / 22 次注入、`aiops2025` 125 异常窗 / 64 次注入）只做一次性终测。
   - **有监督 / 检索类基线（Baseline 2、Baseline 4）**：必须逐档读取 [handoff/results/open_world_route4/preds/tickets.json](handoff/results/open_world_route4/preds/tickets.json) 中完全相同的工单窗口 ID（`k ∈ {1, 3, 5, 10, 全部}`，其中 `k = 3, 5` 跑齐 `s0, s1, s2` 三套独立抽样种子；`nezha` 排除与测试集共用的 4 次 `CODE_ERROR` 注入）。
   - **无监督对比类基线（Baseline 1 `Nezha`、Baseline 3 `BARO / TraceRCA / MicroRank`）**：统一使用目标域 `D_tr` 的 **`800` 条多天正常窗口**（与 Route 4 / Route 5 对应 `data/<ds>/split_manifest.json` 中的训练正常窗口一致）建立正常基线，零故障标签，作为跨所有 `k` 的水平参照线。若为某方法设计使用 `k` 张工单校准阈值或模态权重的增强变体，须单独命名汇报并保留原生零样本版本。
4. **候选组件归一与评估口径**：
   - 候选空间统一取 `library.open_world_attrib.candidate_entities`，组件名统一经 `library.open_world_attrib.service_of` 归一（Pod 副本后缀归一到服务名，宿主机节点 `node-*` / `aiops-k8s-*` 保留原名）。
   - 命中判定统一走 `library.xfer_rl_reward.is_true_entity`（`aiops2025` 双端边级 `NETWORK` 标签命中任一端算对），同时在输出 JSON 中额外保存完整双端标签匹配口径 `strict1`。
   - **双粒度汇报**：
     - **主表（1 分钟窗口级，Window-level）**：与 Route 4 / Route 5 同口径，按故障类型宏平均汇报 `Entity@1`、`Entity@3`、`Type`、`Joint`（类型与组件同时正确），并使用按 `injection_id` 分层的配对 bootstrap（1,000–2,000 次）计算相对 `ren|all+r0.6+e0.6+t0.6` 的配对差与 95% CI。
     - **附表（故障事件级，Injection-level）**：将同一次 `injection_id` 内所有测试异常窗口的得分或票数聚合后每事件评估一次，对齐 `Nezha`、`BARO`、`MicroRank` 原论文的事件级口径。
   - **无类型输出基线的公平配对**：`Nezha`、`BARO`、`TraceRCA`、`MicroRank` 只输出组件排名。除纯定位 `Entity@1 / Entity@3` 外，统一汇报 **`同一套 k-shot 工单路由器（或路由器 + 无组件名类型分类器）判类型 + 该基线排组件`** 的组合 `Joint` 与端到端全对率。
   - **端到端系统评测**：所有方法统一接在 Route 4 / Route 5 冻结的同一前端多天门控（[handoff/results/open_world_route4/](handoff/results/open_world_route4/) 对应 `detect` 输出）之后，汇报端到端组件检出率、端到端类型+组件全对率、`AD_F1`、`FPR`、新日期 `FPR`（`FRESH_DAYS`）与省调用率。若 Baseline 2（如 `Eadro`）自带异常检测头，额外单列一行汇报其原生检测头在 `D_test` 与多日期新鲜正常窗口上的表现。

---

## 3. Stage 0：Route 5 零重训补全分析（CPU）

直接复用 [handoff/results/open_world_route5/](handoff/results/open_world_route5/) 与远端已保存的 Route 5 预测输出（若本机缺原始 `cot-draws` / `views`，在远端执行机运行）：

1. **采样次数–精度折中曲线（`N = 1, 3, 5, 9, 19`）**：
   - 从已保存的 `cot`（1 次贪心）、`cot-draws`（取前 `0, 1, 2, 4, 10` 条采样）和 `views`（取前 `0, 1, 2, 4, 8` 条改名副本）按预算子集混合，配套完全相同的 `+r0.6+e0.6+t0.6` 三小模型融合，汇报 `k = 3, 5, 全部` 上的 `Entity@1 / Entity@3 / Type / Joint`：
     - `N=1`：`1` 贪心
     - `N=3`：`1` 贪心 + `1` 采样 + `1` 改名
     - `N=5`：`1` 贪心 + `2` 采样 + `2` 改名
     - `N=9`：`1` 贪心 + `4` 采样 + `4` 改名
     - `N=19`：`1` 贪心 + `10` 采样 + `8` 改名（Route 5 现状）
   - 同步汇报折算前端门控省调用率（`saved ≈ 86.4%–89.5%`）后的**全量窗口平均每窗 LLM 调用次数** `N_eff = N × (1 - saved)`，例如 `N=1` 约 `0.12` 次/窗、`N=5` 约 `0.6` 次/窗、`N=19` 约 `2.2` 次/窗。
   - 同时对照 `N=3 / 5` 的纯原提示词采样（无改名视角）与含改名视角，确认改名推理视角在低预算下是否优于随机采样。
2. **组件与类型解耦融合**：
   - Route 5 实测大模型在 `k ≥ 5` 的类型准确率低于纯统计小模型（`k=5` 低 `-3.5 pp`，`k=10` 低 `-5.9 pp`），尤其常把 `aiops2025` 的 `NETWORK` 误判为 `CODE_ERROR`。
   - 在 `aiops2022 held` 上对比解耦解码器：组件排名由 `LLM 多视角边缘分布 P(c) + 无组件名排序器 P_ranker(c)` 决定，故障类型仅由 `工单路由器 P_router(t) + 无组件名类型分类器 P_type(t)` 决定（同时测试 `k=1` 保留 LLM 类型票、`k ≥ 3` 类型交由统计头的规则）。在 `held` 上确认是否胜出后写入 `frozen.json`，并在 `D_test` 与原融合并列汇报。
3. **事件级（Injection-level）聚合基准**：
   - 对 Route 5 的 `no LLM`、`cont greedy`、`cont fused`、`ren fused` 按 `injection_id` 聚合（同一次注入内各窗口的融合得分/投票分布取平均后再取 Top-1 / Top-3），作为 Stage 1–4 附表的对照基准。

---

## 4. 四大类外部典型 Baseline 详细规格（Stage 1 – Stage 4）

### 4.1 Baseline 1：`Nezha`（ESEC/FSE 2023，多模态事件图模式对比定位）

- **参考实现**：`https://github.com/IntelligentDDS/Nezha`（Yu et al., ESEC/FSE 2023）。
- **核心算法适配要求**：原仓库面向特定 OpenTelemetry CSV 目录格式，执行方将其核心事件提取、事件图构建与根因打分算法干净适配/移植到本仓库统一的四数据集 `context_evidence` 数据接口。
  - **三模态事件提取**：
    - **指标异常事件**：用目标域 `D_tr` 的 `800` 条正常窗口拟合每个 `<component, metric>` 的正常统计分布（中位数/均值与 IQR/标准差，按 Nezha 异常指标规则设越界阈值），测试窗口指标越界时生成 `<component, metric_name, up/down>` 事件。
    - **调用链异常与拓扑事件**：从 `parse_spans` 提取 `caller → callee` 父子边；用 `D_tr` 正常窗口同 `<service, operation>` 的自耗时/总耗时分布标定慢调用阈值，生成慢调用事件与非健康状态（错误码）事件。
    - **日志事件**：从脱敏清洗后的 `parse_logs` 对日志正文做轻量模板提取（Drain 或正则归一化去除动态数字、IP、UUID、十六进制串），生成 `<component, log_template / severity>` 事件。
  - **故障期 vs 无故障期模式对比**：用 `D_tr` `800` 条正常窗口统计无故障期事件出现频率与成对共现/转移支持度；对每个测试异常窗口（窗口级）及同一次注入的窗口集合（事件级）构建故障期事件图，计算异常事件对支持度差异与图局部化得分，按组件聚合输出完整排名。
- **公平性约束**：对微服务 Pod/服务、宿主机节点（`node-*`、`aiops-k8s-*`）及 VM 实例（`Tomcat*` / `MG*` / `IG*`）一视同仁建事件并参与排名，不得丢弃宿主机候选。
- **预期对照价值**：在 `nezha` 数据集（与原论文同源）及另外三个系统上给出窗口级与事件级双口径对比，衡量事件图方法在单分钟短窗口噪声、非侵入采集及故障类型分类上的表现。

### 4.2 Baseline 2：`DiagFusion`（IEEE TSC 2023）或 `Eadro`（ICSE 2023）（有监督多模态深度 / GNN 联合诊断）

- **参考实现**：
  - `DiagFusion`：`https://github.com/AIOps-Lab-NKU/DiagFusion`
  - `Eadro`：`https://github.com/BEbillionaireUSD/Eadro`
  - 可选增补/替换：`FAMOS`（ICSE 2025，`https://github.com/alibabacloud-observability/famos`）
  - 至少完整跑通 **1 个** 代表性有监督多模态 GNN 联合诊断模型（同时输出根因组件分布与故障类型分布）；若算力充裕可同时跑 `DiagFusion` 与 `Eadro`。
- **跨系统图结构与节点特征对齐要求**：
  - 每个窗口构建一张组件关系图：节点为窗口 `candidate_entities`（含微服务与宿主机节点），边包含调用链 `caller → callee` 边以及指标/日志可提取的部署边 `service/pod ↔ host_node`（按无向或双向关系传入消息传递层）。
  - 节点特征整合三模态信息：① 该节点在各资源族上的指标偏离/统计序列（对齐 `D_tr` `800` 条正常窗口尺度）；② Span 时延、自身耗时占比、错误率、调用深度与出入度；③ 日志严重度计数与日志文本语义向量/哈希特征（如轻量 TF-IDF/SVD 或冻结文本编码，严禁泄漏日历日期和注入工具关键词）。
  - **禁止使用固定词表的组件名 one-hot 作为节点输入**：骨干网络与组件定位打分头（对图内各节点输出标量 logit 后做图内 softmax）必须与具体系统组件个数解耦，确保同一模型可在源域与目标域之间无缝迁移。图池化分类头输出故障类型概率。
- **两种训练范式 × 全套 `k-shot` 曲线（`k ∈ {1, 3, 5, 10, 全部}`，`k=3, 5` 三套种子）**：
  1. **`Target-Only k-shot`**：仅在目标域当次 `k` 套工单窗口上从头训练。必须在 `aiops2022 held` 上调好隐藏维、GNN 层数、dropout、权重衰减、学习率与早停/轮数，确保不因超参不当导致人为欠拟合。
  2. **`Cross-System Pretrain + k-shot Finetune`**：先在源域（`25` 或 `22`，严格对应 Route 4/5 四组迁移方向）全部训练异常窗口上预训练 GNN 骨干与组件定位头，再在目标域 `k` 套工单上重置/微调目标域类型头并微调全网。该范式与 `M_src → Target k-shot` 拥有完全对等的源域与目标域监督信号。
- **可选检测头评测**：若采用 `Eadro` 并实现原生异常检测头，使用目标域 `800` 条正常窗口 + `k` 套工单训练检测头，额外单列汇报其在 `D_test` 与 `FRESH_DAYS` 上的 `AD_F1 / FPR / 新日期 FPR / 端到端全对`。

### 4.3 Baseline 3：`BARO`（FSE 2024）+ `TraceRCA`（IWQoS 2021）或 `MicroRank`（WWW 2021）（统计与调用链无监督基线组）

- **参考实现**：`https://github.com/phamquiluan/RCAEval`（`pip install RCAEval`）与 `https://github.com/phamquiluan/baro`。必须至少包含 **1 个多变量指标统计代表（`BARO`）** 与 **1 个调用链传播/谱分析代表（`TraceRCA` 或 `MicroRank`）**。
- **适配要求**：
  - **`BARO`**：提取窗口内 `timeseries / metrics` 多变量序列并结合 `D_tr` `800` 条正常窗口作为参考正常分布，运行 BARO 的变点/非参数鲁棒统计打分（RobustScorer / BOCPD 或与原库等价的鲁棒偏离检验），再将指标得分聚合到所属组件（对于调用边指标，在 `aiops2022 held` 上对比“归属 callee” vs “归属两端”并冻结最优规则）。注意：当窗口仅含少量采样点时，若原生 BOCPD 因序列过短退化，需同时记录并在 `held` 上核查采用原库 RobustScorer 分支的数值，避免人为制造退化。
  - **`TraceRCA` / `MicroRank`**：用 `D_tr` `800` 条正常窗口拟合每个 `<service, operation>` 的正常耗时分布与错误基线；在测试异常窗口（窗口级）及同一次注入聚合窗口（事件级）内区分正常与异常 trace/span，按异常边局部化或覆盖谱分析（Ochiai / PageRank 权重）对服务排序。若窗口完全无异常 trace 或真凶为不在 trace 中的宿主机节点，保持原生算法输出不加人工补丁，并在**按故障类型拆解表**中展示单调用链方法在 `NETWORK / CODE_ERROR` 与 `DISK / HOST CPU` 上的差异。

### 4.4 Baseline 4：免微调 `Few-Shot RAG + SOP Agent`（对标 `RCACopilot` / `Flow-of-Action`）

- **控制变量**：基座固定为与主方法完全相同的未微调 **`LLMs/Qwen3.5-9B`**（`thinking = False`，压缩证据 `compact_evidence`，开启去日期与去注入日志），目标域可用案例严格限定为当次 `tickets.json` 中的 `k` 套工单窗口，零梯度更新。
- **检索与 SOP 构造**：
  - **SOP 诊断规程**：在提示词中给出目标域各候选故障类型的结构化 SOP 检查规程与判别要点（复用 `library/` 已有策略卡/指南，不注入任何路由后验分数）。
  - **Few-Shot 工单检索（RAG）**：对每个测试异常窗口，从当次 `k-shot` 工单池检索最相似的 `m` 条工单案例（推荐 `m = 3`，在 `k = 1` 且类别较多时按可用工单上限截断并覆盖不同类别）。在 `aiops2022 held` 上对比两项检索与呈现设计并冻结更强的一版（给足基线竞争力）：
    1. 检索相似度：无组件名 19 维物理窗口特征标准化余弦/欧氏距离 vs 去组件名文本 Embedding（如已有 `Qwen3-Embedding-8B`）；
    2. 示例组件名呈现：示例保留原组件名 vs 示例组件名匿名化（如 `SVC_A`、`HOST_1`），防止模型直接照抄历史示例里的故障服务名。
  - **严格控制提示词长度与截断**：确保 `m` 条精简工单示例 + SOP + 当前测试窗口总长度落在 `max_model_len` 预算内，报告 `unparseable` 与截断率（目标 `< 2%`）。
- **双解码器对照**：
  1. **`RAG-SOP (greedy, 1-call)`**：直接对标 `cont|greedy` 与 `ren|greedy`；
  2. **`RAG-SOP + 融合 (all+r0.6+e0.6+t0.6)`**：对同一 RAG-SOP 提示词做与 Route 5 完全相同的多视角投票（或采样+改名视角）并融合同一批 `k` 工单拟合的三个小模型，严格剥离融合解码器的增益，量化“源域微调 + 目标域改名微调”相对“免微调 RAG + SOP”的净贡献。

---

## 5. 预期检验的假设与诚实汇报纪律

| 对比主线 | 预期检验的问题 |
|---|---|
| 主方法 vs `Nezha / BARO / TraceRCA` | 窗口级及跨模态故障（`CODE_ERROR`、`PORT_MISCONFIG`、`JVM`、宿主机故障）上的定位优势；事件级聚合下在 `nezha` 上相对原生 `Nezha` 的表现 |
| 主方法 vs `DiagFusion / Eadro` | `k = 1, 3, 5` 极少样本与跨系统迁移下的冷启动优势；随 `k → 全部` 增长时差距是否收窄或反转 |
| 主方法 vs `Few-Shot RAG + SOP` | 同基座、同 `k-shot` 工单、同融合解码器下，参数化迁移 + 改名微调相比免微调检索提示的净收益 |
| 采样预算与解耦融合（Stage 0） | `N = 3 / 5`（全量平均 `< 0.7` 次/窗）相对 `N = 19` 的精度保留率；类型交给统计头能否消除 `aiops2025 NETWORK → CODE_ERROR` 误判 |

**硬纪律**：所有外部 Baseline 必须在 `aiops2022 held` 上调通确认无实现缺陷；任一 Baseline 在某数据集、某 `k` 档或某类故障上优于主方法时，原样汇报数字并在按故障类型拆解表中解释原因。

---

## 6. 冒烟测试与硬断言（Smoke Tests）

### 6.1 环境隔离与仓库回归
不破坏现有 `mindlog` 与 `swift` 环境依赖；若引入外部库（如 `RCAEval`、`pyg`），优先用现有 `numpy / scipy / scikit-learn / torch` 干净适配，或使用独立虚拟环境并在文档记录安装命令。每次改完代码必跑：
```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
"$PY" -m compileall -q helper models evaluation scripts utils preprocessing knowledge library
"$PY" scripts/checks/check_lib_smoke.py
```

### 6.2 反稻草人合成自测（`--selftest` 硬门槛）
每个 Baseline 模块必须附带秒级 CPU `--selftest`：构造至少 3 类明确的合成故障窗口（① 宿主机 CPU/磁盘指标突增；② 叶子微服务 Span 慢调用/报错；③ 某服务 ERROR 日志爆发），断言：
- `BARO` 在指标突增案例上命中真凶 `Top-1`；
- `TraceRCA / MicroRank` 在调用链异常案例上命中真凶 `Top-1`；
- `Nezha` 与 `DiagFusion / Eadro` 在全部三类合成案例上命中真凶 `Top-1`；
- `RAG-SOP` 提示词构造器通过长度上限、零日期残留、零注入日志残留、零路由概率泄漏、检索集合排除自身 `injection_id` 断言。

跑 `D_test` 前先在 `aiops2022 held`（`Nezha` 同步在 `nezha` 训练池留出注入）做健全性检查并将选中超参与 `held` 成绩写入 `results/lib/r6/frozen.json`。若某 Baseline 在自身优势故障类上接近随机水平，先排查特征映射、时间对齐与归一化 Bug 再继续评测。

### 6.3 一致性与零泄漏审计（`audit` 子命令）
- 校验所有 Baseline 的测试异常窗口集合、`tickets.json` 各档 ID、组件归一映射及 `is_true_entity` 口径与 Route 5 100% 一致；
- 校验所有输入窗口与提示词中 `YYYY-MM-DD` 日历日期残留为 `0`、Byteman 注入日志残留为 `0`、训练/检索工单与 `D_test` 的 `injection_id` 交集为 `0`。

---

## 7. 交付物与文档同步

- **代码**：适配器与 Baseline 实现放进 `library/`，统一调度脚本放进 `scripts/pipeline/open_world_route6_baselines.py`，统一评估与配对 bootstrap 脚本放进 `scripts/analysis/open_world_route6_eval.py`（均使用 `argparse`，幂等支持跳过已完成产物）。
- **实测报告**：撰写 `docs/analysis/open_world_route6_external_baselines.md`，包含：
  1. Stage 0 采样次数折中曲线（含 `N_eff`）、类型/组件解耦融合结果；
  2. 四组迁移 `k = 1, 3, 5, 10, 全部` 窗口级主对比总表（含配对差与 95% CI）；
  3. 按 `injection_id` 聚合的事件级对比附表；
  4. 分数据集与分故障类型（`CPU / MEMORY / DISK / NETWORK / JVM / CODE_ERROR / PORT_MISCONFIG`）的胜负归因表；
  5. 接统一多天门控后的端到端对比表与推理耗时/调用账本（含 `Eadro` 原生检测头若启用）；
  6. 失败案例、限制与一键复现命令。
- **文档同步**：更新 `docs/README.md` 索引、`docs/run.md` 复现小节；若 Stage 0 或新基线带来冻结默认改动，写入 `docs/improvements.md`（`IMP-045+`）。遵循 `AGENTS.md` 写作规则（中文平实直陈事实与数字，不写先划界句，不贴大段日志或原始 JSON）。
- **轻量归档与提交**：指标 JSON、`.jsonl.gz` 逐样本预测、`frozen.json` 及 Slurm 脚本归档至 `handoff/results/open_world_route6/`，更新 `handoff/README.md`；权重与大中间缓存留在 `checkpoints/` 与 `results/`，禁止入 git；全部自检通过后提交并推送至 `origin/main`。
