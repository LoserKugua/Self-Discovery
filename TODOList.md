# Route 2 开放世界探索与自演化归因总计划（高自主权版）

本计划把架构设计、代码实现、消融实验与自由探索的自主权交给远端执行者。所有命令在仓库根 `/root/autodl-tmp/proj/Self-Discovery` 执行。

---

## 1. 已确立的实证前提与总目标

前期三份实测报告已经明确了边界和基线，后续工作直接基于这些结论向前推进：

- [docs/analysis/cross_domain_and_lofo.md](docs/analysis/cross_domain_and_lofo.md)：闭集同分布分类已由 `p2_hybrid` 路由与 `normal_guard` 逼近上限（四数据集 `AD F1 76.4–90.8pp`、`ATI Macro F1 73.8–88.1pp`）；跨系统零样本下 `B0` 路由 `AD F1 15.5`、`Unseen ATI 0.0`。
- [docs/analysis/open_world_lofo_route1.md](docs/analysis/open_world_lofo_route1.md)：大模型不适合直接承担数值阈值 `NORMAL` 检测。难负例 `ow`（95% 异常）和 `1:1` 补写 `ow_bal`（92% 正常目标靠按标签补写）均未学出可靠正常边界，大模型对 AD 检测贡献为 `-0.1` 至 `-2.0pp`。
- [docs/analysis/open_world_route1_1_v2_diag.md](docs/analysis/open_world_route1_1_v2_diag.md)：
  - 摘要写明 `all families quiet` 的正常窗，未微调 `Qwen3.5-9B` 仍将 `73.5%`（`aiops2025` `430/585`）和 `95.1%`（`aiops2021` `617/649`）判为异常。
  - 双层分工基线已跑通雏形：修复后摘要 + 仅路由器门控 + 高置信已见类归路由器 + `open_world` 窗口归插卡基座 LLM，零重训达 `AD F1 86.9 / 类型正确率 57.5 / 未见类型正确 24.1 / 省调用 92.6%`（纯路由 `86.5 / 57.7 / 0.0`；叠加当前包络后未见升至 `31.9` 但 `AD F1` 降至 `78.2`）。
  - `aiops2025` 存在 Chaos Mesh Byteman 注入日志泄漏：训练集 `100/125`、测试集 `9/17` 的 `JVM` 窗口含有注入工具规则名，开启 `LIB_DROP_INJECTION_LOGS=1` 后 `LOFO-B JVM` 检出由 `10/17` 跌至 `1/17`、类型正确由 `1/17` 跌至 `0/17`。
  - `IMP-032` 的摘要规则参考过 `LOFO-A/B/C` 的 `D_test`。

**总目标**：在零测试集调参、零注入日志泄漏、扩充未污染留出基准的前提下，把“统计门控/路由管检测与高置信闭集 + 大模型管开放世界归因、根因实体定位与新策略卡自发现”推进到统计显著且可复现的完整系统。

---

## 2. 代码自主权与五条硬红线

### 自主权范围
- 可自由新增或重构 `library/`、`knowledge/`、`scripts/pipeline/`、`scripts/analysis/`、`scripts/checks/` 下的模块、门控算法、Prompt 结构、S4 目标构造器、LoRA 训练配方与评测脚本。
- 既有闭集四数据集主流水线的默认行为保持不变，新能力通过新增模块、子命令、CLI 参数或环境变量开关隔离。
- 允许根据 `D_val` 与开发折的真实误差分布，调整甚至推翻下文轨道中的局部假设。

### 五条硬红线
1. **严禁看 `D_test` 调参或选方案**：特征门槛、OOD 分数、门控阈值、Prompt 变体、卡片模板、超参与模型选择一律只在 `D_tr` 上拟合、在 `D_val` 或 `D_tr` 内部伪留出类（pseudo-LOFO）上验证。`LOFO-A/B/C` 降级为开发/回归集（dev folds）；主结论必须在**未污染的新留出折（clean folds）**上一次性终测产生。
2. **强制剥离故障注入痕迹**：所有涉及 `aiops2025` 的训练与评测默认开启 `LIB_DROP_INJECTION_LOGS=1`。同时审计 `aiops2021`、`aiops2022`、`nezha` 是否存在注入工具直写故障名的日志或 span 标签，若存在一并清洗并登记规则。
3. **去日期与无路由泄露**：开放世界慢通道统一开启 `LIB_STRIP_DATES=1`、`LIB_HIDE_ROUTER_INFO=1`、`LIB_NO_P1_CARD=1`。
4. **保持既有静态与运行时守卫**：新增代码遵守 `scripts/checks/check_lib_smoke.py` 的 `no_scalar_objective_naming` 以及 `assert_no_val` / `assert_no_test` 切分断言。
5. **先小步证伪再扩跑**：每个新想法先在 `D_val` 或 1–2 个伪留出折做低成本验证；相对更简基线无净增益则直接砍掉并如实记录负面结果，把算力集中投给有效方向。

---

## 3. 主干地基（必做：Stage 0 & Stage 1）

### Stage 0：数据卫生审计、复现性对齐与 Clean-LOFO 基准
- **任务**：
  1. 查清并修复 `IMP-032` 遗留的 `LOFO-C` 重拟合差异（远端裁剪 3 维 / 超标率 `6.75%` vs 本地 0 维 / `4.13%`），确保跨机器拟合结果与哈希确定性一致。
  2. 全量扫描四数据集的 `logs / traces / metrics` 文本，产出故障注入字面泄漏审计表，固化并测试清洗正则（覆盖 `aiops2025` 的 `LIB_DROP_INJECTION_LOGS=1` 及其他数据集新发现项）。
  3. 构建未污染 **Clean-LOFO** 基准（从未参与 `IMP-032` 调参的留出折），将未见故障总量扩充至数百条以收窄 bootstrap 置信区间。参考组合（可按样本量与代表性自定 6–10 个折）：
     - `aiops2022`：4 个单类留出折（`CPU / MEMORY / NETWORK / DISK`）
     - `nezha`：3 个单类留出折（`CPU / NETWORK / CODE_ERROR`）
     - `aiops2021`：非 `JVM` 单类留出折（`CPU / MEMORY / NETWORK / DISK`）
     - `aiops2025`：其余未污染折（如 `CPU / MEMORY / NETWORK`，全程 `LIB_DROP_INJECTION_LOGS=1`）
     - 原 `LOFO-A/B/C` 保留为 dev folds，单独列示对照。
  4. 在 Clean-LOFO 上跑通零微调基线：`B0`（纯已见路由）与 `Route 1.1 分工基线`（仅路由器门控 + 插卡基座）。
- **预期结果**：
  - 四数据集注入泄漏审计表完成且清洗后命中为 `0`；
  - 同一输入重复拟合两次 `open_world_gate.json` 的维度与阈值逐位一致；
  - 产出 Clean-LOFO 基准 JSON 与基线指标表，作为后续所有轨道的统一对比尺。

### Stage 1：基于伪留出（Pseudo-LOFO）校准的开放世界门控
- **要解决的问题**：当前逐维 `max` 分位包络存在多重检验尾部膨胀（dev 折正常窗误放 `40–67` 条，拉低 `AD F1 8.0pp`）；去掉包络又会漏掉被已见路由器高置信判成 `H_NORM` 的未见故障。
- **自主设计空间**：
  - 在 `D_tr` 内部二次留出一个已见类充当伪未见类（pseudo-unseen），在 `D_val` 上做无泄漏的校准与阈值选择。
  - 方法自选或组合：协方差/PCA 重构残差、Ledoit-Wolf 马氏距离、分族聚合能量分、Isolation Forest / One-Class、Conformal p-value + Benjamini-Hochberg 校正、路由器 logit 能量或最大类外残差特征融合、跨天稳健缩放（按日期块/时间块标准化）。
- **预期结果**：
  - 在 `D_val` 伪留出评测与 Clean-LOFO `D_test` 上，相比 `仅路由器门控`，未见故障放行召回率提升 **`≥ +8pp`**；
  - 整体 `AD F1` 相对 `仅路由器门控`（及 `B0`）折损 **`≤ 1.5pp`**（或持平/超越）；
  - 总省 LLM 调用率 **`≥ 80%`**。

---

## 4. 深度探索与创新轨道（择优打透 2–3 条 + Track X 自主拼装）

不必把四条轨道平均铺开。跑完 Stage 0–1 后，结合真实误差分析，重点深挖最有增益的 2–3 条，并留出预算做 Track X 自由创新。

### Track A：纯异常归因与匿名卡片元微调（Meta-Attribution SFT）
- **核心假设**：此前 SFT 损害未见类（如 `LOFO-C JVM 42.9% → 21.4%`），根源在于混入了失衡/补写的 `NORMAL` 样本，且固定策略名（`H_CPU`、`H_DISK`）让模型背诵了已见类输出先验。
- **自主实现方向**：
  - SFT 完全剔除 `NORMAL`，仅在异常窗口（或门控放行的高难异常集）上训练归因与证伪；推理时仅挂载在非 `guard_normal` / `open_world` 分支。
  - **卡片匿名化与 Episodic 元训练**：训练时对策略 ID 与类型名做随机符号置换（如 `S1..Sk` / `TYPE_A..TYPE_K`），或构造模拟未见类 episode，迫使模型依据插入卡片的 `applicability` 与检验步骤做证据对齐和反证；也可探索多数据集联合元微调（严格剔除目标折留出类与注入日志）。
  - 可同步对比 thinking on/off、SFT 步数/学习率、仅做 LoRA 在 `open_world` 子集上的表现。
- **预期结果**：在 Clean-LOFO `open_world` 分支上，微调模型相比未微调基座 `Unseen ATI` 统计显著提升 **`≥ +8pp`**（95% bootstrap CI 下界 `> 0`），同时 `Seen ATI` 不退化。

### Track B：因果拓扑优先级与对比式证伪推理
- **核心假设**：`PORT_MISCONFIG` 下游 `gRPC 14` 会引发上游 `Frontend HTTP 500`，单次直出容易被表象误导；无显式报错日志的应用故障容易被长文本指标淹没。门控已拦截 `85%–92%` 窗口，慢通道完全承受得起更精细的推理预算分配。
- **自主实现方向**：
  - 两阶段漏斗：先由轻量步骤或模型初筛 Top-2/3 竞争假设，再执行**成对对比证伪（Pairwise Falsification）**。
  - 按调用链 `叶子 → 根` 的因果优先级重排证据，区分上游症状（`500`/高延迟）与下游根因（`status=14`/超时/资源打满）。
  - 针对慢通道重新裁剪/结构化上下文，压掉无关噪声指标与冗余日志；可对比单步 vs 多步/自洽投票。
- **预期结果**：dev 折 `PORT_MISCONFIG` / `CODE_ERROR` 及 Clean-LOFO 跨模态易混未见类的归因准确率较单次直出基座提升 **`≥ +10pp`**；总等效 LLM 调用开销 **`≤ 0.30x`** 全量窗口。

### Track C：新故障策略卡自发现闭环（Few-Shot / Zero-Label Card Self-Discovery）
- **核心假设**：当前插入的未见类策略卡为人工编写。若仅凭门控捕获的少量 OOD 窗口（如 `k = 1, 3, 5` 条带标签小样本，或 `D_tr/D_val` 上无标签 OOD 聚类簇）由大模型自动归纳新策略卡（可复用或改造 `library/evolve.py` 的 `ADD` 算子与结构校验）并热插拔入库，将直接完成“策略库自发现与自演化”的核心闭环。
- **自主实现方向**：
  - 设计从 OOD 样本抽取判别证据 → 生成符合 schema 的 `Strategy` 卡片 → 在 `D_val`/已见类上做误触发审核（反回归）→ 热插拔入库的自动管线。
  - 对比：`No-Card` vs 自由开放命名（无卡） vs 自动生成卡（`k=1/3/5` 或无标签簇） vs 人工手写卡上界。
- **预期结果**：自动归纳卡在 Clean-LOFO 未见类上恢复人工手写卡 **`≥ 75%–85%`** 的归因准确率，显著高于 `No-Card` 与自由开放命名基线；生成卡片 `100%` 通过 schema 与模态检查，且对已见类 `Seen ATI` 造成的退化 **`≤ 2pp`**。

### Track D：超越粗分类——根因实体定位与证据溯源忠实度
- **核心假设**：固定类别 GBDT 路由器无法输出动态拓扑中的具体故障实例（哪个服务/Pod/节点），而四个数据集原始标签均包含根因实体字段（`instance / service / cmdb_id / affected_service`）。
- **自主实现方向**：
  - 统一四数据集实体归一化与评测口径（`Entity@1 / Entity@3`、`Type+Entity` 联合准确率、引用证据 ID `[Mxx]/[Lxx]/[Txx]` 与真实故障实体的一致率）。
  - 对比平凡启发式基线（如“取窗内最大 `z_norm` 指标所属实体”或“取最慢 span 实体”）与慢通道多步拓扑推理的差距。
- **预期结果**：在 Clean-LOFO（及四数据集）上给出完整的 `Entity@1 / Entity@3`、`Type+Entity` 与引证一致率，较“最大单指标偏离实体”启发式基线提升 **`≥ +10pp`**。

### Track X：自由探索与组合实验室（Open Sandbox）
- **预留约 `25%–30%` 的算力与设计空间，不设固定套路**。结合 Stage 0–1 和前序轨道暴露的真实误差模式，自主提出、拼接或推翻新机制，例如：
  - 将冻结 `Qwen3-Embedding-8B` kNN 检索到的历史相似窗口证据（`library/emb_selector.py`）对比注入慢通道辅助难例归因；
  - 对 `open_world` 窗口引入多视角自洽度/置信度拒识，把真正未知且无卡的窗口输出为 `UNKNOWN_NOVEL_FAULT`（并统计拒识 AUROC / F1）；
  - 跨系统统一元策略库 + 跨数据集迁移重测（检验去除 `1e-6` 与注入泄漏后的真实零样本泛化）；
  - 任何你在实验日志里发现的新现象驱动的原创想法。
- **唯一准入规则**：每个自创 idea 在文档中写清“针对的具体失败模式 → 机制 → `D_val`/dev 最小证伪实验 → 留/弃判决”。有效的模块合入 `Final System` 做统一消融表，无效的保留简短负面结论。

---

## 5. 冒烟测试与验收门禁（Smoke Tests & Gates）

### 5.1 每次改代码必跑的基础回归
```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
"$PY" -m compileall -q helper models evaluation scripts utils preprocessing knowledge library
"$PY" -m library.open_world_gate --selftest
"$PY" -m library.build_sft_targets --selftest
"$PY" scripts/checks/check_lib_smoke.py
```
- 要求：`compileall` 退出码 `0`，`check_lib_smoke.py` **`13/13 PASS`**。
- 每个新增核心模块都必须提供纯 CPU 秒级确定性 `--selftest`（覆盖正常路径、边界输入、反例与 roundtrip），并在 CI/交付前跑通。

### 5.2 跑 GPU 任务前必跑的数据隔离与防泄漏冒烟
- 确认 `D_tr / D_val / D_test` 的 `sample_id` 与 `groundtruth_id` 跨切分零重叠。
- 确认所有 LOFO 折的路由器训练数据、P1 规则、OOD 门控拟合数据、SFT 训练文本中留出未见类样本数为 **`0`**。
- 确认开放世界 prompt 文本中 `YYYY-MM-DD` 命中数为 **`0`**、路由概率字段命中数为 **`0`**。
- 确认 `aiops2025`（及排查出的其他数据集）启用清洗开关后，注入器日志正则命中数为 **`0`**。
- 对任何新模型或新 prompt 先跑 16–32 条样本的小批量推理 dry-run（若涉及 SFT 则先跑 5–10 步 dry-run）：要求 `unparseable == 0`、`illegal_types.count == 0`、显存与吞吐正常。

### 5.3 出报告前必跑的统计显著性与基线对照
- Clean-LOFO 与跨系统主结论统一使用配对分层 bootstrap（`B >= 2000` 或 `5000`），同时给出点估计与 95% 置信区间。
- 必须包含对应任务的平凡基线对照：纯 `B0` 路由、“门控未拦即判异常”、`No-Card`、未微调基座 `Base`、最大 `z_norm` 实体启发式（针对 Track D）、`Route 1.1` 分工基线。
- 任何模块相对更简基线无净增益时，如实剔除或记录为负面结果。

---

## 6. 交付物与仓库同步

- **代码与自测**：放入对应目录（`library/`、`knowledge/`、`scripts/`），所有 CLI 脚本用 `argparse`，出错返回非零并打印修复命令。
- **文档更新**：
  - 新增技术改进按规范登记到 `docs/improvements.md`（`IMP-033+`）；
  - 新增运行入口同步更新 `docs/run.md` 与 `docs/README.md` 索引表；
  - 撰写完整实测报告 `docs/analysis/open_world_route2_exploration.md`，覆盖 Stage 0–1、所选轨道、Track X 探索（含留弃判决与负面结果）、`Final System` 逐组件消融与复现命令（不贴大段日志或原始 JSON）。
- **轻量化产物归档**：指标 JSON、逐样本 `preds_*.jsonl`、门控参数、自动发现的策略卡与 Slurm 脚本归档至 `handoff/results/open_world_route2/`，更新 `handoff/README.md`；大权重、原始证据图与中间大文件留在 `checkpoints/` 和 `results/`，禁止提交入 git。
- **收尾检查**：跑完 §5.1 全部自检后提交并推送至 `origin/main`。
