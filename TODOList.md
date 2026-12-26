# 跨数据集迁移与未见故障（LOFO）实验 TODOList

目标：脱离同域封闭集合表格分类，在**跨系统迁移（多→少、少→多）**与**同域未见故障（Leave-One-Fault-Out）**三个阶段中，量化验证 LLM + Self-Discovery 可插拔自然语言策略库相对于传统 GBDT 路由与单路径 LLM 的不可替代价值。

---

## 1. 统一实验约束与对照基线

### 1.1 硬约束
- **彻底无路由输入、无目标域监督规则泄漏**：全程开启 `LIB_HIDE_ROUTER_INFO=1`（无 `p1-router` 后验、无 `[Verify] router=`）+ 新增 `LIB_NO_P1_CARD=1`（剥离 `P1 Verification Card` 中的 `DIS_*` 监督规则）+ `LIB_STRIP_DATES=1`（剥离 `YYYY-MM-DD` 日历日期）。
- **取消 `w_test` 先验比例对照**：测试集 `D_test` 直接报告真实分布标准指标（`w_split = 1.0`），同步保留 `per_type`、`TP/FP/FN` 与 `illegal_types`。
- **严格零目标域/零留出类训练标签**：
  - 阶段一、阶段二的目标域 `D_tr` 严禁参与 S4 目标生成、S5 SFT 或任何规则/特征统计拟合；
  - 阶段三 LOFO 的留出故障类严禁进入 S4、S5 或 GBDT 路由器。
- **固定评测入口纪律**：每次 `(源域 -> 目标域)` 或 LOFO 迁移测试写入独立运行目录（`results/lib/xfer_*` / `results/lib/lofo_*`），避免复用目录触发 `TestEvalGuard` 次数限制。

### 1.2 统一对照基线

| 代号 | 方案 | 作用 |
|---|---|---|
| `B0-GBDT` | 源域（或 LOFO 已见类）训练的 GBDT+LR 路由器直接预测 | 量化传统表格分类器在跨系统漂移与未见故障（召回恒为 `0%`）上的失效边界 |
| `B1-Base-Single` | 未微调 `Qwen3.5-9B` 基座 + 单路径全局策略 `G` + 目标域 K1 定义 | 衡量基座模型零样本下限 |
| `B2-Base-Lib` | 未微调 `Qwen3.5-9B` 基座 + 目标域策略库（含未见类卡片） | 衡量策略库卡片在零微调时的先验增益 |
| `B3-SFT-Single` | 源域（或 LOFO 已见类）SFT 单路径 LLM（无策略库，仅目标域 K1 定义） | 剥离策略库贡献，单独对比“只微调单路径” vs “微调可插拔策略库” |
| `Ours-SFT-Lib` | 源域（或 LOFO 已见类）SFT 策略库 LLM + 测试时动态挂载目标域策略库 | 主方法：无路由、无 P1 卡、去日期，测试时仅靠自然语言策略卡片扩展类型空间 |

---

## 2. Phase 0：前置代码改造（支持跨数据集与未见类泛化）

当前代码存在多处按源数据集写死的类别集合、隐式 P1 规则卡依赖及固定策略顺序，必须先完成以下最小改造并通过自检。

### 2.1 剥离 P1 监督规则卡与无路由器模式
- [ ] **`knowledge/eg_lite.py`**
  - 新增 `no_p1_card()`（读取环境变量 `LIB_NO_P1_CARD=1`）。
  - 在 `render_digest_with_p1()` 中当 `no_p1_card()` 为真时跳过 `library.knowledge_rules.render_execution_card()`，仅保留无监督信号摘要（`Signal Summary` / `p1-entities` / `p1-topology`）。
  - 支持无目标域 `metric_norm_stats.json` 的降级渲染模式（显式记录 `digest_version="digest-lite-4"` 纯窗内 `prev_all` 基线，与源域/目标域无标签正常基线统计区分开）。
- [ ] **`library/eval_final.py`**
  - 新增 CLI 参数：`--no-router`、`--no-p1-card`、`--library <path>`、`--dataset <target_ds>`、`--allowed-types <csv>`、`--seen-types <csv>`、`--unseen-types <csv>`。
  - `--no-router` 时跳过加载 `router.json`，所有样本统一按 `branch="routed"`、`select_mode="self"` 渲染，不向 Prompt 注入任何路由先验。
  - `--no-p1-card` 时跳过加载 `knowledge_rules.json`。
  - 确保 `build_rows()` 使用传入的 `--dataset` 与 `--allowed-types` 渲染目标域 K1 指导和策略库，并将 `src_model`、`target_dataset`、`allowed_types`、`seen_types`、`unseen_types` 写入 `eval_data/*_meta.json` 与 `metrics_*_self.json`。

### 2.2 动态类别集合与未见类过滤
- [ ] **`library/prompts.py`**
  - 扩展 `assemble_guidance(dataset, allowed_types=None)` 与 `render_deploy_prompt(..., allowed_types=None)`：当传入 `allowed_types` 时，动态裁剪/拼接对应类型的 K1 定义（来自 `helper/prompt.py` 中四数据集 `*_ANOMALY_TYPE_SPECS*` 的并集注册表），支持任意子集（如 `aiops2025` 去掉 `PORT_MISCONFIG` 与 `CODE_ERROR`）和超集（如 `nezha` 训练模型测 `aiops2025` 7 类）。
  - 在 `LIB_SELECT_RULES` 中明确约束：模型必须严格依据当前 Prompt 中的 `### Candidate Analysis Strategies` 与 `Allowed anomaly types` 选择策略和输出 `<type>`，禁止记忆或套用未出现在当前列表中的历史类别。
- [ ] **`library/build_initial_library.py`**
  - 新增 `--exclude-types <csv>` 与 `--include-types <csv>` 参数，复用 `P1_HYPOTHESIS_PLANS` / `*_AIOPS2021` / `*_AIOPS2025` / `*_NEZHA` 生成两类策略库文件：
    - 仅含已见类的训练库（如 `library_seen_5c.json`）；
    - 动态插入未见类自然语言策略卡片的测试库（如 `library_full_7c.json`）。
  - 统一补充跨数据集全局通用策略定义（按 `target_type` 查表），使 `nezha` / `aiops2022` / `aiops2021` / `aiops2025` 之间策略卡片字段风格一致。
- [ ] **`library/build_sft_targets.py`**
  - 新增 `--exclude-types <csv>`：在 S4 入口过滤掉 `anomaly_type` 落在留出集合内的样本，并在 `sft_stats.json` 中记录 `excluded_types` 与 `excluded_count`，确保 0 条未见类样本进入 S4/S5。
  - 移除 `render_target_prompt()` 中依据库里是否有 `H_PORT` / `H_CODE` / `H_JVM` 反推数据集的隐式分支，改为显式传入 `dataset` 与 `allowed_types`（默认读取 `manifest.dataset`）。
  - 支持 `LIB_NO_P1_CARD=1`：在 `RunContext.load()` 与 `_row_from_attempt()` / `_target_row_from_parsed()` 中跳过 `p1_rules` 卡片与 `[Verify] p1_rules=` 字段，避免跨系统规则泄漏。
  - 在 `sft_train_messages_text.jsonl` 写出后自动断言：`0` 条 `p1-router`、`0` 条 `DIS_`、`0` 条 `YYYY-MM-DD`、`0` 条留出类标签。

### 2.3 防止 SFT 对已见策略 ID 与固定顺序过拟合
- [ ] **`library/build_sft_targets.py`**
  - 新增 `--shuffle-library`（训练时随机打乱 `### Candidate Analysis Strategies` 中非 `G` 候选策略顺序，可选开关），避免模型死记固定槽位位置而忽略 `applies when` 与步骤语义。
  - 在 `SFT` 阶段固定对比 **`NUM_TRAIN_EPOCHS=1`** 与 **`NUM_TRAIN_EPOCHS=2`**，检查更多训练步数是否以牺牲未见类泛化为代价换取已见类拟合。
  - 为 `B3-SFT-Single` 提供等价无策略库目标构建分支（仅保留单条 `G` 路径，同样本量、同 `epoch` 预算）。

### 2.4 评测解析与 Seen / Unseen 分层指标
- [ ] **`evaluation/evaluate_qwen_models.py`**
  - 新增 `--anomaly-types <csv>` 参数（优先级高于文件名推断的 `resolve_anomaly_types()`），确保跨数据集与 LOFO 评测不会因文件名或子集变化报错或错算宏平均。
- [ ] **`library/metrics.py`**
  - 新增 `evaluate_seen_unseen(preds, seen_types, unseen_types)`，在标准 `ad_f1 / ad_acc / ati_acc / ati_macro_f1`（`w_split = 1.0`）之外输出：
    - `seen_ati_acc`、`seen_ati_macro_f1`
    - `unseen_ad_recall`（未见故障被检出为异常 `<class>A` 的比例）
    - `unseen_ati_acc`、`unseen_ati_macro_f1`
    - `unseen_to_seen_confusion_rate`（未见故障被误分到已见类的比例）
    - `unseen_to_normal_fn_rate`（未见故障被漏报为 `NORMAL` 的比例）
    - `illegal_types`（输出了不在当前 `allowed_types` 内标签的次数与占比）

### 2.5 跨系统 GBDT 对照评测脚本
- [ ] **新增 `scripts/analysis/eval_router_transfer.py`（纯 CPU）**
  - 加载源域 `router.json`（及 LOFO 专用仅含已见类的 `router_seen.json`）。
  - 按 `dimension_names` 与目标域 `eg_test.jsonl` 对齐（缺失维补 `0.0`，多余维丢弃），直接输出源域 GBDT 在目标域 `D_test` 上的四元组、逐类 Recall 以及未见类召回（数学上恒为 `0.0%`）。
  - 额外统计源域与目标域之间的特征重叠维度数，记录 GBDT 迁移失效的结构性原因。

### 2.6 改造验收自检
- [ ] 运行 `python -m compileall -q helper models evaluation scripts utils preprocessing library knowledge`
- [ ] 运行 `python scripts/checks/check_lib_smoke.py`（确保全部通过，并注意 AST `no_scalar_objective_naming` 禁止新增 `*score*` 标识符）
- [ ] 分别对 `--exclude-types PORT_MISCONFIG,CODE_ERROR` 的 S4 `dry-run` 与 `eval_final --build-only --no-router --no-p1-card` 做提示词断言（确认 `0 p1-router`、`0 DIS_`、`0 YYYY-MM-DD`、动态 K1 与策略库条目精确匹配 `--allowed-types`）。

---

## 3. 阶段一：多类 → 少类跨系统零样本迁移（Many-to-Few）

在类别最多的数据集上训练，零样本直测类别更少的其余三个数据集，检验跨微服务架构（OpenTelemetry Demo → Tomcat / HipsterShop / TrainTicket）、跨指标命名体系与跨日志格式的泛化能力。

- **源域训练集**：`aiops2025`（7 类：`CPU, MEMORY, NETWORK, DISK, JVM, CODE_ERROR, PORT_MISCONFIG`；`D_tr=1,500`）
- **环境配置**：`LIB_HIDE_ROUTER_INFO=1 LIB_NO_P1_CARD=1 LIB_STRIP_DATES=1`，`PER_DEVICE_BS=1 GRAD_ACCUM=8`（全局 batch 16，显存约 `36 GiB`）

### 任务清单
- [ ] **S1.1**：在 `aiops2025` 上构建无路由、无 P1 卡、去日期的 S4 目标（`results/lib/xfer_src_aiops2025/`），记录 `blind_success`、`gt_fallback_rate`、`source_imbalance_gap`。
- [ ] **S1.2**：训练源域模型：
  - `Ours-SFT-Lib`：`NUM_TRAIN_EPOCHS=2 SAVE_STEPS=100`（同时保留 `checkpoint-100` 近似 `1 epoch` 做泛化对比）；
  - `B3-SFT-Single`：同样本量、同预算的单路径 `G` 对照。
- [ ] **S1.3**：目标域零样本直测（挂载对应目标域策略库与 K1 定义，**0 条目标域训练数据**）：
  - `aiops2025 (7类) → aiops2021 (5类)`（`results/lib/xfer_25_to_21/`）
  - `aiops2025 (7类) → aiops2022 (4类)`（`results/lib/xfer_25_to_22/`）
  - `aiops2025 (7类) → nezha (3类)`（`results/lib/xfer_25_to_nezha/`）
- [ ] **S1.4**：跑齐全部对照基线（`B0-GBDT` 跨系统直测、`B1-Base-Single`、`B2-Base-Lib`、`B3-SFT-Single`）。
- [ ] **S1.5**：重点核验指标：跨系统 `ad_f1 / ad_acc / ati_acc / ati_macro_f1`、`illegal_types`、策略 `[Select]` 分布、以及与目标域 `p2_hybrid` 域内结果的迁移落差；评测完毕立即删除 18G `*-merged` 目录，仅保留 LoRA adapter。

---

## 4. 阶段二：少类 → 多类 & 未见类跨系统迁移（Few-to-Many + Unseen Faults）

反向检验：源域仅见过少量故障类，目标域不仅更换了微服务系统，还新增了源域从未见过的故障类型；测试时仅向策略库插入未见类型的自然语言策略卡片与 K1 定义（0 参数更新）。

### 4.1 组合 2A（极少类 → 多类）：源域 `nezha`（3 类：`CPU, NETWORK, CODE_ERROR`）
- [ ] **S2A.1**：在 `nezha` 上构建无路由、无 P1 卡、去日期的 S4 + S5（`Ours-SFT-Lib` 与 `B3-SFT-Single`，`results/lib/xfer_src_nezha/`）。
- [ ] **S2A.2**：零样本迁移直测：
  - `nezha (3类) → aiops2022 (4类)`（**未见：`MEMORY, DISK`**；已见：`CPU, NETWORK`）
  - `nezha (3类) → aiops2021 (5类)`（**未见：`MEMORY, DISK, JVM`**；已见：`CPU, NETWORK`）
  - `nezha (3类) → aiops2025 (7类)`（**未见：`MEMORY, DISK, JVM, PORT_MISCONFIG`**；已见：`CPU, NETWORK, CODE_ERROR`）
- [ ] **S2A.3**：跑齐 `B0-GBDT`、`B1-Base-Single`、`B2-Base-Lib`、`B3-SFT-Single` 对照，重点输出 **Seen vs Unseen** 分层指标表。

### 4.2 组合 2B（资源 4 类 → 新语义/运行时类）：源域 `aiops2022`（4 类：`CPU, MEMORY, NETWORK, DISK`）
- [ ] **S2B.1**：在 `aiops2022` 上构建无路由、无 P1 卡、去日期的 S4 + S5（`Ours-SFT-Lib` 与 `B3-SFT-Single`，`results/lib/xfer_src_aiops2022/`）。
- [ ] **S2B.2**：零样本迁移直测：
  - `aiops2022 (4类) → aiops2021 (5类)`（**未见：`JVM`**）
  - `aiops2022 (4类) → nezha (3类)`（**未见：`CODE_ERROR`**；已见：`CPU, NETWORK`）
  - `aiops2022 (4类) → aiops2025 (7类)`（**未见：`JVM, CODE_ERROR, PORT_MISCONFIG`**）
- [ ] **S2B.3**：跑齐对照基线并清理 18G `*-merged` 临时权重。

### 4.3 诊断焦点
- 未见故障是被漏报为 `NORMAL`（`unseen_to_normal_fn_rate`），还是被吸进了最相似的已见类（`unseen_to_seen_confusion_rate`，如 `JVM → CPU/MEMORY`、`PORT_MISCONFIG → NETWORK`）。
- 比较 `epoch=1` vs `epoch=2` 的 `seen` 与 `unseen` 曲线，确认是否存在对已见标签空间的过拟合塌缩。

---

## 5. 阶段三：同域未见故障实验（LOFO，原方案 2a）

固定同一微服务系统与同一套指标/日志分布，彻底剥离“跨系统漂移”干扰，纯净验证**自然语言策略库即插即用应对未见故障**的净收益。

### 5.1 三组留出实验设计

| 组别 | 数据集 | 留出未见类（训练集严禁出现） | 训练集已见类 | 测试时动态插入的策略卡片 | 设计意图 |
|---|---|---|---|---|---|
| **LOFO-A** | `aiops2025` | `PORT_MISCONFIG, CODE_ERROR` | `NORMAL + CPU, MEMORY, NETWORK, DISK, JVM`（5 类） | `H_PORT`, `H_CODE` | 验证强语义/日志配置类未见故障 |
| **LOFO-B** | `aiops2025` | `JVM, DISK` | `NORMAL + CPU, MEMORY, NETWORK, CODE_ERROR, PORT_MISCONFIG`（5 类） | `H_JVM`, `H_DISK` | 验证运行时/资源类未见故障，防单折偶然性 |
| **LOFO-C** | `aiops2021` | `JVM` | `NORMAL + CPU, MEMORY, NETWORK, DISK`（4 类） | `H_JVM` | 跨数据集复验“资源类 → JVM 运行时类”零样本识别 |

### 5.2 任务清单
- [ ] **S3.1**：分别生成 `LOFO-A` / `LOFO-B` / `LOFO-C` 的已见类训练集（`--exclude-types`）、已见类训练库与完整测试库（`results/lib/lofo_{a_25_port_code,b_25_jvm_disk,c_21_jvm}/`）。
- [ ] **S3.2**：在已见类上拟合 `B0-GBDT` 路由器（验证测试集上未见类 Recall = `0.0%`）。
- [ ] **S3.3**：训练 `Ours-SFT-Lib`（`LIB_HIDE_ROUTER_INFO=1 LIB_NO_P1_CARD=1 LIB_STRIP_DATES=1`，`NUM_TRAIN_EPOCHS=2 SAVE_STEPS=100`，同步评测 `epoch=1` checkpoint）与 `B3-SFT-Single`。
- [ ] **S3.4**：对每组 LOFO 在完整测试集上执行**配对插卡消融**：
  - `No-Card`：测试时**不插**未见类策略卡片与 K1 定义；
  - `With-Card`：测试时**仅插入**未见类自然语言策略卡片与 K1 定义（0 条样本、0 参数更新）。
- [ ] **S3.5**：汇总 `Seen / Unseen` 分层对比（`B0-GBDT` vs `B1-Base-Single` vs `B2-Base-Lib` vs `B3-SFT-Single` vs `Ours-SFT-Lib No-Card` vs `Ours-SFT-Lib With-Card`），清理临时 18G `*-merged` 权重。

---

## 6. 算力预算与收尾归档

### 6.1 预计耗时参考（2 × 96 GiB RTX PRO 6000，`PER_DEVICE_BS=1 GRAD_ACCUM=8`）
- **Phase 0 代码改造与自检**：纯 CPU，`< 1 小时`。
- **单个源域全流程（S4 + S5 `2ep` + 单次 merge）**：约 `2.5–3 小时`（S4 `~1.5–1.8h` + S5 `~1h`）。
- **单次目标域 `D_test` vLLM 评测（`~1,000` 行）**：约 `15–20 分钟`。
- **总计估算**：
  - 阶段一（`aiops2025` 双模型 S4/S5 + 3 目标域评测）：约 `6–7 小时`；
  - 阶段二（`nezha` + `aiops2022` 训练 + 6 目标域评测）：约 `11–13 小时`；
  - 阶段三（3 组 LOFO 训练 + 配对插卡评测）：约 `12–15 小时`。
  - 建议按**阶段一 → 阶段二 → 阶段三**逐阶段启动，每阶段结束立即验证结果并清理 18G `*-merged` 目录（磁盘保持 `> 80G` 可用）。

### 6.2 文档与验收收尾
- [ ] 汇总全部结果写入 [docs/analysis/cross_domain_and_lofo.md](docs/analysis/cross_domain_and_lofo.md) 并在 [docs/README.md](docs/README.md) 索引表添加一行。
- [ ] 同步更新 [README.md](README.md) 与 [docs/verification_checklist.md](docs/verification_checklist.md) 中的新增参数与结论摘要。
- [ ] 确认全部临时 `*-merged` 权重已删除、所有 LoRA adapter 与逐样本 `preds_*.jsonl` / `metrics_*.json` 已保留于 `results/lib/{xfer,lofo}_*/`。
- [ ] 提交代码与报告至 `origin/main`。
