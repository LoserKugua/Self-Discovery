# Route 4 跨系统小样本 RLVR 适应总计划（源域短 CoT SFT → 目标域工单 GRPO）

本计划把架构实现、奖励设计与实验调优交给远端执行者。所有命令在仓库根 `/root/autodl-tmp/proj/Self-Discovery` 执行。

---

## 1. 核心命题与承接的前期反馈

### 1.1 为何重启 RLVR（对照旧 P3 与 Route 2/3）
1. **旧 P3 同域 GRPO 失败的两大症结**（[docs/analysis/lib_p3_rlvr_grpo.md](docs/analysis/lib_p3_rlvr_grpo.md)）：
   - 同域 SFT + 路由卡已让 `74.9%`（`504/673`）的非守卫 `D_tr` 样本达到 `4/4` 全对，仅 `92/673 (13.7%)` 存在组内方差；
   - 混入 `NORMAL` 导致 `D_test` 出现 `13 进 13 出` 零和互换，且 `11k token` 全文 + `thinking=True` 单步耗时高达 `73.8 s/step`。
2. **跨系统小样本适应解开这两个死穴**（[docs/analysis/open_world_route2_exploration.md](docs/analysis/open_world_route2_exploration.md)、[docs/analysis/open_world_route3.md](docs/analysis/open_world_route3.md)）：
   - Route 3 实测模型在未训练故障上的组件定位 `@3 − @1` 采样空间达 **`+8.4pp ~ +18.7pp`**（基座 `60.8% → 78.6%`，跨类 SFT `69.8% → 81.0%`）；跨系统拓扑与指标量纲漂移下 `pass@G ∈ (0, 1)` 组内方差充足；
   - 改用 Route 2 胜出的 `compact_evidence`（`~3.9k tokens`，原长 `28%`）+ 关闭 `thinking`（避免 Route 2 中 `364/735` 条截断无答案）+ `≤120 词` 短因果分析，保留短分析相对直接作答的 **`+15.1pp`** 增益（`59.7%` vs `44.6%`），同时将单步 GRPO 耗时压至 `~10–15 s/step`。
   - 新系统上线只有极少量带结果结论 `(type, entity)`、无人工推理链的故障工单：直接继续 SFT 容易洗掉源域分析链并死记少数服务名；离线 RFT 丢掉了“把上游症状当根因”的负例对比梯度；在线 GRPO 只需结果标签即可同时利用正负轨迹与 `KL` 锚定源域能力。

### 1.2 必须吸纳的 Route 2/3 六条关键反馈
1. **绝不让 LLM 训或判 `NORMAL`**：异常检测与跨天抗漂移交由 Route 3 的多天正常样本路由器与新颖度门控（新日期误报 `1.6%–2.1%`）。同时补齐 Route 3 遗留项：**用多天无标签正常窗口重算目标域 `metric_norm_stats.json`**，替代旧单天归一化统计。
2. **严格按独立故障注入（`injection_id`，同组件同类型 `≤ 20 min` 聚类）切分 `k-shot`**：严禁按窗口随机切分。原 `D_val` 与 `D_tr` 共用 `89%–100%` 注入，`nezha D_test` 与 `D_tr` 共用 `17%–66%` 注入。
3. **主攻大模型不可替代的任务**：根因组件定位（`Entity@1 / Entity@3`）与端到端归因（`Type + Entity`）；端到端阶段接回 Route 3 的“多天门控 + `k-shot` 样例相似度类型融合”强基线。
4. **拉出样本效率曲线（`k = 0, 1, 3, 5, 10, Full` 次独立注入/类）**：覆盖小样本区与全量收敛区，正面回答不同标注预算下 `Zero-Shot`、`Scratch SFT`、`Direct Continued SFT`、`Offline RFT`、`Xfer-GRPO` 的真实胜负。
5. **补齐多种子评测**：在核心小样本点（`k = 3, 5`）各跑 **3 套独立随机抽取的注入子集**，按注入聚类做 2,000 次配对 bootstrap。
6. **严禁看 `D_test` 调参**：所有奖励权重、超参、步数与提示词在单个开发迁移对（Dev Pair）的目标域 `D_tr` 内部按注入分组交叉验证选定并写入 `frozen.json`，Clean Holdout Pairs 的 `D_test` 只做一次性终测。

---

## 2. 代码实现规格与复用资产

可复用模块（不破坏既有闭集流水线与 Route 2/3 默认行为）：
- RLVR / GRPO：`library/rlvr_reward.py`、`library/rlvr_data.py`、`scripts/lora/Qwen3.5-9B-swift-grpo.sh`（`ms-swift 4.5.0`）。
- 紧凑证据、组件匹配与多天门控：`library/open_world_attrib.py`、`library/open_world_infer.py`、`library/novelty_gate.py`、`scripts/pipeline/open_world_route2.py`、`scripts/pipeline/open_world_route3.py`。

要求新增或扩展以下模块（内部接口由执行者自主设计，CLI 统一用 `argparse`）：

### 2.1 源域短 CoT 归因底座（`M_src`）
- 仅使用源域异常窗口（`0` 条 `NORMAL`），全程开启 `LIB_DROP_INJECTION_LOGS=1 LIB_STRIP_DATES=1 LIB_HIDE_ROUTER_INFO=1 LIB_NO_P1_CARD=1`。
- Prompt 复用 `library/open_world_attrib.py` 的 `compact_evidence`、`candidate_entities`、可选 `deviating_entities` Top-8 提示及类型说明/策略卡（`thinking=False`）。
- 输出格式固定：`≤120 词` 证据因果分析（点名最深失败下游组件、排除仅表现症状的上游调用方、引用 `[Mxx]/[Txx]/[Lxx]`）+ `<type>...</type>` + `<entity>...</entity>`。同时支持纯 `<entity>` 变体用于消融对照。
- 源域 SFT 目标由基座拒绝采样得到（筛出类型与组件均命中真值且引证合法的短分析链），LoRA 微调 1–2 epoch 并合并为 `M_src`。

### 2.2 目标域多天 `norm_stats` 与 `k-shot` 工单池（`library/xfer_rl_data.py`）
- 目标域允许使用**无标签多天正常窗口**拟合 `metric_norm_stats.json` 与 Route 3 多天新颖度门控。
- 目标域适应故障工单从训练故障池严格按 `injection_id` 分层抽样 `k ∈ {1, 3, 5, 10, Full}` 次独立注入/类；每条训练样本**只暴露 `(gt_type, gt_entity)` 结果标签，禁止携带任何人工或教师 CoT**。
- 若目标测试集与所抽注入存在重叠（如 `nezha`），按 Route 3 同口径从全部对比系统中一致剔除重叠窗口。
- 顺手修复 `library/open_world_attrib.py` 中 `aiops2025` 边级 `NETWORK` 的逗号双组件标签（如 `"checkoutservice, shippingservice"`，测试集 9 条 / 训练集 81 条）：新增兼容判等模式并保留原口径以便与 Route 2/3 对齐。

### 2.3 跨系统拓扑感知可验证奖励插件（`library/xfer_rl_reward.py`）
接入 `ms-swift --external_plugins`（不依赖重型外部评判模型），建议奖励项与初始权重（允许在 Dev Pair `D_tr` CV 上消融精调）：
- **`r_entity`**：经 `entity_match` 命中真值组件给 `+1.0`；未命中真值但误选同一调用链上的**上游 caller（症状组件）**给 `-0.2`；选无关组件给 `0.0`；不在 `candidate_entities` 内给 `-0.5`。
- **`r_type`**：`<type>` 命中真值类型给 `+0.5`（纯组件定位模式置 `0`）。
- **`r_faith`**（仅 `r_entity > 0` 时给 `+0.2`，防刷分）：分析段未超字数上限，引用 `[Mxx]/[Txx]/[Lxx]` 均真实存在于输入窗口且至少有一条关联真值组件。
- **`r_fmt`**：完整闭合分析段与 `<type>/<entity>` 标签给 `+0.1`；截断或标签非法给负分。

### 2.4 小样本 GRPO 训练与统一调度
- 新增 `scripts/lora/Qwen3.5-9B-swift-xfer-grpo.sh` 与 `scripts/pipeline/open_world_route4_rl.py`。
- 推荐起始配置：从 `M_src` merged 权重启动，`--enable_thinking false`、`max_completion_length=256–384`、`MAX_LENGTH=6144–8192`、`GROUP_SIZE=8`、`BETA=0.02–0.05`（强锚定防小样本遗忘）、`LEARNING_RATE=1e-5`（或经 Dev CV 调整）；步数按 `k` 自适应（如 `k=3, 5` 跑 `40–100` 步）。若 `swift` 环境启用 vLLM rollout 稳定且更快可自主开启，否则使用已验证的 `--use_vllm false`。

---

## 3. 分阶段验证逻辑与五方基线对照

### Stage 0：数据卫生、多天 `norm_stats` 与方差摸底（CPU + ~10 min GPU）
- 迁移对规划（跨架构优先）：
  - **源域 `M_src`**：`aiops2025`（HipsterShop 7 类，剥离注入日志）或 `{aiops2025 + aiops2022}`；
  - **Dev Pair（唯一调参对）**：如 `M_src → aiops2021`（VM/Tomcat/MG/IG）；
  - **Clean Holdout Pairs（终测对）**：如 `M_src → nezha`（Train-Ticket 40+ 微服务）、`M_src → aiops2022`（仅 `aiops2025` 为源时），以及反向 `nezha/22 → 21/25`。
- 在 Dev Pair 目标域 `D_tr` 上用 `M_src`（`T=1.0, G=8`）采样摸底，统计 `pass@8 − greedy` 与 `r_var > 0` 样本占比。

### Stage 1：Dev Pair `D_tr` 内部 MVP 五方硬碰硬（`< 2 GPU 时`，零 `D_test` 接触）
在 Dev Pair 目标域 `D_tr` 内部按 `injection_id` 切出 `k = 3` 与 `k = 5` 次注入作适应集、其余独立注入作验证集，同数据对比 5 个对手：
1. **`B0`**：`max-z` 启发式，以及 `Zero-Shot M_src`（`k=0`）；
2. **`B1-Target-Scratch-SFT`**：从 `Qwen3.5-9B` 基座直接在目标域 `k-shot` 裸标签上训 LoRA SFT；
3. **`B2-Direct-Continued-SFT`**：从 `M_src` 出发，在目标域 `k-shot` 裸标签（无目标 CoT）上继续 SFT；
4. **`B3-Offline-RFT`**：从 `M_src` 出发，在目标域 `k-shot` 上离线采样 `G=8`（同总采样预算），筛出答对的短 CoT 做拒绝采样 SFT（剥离“保留 CoT”因素，专门检验在线 GRPO 负例对比梯度 + caller 惩罚 + KL 的净增益）；
5. **`Ours-Xfer-GRPO`**：从 `M_src` 出发，在目标域 `k-shot` 工单上跑在线 GRPO。

**自主迭代与诚实止损**：
- 可在 Dev Pair 验证注入上尝试改进（如短步 `RFT 热身 + GRPO`、调整 `G / β / caller 惩罚`、对比纯短 CoT+`<entity>` vs `<type>+<entity>`、或加测 `DPO`）；
- 若 `Ours` 超越 `Zero-Shot`、`B2` 和 `B3`，冻结唯一最佳配方写入 `frozen.json` 进入 Stage 2；
- 若诊断调优后在线 GRPO 仍未超越同预算 `B3-Offline-RFT` 或 `B2`，严禁挑测试种子凑数，直接将全部五方按 `k = 0, 3, 5, Full` 跑完 Clean Pairs 并如实报告优劣与原因。

### Stage 2：Clean Pairs 样本效率曲线 + 3 种子 + Route 3 全链路合流
1. **样本效率曲线**：`k ∈ {0, 1, 3, 5, 10, Full}` 下汇报五方的 `Entity@1`、`Entity@3`、`Type Acc`、`Type+Entity`。
2. **3 种子稳健性**：`k = 3` 与 `k = 5` 各抽 3 套独立注入子集，汇报均值、标准差与按注入聚类的 2,000 次配对 bootstrap 95% CI。
3. **端到端系统合流**：接入 Route 3 骨架（多天正常样本 + 多天 `norm_stats` 门控 + `k-shot` 样例相似度类型融合 + 适应后 LLM 组件定位），同时在原 `D_test` 与多日期新鲜正常窗口上汇报 `AD F1`、误报率、省调用率与“检出且类型+组件全对”联合准确率。

---

## 4. 预期结果（可证伪假设）

| 维度 | 预期目标 |
|---|---|
| 组内方差与吞吐 | 适应前 `M_src` 在目标域 `G=8` 下 `r_var > 0` 占比 `≥ 30%`（高于旧 P3 的 `13.7%`）；单步耗时较旧 P3（`73.8 s/step`）下降 `≥ 60%`，截断无答案率 `< 2%` |
| 小样本 `k = 3, 5`（Clean Pairs `D_test`） | `Ours-Xfer-GRPO` 显著优于 `max-z`（`Entity@1 ≥ +15pp`）、`Zero-Shot M_src`（`≥ +6pp`）与 `B2-Direct-Continued-SFT`（`≥ +5pp`，95% CI 下界 `> 0`），并优于 `B3-Offline-RFT` |
| 大样本 `k = Full` | 各微调方法差距收窄趋于同一上限，形成清晰的样本效率曲线 |
| 多天 `norm_stats` 修复 | `aiops2021 / aiops2025` 新日期正常窗误报保持 `≤ 3%`，检验跨天已见故障检出率是否高于 Route 3 单天统计版本（`64.7%`） |

---

## 5. 冒烟测试与硬断言（Smoke Tests）

### 5.1 编译与模块自测（每次改代码必跑，必须全绿）
```bash
PY=/root/autodl-tmp/conda/mindlog/bin/python
"$PY" -m compileall -q helper models evaluation scripts utils preprocessing knowledge library
"$PY" -m library.open_world_gate --selftest
"$PY" -m library.open_world_attrib --selftest
"$PY" -m library.rlvr_reward --selftest
"$PY" scripts/checks/check_lib_smoke.py
```
新增模块均须自带纯 CPU 秒级 `--selftest`（覆盖奖励正负例、caller 惩罚、引证防刷分、双组件匹配、按 `injection_id` 切分零重叠断言）。

### 5.2 防泄漏断言（跑 GPU 前必跑）
- 源域 `M_src` 与目标域零同数据集样本，`aiops2025` 开启 `LIB_DROP_INJECTION_LOGS=1` 后注入日志残留命中为 `0`。
- 目标域 `k-shot` 适应集含 `0` 条 `NORMAL`、`0` 条外部 CoT，且与测试集 `injection_id` 交集为 `0`。
- 所有 Prompt 文本含 `0` 条 `YYYY-MM-DD` 日历日期、`0` 条路由概率字段。

### 5.3 GRPO 10 步 GPU Dry-Run（正式开跑前必跑）
在 `swift` 环境用 16 条目标域 `k-shot` 样本跑 `MAX_STEPS=10` dry-run：确认单步耗时、显存峰值无 OOM、`r_fmt >= 0.95`、无截断洪水、`frac_reward_zero_std < 0.85`，合并权重在 `mindlog` vLLM 下推理 `unparseable == 0`。

---

## 6. 交付物与仓库同步

- **代码与自测**：放入 `library/`、`scripts/lora/`、`scripts/pipeline/`、`scripts/analysis/`；改进记录写入 `docs/improvements.md`（`IMP-040+`），入口与参数同步更新 `docs/run.md` 与 `docs/README.md`。
- **实测报告**：撰写 `docs/analysis/open_world_route4_xfer_rl.md`，覆盖样本效率曲线、3 种子方差、五方对照、多天 `norm_stats` 效果、端到端合流、正负结论与复现命令（不贴大段日志或原始 JSON）。
- **轻量归档**：指标 JSON、压缩预测、`frozen.json` 与 Slurm 脚本归档至 `handoff/results/open_world_route4/` 并更新 `handoff/README.md`；大权重与中间文件留在 `checkpoints/` 与 `results/`，禁止入 git。
- 全部自检通过后提交并推送至 `origin/main`。
