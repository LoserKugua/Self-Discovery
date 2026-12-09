# Meta-CoT 库（P0 lite）

本文说明库版流水线的结构、参数和产物。运行命令见 [run.md](run.md)，数据布局见 [data.md](data.md)，方法推导见 [method.md](method.md)。

P0 lite 的目标只有一个：在训练之前，用 `D_val` 上的四元组比较回答三个问题——库有没有信息增量（H1）、路由能不能学到（H2）、增益是否来自库而不是 digest（H3）。三个问题都在 `Gate A` 判定，`Gate A` 不过就不该花 20 小时做 SFT。

---

## 1. 与 7 阶段 pipeline 的关系

库版是一条**独立流水线**，从已有的 `context_evidence` 与 rollouts 开始，不重跑数据准备：

```bash
bash scripts/pipeline/aiops2022_library_pipeline.sh
```

| 阶段 | 内容 | 产物 | 开关 |
|---|---|---|---|
| 0 | profile 检测 + 依赖检查 + 划分一致性（硬门） | `split_manifest.json`、`split_check.md` | 不通过直接退出 |
| 0.5 | 算法级验收 V1–V6 回放 | `checks/v*.md` | `SKIP_VALIDATION` |
| 1 | EG-lite + 信号效用 | `eg.jsonl`、`signal_report.{json,md}` | `SKIP_EG` / `FORCE_EG` |
| 2 | 步骤类型化 + 初始库 L0 | `typed_rollouts.jsonl`、`library_it0.json` | `SKIP_LIB` / `FORCE_LIB` |
| 3 | 覆盖矩阵 + 路由 + 规则 | `coverage_{probe,val}.jsonl`、`router.json`、`rules.json` | `SKIP_COVER` / `FORCE_COVER` |
| 4 | S4 训练数据（盲解 + GT 兜底） | `sft_train.jsonl`、`sft_stats.json` | `SKIP_SFTDATA` |
| 5 | S5 LoRA SFT + merge | checkpoint | `SKIP_SFT` |
| 5.5 | 构建库版评测集 | `*_lib_{split}_{hash8}.jsonl` | `FORCE_EVALDATA` |
| 6 | `D_val` 评测（`forced` + `self`） | `preds.jsonl`、`metrics.json` | `SKIP_VAL_EVAL` |
| 7 | 外循环 C | `evolve_log.jsonl` | `SKIP_OUTER` / `ROUNDS` |
| 8 | 报告 → Gate B | `report.md` | — |
| 9 | 最终测试集评测，**整轮只跑一次** | `test_metrics.json` | `FINAL_TEST=1` |

`DRY_RUN=1` 走 20 样本、`MAX_STEPS=5`、单卡可跑，用来校准吞吐。

---

## 2. Profile

两套预算参数在 `config/lib_2gpu.yaml` 与 `config/lib_4gpu.yaml`，代码里不出现与卡数相关的硬编码。

```bash
python -m library.profile            # 打印生效 profile 与关键参数
python -m library.profile --print    # 只输出 profile 名，供 pipeline 捕获
python -m library.profile --dump results/lib/r0/run_meta.json
```

检测优先级：`--profile` > `LIB_PROFILE` > `CUDA_VISIBLE_DEVICES` 里的设备数 > `config/datagen_config.yaml: num_gpus`。

| 参数 | 4gpu | 2gpu |
|---|---|---|
| `coverage.probe_size` | 480 | 240 |
| `coverage.samples_per_cell` | 1 | 1 |
| `coverage.val_size` | 360 | 360（不缩） |
| `sft.per_device_bs × grad_accum` | 4 × 1 | 1 × 8 |
| global batch | 16 | 16 |
| `sft_data.top_k_blind` | 3 | 2 |
| `outer.rollout_n` / `max_rounds` | 4 / 3 | 2 / 2 |
| `evolve.max_candidates_per_round` / `t_max` | 6 / 3 | 4 / 2 |

**global batch 两套必须一致**：它改变优化过程，不是吞吐差异。profile 只改预算，算子集合、接受谓词、指标定义在两套 profile 下逐字相同，否则 2 卡结论不能与 4 卡互相印证。

`cpu` profile 只放行阶段 0、0.5、1 和报告渲染；碰到需要生成的阶段立即非零退出。

### 2.1 覆盖矩阵用 temperature 0

`coverage.samples_per_cell` 默认 1，`coverage.temperature` 默认 0.0。矩阵问的是确定性问题：「这条 strategy 能不能解对这个样本」。温度为 0 时多采一次得到完全相同的输出，多采只花时间不提供信息。格子级噪声由配对分层 bootstrap 处理，不靠重复采样。

`eval.temperature` 仍是 1.0，只用于 SFT 后的评测，与矩阵无关；两者是不同的键，不能互相顶替。

---

## 3. 划分与不变量

`python -m library.split` 从训练池切 `D_val`，再从 `D_tr` 抽 `D_probe`：

| 集合 | 规模 | 与其它集合的关系 |
|---|---|---|
| `train_pool` | 1800（1000 NORMAL + 4×200） | = `D_tr ⊎ D_val` |
| `D_tr` | 1440（800 + 4×160） | ⊃ `D_probe` |
| `D_probe` | 480（2 卡取 240） | ⊆ `D_tr`，不是独立集 |
| `D_val` | 360（200 + 4×40） | ⊂ `train_pool`，与 `D_tr` 互斥 |
| `D_test` | 972（857 负 / 115 正） | 与 `train_pool` 整体互斥 |

`scripts/checks/check_split_manifest.py` 跑 20 条硬门：互斥、包含、每层数量、rollouts 可归位、无 `POD_FAILURE`、一个样本只对应一个日期和一个 rollout 文件、`w` 唯一。

**`sample_id`**：现有划分没有 id 字段。`sample_id = hash(window_start, traces)`。`window_start` 在 1800 行里有 1 个重复，渲染出的 trace 块把那一对分开，因此拼接后唯一。

**加权 `w`**：只由 `D_test` 实测标签算一次，`w = 857 / 115 = 7.452174`，写进 `split_manifest.json`。全流程只有这一个 `w`；`D_val` 用同一个，历史基线也用同一个重算。

---

## 4. 数据使用纪律

| 工作 | 只用 | 标签 |
|---|---|---|
| 覆盖矩阵 `S[m,x]` | `D_probe ∪ D_val` | 允许（打分需要） |
| 拟合路由 / 校准 / 阈值 / 规则 | `D_probe`，5 折 OOF | 允许 |
| 选 best-single `R0` | `D_probe`，选定后冻结 | 允许 |
| SFT 的 `[Select]` 标签 | `D_tr \ D_probe` | 用冻结路由的样本外预测，不读标签 |
| H1/H2/H3 判定 | `D_val` | 只作接受/拒绝 |
| 测试集 | 最终 checkpoint 定稿后一次 | — |

代码里不是靠人记：
- `knowledge.eg_lite.assert_no_val` / `assert_no_test` 在每个拟合入口调用。
- `library.coverage.load_coverage(allow_val=False)` 读拟合用表时断言不含 `val`。
- `library.enforce.TestEvalGuard` 要求 `FINAL_TEST=1`，并把 `test_eval_calls` 累加进 `run_meta.json`，第三次调用直接报错。
- `scripts/checks/check_lib_smoke.py` 静态解析 AST，禁止 `J` / `J_val` / `delta_J` / `objective` 这些标识符，并禁止 `library/`、`knowledge/`、`models/` 从 `scripts/analysis` 导入。

---

## 5. 指标

四元组 `(ad_f1, ad_acc, ati_acc, ati_macro_f1)`，0–1 存储，报告展示时乘 100 变百分点。

- **主口径不加权**：`ad_f1` / `ad_acc` 在完整 split（含 NORMAL）上算，与 `utils/metrics.compute_binary_classification_metrics` 逐位一致，`library/metrics.py` 在非加权分支里断言这一点。
- **副口径加权**：NORMAL 样本的计数乘 `w`，只影响 FP 与 acc，不进任何 gate。
- `ati_acc` / `ati_macro_f1` 只在真实异常子集上算，4 类各一个 F1 再算术平均，缺席的类计 0 而不是跳过。

多候选不做加权和：先用接受谓词过滤，再在合格集上做四维 Pareto，唯一非支配者胜出；多个互不支配时按「`ati_macro_f1` 高 → `ad_f1` 高 → OOF AUC 高 → 改动小 → 否则拒绝」排序，绝不随机。

---

## 6. 信号与 EG-lite

八个信号，可逐个开关（`eg.signals_enabled`）：

| 信号 | 来源 | 进 `sig` 的维度 |
|---|---|---|
| `node.M.cpu` / `mem` / `disk_io` / `latency` | 指标时序 | 最大相对偏离 + robust z |
| `node.T.err_span` | trace `status_code` | 错误 span 占比与计数 |
| `node.T.self_time` | `duration_ms` 减去直接子 span | self-time / 窗口 p95 |
| `node.L.severity` | 日志级别与关键词 | 错误计数与关键词命中 |
| `edge.latency` | istio `request_duration_*` 的 source/destination 对 | 最大边时延偏离 |

**时间口径**：窗口自己那一分钟对**之前各点**的中位数与总体标准差，`eg.deviation_baseline: prev_all`。这一口径与 `scripts/analysis/diagnose_self_disc_eval.py` 的 `peak_zscore` / `peak_relative_change` 一致。改成 `prev3` 只需改配置，报告里必须标注用的是哪个。

**两处必须知道的数据格式**：证据里同时有两种指标行。分组行是 `values={M00 a: <ts><ts/>; M01 b: <ts><ts/>}`，单行是 `values=<ts><ts/>`，且单行的前缀是 `timestamp=` 而不是 `timestamps=`。只解析分组行会静默丢掉全部 container CPU / system.load / disk 行，并且因为占位符游标推进不足，后面所有序列都会错位。解析后 `timeseries` 长度必须与序列数一致，这是 V1 的检查项之一。

**digest** 有两个版本，由 `eg.digest_version` 选择，默认 `digest-lite-1`。两个版本共用行数预算 `eg.digest_max_lines`，digest 里出现的每个 ID 都必须能在证据里查到，否则该行被丢弃。

`digest-lite-1`（默认）槽位：top-3 指标偏离（按相对幅度）→ top-1 边时延 → top-1 self-time（仅当 ≥1.5 倍 p95）→ 错误计数。

`digest-lite-2b`（当前默认）在 v1 的槽位结构上**只加一行**：窗口后一分钟的上升。判定见 IMP-002：`Δad_f1 +7.33pp`（`P(Δ>0)=0.995`）、`Δati_macro_f1 +4.92pp`（0.926）、`Δad_acc +2.50pp`、`Δati_acc +5.62pp`。

另外四个候选都保留在同一实现里，由 `eg.digest_version` 选择，便于重复判定：

| 版本 | 改动 | 状态 |
|---|---|---|
| `digest-lite-1` | 三条资源偏离（按相对幅度）+ 边时延 + self-time + 错误计数 | 基线，可复现 |
| `digest-lite-2a` | 行内补 `baseline -> value` 与 z | 通过接受谓词，按次级准则落选 |
| `digest-lite-2b` | 追加一条「窗口后一分钟的上升」 | **默认** |
| `digest-lite-3` | 2a + 2b，保留 v1 三条槽位 | 未通过（`ad_acc` −2.50pp 超过容差） |
| `digest-lite-2` | 2a + 2b + 槽位压到 2 条 + 按 z 排序 | 未通过（`ati_macro_f1` 概率 0.785） |

`digest-lite-2` 的六个关注点槽位是：

| 槽位 | 内容 |
|---|---|
| 1–2 | 资源族按 robust z 排序的前两名，含 `baseline -> value`、相对变化与 z；基线无离散时渲染 `z=flat` |
| 3 | 窗口后一分钟的上升（仅正值，且强于窗口分钟；同一序列时替换而非重复） |
| 4 | 最强调平边时延 |
| 5 | 错误计数，含零值 |
| 6 | 离散度：几个资源族移动超过 50%，是否集中在同一实体 |

该版本的槽位压缩会让 29% 的 MEMORY 窗口丢掉 `node.M.mem` 那一行（`node.M.mem` 按 z 排第 3 或第 4 的窗口比例），因此没有被采纳。

隔离验证用 `python -m library.coverage_runner --stage digest-ab --variant <版本>`：只跑 group E、只改 digest 文本，其余全部固定。结论与未通过的判定见 `docs/analysis/lib_p0_lite_gate_a.md` §7 与 `docs/improvements.md` IMP-002。

`node.T.self_time` 引用的是提示里渲染出来的 `[T07]` 标签，不是行内的十六进制 `span_id`。后者不可引用，引用它就是伪造 ID。

---

## 7. 五种消融（H3）

五组只差两个受控块：`digest_block` 和 `library_block`。

| 组 | strategy 块 | digest | 差值含义 |
|---|---|---|---|
| A | 只有 R0 | 无 | 参照 |
| B | 只有 R0 | 有 | `B − A` = digest 贡献 |
| C | 整库 + 路由 | 无 | `C − A` = 库贡献 |
| D | 整库 + 路由 | 有 | 完整方案 |
| E | 显式「无策略」块 | 有 | `D − E` = H3 |

五组**全部实跑**，A 与 C 不查 `S` 矩阵：矩阵是 `cover` 形态（evidence 在前、库在后、预填）的产物，与消融组的 `eval` 形态不同源，拿它当 A/C 的结果会同时破坏「同一执行器」和「同一 prompt 形态」。

`library/prompts.py:assert_controlled` 在剥掉两个受控块后要求五组逐字节相同；`check_lib_smoke.py` 每次跑这条断言。E 组拿到的不是空字符串，而是显式的 `LIB_EMPTY_LIBRARY` 块，因为「没有策略」本身也是受控变量的一部分。

归因规则：库的净贡献看 `C − A` 与 `D − E`，digest 的净贡献看 `B − A` 与 `E − A`。**`D − A` 不得报成「库的效果」**。

---

## 8. 路由

`p_m(x) = P(ad_correct | x, m)`，K 个 head 共享一层表示，各自独立 sigmoid。不用 softmax：一个样本可能被多条 strategy 同时解对，也可能一条都解不对，`Σ p = 1` 与任务不符。ATI 另设 K 个 head，只供报告。

分支定义，三者互斥：

1. `normal_guard` 命中 → `guard`，不选 strategy，不计入 abstain。
2. 否则算全部 `p_m`，`p* = max`。`p* < τ_route` → `abstain`，兜底是固定的 `G`。
3. 否则 `primary = argmax`，`fallback` 取次高项，**只记录不切换**。

`τ_route` 只在 `D_probe` 的 OOF 概率上扫：先保留两个 acc 都不低于 `τ=0` 参照点 0.005 的 τ，再取 `ati_macro_f1` 最大者，平局取更大的 τ；合格集为空则记 `tau_route=none`，本轮不启用 abstain。

`normal_guard` 只在 `D_probe` 上按「触发率 ≥ 1%」的分位点拟合，且 `P(NORMAL | 触发) ≥ 0.95` 才入库。阈值只取两个不同取值之间的边界：切在一组相同值中间时，`<= threshold` 会命中整组，实际触发率远大于切点位置暗示的值。

---

## 8.1 ADD 与 S0：库怎么才有多样性

第一轮把 ADD 的素材定义成「`D_tr` 上已做对目标的抽象」，结果挖出五条几乎相同的路径（两两 Jaccard 0.976–1.000），H1 不成立。原因是素材同质：`D_tr` 的目标全都按「对齐 → 逐模态 → 归并」写，任何按模态切分的分组都只能切出同一族。

改回 html 的原始设计：ADD 的素材是**模型自己在缺口样本上拟计划并解对**的轨迹。三件东西成套出现，缺一不可：

| 部件 | 实现 | 说明 |
|---|---|---|
| `S0` 条目 | `library.explore.s0_entry` | 常驻库的一条，「没有合适策略时自己拟计划」。作为普通条目参与路由与覆盖 |
| 自拟计划 | `library.explore --stage explore` | 缺口样本上自由生成，`outer.rollout_n` 条、`outer.rollout_temperature=1.0`，不加候选策略约束 |
| ADD 通道 | `library.explore --stage add` | 成功计划交给 GVM 挖一条，`source_operator=add`、`parent_ids=[S0]` |

**SFT 占比**：html 规定 S0 在 SFT 数据中不超过 10%（`S0_MAX_SFT_SHARE`）。P0 在 Gate A 之前不做 SFT，因此该比例只登记不使用；进入 S5 时必须按此上限抽样。

**缺口定义**（`library/explore.py`）：
1. 缺口样本 = 所有条目 `composite_score < 0.5` 的样本，即连检测都判错。
2. 按 `sig` 做固定 `k=8`、`random_state=42` 的 KMeans。
3. 保留 `coverage_share < evolve.gap_share_max` 且 `oracle_success_rate < evolve.gap_oracle_max` 的簇。`coverage_share` 用策略 schema 自己的定义：簇内被现有条目**覆盖**（`composite_score ≥ 0.5`）的比例；`oracle_success_rate` 是完全解对（`≥ 1.0`）的比例。两者都是簇内覆盖率，不是该簇占 probe 的比例——按后者读会把最大的系统性缺口排除掉，而那正是最该补的地方。
4. 成功计划数达到 `evolve.gap_min_success_trajectories`（5）才允许 ADD；按簇的主导类型聚合，因为 1 个样本的簇永远达不到 5。达不到就记 `no_candidate`，不造编辑。

**探索阶段和挖掘阶段必须分两个进程**：`LLMClient` 拆掉后在同一进程里再建一个无法重建 multiprocessing manager。所以 `--stage explore` 只写 `exploration.jsonl`，`--stage add` 在新进程里读它。

探索用 `eval` 形态的 prompt，并在答案里显式要求 `**Analysis Plan**` 编号段：关闭思考块后模型会直接给结论，计划就丢了；把计划变成输出的一节才能稳定抓到。

## 9. 产物

```
results/lib/r{r}/
├── run_meta.json          profile、git sha、最终 checkpoint 与库 hash、test_eval_calls、w
├── split_manifest.json    sample_id / date / type / split / rollout
├── split_check.md         20 条硬门
├── eg.jsonl               sig + digest 源
├── signal_report.{json,md} 两阶段信号效用
├── typed_rollouts.jsonl   步骤模态标注
├── typing_report.json
├── library_it{t}.json     库（含 hash）
├── library_it{t}_rendered.txt
├── coverage_{probe,val}.jsonl
├── coverage_{probe,val}_summary.json
├── router.json            heads + guard + τ
├── rules.json / rules_audit.md
├── r0_choice.json         冻结的 best-single
├── ablation.json          A–E 四元组
├── evolve_log.jsonl
├── sft_train.jsonl / sft_stats.json
├── preds*.jsonl / bootstrap.json / metrics.json
├── report.md
└── checks/v*.md
```

**覆盖矩阵缓存键**覆盖全部输入与执行条件：`strategy_hash`、`sample_id`、`model_weight_hash`、`prompt_template_hash`、`system_prompt_hash`、`evidence_order`、`digest_version`、`library_version`、`decoding_config_hash`、`seed`、`dataset_split_hash`、`parser_version`、`block_order`、`select_mode`。任一项不同就不复用。

**库版评测集文件名必须带 `library_hash`**（`..._lib_{split}_{hash8}.jsonl`），否则无法从数字指回具体库。

---

## 10. P0 的验证边界

P0 只验证「库 + 路由 + 数据闭环能不能涨预测指标」。**不验证**：

- 推理忠实性。规则只有 `normal_guard` 与 `applicability`，步骤只有模态粗分类。S4 的校验只用于构造可信训练目标。代码里不存在 `[Verify]` 块、必要规则校验或引用一致性打分。
- 「深度 / 层」。`d` 固定为 1，签名只用第 1 步模态。
- 「知识约束」的价值。没有 necessary / discriminative，编辑前没有任何 EG 谓词静态检查。
- 推理时 Switch。只记录候选 fallback，只报离线 fallback oracle 增益。
- S0 自拟计划。lite 不存在这个数据源。
- contam 两版。`w` 只有一个。

报告必须逐条写明这些边界。NG 项之外的结论不写。

---

## 11. 已知偏离与理由

| 偏离 | 理由 | 记录位置 |
|---|---|---|
| `coverage.samples_per_cell=1` + `temperature=0` | 温度为 0 时重复采样得到相同输出，不提供信息；格子噪声交给分层 bootstrap | 本节 + `coverage_*_summary.json` |
| 覆盖矩阵预填退化为指令约束 | 提示词末尾的 `[Select]` 只是文本，不是 assistant 预填。覆盖率只看「这条 strategy 能否解对」，不受影响；`prefill_miss` 如实记录 | `coverage_*_summary.json` 的 `prefill_miss_rate` |
| `digest-lite-2`/`-3` 不采用 | 合并改动在 360 行上判不出显著（`ati_macro_f1` 概率 0.785），`-3` 还把 `ad_acc` 压掉 2.50pp | `docs/improvements.md` IMP-002 |
| `digest-lite-2b` 成为默认 | 相对 v1 的 `Δad_f1 +7.33pp`（`P=0.995`）已过接受谓词；`ablation.json` 里的五组数字仍是 v1 下产出，重判 Gate A 需重跑消融 | `results/lib/r0/digest_selection.json` |
| `G` 的 9 步折成 8 步 | 现有全局 meta-cot 是 9 步，超过 8 步上限。`G` 必须与历史基线可比，因此把相邻的核查步骤合并，而不是删内容 | `library_stats.json` |
| `validation_llm_path` 指向不存在的 122B | 122B 只用于阶段 ② 的证据一致性校验，该产物已有缓存；库版流水线不重跑数据准备 | `run_meta.json` 的 `model_paths` |
