# Meta-CoT 库（P0 lite）

本文说明库版流水线的结构、参数和产物。运行命令见 [run.md](run.md)，数据布局见 [data.md](data.md)，方法核验点见 [verification_checklist.md](verification_checklist.md)。

P0 lite 的目标只有一个：在训练之前，用 `D_val` 上的四元组比较回答三个问题——库有没有信息增量（H1）、路由能不能学到（H2）、增益是否来自库而不是 digest（H3）。三个问题都在 `Gate A` 判定，`Gate A` 不过就不该花 20 小时做 SFT。

**两卡实测结果**：
- r0 归档轮：原 Gate A 失败；E→D 级联 gate 通过后跑了 S4/S5、`baseline_1440`、一轮外循环和一次测试集。修复 SFT 输入形态与解码（I1/I2/I9）后，D_val 加权三方对照为库版 `r0 self` `56.10 / 40.09pp`、`baseline_1440` `81.21 / 86.71pp`、`baseline_1440 + digest` `82.96 / 89.10pp`（见 [analysis/lib_p0_lite_gate_b.md](analysis/lib_p0_lite_gate_b.md) §7）。
- r2 闭环轮（IMP-019 修复 B1/B2、C/D 路由与零模型读取）：`H1`（`+44.92/+43.76pp`）、`H1_vs_null`（`+8.62/+7.47pp`）、`H2` 全过；`Group D (system)` 下 `H3` 亦通过（四项全过，基座 `61.72 / 70.87pp`）。S4 产出 `1357/1440 (94.24%)`，`gt_fallback_rate=22.78%`，V4 20/20 全过。同预算 SFT 后 `lib_r2_self` 升至 `64.75 / 65.76pp`（`forced` `62.63 / 72.65pp`，`illegal_types=0`），但仍落后 `baseline_1440 + digest` `−18.21pp / −23.34pp`（`P=0.000`），详见 [analysis/lib_r2_gate_a_and_sft.md](analysis/lib_r2_gate_a_and_sft.md)。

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
| 1 | EG-lite + 信号效用（只统计 `D_tr`，按 `split_manifest.json` 过滤 `eg.jsonl`） | `eg.jsonl`、`signal_report.{json,md}` | `SKIP_EG` / `FORCE_EG` |
| 2 | 初始库 L0（默认 `--init-mode hypothesis`：五条正交计划；`mined` 才跑步骤类型化） | `library_it0.json`、`library_stats.json`、`typed_rollouts.jsonl`（`mined`） | `SKIP_LIB` / `FORCE_LIB` / `INIT_MODE` / `USE_EXPLORE_IT1` |
| 3 | 覆盖矩阵 + 路由 + 规则（`NULL_CONTROL=1` 另跑 `coverage_val_null.jsonl`） | `coverage_{probe,val}[_null].jsonl`、`router.json`、`rules.json` | `SKIP_COVER` / `FORCE_COVER` / `NULL_CONTROL` |
| 4 | S4 训练数据（盲解 + GT 兜底） | `sft_train.jsonl`、`sft_stats.json` | `SKIP_SFTDATA` |
| 5 | S5 LoRA SFT + merge | checkpoint | `SKIP_SFT` |
| 5.5 | 构建库版评测集 | `*_lib_{split}_{hash8}.jsonl` | `FORCE_EVALDATA` |
| 6 | `D_val` 评测（`forced` + `self`） | `preds.jsonl`、`metrics.json` | `SKIP_VAL_EVAL` |
| 7 | 外循环 C | `evolve_log.jsonl` | `SKIP_OUTER` / `ROUNDS` |
| 8 | 报告 → Gate B | `report.md` | — |
| 9 | 最终测试集评测，**整轮只跑一次** | `test_metrics.json` | `FINAL_TEST=1` |

`DRY_RUN=1` 走 20 样本、`MAX_STEPS=5`、单卡可跑，用来校准吞吐。

V 的接线：阶段 0.5 → V1/V2/V5，阶段 1 → V1，阶段 2 → V2，阶段 3 → V3+V5，阶段 4 → V4，阶段 5 → V5 复核，阶段 7/8 → V6。映射由 `check_lib_smoke.py` 的 `pipeline_validation_mapping` 检查。

---

## 2. Profile

预算参数在 `config/lib_2gpu.yaml`，代码里不出现与卡数相关的硬编码，只保留 2 卡与 CPU。

```bash
python -m library.profile            # 打印生效 profile 与关键参数
python -m library.profile --print    # 只输出 profile 名，供 pipeline 捕获
python -m library.profile --dump results/lib/r0/run_meta.json
```

检测优先级：`--profile` > `LIB_PROFILE` > `CUDA_VISIBLE_DEVICES` 里的设备数 > `config/datagen_config.yaml: num_gpus`。

| 参数 | 2gpu |
|---|---|
| `coverage.probe_size` | 240 |
| `coverage.samples_per_cell` | 1 |
| `coverage.val_size` | 360（不缩） |
| `sft.per_device_bs × grad_accum` | 1 × 8 |
| global batch | 16 |
| `sft_data.top_k_blind` | 2 |
| `outer.rollout_n` / `max_rounds` | 2 / 2 |
| `evolve.max_candidates_per_round` / `t_max` | 4 / 2 |

profile 只改预算，算子集合、接受谓词、指标定义在所有 profile 下逐字相同。

`cpu` profile 只放行阶段 0、0.5、1 和报告渲染；碰到需要生成的阶段立即非零退出。

### 2.1 覆盖矩阵与 gate 评测都用 temperature 0

`coverage.samples_per_cell` 默认 1，`coverage.temperature` 默认 0.0。矩阵问的是确定性问题：「这条 strategy 能不能解对这个样本」。温度为 0 时多采一次得到完全相同的输出，多采只花时间不提供信息。格子级噪声由配对分层 bootstrap 处理，不靠重复采样。

`eval.temperature` 默认 0.0、`eval.top_p` 1.0、`eval.seed` 20261207，只用于 SFT 后的评测，与矩阵是两套键，不能互相顶替。gate 评测走贪婪解码：原先 T=1.0 下单次采样，同一 checkpoint 的种子间差没有测过，T2 的 +2.9 到 +8.7pp 没有扣除解码噪声。要量这个差就加 `--seeds 20261207,20261208`（pipeline 用 `EVAL_SEEDS=20261207,20261208`）：每个种子写一份 `metrics_<split>_<mode>_seed<id>.json`，所有 D_val metrics 同时带 `seed_deltas`（每个四元项的 `max_abs_delta_vs_first` 与 `range`）。报告的增益必须大于这个差才算结论；`library.report` 在有 `seed_deltas` 时于 `report.md` 渲染 `Decoding variance (D_val)` 表。测试集不做多种子：阶段 9 只读一次，`run_split` 在 `split=test` 且种子多于一个时直接退出。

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

**加权 `w`**：只由 `D_test` 实测标签算一次，`w = 857 / 115 = 7.452174`，写进 `split_manifest.json`。这是 `w_test`，不是直接乘到别的 split 上的权重：被评集合的权重是 `w_split = w_test × n_pos_split / n_neg_split`（`library/metrics.py:effective_normal_weight`），`D_val` 为 5.961739，`D_probe(240)` 为 5.995432，`D_test` 恒为 1.0。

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

- **主口径按部署先验加权**：NORMAL 行的计数乘 `w_split`，`ad_f1` / `ad_acc` 因此对应测试集的类别先验。所有 gate、接受谓词、`r0_choice`、`tau_route`、外循环候选验收都读这一份。
- **副口径不加权**（`unweighted`）：与 `utils/metrics.compute_binary_classification_metrics` 逐位一致，`library/metrics.py` 在非加权分支里断言这一点。只作对照，不进任何判决；历史基线（F1 0.7188 / P 0.6525）是按这个口径测的。
- 报告同时给 `precision`（按主口径）、`normal_fpr = FP/(FP+TN)` 与 `normal_false_positives`。FPR 与权重无关；`D_val` 的 FPR 是 43%，测试集是 7.9%，只看不加权 AD-F1 会把这个差别全部藏起来。
- `ati_acc` / `ati_macro_f1` 只在真实异常子集上算，4 类各一个 F1 再算术平均，缺席的类计 0 而不是跳过；它们与 NORMAL 权重无关。
- **非法类型与矛盾标签单列**：`pred_type` 不在 `{CPU, MEMORY, NETWORK, DISK, None}` 时（`SERVICE`、`LOAD` 等），`metrics_*.json` 的 `illegal_types` 记 `count`、`rate`、`on_anomaly_count`、`by_label`；`report.md` 与 `t2_ablation_*.md` 加独立列。它仍按真实类的 FN 计入 ATI，**不进入标签集合**，四元组口径不变；`evaluation/evaluate_qwen_models.py` 的 `result.json` 同名记录 `illegal_type_count` / `illegal_type_counts`。同时 `class_a_type_none` 单列计数 `pred_is_anomaly=True` 且 `<type>None</type>` 的自相矛盾输出（总计、占比、NORMAL 侧与异常侧），接入 `coverage_*_summary.json`、`ablation.json`、`digest_ab_*.json`、`metrics_*.json` 与 `sft_stats.json:blind_class_a_type_none`。
- 预测只从覆盖表的 `pred_is_anomaly` / `pred_type` 列读（`CellTable`），不从 `composite_score` 逆推。得分 1.0 只表示「这条 entry 答对了」，对 NORMAL 窗口即「答的是 NORMAL」；按得分逆推会把每一条答对的 NORMAL 翻成误报。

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

**digest** 有多个版本，由 `eg.digest_version` 选择，当前默认 `digest-lite-4`。所有版本共用行数预算 `eg.digest_max_lines`，digest 里出现的每个 ID 都必须能在证据里查到，否则该行被丢弃。

**尺度与水平门**：每个 `metric_name` 的 `med_val` / `p90_val` / `scale_floor` 只用 D_tr NORMAL 800 行拟合，产物 `metric_norm_stats.json`（阶段 1 先跑 `knowledge.eg_lite --fit-norm-stats`）。`eg.level_gate: true` 时，一个资源族或边时延的代表序列只在 `v_t0 ≥ med_val` 的序列里选；整族都低于中位数时保留原始最佳值并标 `above_normal_median=0`。`sig(x)` 里的 `max_rel_dev_*` 因此是「通过水平门的最强相对变化」。不拟合尺度时行为与加门之前一致。细节见 IMP-017。

lookahead 行在 `build_eg()` 里算好并写进 `eg.jsonl` 的 `lookahead_line`；从 `eg.jsonl` 重载后 `source` 不在了，渲染不再重算，训练与评测拿到同一行。

`digest-lite-1`（基线）槽位：top-3 指标偏离（按相对幅度）→ top-1 边时延 → top-1 self-time（仅当 ≥1.5 倍 p95）→ 错误计数。

`digest-lite-2b` 在 v1 的槽位结构上**只加一行**：窗口后一分钟的上升。判定见 IMP-002：`Δad_f1 +7.33pp`（`P(Δ>0)=0.995`）、`Δati_macro_f1 +4.92pp`（0.926）、`Δad_acc +2.50pp`、`Δati_acc +5.62pp`。

`digest-lite-4`（当前默认）= v1 骨架 + lookahead + **四个资源家族全列**。相对 v1：`Δad_f1 +8.03pp`（`P=0.997`）、`Δati_macro_f1 +6.68pp`（0.962）、`Δad_acc +2.50pp`、`Δati_acc +8.76pp`；相对 2b 四项都不低，因此按 Pareto 选 4。

另外四个候选都保留在同一实现里，由 `eg.digest_version` 选择，便于重复判定：

| 版本 | 改动 | 状态 |
|---|---|---|
| `digest-lite-1` | 三条资源偏离（按相对幅度）+ 边时延 + self-time + 错误计数 | 基线，可复现 |
| `digest-lite-2a` | 行内补 `baseline -> value` 与 z | 通过接受谓词，按次级准则落选 |
| `digest-lite-2b` | 追加一条「窗口后一分钟的上升」 | 通过；4 之前曾为默认 |
| `digest-lite-4` | 2b + 四个资源家族全列（v1 骨架） | **当前默认** |
| `digest-lite-3` | 2a + 2b，保留 v1 三条槽位 | 未通过（`ad_acc` −2.50pp 超过容差） |
| `digest-lite-2` | 2a + 2b + 槽位压到 2 条 + 按 z 排序 | 未通过（`ati_macro_f1` 概率 0.785） |
| `digest-lite-5` | 4 + 水平门 + `z_norm` / 水平比较 + quiet 行 | implemented；D_val 360 行 Group E 加权验收未过接受谓词（`Δad_f1 +0.56pp P=0.673`、`Δati_macro_f1 +1.75pp P=0.654`），保持 4 为默认 |

`digest-lite-5` 的行形如 `- resource node-6 container_cpu_usage_seconds: 0.34 -> 1.18 (+247%, z=6.4, z_norm=6.4, >norm_p90) [M79 @00:04]`。低于 D_tr NORMAL 中位数且 `floored_z < 5` 的家族不进偏离槽位，只在尾部 `quiet:` 行记名。accepted 之前 `eg.digest_version` 保持 4。

验收命令（只读阶段 1 产物，D_val 360 行）：

```bash
python scripts/checks/check_digest_scale.py --run-dir results/lib/r0 --split val --strict
```

当前实测：无尺度/无水平门 `AUC 0.7927`、NORMAL 强偏离 77.0% 对异常 90.0%；加门后 `0.8236 / 57.0% / 83.8%`；`digest-lite-5` `0.8111 / 51.5% / 81.2%`。三条都过 `AUC ≥ 0.787`。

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

五组**全部实跑**，A 与 C 不查 `S` 矩阵：矩阵是 `cover` 形态（evidence 在前、库在后、预填）的产物，与消融组的 `eval` 形态不同源，拿它当 A/C 的结果会同时破坏「同一执行器」和「同一 prompt 形态」。`library/coverage_runner.py:run_ablation()` 对 A/B 组固定强制 `R0`，对 C/D 组加载 `router.json` 逐样本路由并在 `ablation.json` 记录 `routed_groups`；E 组传 `has_strategy_block=False`，不渲染 `LIB_SELECT_RULES` 与强制指令。

`library/prompts.py:assert_controlled` 在剥掉两个受控块后要求五组逐字节相同；`check_lib_smoke.py` 每次跑这条断言。E 组拿到的不是空字符串，而是显式的 `LIB_EMPTY_LIBRARY` 块，因为「没有策略」本身也是受控变量的一部分。

归因规则：库的净贡献看 `C − A` 与 `D − E`，digest 的净贡献看 `B − A` 与 `E − A`。**`D − A` 不得报成「库的效果」**。

---

## 8. 路由

两种路由目标，由 `route.route_target` 选择，默认 `hypothesis`。

**假设路由（默认）**：五分类 softmax 回归（`NORMAL/CPU/MEMORY/NETWORK/DISK`），每条库条目的概率 = 它检验的那一层的类概率，`G` 不设头、只作 abstain 兜底。条目自己的 `target_type` 决定映射，由 `build_initial_library --init-mode hypothesis` 写入。五折 OOF 的每条目 OvR AUC 是准入门：`oof_auc[sid] ≥ route.min_oof_auc`（默认 0.65）才参与路由，达标的不足 2 条时退化为单一 R0（`router.degraded_to_r0=true`，abstain 关闭）。特征先做 `sign(x)·log1p(|x|)`，再按训练折 `[p01,p99]` 裁剪并标准化。crossfit 下 OOF 覆盖全部 D_tr 1440 行（IMP-015、IMP-016）。

实测（D_tr 1440，重建 `eg.jsonl`）：`H_NORM 0.891 / H_CPU 0.876 / H_MEM 0.887 / H_NET 0.946 / H_DISK 0.873`，全部过门；`applicability` 覆盖率 5.8–40.3%。旧目标（`p_m`）在 240 条 D_probe 上是 0.470–0.563。

**覆盖目标（对照）**：`route.route_target: coverage_ad`。`p_m(x) = P(ad_correct | x, m)`，K 个 head 共享一层表示，各自独立 sigmoid。不用 softmax：一个样本可能被多条 strategy 同时解对，也可能一条都解不对，`Σ p = 1` 与任务不符。ATI 另设 K 个 head，只供报告。这一模式下 `router.json` 的 `ad_heads.kind` 缺省，旧产物可直接加载。

分支定义，三者互斥：

1. `normal_guard` 命中 → `guard`，不选 strategy，不计入 abstain。
2. 否则算全部 `p_m`，`p* = max`。`p* < τ_route` → `abstain`，兜底是固定的 `G`。
3. 否则 `primary = argmax`，`fallback` 取次高项，**只记录不切换**。

`τ_route` 只在 `D_probe` 的 OOF 概率上扫：先保留两个 acc 都不低于 `τ=0` 参照点 0.005 的 τ（`ad_acc` 按 `w_split` 加权，否则抬高误报率的 τ 也能过容差），再取 `ati_macro_f1` 最大者，平局取更大的 τ；合格集为空则记 `tau_route=none`，本轮不启用 abstain。扫描结果逐 τ 记录加权与不加权两份四元组。

`normal_guard` 在路由头的同一 fit 集上按「触发率 ≥ 1%」的分位点拟合（crossfit 下为全部 D_tr），且 `P(NORMAL | 触发) ≥ 0.95` 才入库。阈值只取两个不同取值之间的边界：切在一组相同值中间时，`<= threshold` 会命中整组，实际触发率远大于切点位置暗示的值。guard 只决定「不进库块」分支，不选条目，不影响 `[Select]` 的样本外性质。

`applicability` 由浅树蒸馏：`min_samples_leaf = max(12, 5% × n)`，只保留覆盖率 ≥ 5% 的叶子，按 `f1 = 2pc/(p+c)` 排序。假设路由下树的标签是「该窗口 GT 层 == 条目的 `target_type`」。

`[Select]` 的理由由 `library.build_sft_targets.render_select_reason()` 从窗口信号生成，例如 `M59 node-5 usage_MB 42.2->110.5 (+162%, z=618.2)`；盲解自带的带 ID 理由保留，常量串与缺失理由重写。V4 检查 `select_reason_nonconstant` 与 `select_reason_ids_valid`。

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


## 8.1b 初始库：五条假设计划，不是一份清单的五次重排

`library_it0.json` 由 `library/build_initial_library.py` 产出，两种 `--init-mode`：

| 模式 | 条目 | 是否需要 GPU |
|---|---|---|
| `hypothesis`（默认） | `G` + `H_NORM` / `H_CPU` / `H_MEM` / `H_NET` / `H_DISK`，每条 4 步 | 不需要：全是固定文本 |
| `mined` | `G` + 按 `signature_d1` 分组后 GVM 挖出的条目 | 需要 9B 执行器与 8B embedder |

`hypothesis` 的计划表在 `HYPOTHESIS_PLANS`：一条「排除式确认正常」，四条「验证并证伪某一类型」。每条最后一步是显式判定步，`applicability` 写成语义可判定的 EG 信号（例如 `H_NET: edge.latency elevated or node.T.err_span elevated`）。`mined` 模式保留作对照：`typed_rollouts.jsonl` 里的轨迹都来自同一条 self_disc 链路，按第一步模态分组只能切出同一张通用清单的微调版，条目间的差异落在激进程度上，oracle 增益也就无法与 prompt 扰动区分。

`--dry-run` 不写任何文件：一个空的 `library_it0.json` 会让 pipeline 跳过真正的阶段 2。

`USE_EXPLORE_IT1=1` 在阶段 2 之后插入 `library.explore`（`--stage explore` 与 `--stage add` 两个进程），产出含 `S0` 与 `A1` 的 `library_it1.json`，后续 `LIB_PATH` 自动选中它。缺口定义读的是当前库的 probe 矩阵，所以这一步先在 `library_it0` 上测一遍，产出 it1 后再重测一遍；已有格子按缓存键复用，只为 `S0`/`A1` 生成。少了第二次测量，阶段 3 的路由会在 it0 的格子上拟合 it1 的条目。

**扰动零模型**：`H1_vs_null` 把库的 oracle 与「同一批步骤随机重排 5 次」的 oracle 对比。

```bash
python -m library.strategy --selftest                      # permute_strategy_steps 自测
python -m library.coverage_runner --stage null-cover --split val --run-dir results/lib/r0
python -m library.gate_a --run-dir results/lib/r0 --require-null-control
```

`permute_strategy_steps` 保留每个 `(text, modality)` 对、只换顺序，因此步骤标签不会失真；null 矩阵与真实矩阵共用样本、digest 与 prompt 形态，只有条目不同。`gate_a_verdict.json` 的 `comparisons.H1_vs_null` 记录加权 `Δad_f1`、`Δati_macro_f1` 与 `P(Δ>0)`，要求两个 Δ 都大于 0 且 `P ≥ gates.min_prob_gain`。产物缺失时记 `not_run`：默认不阻断，加 `--require-null-control` 才阻断。没有这个对照，库的 oracle 高于单条时无法排除「只是把同一批探针换了个顺序」的解释。

## 8.2 S4、演化算子与阶段 4–9 的入口

P0 在 Gate A 之后才进入训练，入口与契约如下。四个模块都可以 `python -m <module> --selftest` 单跑，不占 GPU。

| 阶段 | 模块 | 关键约束 |
|---|---|---|
| 4 S4 | `library/build_sft_targets.py` | 盲解优先；`fallback_policy=gt_rationalize`（默认）保留路由的 `[Select]` 并转 GT，`reject` 为对照；训练输入按部署形态 `self` 重建（无标签块、无 forced 预填），GT 兜底同样重建；A 类校验；产量两条线（目标比 ≥0.6，`--crossfit` 下 V4 要求 ≥0.90；GT 兜底率 ≤0.6） |
| 5 S5 | `scripts/lora/Qwen3.5-9B-swift-aiops22.sh` | `MODE=lib` 优先读数据目录，缺失时读 `LIB_RUN_DIR` 的 `sft_train*.jsonl`；`SFT_NAME` 带 profile 与轮次；从基座重训（STaR）；`SFT_DRY_RUN=1` 只解析路径 |
| 5b baseline | `library/baseline_1440.py` + `MODE=self_disc` | 从 1800 自发现数据按 `sample_id` 过滤出 D_tr 1440；同 bs/accum/epochs 重训；D_val 360 与测试 972 各评一次 |
| 5b digest 对照 | `library/baseline_1440.py --with-digest` | I8：同一批 1440 目标、同一预算，只在 `### Step-by-Step Analysis Instructions:` 前插入 `digest-lite-4`；产物在 `baseline_1440_digest/`；`SKIP_BASELINE_DIGEST=1` 关闭 |
| 5.5 评测集 | `library/eval_final.py --build-only` | 文件名带 `library_hash`；`block_order=eval` |
| 6 D_val | `library/eval_final.py --split val --mode both` | `forced` 与 `self` 两份；`self` 才是部署形态；`--seeds` 可选，种子间差写进 `seed_deltas` |
| 7 外循环 | `library/evolve.py` | ADD/MERGE/PRUNE 编排、规则审计、四元组接受谓词 + 候选数校正 + Pareto |
| 8 报告 | `library/report.py` | `report.md` + `gate_b_verdict.json`；缺失阶段写 `not_run` |
| 9 测试集 | `library/eval_final.py --split test --mode self` | `FINAL_TEST=1`；`test_eval_calls` 累加，第二次报错 |

独立入口：`data/build_lib_eval_dataset.py`（评测集）、`models/build_ad_llm_library_dataset.py`（S4）、`evaluation/collect_preds.py`（preds+metrics）、`scripts/analysis/diagnose_lib_eval.py`（只读诊断）、`models/rationalization_assemble.py --prompt-mode lib`（库版消息拼装）。前四个是薄封装，CPU 可测；Stage 4/6/9 不依赖它们。

`baseline_1440` 的产物在 `results/lib/r0/baseline_1440/`：`train_1440*.jsonl`、`aiops2022_baseline_val_360.jsonl`、`aiops2022_baseline_test_972.jsonl`、`preds_{val,test}.jsonl`、`metrics_{val,test}.json`。文件名带 `aiops2022` 是因为 `evaluate_qwen_models` 从路径推断数据集类型。过滤键是 `sample_id = window_start|sha1(traces)[:10]`，与 `split_manifest.json` 完全一致；D_tr/D_val 若与 1440/360 不符会直接退出。

I8 的 digest 对照写到 `baseline_1440_digest/`，结构相同，`baseline_stats.json` 多 `with_digest`、`digest_version`、`digest_position`。注入后脚本断言 `sample_id` 不变、`<ts><ts/>` 计数不变、`### Input Evidence` 之后的文本逐字节不变，因此两组数据只差一个 digest 块。`report.md` 的 `Three-way control (D_val, weighted)` 并列 `baseline_1440`、`baseline_1440 + digest` 与库版 `self`，并给出库版对 digest 对照的加权配对 bootstrap；Gate B 的 `beats_baseline_with_digest` 要求两个 F1 的 delta 都为正且 `P(Δ>0) ≥ gates.min_prob_gain`。

**S4 的三种来源**：

| 来源 | 条件 | P0 处理 |
|---|---|---|
| `blind_success` | 冻结路由的 primary 盲解正确且过 A 类校验 | 直接作为训练目标 |
| `fallback_success` | primary 失败，top-k 内其它条目成功 | 默认丢弃；不写成 primary 的 `[Select]` |
| `gt_rationalization` | 全部失败，或 primary 输出过不了校验 | 带 GT 标签块生成，校验后按部署形态重建输入（无标签块、无 forced 预填）再入 SFT |

训练输入与生成 prompt 是两次不同的渲染。盲解在 forced 预填下生成，GT 兜底带着参考标签块生成，两者都不能当训练文本：`TargetRow.input` 一律从 record 重新渲染成部署的 `self` 形态，`[Select]` 只出现在目标里。`build_sft_targets` 与 `eval_final` 调同一个 `library.prompts.render_deploy_prompt`，因此同一窗口的训练输入与评测 prompt 逐字节相同；`scripts/checks/lib_validation.py --stage v4` 检查 `input_nonempty`、`input_has_evidence`、`input_single_evidence_block`、`input_no_unfilled_placeholders`、`input_no_gt_leak`、`input_form_matches_deploy`（`input_mode=self` 且无 `(forced by the router)`）、`messages_text_aligned` 与 `blind_class_a_type_none_low`（≤ 0.02）。`--input-mode forced` 只用于声明过的 forced 部署实验，不在一份数据里混用两种形态。

`--offline-cache` 只用 `gt_rollouts.jsonl` 与 `blind_repairs.jsonl` 重建 S4 产物，不加载模型；缓存缺行时报错并给出重跑命令，不会静默起 GPU。

盲解输出经常把同一组步骤写两遍；解析按 `(strategy, step)` 去重，保留第一次出现。`targets` 阶段会用当前校验器重新解析并校验已保存的 `blind_rollouts.jsonl`，因此修解析不需要重跑盲解。重复步骤、截断缺段等仍按 A 类失败处理。

S4 的生成上限单独配置：`sft_data.blind_max_tokens=2048`、`sft_data.gt_max_tokens=4096`。盲解只需要 `[Select]`、步骤行和三段结论，不需要完整思考过程；8192 上限在 2 卡上实测约 40s/prompt，会单独占掉 20 h 以上。`--max-tokens` 可临时覆盖。

`gt_rationalization` 按路由分支处理：`guard` 生成正常性确认，`abstain` 用 `[Select] G`，`routed` 用 `[Select] primary`。GT 为异常但 `guard` 命中时按数据分支规则丢弃。校验失败最多修 `sft_data.gt_repair_max` 次，仍失败即 `rejected`。

`sft_stats.json` 必须包含 `blind_pass_rate_at_1`、`topk_pass_rate`、`primary_blind_success_rate`、`fallback_success_rate`、`gt_fallback_rate`、`validation_rejection_rate`、`per_type_target_coverage`、`branch_counts`、`select_distribution` 与 `production_lines`。两条产量线在跑之前固定：`|sft_train| ≥ 0.6·|D_tr|`、`gt_fallback_rate ≤ 0.6`；任一不满足，阶段 4 返回非零，不能进 S5。

**演化算子的实现口径**：

- ADD：在 D_probe 上按 `sig` 做固定 k、固定种子的 KMeans；保留 `coverage_share < evolve.gap_share_max` 且 `oracle_success_rate < evolve.gap_oracle_max` 且至少 `gap_min_success_trajectories` 条正确轨迹的簇。素材来自库模式 rollouts，不来自“已被现有条目做对的样本”。
- MERGE：只用 D_probe 的 `ad_correct=True` 集合算 Jaccard，且第一步模态相同；`G` 与 `S0` 不参与合并。真实轮次用 LLM 合并，离线 union 只用于自测。
- PRUNE：顺序与 L0.4 一致；`exclusive_type_coverage > 0` 保护；否则两个 F1 的 leave-one-out 下降都要小于容差才进候选。AUC、支配、路由样本数只作诊断。
- 接受：第 r 轮实际评估 `n_cand` 个候选时，门槛为 `1 − (1 − min_prob_gain)/n_cand`；合格候选做四维 Pareto，多个互不支配时按固定次级准则，仍平局则拒绝。模拟或缺失的 D_val 预测**不能**接受编辑。

**外循环的驱动**：`library.evolve` 提供 `audit / propose / evaluate / select` 四个阶段，`--eval-command` 可以替换 `evaluate`。每个候选在自己的目录里跑 coverage → router → diagnostics → S4 → S5 → D_val，`eval.json` 记录 `quad`、`preds`、`checkpoint`、`basis`；`basis` 不是 `real` 的候选一律拒绝。拒绝时回滚到上一轮的库与 checkpoint，`evolve_log.jsonl` 追加一条记录。

成本：`evaluate` 对每个候选跑一次完整 S4/S5，成本按 `n_cand` 倍增。预算紧时把 `evolve.max_candidates_per_round` 设为 1；接受谓词的 `n_cand` 校正仍按实际评估数计算，设为 1 时门槛就是 `min_prob_gain`。

## 8.3 Gate A-cascade：E→D 级联

原 Gate A 在 `digest-lite-4` 下仍失败：D 39.29pp vs E 64.57pp。逐样本看，D 在 E 已答对的 79 个样本上答错，只在 33 个 E 错的样本上救回；库块对 E 已经答对的窗口是净伤害。级联把库限制在 E 判 NORMAL 的窗口：

1. 先跑 digest-only（group E）；
2. 只有 E 判 NORMAL 时再跑完整库（group D），用 D 的答案；
3. E 判异常时保留 E。

门不读 GT。D_val 360 行、temperature 0 的结果：

| 策略 | ad_f1 | ad_acc | ati_acc | ati_macro_f1 |
|---|---|---|---|---|
| E only | 64.57pp | 75.00pp | 41.25pp | 49.99pp |
| D only | 39.29pp | 62.22pp | 11.25pp | 19.10pp |
| cascade | **71.86pp** | **76.94pp** | **45.62pp** | **54.21pp** |

H3c（cascade vs E）`+7.30pp ad_f1` / `+4.22pp ati_macro_f1`（`P=0.999/0.998`），H2c（cascade vs A）`+23.02pp / +27.95pp`（`P=1.000`），都过 §1 的接受谓词。判据在 `config/lib_*.yaml: gates_cascade`，执行入口 `python -m library.gate_cascade`，产物 `gate_a_cascade_verdict.json` / `gate_a_cascade.md` / `cascade_preds.jsonl`。

这是**独立的新 gate**，不覆盖 `gate_a_verdict.json`；原 Gate A 仍是 FAIL。pipeline 只有在 `CASCADE_GATE=1` 时才在原 Gate A 失败后运行级联并继续。级联是运行时策略，属于 P0 验证边界里“未验证运行时 Switch”的扩展；报告必须写明，不能把 H2c/H3c 写成原 H2/H3 通过。调用量约为单次推理的 1.74 倍（E 全量 + D 在 E-NORMAL 的 266/360 行）。

## 8.4 P1 知识层（实体对齐、拓扑谓词与复合规则）

`knowledge/signals.py` + `knowledge/eg_lite.py` + `library/knowledge_rules.py` 实现 P1 知识层（拟合与审计纯 CPU；`LIB_P1_MODE=1` 时接入 S4/S5/评测）：

| 功能 | 定义 | 产物 |
|---|---|---|
| 实体与拓扑特征 | 修复 `pod_name > service_name > node_name` 实体解析优先级，排除 JVM Eden/Survivor 锯齿干扰；按实体聚合正向偏离与前瞻，从 trace 提取 `callee_of` 跨 pod 传输间隔与 `on_lat_path` 关键路径（32 维 `p1_features` + `p1_entities`） | `eg.jsonl` 增量字段、`digest-p1` |
| `necessary(t)` | 类型 t 的 D_tr 窗口中覆盖率 ≥ `p1.necessary_coverage_min_abs`（0.95）的信号家族 | `knowledge_rules.json` 的 `NEC_*` |
| `discriminative(t vs rest)` | 1/2 项复合 EG+P1 谓词，针对全部非 t 窗口（含 NORMAL）优化，经 D_tr 5 折 OOF 稳定筛选，满足精度 ≥ `0.80` 且支持 ≥ `10` | `knowledge_rules.json` 的 `DIS_*` |
| 执行卡与 B 类忠实性 | `render_execution_card()` 输出零标签规则验证卡并接入 `digest-p1`；`check_faithfulness()` 在 S4 检查引用 ID、`necessary` 覆盖、跨类矛盾与 `[Verify]` 块 | `sft_stats.json:faithfulness_violations` |
| 静态编辑检查 | 类型占比 ≥ `p1.type_share_min_abs` 的每个类型，编辑的 applicability 至少覆盖一条 `necessary(t)` 家族 | `knowledge_rules_check.json` |

命令（纯 CPU）：

```bash
LIB_P1_MODE=1 python -m knowledge.eg_lite --manifest results/lib/p1/split_manifest.json --norm-stats results/lib/p1/metric_norm_stats.json --out results/lib/p1/eg.jsonl
LIB_P1_MODE=1 python -m library.knowledge_rules --stage fit --run-dir results/lib/p1 --profile 2gpu
LIB_P1_MODE=1 python -m library.knowledge_rules --stage audit --run-dir results/lib/p1 --profile 2gpu
LIB_P1_MODE=1 python -m library.knowledge_rules --stage check-library --run-dir results/lib/p1 --profile 2gpu
```

`results/lib/p1/` 在 `D_val`（360 行，含 200 NORMAL）上的实测（详见 `docs/analysis/lib_p1_knowledge_and_sft.md`）：

- 拟合 30 条规则：22 条 `necessary`、8 条 `discriminative`（四类各 2 条）；
- **D_val 审计 30/30 通过（`gate_passed=True`）**：22/22 `necessary` 覆盖 `0.950–1.000`；8/8 `discriminative` 精度 `0.800–1.000`、支持 `14–30`（CPU `0.875/14` & `0.857/18`，MEMORY `0.941/16` & `0.900/18`，NETWORK `0.800/28` & `0.968/30`，DISK `0.960/24` & `1.000/20`）；
- 接入 47 维交叉拟合路由（OOF AUC `0.944–0.989`）、6 步 `p1_hypothesis` 库、`digest-p1` + P1 Verification Card 与 S4/B4 后，同预算 SFT 在 `D_val` 上 `lib_p1_forced` 达 `74.53 / 93.23 / 79.38 / 86.49pp`（较 `r2` 涨 `+11.90 / +13.84pp`，`P=0.992/1.000`），`lib_p1_self` 达 `68.64 / 91.83 / 67.50 / 75.97pp`（较 `r2` 涨 `+3.89 / +10.21pp`，`select_agreement=86.67%`）。

## 8.5 P2 演化加强（先验校准、四算子与 D4 层控制）

`library/evolve_p2.py` + `library/evolve.py` + `library/router.py` / `router_fit.py` 实现 P2 外循环与 CPU 预筛（配置项在 `config/lib_2gpu.yaml: route / p2`）：

| 功能 | 内容 |
|---|---|
| 部署先验校准（`scan_prior_alpha`） | `HypothesisRouterModel` 在 class 0（NORMAL）logit 上施加平滑 Bayes 平移 $\alpha \cdot \ln(w_{\text{test}} / r_{\text{train}})$；`router_fit.py --prior-calibration` 仅在 `D_tr` OOF 上按主口径加权 `(ad_f1, ati_macro_f1)` 扫描 `route.prior_alpha_grid`（要求 `ati_macro_f1` 下降 `≤ 0.02`），并在 `router.json` 与 `router_fold{0,1}.json` 中分别使用对应训练集的严格样本内 $r_{\text{train}}$ 计算平移量 |
| 混合 PoE 路由与时间块 OOF | `HypothesisRouterModel` 支持 `--hgb-weight`（`route.hypothesis_hgb_weight`，默认 `0.0`），非零时将 3 种子浅层正则 `HistGradientBoostingClassifier(d=3, l2=5, leaf=20)` 与线性 softmax 在 log-prob 空间融合；`--temporal-normal-folds`（`route.temporal_normal_folds`，默认 `false`）将 `D_tr` NORMAL 按时间连续分块，避免相邻分钟泄漏并输出诚实的先验扫描与多维 `normal_guard`（`--multivariate-guard`）OOF 估计 |
| 两级 `p_class` 切分路由 | `HypothesisRouterModel.predict_proba()` 在同 `target_type` 多子策略场景下支持 `applicability_pred` 中的虚拟变量 `p_class`（第 1 级校准后验 $P(t \mid x)$），且 `router_fit.py` 保留 `split`/`rescope` 子策略的显式谓词不被父层决策树覆盖 |
| 层控制 D4 | `layer_decision()` 输入每层四元组与基线 `B0`（P2 下为 `results/lib/p1b/`），输出 `stop` / `deepen` / `rollback`（`stop_abs=0.05`、`deepen_min_gain_abs=0.01`、`layer_max_other_drop_abs=0.005`、`d_max=3`）；已接入 `evolve.py:select_round()` 并写进 `decision.json` 与 `rounds/state.json` |
| `SPLIT@d+1` / `MUTATE` / `RESCOPE` / `CARD` | `evolve_p2.propose_p2_edits()` 仅读 `D_tr` OOF 与 `knowledge_rules.json`，构造面向误差结构的候选（拆分 `H_NORM` 为安静正常 `H_NORM.1` 与边界复核 `H_NORM.2`、引用 `DIS_CPU_*`/`DIS_DISK_*` 的 `MUTATE+CARD`、拆分 `H_CPU`、`RESCOPE`），依次经按 `target_type` 判定的 P1 静态知识剪枝与 `D_tr` OOF 两级路由准入检查，按 `p2.max_candidates_per_round`（默认 2）截断 |
| 外循环接线 | `python -m library.evolve --stage propose --run-dir results/lib/p2 --profile 2gpu --p2 --max-candidates 2` 产出候选目录；`--stage evaluate` 支持 `--prior-calibration` 与 `--offline-cache` |

P2.0 CPU 实测（`results/lib/p2/rounds/r1/candidates.json`，仅 `D_tr` 1440 行）：先验校准选出 `alpha=0.60`（`shift=+1.0712`），`D_tr` 5 折 OOF 加权 `ad_f1` 由 `79.30pp` 升至 `81.50pp`（`+2.20pp`），FPR 由 `3.75%` 降至 `2.25%`（`−40.0%`，FP `30→18`），`stop_loss_pass=True`；4/4 候选通过 P1 静态检查与两级路由准入（`min_oof_auc=0.9523`），截断留存 `split_H_NORM` 与 `mutate_H_CPU_H_DISK` 进入 P2.1 GPU 演化（两候选在 `D_val` `self` 均未过 §1 谓词并回滚至 `p1b`，详见 `docs/analysis/lib_p2_r1_evolution.md`）。

**P2 封版结果（`p2_hybrid + guard`）与跨数据集参数化**：

- **`aiops2022`（4 分类，`results/lib/p2_hybrid/`）**：`65% HGB + 35% LogReg` + 连续时间块 OOF（`alpha=0.40, thr=0.85`）零重训接入 `p1b/checkpoint-258-merged`，`D_val` 达 **`85.04 / 96.46 / 82.50 / 89.01pp`**（FP=4，通过 §1/§7 Gate，省 `54.2%` 推理），`D_test` 达 **`71.43 / 92.18 / 73.91 / 80.47pp`**（`P=0.629, R=82.61%`，相对 `p1b` `+6.80pp, P=1.000`，省 `68.1%` 推理且 `lost_tp=0`）。
- **`aiops2021` 5 分类迁移（`results/lib/aiops2021_p2_hybrid/`，同套超参）**：`library/{split,metrics,bootstrap,knowledge_rules,build_initial_library,router,prompts,build_sft_targets,eval_final}.py` 与 `knowledge/{signals,eg_lite}.py` 均支持 `--dataset aiops2021`（5 类增加 `JVM`、`H_JVM`）；`eval_final.py` 新增 `--allow-no-gate` 供无本地消融的跨数据集直测使用（仍强制 `FINAL_TEST=1` 与 `TestEvalGuard`）。实测 `D_val`（400 行）达 **`93.14 / 98.00 / 94.00 / 96.33pp`**（省 `49.75%` 推理），`D_test`（1000 行）达 **`90.78 / 97.40 / 70.63 / 73.83pp`**（`P=92.09%, R=89.51%, FPR=1.28%`，省 `83.0%` 推理且 `lost_tp=0`，详见 `docs/analysis/lib_p2_aiops2021_transfer.md` 与 `docs/improvements.md` IMP-026）。
- **注意**：调用带 HGB 混合路由的 CPU/推理脚本时，设置 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 避免 sklearn 单行推理的 OpenMP 线程竞争。

## 8.6 T1/T2：部署形态的判定与 prompt 消融

归档轮 Gate B 失败的主因是 NORMAL 误报（D_val/测试集 FP 是 baseline 的 7–10 倍）与库块对 prompt 的干扰。T1/T2 针对这两点，都是评测侧改动，不改 S4 与 SFT 数据。I8 重训后失败模式变了：FP 5 低于两个 baseline，但漏掉 86/160 个异常、ATI 31.25pp（见 [analysis/lib_p0_lite_gate_b.md](analysis/lib_p0_lite_gate_b.md) §7）；T1/T2 的结论仍是旧 checkpoint、T=1.0 单采样的产物。

**T1 两段判定**有两种 score，代码都在仓库里：

- **A. 模型 class 概率**：`evaluation/evaluate_qwen_models.py --class-prob` 在生成时记录最终 `<class>` 位置的 `P(class A | A or B)`。字母常与标记合并成一个 token（`>A`），所以按字符位置从该 token 的 top-k 分布里取 A/B 概率，不依赖 BPE 边界。`library/calibrate.py` 在 D_probe 上扫描阈值，保留 `precision ≥ t1.min_precision`（默认 0.60）的点，取 F1 最大者并冻结；D_val 与测试集只应用这个 `tau`。第二段只在第一段判异常时保留模型给出的 `<type>`。没有 `class_prob` 的行不会当成 NORMAL：计入 `unscored` 并回退到 argmax。argmax 的指标始终与校准后的指标并列，Gate B 仍按预注册口径读取未校准结果。
- **B. 证据层 stage-1**：`library/stage1.py` 对 EG 的 15 维 `signature` 做逻辑回归，5 折 OOF 选 `tau`；stage-1 决定 NORMAL/异常，LLM 只提供 `<type>`。入口 `--stage fit` / `--stage apply`，产物 `stage1_model.pkl`、`stage1_apply.json`。

D_val 实测（`docs/analysis/lib_p0_lite_t1_t2.md`）：A 的概率饱和，`tau=0.0601`，calibrated 与 argmax 只差 +0.15pp（self，`P=0.544`）；B 把 self AD 从 71.88 提到 76.88（`P=0.979`）、FP 86→53，但 ATI 掉 5pp，四元组谓词不通过。A 关闭，B 保留为 type-only 二段的起点。

**T2 库块消融**：`library/eval_final.py --prompt-variant`：

| variant | 变化 | 受控点 |
|---|---|---|
| `baseline` | 库块在 user message，全部条目 | 已部署形态 |
| `system` | 只把库块移到 system message | 其余文本逐字节不变 |
| `top2` / `top4` | 只渲染路由 `p_m` 最高的 2/4 条 | 只改条目集合，不读标签 |
| `two_call` | 第一次 self 取模型自己的 `[Select]`，第二次用该选择做 forced | 两次调用同一库、digest、证据 |

D_val 实测：`system` self `+4.06pp ad_f1 / +8.04pp ati_macro_f1`（`P=0.933/0.967`），`top2` self `+2.39/+10.81pp`（`0.820/0.998`），`top4` self 也过谓词。`system` 的精度最好（FP 86→54），`top2` 的 ATI 最高。这是换 prompt 的消融，SFT 仍用旧形态。

`two_call` 由 `library/eval_variants.py --stage two-call` 串起来，stage 1 的选择写入 `two_call_selections_{split}.jsonl`，无效 id 回退到冻结路由并记录 `source`。`--stage summarize` 把 baseline/system/top2/top4 与 two_call 汇总成 `t2_ablation_{split}.{json,md}`。

**运行**：

```bash
# T1：D_probe 记录概率，D_val 应用冻结阈值
python -m library.eval_final --split probe --mode self --model <merged> --class-prob
python -m library.calibrate --probe results/lib/r0/preds_probe_self.jsonl \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl

# T2：四个单调用变体 + 两调用
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant system --class-prob
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant top2 --class-prob
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant top4 --class-prob
python -m library.eval_variants --stage two-call --split val --model <merged> --class-prob
python -m library.eval_variants --stage summarize --split val

# T1-B：证据层 stage-1
python -m library.stage1 --stage fit
python -m library.stage1 --stage apply \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl
```

pipeline 的开关：`SKIP_PROBE_EVAL`、`SKIP_CALIB`、`T1_STAGE1=1`、`PROMPT_ABLATION=1`、`TWO_CALL=1`。测试集只在 `FINAL_TEST=1` 的那一次评测上记录 `class_prob`，之后用同一个 `tau` 离线应用；`test_metrics.json` 仍是未校准值。

## 8.7 P3 RLVR（2 卡 `ms-swift 4.5.0 GRPO`）

`library/rlvr_reward.py`（`ms-swift` 外部 ORM 插件：`rlvr_ans` / `rlvr_fmt` / `rlvr_faith`）、`library/rlvr_data.py`（交叉拟合非守卫 `D_tr` `pass@4` 采样与高方差池构造）与 `scripts/lora/Qwen3.5-9B-swift-grpo.sh` 实现 P3 RLVR，配置见 `config/lib_2gpu.yaml: rl`。实测两轮 GRPO（`lam1` / `lam2_v2`）在 `D_val` 均未过 §1 显著性 Gate，已按纪律回滚保留 `p2_hybrid + guard`（详见 `docs/analysis/lib_p3_rlvr_grpo.md` 与 `docs/improvements.md` IMP-027）。

## 9. 产物

```
results/lib/r{r}/
├── run_meta.json          profile、git sha、最终 checkpoint 与库 hash、test_eval_calls、w
├── split_manifest.json    sample_id / date / type / split / rollout
├── split_check.md         20 条硬门
├── eg.jsonl               sig + digest 源
├── signal_report.{json,md} 两阶段信号效用，只含 D_tr（split_scope 记 manifest 与剔除数）
├── typed_rollouts.jsonl   步骤模态标注
├── typing_report.json
├── library_it{t}.json     库（含 hash）
├── library_it{t}_rendered.txt
├── coverage_{probe,val}.jsonl
├── coverage_{probe,val}_summary.json
├── metric_norm_stats.json 每个指标的 D_tr NORMAL 中位数 / p90 / 尺度下限
├── router.json            heads + guard + τ
├── router_fold{0,1}.json  crossfit 路由：在另一折上拟合，路由本折
├── rules.json / rules_audit.{json,md} / rules_disabled.json
├── r0_choice.json         冻结的 best-single
├── ablation.json          A–E 四元组
├── blind_rollouts.jsonl / rollouts.jsonl   S4 盲解与每轮 ADD 素材
├── sft_train.jsonl / sft_train_messages_text.jsonl / sft_stats.json
├── eval_data/aiops2022_lib_{split}_{mode}_{hash8}.jsonl
├── preds_{val,test}_{forced,self}.jsonl / metrics_{val,test}_{mode}.json
│                         每份 metrics 都带 seed_deltas（四元项的种子间差）
├── metrics_val_{mode}_seed<id>.json                       EVAL_SEEDS 的额外种子
├── preds_probe_self.jsonl / metrics_probe_self.json        T1 阈值选择
├── calibration.{json,md} / preds_*_calibrated.jsonl       T1-A 冻结阈值与校准结果
├── stage1_model.pkl / stage1_calibration.json / stage1_apply.json   T1-B 证据分类器
├── metrics_val_{self,forced}_{system,top2,top4}.json      T2 单调用变体
├── t2_ablation_val.{json,md} / two_call_val.json          T2 汇总与两调用
├── rounds/r{r}/candidates/{id}/{library.json,coverage_*.jsonl,router.json,
│                              sft_*, preds_val_*.jsonl, eval.json, decision.json}
├── rounds/state.json / evolve_log.jsonl / rules_audit_r{r}.{json,md}
├── report.md / gate_b.md / gate_b_verdict.json / test_metrics.json
└── checks/v*.md
```

**覆盖矩阵缓存键**覆盖全部输入与执行条件：`strategy_hash`、`sample_id`、`model_weight_hash`、`prompt_template_hash`、`system_prompt_hash`、`evidence_order`、`digest_version`、`digest_hash`、`library_version`、`decoding_config_hash`、`seed`、`dataset_split_hash`、`parser_version`、`block_order`、`select_mode`。任一项不同就不复用。`digest_hash` 是该样本渲染后 digest 文本的哈希：只写 `digest_version` 时，同一版本名下的渲染改动（例如 IMP-017 的水平门）会静默复用旧 prompt 的格子。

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
| `eval` 的 `forced` 同样是文本约束 | `evaluate_qwen_models.py` 没有 assistant 预填接口，`forced` 行把强制策略指令放在 `{forced_block}` 槽位（策略规则之后、输出格式与证据之前，见 IMP-019）。`self` 与 `forced` 的差因此包含「指令遵循」与「内化选择」两部分，报告用 `select_agreement.missing_select` 区分 | `metrics_val_*.json` 的 `select_agreement`、`helper/prompt.py:LIB_FORCED_PREFILL` |
| 旧口径产物与新口径混用 | 修复按测试先验加权前写出的 `metrics_*.json`、`r0_choice.json`、`gate_a_verdict.json` / `gate_a_cascade_verdict.json` 用的是不加权 AD，且覆盖表按得分逆推预测会把答对的 NORMAL 翻成误报。这些文件不会自愈 | 重跑 `library.router_fit` → `coverage_runner --stage ablation` → `library.gate_a` / `library.gate_cascade`；新旧数字不拼表。口径细节见 `docs/improvements.md` IMP-010 |
| `digest-lite-2`/`-3` 不采用 | 合并改动在 360 行上判不出显著（`ati_macro_f1` 概率 0.785），`-3` 还把 `ad_acc` 压掉 2.50pp | `docs/improvements.md` IMP-002 |
| `digest-lite-4` 成为默认 | 相对 v1 的 `Δad_f1 +8.03pp`（`P=0.997`）已过接受谓词；五组消融已按 B2 在 4 下重跑，Gate A 的 H2/H3 数字更新，旧 v1 产物保存在 `results/lib/r0/archive/ablation_digest-lite-1/` | `results/lib/r0/digest_selection.json`、`docs/analysis/lib_p0_lite_gate_a.md` §7.3 |
| 水平门改变 `sig(x)` 语义 | `node.M.cpu` 等家族的 `max_rel_dev_*` 现在是「通过 D_tr NORMAL 中位数门的最强相对变化」，不是全序列最大值。测到 D_tr 上 `node.M.cpu` 对 NETWORK 的单变量 AUC 由 0.612 降到 0.493，`node.M.latency` 对 NETWORK 由 0.716 升到 0.865；路由是重新拟合的，跨版本比较必须注明是否带尺度 | `docs/improvements.md` IMP-017、`signal_report.json` |
| 假设路由的概率是类概率 | 条目概率 = 它检验的那一层的类概率，`G` 的概率恒为 0，路由到 `G` 只经由 `tau_route` 的 abstain。旧目标 `p_m = P(ad_correct)` 仍在 `route_target: coverage_ad` 下可用 | `docs/improvements.md` IMP-015、`router_summary.json` |
| `G` 的 9 步折成 8 步 | 现有全局 meta-cot 是 9 步，超过 8 步上限。`G` 必须与历史基线可比，因此把相邻的核查步骤合并，而不是删内容 | `library_stats.json` |
| `validation_llm_path` 指向不存在的 122B | 122B 只用于阶段 ② 的证据一致性校验，该产物已有缓存；库版流水线不重跑数据准备 | `run_meta.json` 的 `model_paths` |
