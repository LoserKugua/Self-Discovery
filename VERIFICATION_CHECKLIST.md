# Self-Discovery 方法核验清单

用途：改代码、复现结果、评审方法之前逐条核验。每条给四样东西——**核验点**、**代码位置**、**期望值**、**怎么验**。期望值只写能从代码、配置或产物里查到的数；查不到就写「以产物为准」。

用法：按阶段顺序过；打勾表示已在当前 run dir 上确认过。命令都在仓库根执行。

---

## 0. 运行前提

- [ ] **命令在仓库根执行** — `helper/*_io.py` 等模块 import 时按 `config/...` 相对路径读配置 — cwd 不是仓库根直接报错 — `python scripts/checks/check_env.py`
- [ ] **大目录是软链** — `scripts/setup/autodl_setup.sh` 建 `LLMs` / `dataset` / `checkpoints` / `results` / `logs` — `ls -la` 看箭头，`readlink -f dataset`
- [ ] **profile 解析顺序** — `library/profile.py`：`--profile` > `LIB_PROFILE` > `CUDA_VISIBLE_DEVICES` 设备数 > `config/datagen_config.yaml: num_gpus` — `python -m library.profile --print`
- [ ] **profile 只改预算** — 算子集合、接受谓词、指标定义在所有 profile 下逐字相同 — 读 `config/lib_2gpu.yaml` 与 `library/profile.py`
- [ ] **P1 开关** — `LIB_P1_MODE=1` 把 `eg.digest_version` 设成 `digest-p1` 并打开 `sft_data.faithfulness_checks` — `library/profile.py`
- [ ] **去日期开关** — `LIB_STRIP_DATES=1` 或 `prompts.strip_dates` — `library/prompts.py: default_strip_dates()`；产物里 `YYYY-MM-DD` 计数应为 0
- [ ] **HGB 路由的线程** — 调用带混合 PoE 的 CPU/推理脚本时设 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` — 否则 sklearn 单行推理线程竞争
- [ ] **阶段幂等** — 产物已存在就跳过，`FORCE_*=1` 强制重跑；pipeline 头部注释列出全部开关 — `scripts/pipeline/aiops2022_library_pipeline.sh`
- [ ] **import 不读大数据、不占 GPU** — 重活在 `main()` 里 — 抽查新模块
- [ ] **基础自检** — `python -m compileall -q helper models evaluation scripts utils preprocessing`、`python scripts/checks/check_env.py`、`python scripts/checks/check_prepared.py --dataset aiops2022`

---

## 1. 证据层（`preprocessing/`、`helper/`）

- [ ] **两种指标行都要解析** — 分组行 `values={M00 a: <ts><ts/>; ...}`、单行 `values=<ts><ts/>`（前缀 `timestamp=`）— 只解析分组行会静默丢掉 container CPU / system.load / disk 行并让后续序列错位 — `helper/*_evidence.py`
- [ ] **`timeseries` 长度 == 序列数** — 占位符游标必须一一对应 — `knowledge/eg_lite.py`；V1 检查项
- [ ] **证据 ID 可引用** — digest 与目标里出现的每个 `M##` / `L##` / `T##` 都能在记录的证据块里查到，否则该行被丢弃 — `knowledge/eg_lite.py: _ids_in_line()`
- [ ] **self-time 引用渲染标签** — `node.T.self_time` 引用提示里的 `[T07]`，不是行内十六进制 `span_id` — `knowledge/signals.py`
- [ ] **标签与实体字段只在一处** — `config/io_dataset_definitions.json` 与 `helper/<ds>_io.py`，不散落到 `models/` 与 `library/`
- [ ] **新数据集四处** — `helper/<ds>_{io,evidence,sampling}.py`、`preprocessing/<ds>_extract_context_evidence.py`、两个 builder 的 `BUILD_SPECS`（两份独立副本）、`scripts/pipeline/` 与 `scripts/lora/` 各一个脚本

---

## 2. 划分与硬门（阶段 0）

- [ ] **四集合规模** — `library/split.py: EXPECTED_COUNTS_BY_DATASET` — aiops2022 1800 / 1440 / 360 / 480 / 972；aiops2021 2000 / 1600 / 400 / 480 / 1000；aiops2025 1875 / 1500 / 375 / 480 / 982；nezha 2000 / 1600 / 400 / 480 / 1000
- [ ] **分层计数** — `EXPECTED_BY_STRATUM_BY_DATASET` — aiops2022：train_pool 1000+4×200、train 800+4×160、val 200+4×40、test 857+29/29/29/28
- [ ] **`sample_id`** — `hash(window_start, traces)`；1800 行里有 1 个重复窗口，靠渲染后的 trace 块分开 — `library/split.py: sample_id_for()`
- [ ] **`w` 唯一来源** — 只由 `D_test` 实测算一次 `w_test = 857/115 = 7.452174`，写进 `split_manifest.json` 与 `run_meta.json` — `library/split.py`
- [ ] **`w_split`** — `w_test × n_pos_split / n_neg_split` — D_val 5.961739、D_probe(240) 5.995432、D_test 1.0 — `library/metrics.py: effective_normal_weight()`
- [ ] **crossfit 折** — `SplitEntry.crossfit_fold` ∈ {0, 1}，D_val / D_test 为 −1 — `library/split.py`
- [ ] **20 条硬门全过** — `scripts/checks/check_split_manifest.py`（docstring 分 4 组，实际记录 20 条）— 产物 `split_check.json` / `split_check.md`
  - 集合关系 5 条：`train_and_val_disjoint`、`pool_and_test_disjoint`、`val_and_test_disjoint`、`probe_subset_of_train`、`train_plus_val_equals_pool`
  - rollout 与标签 5 条：`every_entry_has_split`、`no_pod_failure`、`rollout_file_unique_per_sample`、`rollouts_resolve_to_a_split`、`one_date_per_sample`
  - 数量 10 条：`count_{train_pool,train,val,probe,test}` 5 条 + `strata_{train_pool,train,val,test}` 4 条
  - 权重 1 条：`normal_weight_single_source`（容差 1e-6）
- [ ] **`rollouts_resolve_to_a_split` 是死检查** — `_unmatched_rollouts()` 用同一批 entry 构造 `starts` 再过滤，恒为空；真正把关的是 `rollout_file_unique_per_sample` 与 `every_entry_has_split` — 改划分逻辑时注意
- [ ] **数据使用纪律由代码强制** — `knowledge.eg_lite.assert_no_val` / `assert_no_test` 在每个拟合入口调用；`library.coverage.load_coverage(allow_val=False)`；`library.enforce.TestEvalGuard` 累加 `test_eval_calls`，`MAX_TEST_EVAL_CALLS = 2`（终评 + 一次重跑），第三次报错
- [ ] **AST 静态禁止标量目标** — `J` / `J_val` / `delta_J` / `objective` — `scripts/checks/check_lib_smoke.py`；同时禁止 `library/` `knowledge/` `models/` 从 `scripts/analysis` 导入

---

## 3. 证据图 EG-lite、信号与 digest（阶段 1）

- [ ] **八个信号可逐个开关** — `eg.signals_enabled` — `node.M.cpu` / `mem` / `disk_io` / `latency`、`node.T.err_span`、`node.T.self_time`、`node.L.severity`、`edge.latency`
- [ ] **sig 15 维** — `knowledge/signals.py: sig_dimension_names()` — 4 资源族 × 2 + err_span 2 + self_time 1 + severity 2 + edge 2 = 15，顺序由启用信号决定
- [ ] **P1 再加 32 维** — `p1_features`（实体归因 + 拓扑）→ aiops2022 合计 47 维 — `knowledge/eg_lite.py: graph_vector_for_dimensions()`（docstring 写明 P0 15-d / P0+P1 47-d）
- [ ] **时间口径** — `eg.deviation_baseline: prev_all`：窗口那一分钟对之前各点的中位数与总体标准差
- [ ] **尺度统计只用 D_tr NORMAL** — `metric_norm_stats.json` 的 `med_val` / `p90_val` / `scale_floor` — `python -m knowledge.eg_lite --fit-norm-stats --manifest … --out …`
- [ ] **水平门** — `eg.level_gate: true`：资源族代表序列只在 `v_t0 ≥ med_val` 的序列里选；整族低于中位数时保留原始最佳值并标 `above_normal_median=0` — 跨版本比较必须注明是否带尺度
- [ ] **digest 版本与默认** — 代码内 `digest-lite-1 / 2a / 2b / 2d / 2 / 3 / 4 / 5` 与 `digest-p1`；配置默认 `digest-lite-4`；P1 运行用 `digest-p1` — `knowledge/eg_lite.py: render_digest()`
- [ ] **槽位顺序固定、互不竞争** — 四个资源族（`all_families` 时全列）→ 边时延 → self-time（仅当 ≥ 1.5 × 窗口 p95）→ 错误计数（含 0 值）→ lookahead — `_render_digest_v1()`
- [ ] **行数预算** — `eg.digest_max_lines = 6`，`all_families` 时至少 8
- [ ] **ID 不存在则丢行；同族 per-series 行按 ID 去重** — 错误计数行与 self-time 行不参与去重（否则健康窗口的「0 errors」行会被吞掉）
- [ ] **lookahead 行只算一次** — `build_eg()` 里算好写进 `eg.jsonl` 的 `lookahead_line`；重载后不再重算，训练与评测拿到同一行
- [ ] **digest-p1 两行** — `p1-entities`（覆盖 CPU / MEMORY / DISK / JVM / CODE_ERROR / PORT_MISCONFIG，只留有实体、ID 可引用且 `pos_fz ≥ 3.0` 或 `pos_rel ≥ 0.25` 的，最多 3 个）与 `p1-topology`（`root=` / `on_lat_path_leaf=` / `callee_of_gap(...)`）— `_render_digest_p1()`
- [ ] **P1 验证卡** — `library/knowledge_rules.py: render_execution_card()` — `p1-router` 后验行（top1 / top2 + 前 8 个概率）、每条触发的判别规则（`rule_id`、类型、精度、条件、实体、证据 ID）、无规则触发行、topology 行；零标签
- [ ] **digest 进覆盖缓存键** — `digest_version` 与 `digest_hash`（渲染后文本的哈希）都在键里；换版本或改渲染要重跑覆盖矩阵 — `library/prompts.py: prompt_cache_key()`
- [ ] **digest 隔离验收** — `python -m library.coverage_runner --stage digest-ab --variant <版本>`（只跑 group E、只改 digest 文本）；`python scripts/checks/check_digest_scale.py --run-dir … --split val --strict`
- [ ] **信号效用只含 D_tr** — `signal_report.{json,md}` 按 `split_manifest.json` 重打 split 并剔除 D_val 行 — `knowledge/signal_report.py`

---

## 4. 策略库（阶段 2）

- [ ] **schema 上限** — `library.max_strategies = 8`、`max_steps = 8`、`max_words_per_step = 8`、`prompt_token_budget = 1500` — `library/strategy.py`
- [ ] **`G` 的特殊待遇** — `Strategy.validate()` 里 `G` 免除 8 词上限与 applicability 非空；`Library.candidates()` 排除 `G`；MERGE / PRUNE 跳过 `G` 与 `S0`
- [ ] **条目字段** — `strategy_id` / `name` / `target_type` / `applicability` / `applicability_pred` / `steps[{index,text,modality}]` / `signature_d1` / `source_operator` / `parent_ids` / `group_key` / `group_success_rate` / `coverage` / `round_index` / `layer` / `mutation_rules`
- [ ] **`prompt_signature()` 不含 `target_type`** — 它改路由不改渲染 — `library/strategy.py`
- [ ] **`library_hash` 覆盖范围** — schema、`digest_version`、四个预算、每条 `prompt_signature()` — 评测集文件名带它的前 8 位
- [ ] **渲染格式** — `### Candidate Analysis Strategies` → `- <id> (<name>)` → `  applies when: <applicability>` → `  <n>. [<modality>] <text>` — `Strategy.render()` / `Library.render()`
- [ ] **截断顺序** — `render_budgeted()`：`G` 永不丢 → `exclusive_type_coverage > 0` 保护 → `loo_quad` 两个 F1 下降最小者 → `mean_auc` 打破平局；**不按整体平均 AUC 排序** — `_truncation_victim()`
- [ ] **三种 `--init-mode`** — `hypothesis`（默认，G + 5 条 4 步计划）、`p1_hypothesis`（G + 6 步 P1 计划；aiops2021 加 `H_JVM`，aiops2025 再加 `H_CODE` / `H_PORT`，nezha 用自己的四条）、`mined`（G + GVM 挖出的 `S*`）— `library/build_initial_library.py`
- [ ] **`G` 的来源** — `run_dir/optimized_pattern.json`（pipeline 阶段 2 从 1800 版 self_disc 产物拷入）；`fit_global_steps()` 超 8 步时合并相邻步而不是截断 — 现役 9 → 8
- [ ] **计划形态** — 每条最后一步是显式判定步；`applicability` 写成可判定的 EG 信号
- [ ] **mined 的素材门槛** — `library.mining_min_correct = 30`；每组素材上限 `max_per_group = 40`（`_evenly_spaced` 均匀抽样）；只留 `score ≥ 1.0` 的轨迹，跳过 `source` 以 `without_gt` 开头的行
- [ ] **mined 条目没有 `target_type`** — 假设路由下拿不到层概率，只能配 `route_target: coverage_ad` — `library/router.py: hypothesis_target_for()`
- [ ] **S0 与 ADD 三件成套** — `library.explore.s0_entry`（常驻条目）、`--stage explore`（缺口样本自拟计划）、`--stage add`（GVM 挖一条，`source_operator=add`、`parent_ids=[S0]`）；探索与挖掘必须分两个进程
- [ ] **缺口定义** — `composite_score < 0.5` 的样本按 `sig` 做固定 `k=8`、`random_state=42` 的 KMeans；保留 `coverage_share < evolve.gap_share_max (0.10)` 且 `oracle_success_rate < evolve.gap_oracle_max (0.40)` 的簇；成功计划数 ≥ `gap_min_success_trajectories (5)` 且去重后 ≥ 2 个样本；按簇的主导类型聚合；达不到记 `no_candidate`
- [ ] **`USE_EXPLORE_IT1=1` 的两次测量** — 先在 `library_it0` 上测 probe 矩阵定缺口，产出 `library_it1` 后再测一次；旧格子按缓存键复用

---

## 5. 覆盖矩阵（阶段 3a）

- [ ] **`CoverageRecord` 字段** — `sample_id` / `strategy_id` / `split` / `pred_is_anomaly` / `pred_type` / `ad_correct` / `ati_correct` / `composite_score` / `seed` / `executor_id` / `block_order` / `select_mode` / `cache_key` / `prefill_respected` / `parse_ok` — `library/coverage.py`
- [ ] **`S[m,x]` 只是 `composite_score` 视图** — 预测必须从 `pred_is_anomaly` / `pred_type` 读；按得分逆推会把答对的 NORMAL 翻成误报
- [ ] **确定性采样** — `coverage.samples_per_cell = 1`、`coverage.temperature = 0.0`；格子噪声交给配对分层 bootstrap
- [ ] **缓存键 15 个字段** — `strategy_hash`、`sample_id`、`model_weight_hash`、`prompt_template_hash`、`system_prompt_hash`、`evidence_order`、`digest_version`、`digest_hash`、`library_version`、`decoding_config_hash`、`seed`、`dataset_split_hash`、`parser_version`、`block_order`、`select_mode` — `library/prompts.py: prompt_cache_key()`
- [ ] **两种形态不能混用** — `cover`（证据在前、库在后、预填）用于矩阵；`eval` 用于消融与评测；A 与 C 组不查 `S` 矩阵，全部实跑
- [ ] **零模型** — `permute_strategy_steps()` 保留每个 `(text, modality)` 对、只换顺序 — `python -m library.coverage_runner --stage null-cover --split val --run-dir …`
- [ ] **`prefill_miss_rate` 如实记录** — 预填退化为指令约束，报告里要有这个数 — `coverage_*_summary.json`

---

## 6. 路由与守卫（阶段 3b）

- [ ] **目标是层不是条目** — N+1 类 softmax；条目概率 = 它 `target_type` 那一层的类概率；`G` 概率恒为 `1 − max P` — `library/router.py: HypothesisRouterModel`
- [ ] **两级概率** — 同层多条子策略时第二级用 `MultiLabelModel` 或 `applicability_pred`（含虚拟变量 `p_class`）排序，按 `[0.5, 1] × P(t|x)` 缩放，保持类优势
- [ ] **OOF AUC 口径** — `fit_hypothesis_oof()`：分层 5 折（或时间块），每折由没看过它的模型预测；每条目 AUC = 其 target 层概率的 one-vs-rest 秩 AUC（`_rank_auc`）
- [ ] **准入门与退化** — `route.min_oof_auc = 0.65`；达标不足 2 条 → `degraded_to_r0 = true`，abstain 关闭 — `gate_hypothesis_entries()`
- [ ] **特征变换按折拟合** — `signed_log1p` → 训练折 `[p01, p99]` winsorize → 标准化；分位数随模型序列化 — `_fit_feature_scaler()` / `_apply_feature_scaler()`
- [ ] **三分支互斥** — guard（不选策略、不计入 abstain）→ `p* < τ_route` 走 abstain（primary = `G`）→ routed（primary = argmax）
- [ ] **fallback 的定义** — 概率次高且 `target_type` **不同**的条目；只记录不切换 — `Router.route()`
- [ ] **`τ_route` 扫法** — 只在 D_probe OOF 上：先保留两个 acc 都不低于 `τ=0` 参照点 0.005 的 τ（`ad_acc` 按 `w_split` 加权），再取 `ati_macro_f1` 最大者，平局取更大的 τ；合格集为空记 `tau_route = none`；逐 τ 记录加权与不加权两份四元组
- [ ] **单变量守卫** — 阈值只取两个不同取值之间的边界；触发率 ≥ `guard_min_trigger_rate (0.01)` 且 `P(NORMAL|触发) ≥ guard_min_normal_precision (0.95)`；多个合格时选触发率**最小**的 — `fit_normal_guard()`
- [ ] **多维守卫** — `primary` 落在 NORMAL 层 且 `p_NORM ≥ thr` 且无 P1 判别规则触发（规则状态缺失时 fail closed）；阈值网格 `0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.85`；严格在 D_tr OOF 上评估；过门者里选触发率**最大**的；报 `deploy_normal_precision` — `fit_multivariate_normal_guard()`
- [ ] **守卫不选条目、不影响 `[Select]` 的样本外性质**
- [ ] **crossfit** — `router_fit --crossfit` 写 `router_fold{0,1}.json`；fold 0 由 fold 1 的模型路由，反之亦然
- [ ] **部署先验校准** — class 0 logit 加 `α·ln(w_test / r_train)`，`r_train` 严格折内；`route.prior_alpha_grid = [0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]`；要求 `ati_macro_f1` 下降 ≤ `prior_max_ati_drop_abs (0.02)` — `scan_prior_alpha()`
- [ ] **混合 PoE** — 3 种子浅层 `HistGradientBoostingClassifier(d=3, l2=5, leaf=20)` 与线性 softmax 在 log-prob 空间融合；`route.hypothesis_hgb_weight` 默认 0.0，现役用 `--hgb-weight 0.65`
- [ ] **时间块 OOF** — `--temporal-normal-folds`：`D_tr` NORMAL 按时间连续分块，避免相邻分钟泄漏
- [ ] **去无锚定 trace 时延维** — `UNANCHORED_TRACE_DUR_DIMS` = `max_self_time_ratio`、`p1_topo_edge_dur_ms`、`p1_topo_root_dur_ms`、`p1_topo_leaf_self_ms`（47 → 43）— `library/router_fit.py`
- [ ] **applicability 蒸馏** — 浅树 `distill_max_depth = 3`、`min_samples_leaf = max(12, 5%·n)`、只留覆盖率 ≥ 5% 的叶子；假设路由下树的标签是「该窗口 GT 层 == 条目 `target_type`」；结果写回 `applicability_pred` 并进 `rules.json`
- [ ] **诊断量** — `router_summary.json` 里有 `oof_auc`、`class_auc`、OOF accuracy、`top1_agreement`、`ece`、`degraded_to_r0`、`tau_scan`、`tau_route`、`guard`、`guard_fit_scope`、`r0_choice`、`prior_calibration`
- [ ] **`[Select]` 理由** — `render_select_reason()` 从窗口信号生成；常量串 `chosen by the frozen route` 会被 `resolve_select_reason()` 重写

---

## 7. 五组消融与 Gate A（阶段 3.2 / 3.5 / Gate A）

- [ ] **五组只差两个受控块** — `digest_block` 与 `library_block`；`assert_controlled()` 剥掉两块后要求五组逐字节相同；`check_lib_smoke.py` 每次跑这条断言 — `library/prompts.py`
- [ ] **E 组拿显式空库块** — `LIB_EMPTY_LIBRARY`，不是空字符串
- [ ] **差值含义** — 库净贡献看 `C − A` 与 `D − E`；digest 净贡献看 `B − A` 与 `E − A`；`D − A` 不能报成库的效果
- [ ] **判据阈值预注册** — `config/lib_2gpu.yaml: gates` — H1 `+0.05 / +0.05`、H2 `+0.02 / +0.02` 且两个 acc 下降 ≤ `max_other_drop_abs (0.005)`、H3 `+0.02 / +0.02`、`min_prob_gain = 0.8`；跑完不改
- [ ] **`H1_vs_null`** — 库的 oracle vs 步骤重排零模型；`--require-null-control` 让缺对照直接阻断
- [ ] **Gate A-cascade 是独立判决** — E→D（E 判 NORMAL 才调 D），`gates_cascade` 单独预注册，不覆盖 `gate_a_verdict.json`；`CASCADE_GATE=1` 才在原 Gate A 失败后运行
- [ ] **r2 实测** — Group D (system) 下 4/4：H1 `+44.92 / +43.76pp`、H1_vs_null `+8.62 / +7.47pp`、H2 `+44.58 / +58.71pp`、H3 `+36.06 / +13.22pp`

---

## 8. S4 训练目标（阶段 4）

- [ ] **样本范围** — 默认 `D_tr \ D_probe`（960）；`--crossfit` 下全部 D_tr（1440）；`--include-probe` 额外纳入 probe — `RunContext.entries()`
- [ ] **`[Select]` 来源** — 冻结 `router.json`，或 crossfit 下按 `manifest.crossfit_fold_of(sample_id)` 取 `router_fold{0,1}.json`；从不读标签
- [ ] **候选顺序** — `rank_strategies(route, top_k)`：primary 永远第一，再按概率补到 `sft_data.top_k_blind = 2`；guard 分支只发一条无策略 prompt
- [ ] **生成设置** — forced 预填（`LIB_FORCED_PREFILL`）、`coverage.temperature = 0.0`、`sft_data.blind_max_tokens = 2048`
- [ ] **每条 attempt 的四步** — `parse_target()` → `score_attempt()`（`score_cell`）→ 强制策略一致性（选了别的 primary 记错、没写就补上）→ `coerce_step_schema()` → `validate_target()`
- [ ] **`targets` 阶段重解析重校验** — `refresh_attempt()` 用当前解析器与校验器重跑已保存的 `blind_rollouts.jsonl`；修解析不需要重跑盲解
- [ ] **A 类校验 10 项** — `<class>` 唯一 A/B、`<type>` 存在、label mismatch、type mismatch、Explanation 非空、引用证据 ID 都在 prompt 里、`select_primary` 等于被实例化的策略、步骤序号 = schema `1..N`、步骤行策略 id 一致、每步模态与引用前缀相符；guard 目标不得选策略、不得实例化步骤
- [ ] **`coerce_step_schema()` 只放行两种形状** — 多写一条末尾总结步（`N+1`）截掉；少写最后一条 `Conclude …` 步时按 `<class>/<type>` 补一条；其它差异仍是错误
- [ ] **判决顺序** — 反翻盘守卫（`--h-norm-guard-p`）→ primary `valid` 且 `ad_correct` 记 `blind_success` → 答对但格式不过走无 GT 的 repair（修好仍算 `blind_success`）→ primary 不成而别的条目解对记 `fallback_success` → guard 分支且 GT 异常丢弃 → 其余走 `gt_rationalization`
- [ ] **`fallback_policy`** — `gt_rationalize`（默认，保留路由的 `[Select]`、目标改由 GT 条件生成）或 `reject`（丢弃）；`use_topk` 被显式禁止（会写非路由条目进 `[Select]`，需要 V4 放宽 `select_in_router_topk`）
- [ ] **GT 合理化** — prompt 带 `### Reference label` 块；策略按分支（guard 无策略，否则 `route.primary or "G"`）；`gt_max_tokens = 4096`；校验失败最多修 `gt_repair_max = 2` 次；`REPAIR_PROMPT` 要求整篇重写
- [ ] **缓存重校验** — `gt_rollouts.jsonl` 命中时用当前校验器与当前库重新解析校验；路由 primary 变了视为 cache miss 重新生成；恢复结果写回缓存
- [ ] **训练输入永远重渲染** — `_build_sft_input()` → `render_target_prompt(select_mode=input_mode)`；默认 `self`；guard 窗口也给全库块（评测就是这么渲染的）
- [ ] **写行时的四条** — `select_reason` 由 `resolve_select_reason()` 生成；P1 开启且缺 `[Verify]` 时用 `build_p1_verify_line(graph, rules, router_probs)` 零 GT 补一行；`normalize_think_steps()` 对 blind 与 GT 两条来源做同一套 `<think>` 规范化；`output` 由 `assistant_message()` 拼出
- [ ] **两条产量线** — `target_ratio = |rows| / eligible ≥ min_target_ratio_abs (0.6)`；`gt_fallback_rate = gt_attempted / eligible ≤ max_gt_fallback_rate_abs (0.6)`；分母是 S4 eligible 不是 `|D_tr|`；不满足返回 2 并打印「不要开始 S5」，`--allow-below-floor` 可强过
- [ ] **`sft_stats.json` 必备字段** — `blind_pass_rate_at_1`、`topk_pass_rate`、`primary_blind_success_rate`、`fallback_success_rate`、`gt_fallback_rate`（含 `pure_gt_fallback_rate` / `fallback_rationalized_rate`）、`validation_rejection_rate`、`per_type_target_coverage`、`branch_counts`、`select_distribution`（probe vs train 分支占比差 > 10pp 标警）、`label_x_source`、`source_imbalance_gap`、`blind_class_a_type_none`、`faithfulness_violations`、`production_lines`
- [ ] **V4 正常路径 20 项** — `python scripts/checks/lib_validation.py --stage v4 --run-dir …` — 目标与输入 8 项（`sft_targets_present`、`one_target_per_sample`、`input_nonempty`、`input_has_evidence`、`input_single_evidence_block`、`input_no_unfilled_placeholders`、`input_no_gt_leak`、`input_form_matches_deploy` 必须 `self` 且 0 条 forced）、`messages_text_aligned`、选择与证据 4 项（`select_matches_frozen_route` 只比 primary、`target_evidence_ids_exist`、`select_reason_nonconstant`、`select_reason_ids_valid`）、统计 7 项（`label_x_source_reported`、`source_imbalance_reported`、`source_breakdown_reported`、`branch_breakdown_reported`、`both_production_lines_recorded`、`target_ratio_d_tr_ok` crossfit 下 ≥ 0.90、`blind_class_a_type_none_low` ≤ 0.02）；`router_artifact_present` 与 `sft_stats_present` 只在对应文件缺失时出现
- [ ] **产物** — `sft_train.jsonl`、`sft_train_messages.jsonl`、`sft_train_messages_text.jsonl`（`<ts><ts/>` 回填）、`sft_decisions.jsonl`、`sft_stats.json`；缓存 `blind_rollouts.jsonl` / `blind_repairs.jsonl` / `gt_rollouts.jsonl`
- [ ] **`--offline-cache`** — 只用缓存重建，不加载模型；缓存缺行时报错并给重跑命令，不静默起 GPU

---

## 9. S5 训练与同预算对照（阶段 5 / 5b）

- [ ] **训练入口** — `MODE=lib bash scripts/lora/Qwen3.5-9B-swift-<ds>.sh`，优先读数据目录，缺失时读 `LIB_RUN_DIR` 的 `sft_train*.jsonl`
- [ ] **预算** — `per_device_bs 1 × grad_accum 8 × 2 卡 = global batch 16`、`epochs 3`、`max_length 32768`；LoRA rank 8 / alpha 16，`target_modules q,k,v,o,down,gate,up`，lr 1e-4
- [ ] **每轮从基座重训** — STaR，不在上一轮 checkpoint 上继续
- [ ] **`baseline_1440`** — 从 1800 条 self_disc 数据按 `sample_id = window_start|sha1(traces)[:10]` 过滤出 D_tr 1440；数量不符直接退出
- [ ] **`baseline_1440 + digest`** — 同一批目标、同一预算，只在 `### Step-by-Step Analysis Instructions:` 前插入 digest；注入后断言 `sample_id` 不变、`<ts><ts/>` 计数不变、`### Input Evidence` 之后的文本逐字节不变
- [ ] **三方对照** — `report.md` 的 `Three-way control (D_val, weighted)`；`beats_baseline_with_digest` 要求两个 F1 的 delta 都为正且 `P(Δ>0) ≥ min_prob_gain`

---

## 10. 评测口径、Gate B 与测试集纪律（阶段 5.5 / 6 / 8 / 9）

- [ ] **四元组唯一实现** — `library/metrics.py: compute()`；0–1 存储、报告展示为 pp
- [ ] **加权只乘 FP 与 TN** — `total = (tp + fn) + (fp + tn)`；precision / ad_f1 / ad_acc 变，recall 不变，`ati_*` 不变
- [ ] **不加权分支逐位一致** — 与 `utils/metrics.compute_binary_classification_metrics` 断言一致；只作对照，不进判决
- [ ] **`evaluate()` 的拆分** — per-type F1、per-date、precision（主口径）、`normal_fpr`、illegal_types、class_a_type_none；**没有 per-branch 拆分**（要按分支看指标需自己分组）
- [ ] **非法类型与矛盾标签** — `illegal_types`（count / rate / on_anomaly_count / by_label）仍按真实类的 FN 计入 ATI；`<class>A + <type>None` 记 `class_a_type_none`
- [ ] **解码** — `eval.temperature 0.0`、`top_p 1.0`、`seed 20261207`；`EVAL_SEEDS` 写 `metrics_<split>_<mode>_seed<id>.json` 并给每份 metrics 加 `seed_deltas`；测试集不多种子（`run_split` 直接退出）
- [ ] **`select_agreement`** — 只比 primary、只算非 guard 行；`missing_select` 单独计；forced 续写预填的行没有 `[Select]`，只在 self 行上测
- [ ] **评测集文件名带库哈希** — `..._lib_{split}_{mode}_{hash8}.jsonl`
- [ ] **守卫离线叠加** — `--apply-guard-from`：命中行确定性短路成 NORMAL，非命中行保留冻结预测；`guard_stats` 有 `guard_triggered` / `llm_calls_saved_rate` / `overridden_to_normal` / `saved_fp` / `lost_tp` 及按类型拆分；测试集仍要 `FINAL_TEST=1`
- [ ] **测试集纪律** — `FINAL_TEST=1` 才放行；`test_eval_calls` 累加进 `run_meta.json`，超限报错；失败的 SIGKILL 尝试不计入
- [ ] **`--allow-no-gate`** — 供没有本地消融的跨数据集直测，仍强制 `FINAL_TEST=1` 与 `TestEvalGuard`
- [ ] **Gate B 五条** — 产量线 → 至少一轮被接受且最终轮 D_val self 过四元组谓词 → 测试集一次且对应最终 checkpoint → 对 `baseline_1440` 非劣（`Δad_f1 ≥ −0.02`、`Δati_macro_f1 ≥ −0.02`、95% CI 下界 ≥ −0.05、`precision ≥ 0.60`）→ 冻结对照组（A–E、R0、R_argmax、R_full、R_oracle）一次补齐 + 规则审计有结论 + 边界声明
- [ ] **T1 / T2 的口径** — 结论来自旧 checkpoint 与 T=1.0 单采样；换 checkpoint 或解码后需重测

---

## 11. 外循环与 P2 算子（阶段 7）

- [ ] **四阶段编排** — `library.evolve` 的 `audit / propose / evaluate / select`；`--eval-command` 可替换 `evaluate`；每个候选在自己的目录里跑 coverage → router → diagnostics → S4 → S5 → D_val；`eval.json` 的 `basis` 不是 `real` 一律拒绝；拒绝即回滚库与 checkpoint
- [ ] **ADD** — 素材来自库模式 rollouts（缺口样本上自拟并解对），不来自「已被现有条目做对的样本」；无合格缺口记 `no_candidate`
- [ ] **MERGE** — 只用 D_probe 的 `ad_correct=True` 集合算 Jaccard（`evolve.merge_jaccard = 0.8`），且第一步模态相同；`G` 与 `S0` 不参与
- [ ] **PRUNE** — `exclusive_type_coverage > 0` 保护 → leave-one-out 两个 F1 下降都要小于容差才进候选 → 其余由接受谓词定；AUC、支配、路由样本数只作诊断
- [ ] **P2 四算子** — `SPLIT@d+1` / `MUTATE` / `RESCOPE` / `CARD`；只读 D_tr OOF 与 `knowledge_rules.json`；先过 P1 静态知识剪枝与两级路由准入；按 `p2.max_candidates_per_round = 2` 截断
- [ ] **层控制 D4** — `stop_abs 0.05`、`deepen_min_gain_abs 0.01`、`layer_max_other_drop_abs 0.005`、`d_max 3`；写进 `decision.json` 与 `rounds/state.json`
- [ ] **接受规则** — `min_f1_gain_abs 0.005`、`max_other_drop_abs 0.005`、两个 F1 的 `P(Δ>0) ≥ 1 − (1 − 0.8)/n_cand`（`corrected_min_prob_gain`）；合格候选做四维 Pareto；互不支配时按 `ati_macro_f1 → ad_f1 → OOF AUC → 改动小 → 拒绝`
- [ ] **成本** — `evaluate` 对每个候选跑完整 S4/S5，成本按 `n_cand` 倍增；`evolve.max_candidates_per_round` 设 1 时门槛就是 `min_prob_gain`
- [ ] **零重训路径** — `p2_live`（alpha=0.60 + 多维守卫 thr=0.95）→ `p2_hybrid`（65% HGB + 时间块 OOF，alpha=0.40、thr=0.85）→ `p2_hybrid_clean`（43 维，alpha=0.25）：都只换 `router.json`

---

## 12. P1 知识层

- [ ] **实体解析优先级** — `pod_name > service_name > node_name`；`canonical_entity()` 归一（去 `.ts:端口`、去 `-grpc/-http`、`.source./.destination.` 取前缀、`node-` 保留）
- [ ] **正向上升口径** — `_signed_positive_rise()`：窗口分钟与后两分钟，相对窗口之前各点的中位数；`pos_rel = delta/|med|`、`pos_fz = delta / max(stdev, scale_floor)`；峰值低于 D_tr NORMAL 中位数一半时 `fz` 与 `rel` 都 × 0.25
- [ ] **32 维聚合** — 每族最强、关键路径上、同实体纯度、族间 `log1p` 差、拓扑 5 维、网络 6 维等；`p1_entities` 记每类型的实体、证据 ID、指标、`pos_fz`、`pos_rel`、`med`、`val`、`on_lat_path`
- [ ] **规则门槛** — `necessary` 覆盖 ≥ `p1.necessary_coverage_min_abs (0.95)`；`discriminative` 精度 ≥ `0.80` 且支持 ≥ `p1.support_min (10)`；每类最多 `max_discriminative_per_type = 2`；阈值网格 `threshold_grid = 9`；`type_share_min_abs = 0.10`
- [ ] **三段命令** — `python -m library.knowledge_rules --stage fit | audit | check-library --run-dir … --profile 2gpu`（纯 CPU）
- [ ] **B 类忠实性** — `check_faithfulness()` 检查引用 ID、`necessary` 覆盖、跨类矛盾与 `[Verify]` 块；违规数写进 `sft_stats.json: faithfulness_violations`
- [ ] **静态编辑检查** — 类型占比 ≥ 10% 的每个类型，编辑的 `applicability` 至少覆盖一条 `necessary(t)` 家族 — `knowledge_rules_check.json`
- [ ] **aiops2022 实测** — 30 条规则（22 necessary + 8 discriminative），D_val 审计 30/30；47 维 OOF AUC 0.944–0.989；B 类违规 0/1366

---

## 13. P3 RLVR

- [ ] **框架与配置** — `ms-swift 4.5.0` GRPO；`rl.group_size = 4`、`beta 0.02`、`learning_rate 1e-5`、LoRA rank 8 / alpha 16、`max_completion_length 2048`、`max_steps 200`、`save_steps 50`、`use_vllm = false`
- [ ] **奖励三插件** — `rlvr_ans`（答对 1.0；不可解析或非法类型 −0.5；NORMAL 误报 `−lambda_fp`；漏检 `RLVR_FN_PENALTY` 默认 0.0；类型错 `RLVR_WRONG_ATI_REWARD` 默认 0.2）、`rlvr_fmt`、`rlvr_faith`；权重 `1.0 / r_fmt_weight 0.1 / r_faith_weight 0.2`
- [ ] **采样池** — `library.rlvr_data --stage dry-run | sample | build`；只取交叉拟合非守卫 D_tr 且 `r_ans` 有方差的样本；`pass_k_samples 4`、`pass_k_temperature 1.0`、`anchor_ratio 0.2`
- [ ] **判决** — 6 个 checkpoint 均未过 `P ≥ 0.933`；诊断 D_test 与 `p2_hybrid + guard` 精确持平；按纪律回滚，现役不含 RL 权重

---

## 14. 跨数据集参数化

- [ ] **`--dataset` 出现在** — `library/split.py`、`knowledge/eg_lite.py`、`knowledge/signal_report.py`、`library/build_initial_library.py`、`library/eval_final.py`；其余模块从 `split_manifest.json` 的 `dataset` 字段与证据里的类型集合推断
- [ ] **类型集合两处** — `library/split.py: DATASET_ANOMALY_TYPES` 与 `library/metrics.py: DATASET_ANOMALY_TYPES`（非法类型判定与 ATI 类别集合）
- [ ] **prompt 侧** — `library/prompts.py: ALLOWED_ANOMALY_TYPES_BY_DATASET` 与 `assemble_guidance()` 的类型规格
- [ ] **初始库计划** — `P1_HYPOTHESIS_PLANS_{AIOPS2021,AIOPS2025,NEZHA}` 与 `--dataset` 分支
- [ ] **去日期** — `LIB_STRIP_DATES=1` 全程；产物里 `YYYY-MM-DD = 0`
- [ ] **跨数据集现役数字** — aiops2022 D_test `76.42 / 94.03 / 73.91 / 80.28pp`（省 75.4%，`lost_tp=0`）；aiops2021 `90.78 / 97.40 / 70.63 / 73.83pp`（省 83.0%）；aiops2025 `89.18 / 97.45 / 76.00 / 80.10pp`（省 84.4%）；nezha `88.64 / 97.00 / 81.82 / 88.13pp`（省 79.5%）— 以 `results/lib/*/metrics_*_self_guarded.json` 为准

---

## 15. 报告、边界与归档

- [ ] **报告必须写边界** — P0 只验证「库 + 路由 + 数据闭环能否提升预测指标」；不验证推理忠实性、深度 / 层、知识约束的价值、推理时 Switch、S0 自拟计划、contam 两版
- [ ] **已知偏离逐条在册** — `docs/library.md` §11：T=0 每格 1 次、预填退化为指令约束、forced 同样是文本约束、假设路由的概率是类概率、`G` 的 9 步折成 8 步、水平门改变 `sig` 语义、`validation_llm_path` 指向不存在的 122B
- [ ] **数字可追溯** — 每个结论给产物路径与生成命令；不贴大段日志、JSON 或模型输出
- [ ] **口径不混用** — 同一张表里不出现加权与不加权混排；`w_split` 只有一种取值；新旧数字不拼表

---

## 16. 工程约定

- [ ] **注释、docstring、标识符用英文**；面向人的文档与结论用中文
- [ ] **不新增依赖**；必须新增时写进 `requirements.txt` 并注明是否需要源码编译
- [ ] **路径、模型、超参从 `config/*.yaml`、CLI 或环境变量读**，不写死在函数里
- [ ] **CLI 用 `argparse`**；`--dataset` 取值来自 `BUILD_SPECS`；出错返回非零并打印可直接执行的修复命令
- [ ] **聚合统计打到 stdout，逐样本明细写入文件**，失败样本落盘
- [ ] **改代码同步改文档** — 阶段或参数变 → `docs/run.md`；数据路径或格式变 → `docs/data.md`；方法、默认常量、公式变 → `docs/method.md`；排错与收尾 → `docs/operations.md`；方法改进 → `docs/improvements.md` 的 `IMP-xxx` 条目
- [ ] **新脚本进对应子目录**；`scripts/` 根下的同名文件是已被忽略的旧副本
