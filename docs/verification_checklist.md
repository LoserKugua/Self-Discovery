# Self-Discovery 技术细节核验清单

用途：改代码、复现结果、评审方法之前逐条核验。**每条都是可判定的技术事实**——给代码位置、期望值、验证方式（命令或产物）。查不到确定值的写「以产物为准」，不写推测。

用法：按组件顺序过；打勾表示已在当前 run dir 上确认。命令都在仓库根执行。

---

## 0. 运行前提

- [ ] **命令必须在仓库根执行** — `helper/*_io.py` 等模块 import 时按 `config/...` 相对路径读配置，cwd 不是仓库根直接报错 — `python scripts/checks/check_env.py`
- [ ] **四个大目录是软链** — `scripts/setup/autodl_setup.sh`：`LLMs` / `dataset` / `checkpoints` / `results`（`logs` 反向链到数据盘）— `readlink -f dataset`
- [ ] **profile 解析顺序** — `library/profile.py`：`--profile` > `LIB_PROFILE` > `CUDA_VISIBLE_DEVICES` 设备数 > `config/datagen_config.yaml: num_gpus` — `python -m library.profile --print`
- [ ] **`LIB_P1_MODE=1` 的两个副作用** — `eg.digest_version = digest-p1`、`sft_data.faithfulness_checks = true` — `library/profile.py`
- [ ] **`LIB_STRIP_DATES=1`** — `library/prompts.py: default_strip_dates()`；产物里 `YYYY-MM-DD` 计数应为 0
- [ ] **HGB 路由的线程** — 带混合 PoE 的 CPU/推理脚本要设 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`
- [ ] **阶段幂等** — 产物已存在就跳过，`FORCE_*=1` 强制重跑；pipeline 头部注释列出全部开关 — `scripts/pipeline/aiops2022_library_pipeline.sh`
- [ ] **路径、模型、超参从 `config/*.yaml`、CLI 或环境变量读**，不写死在函数里
- [ ] **import 不读大数据、不占 GPU**；重活在 `main()` 里
- [ ] **CLI 用 `argparse`**，出错返回非零并打印可直接执行的修复命令
- [ ] **聚合统计打到 stdout，逐样本明细写入文件，失败样本落盘**

---

## 1. 证据层（`preprocessing/`、`helper/`）

- [ ] **两种指标行都要解析** — 分组行 `values={M00 a: <ts><ts/>; ...}`、单行 `values=<ts><ts/>`（前缀 `timestamp=`）— 只解析分组行会静默丢掉 container CPU / system.load / disk 行并让后续序列错位 — `helper/*_evidence.py`
- [ ] **`timeseries` 长度 == 序列数** — 占位符游标一一对应 — V1 检查项
- [ ] **证据 ID 可引用** — digest 与目标里出现的每个 `M##` / `L##` / `T##` 都能在证据块里查到，否则该行丢弃 — `knowledge/eg_lite.py: _ids_in_line()`
- [ ] **self-time 引用渲染标签** — 引用提示里的 `[T07]`，不是行内十六进制 `span_id`
- [ ] **标签与实体字段只在一处** — `config/io_dataset_definitions.json` 与 `helper/<ds>_io.py`
- [ ] **`BUILD_SPECS` 五个 key、两个副本** — `aiops2021` / `aiops202203` / `aiops2022` / `aiops2025` / `nezha` — `models/build_ad_llm_dataset.py` 与 `models/build_ad_llm_self_discovery_dataset.py`
- [ ] **采样 variant** — `pos1_neg6`：`TRAIN_SIZE = 2000`、`TEST_SIZE = 1000`、`SAMPLE_TEST_POSITIVE_WEIGHT = 1`、`SAMPLE_TEST_NEGATIVE_WEIGHT = 6`

---

## 2. 划分与硬门（阶段 0）

- [ ] **四集合规模** — `library/split.py: EXPECTED_COUNTS_BY_DATASET` — aiops2022 1800 / 1440 / 360 / 480 / 972；aiops2021 2000 / 1600 / 400 / 480 / 1000；aiops2025 1875 / 1500 / 375 / 480 / 982；nezha 2000 / 1600 / 400 / 480 / 1000
- [ ] **分层计数** — `EXPECTED_BY_STRATUM_BY_DATASET` — aiops2022：train_pool 1000 + 4×200、train 800 + 4×160、val 200 + 4×40、test 857 + 29/29/29/28
- [ ] **`sample_id = hash(window_start, traces)`** — 1800 行里有 1 个重复窗口，靠渲染后的 trace 块分开 — `library/split.py: sample_id_for()`
- [ ] **`w` 唯一来源** — 只由 `D_test` 实测算一次 `w_test = 857/115 = 7.452174`，写进 `split_manifest.json` 与 `run_meta.json`
- [ ] **`w_split = w_test × n_pos_split / n_neg_split`** — D_val 5.961739、D_probe(240) 5.995432、D_test 1.0 — `library/metrics.py: effective_normal_weight()`
- [ ] **`crossfit_fold`** — `SplitEntry.crossfit_fold` ∈ {0, 1}，D_val / D_test 为 −1
- [ ] **20 条硬门全过** — `scripts/checks/check_split_manifest.py`，产物 `split_check.json` / `split_check.md`
  - 集合关系 5 条：`train_and_val_disjoint`、`pool_and_test_disjoint`、`val_and_test_disjoint`、`probe_subset_of_train`、`train_plus_val_equals_pool`
  - rollout 与标签 5 条：`every_entry_has_split`、`no_pod_failure`、`rollout_file_unique_per_sample`、`rollouts_resolve_to_a_split`、`one_date_per_sample`
  - 数量 10 条：`count_{train_pool,train,val,probe,test}` 5 条 + `strata_{train_pool,train,val,test}` 4 条
  - 权重 1 条：`normal_weight_single_source`（容差 1e-6）
- [ ] **`rollouts_resolve_to_a_split` 是死检查** — `_unmatched_rollouts()` 用同一批 entry 构造 `starts` 再过滤，恒为空；把关的是 `rollout_file_unique_per_sample` 与 `every_entry_has_split`
- [ ] **纪律由代码强制** — `knowledge.eg_lite.assert_no_val` / `assert_no_test`；`library.coverage.load_coverage(allow_val=False)`；`library.enforce.TestEvalGuard`（`MAX_TEST_EVAL_CALLS = 2`，第三次报错）
- [ ] **AST 静态禁止标量目标** — `J` / `J_val` / `delta_J` / `objective`；并禁止 `library/` `knowledge/` `models/` 从 `scripts/analysis` 导入 — `scripts/checks/check_lib_smoke.py`

---

## 3. EG-lite、信号与 digest（阶段 1）

- [ ] **八个信号可逐个开关** — `eg.signals_enabled`：`node.M.cpu` / `mem` / `disk_io` / `latency`、`node.T.err_span`、`node.T.self_time`、`node.L.severity`、`edge.latency`
- [ ] **sig 15 维** — `knowledge/signals.py: sig_dimension_names()` — 4 资源族 × 2 + err_span 2 + self_time 1 + severity 2 + edge 2，顺序由启用信号决定
- [ ] **P1 32 维** — `p1_features` 拼在 sig 后 → aiops2022 47 维；`graph_vector_for_dimensions()` 按 `router.dimension_names` 名称对齐
- [ ] **时间口径** — `eg.deviation_baseline = prev_all`：窗口那一分钟对之前各点的中位数与总体标准差
- [ ] **尺度统计只用 D_tr NORMAL** — `metric_norm_stats.json` 的 `med_val` / `p90_val` / `scale_floor` — `python -m knowledge.eg_lite --fit-norm-stats --manifest … --out …`
- [ ] **水平门** — `eg.level_gate = true`：资源族代表序列只在 `v_t0 ≥ med_val` 的序列里选；整族低于中位数时保留原始最佳值并标 `above_normal_median = 0`
- [ ] **digest 版本** — 代码内 `digest-lite-1 / 2a / 2b / 2d / 2 / 3 / 4 / 5` 与 `digest-p1`；配置默认 `digest-lite-4`；`LIB_P1_MODE=1` 用 `digest-p1` — `knowledge/eg_lite.py: render_digest()`
- [ ] **槽位顺序固定、互不竞争** — 四个资源族（`all_families` 时全列）→ 边时延 → self-time（仅当 ≥ `SELF_TIME_DIGEST_MIN_RATIO = 1.5` × 窗口 p95）→ 错误计数（含 0 值）→ lookahead — `_render_digest_v1()`
- [ ] **行数预算** — `eg.digest_max_lines = 6`，`all_families` 时至少 8
- [ ] **ID 不存在则丢行**；同族 per-series 行按 ID 去重，错误计数行与 self-time 行不参与去重
- [ ] **lookahead 只算一次** — `build_eg()` 里写进 `eg.jsonl` 的 `lookahead_line`；重载后不再重算
- [ ] **digest-p1 两行** — `p1-entities`（CPU / MEMORY / DISK / JVM / CODE_ERROR / PORT_MISCONFIG；要有实体、ID 可引用，且 `pos_fz ≥ 3.0` 或 `pos_rel ≥ 0.25`；最多 3 个）与 `p1-topology`（`root=` / `on_lat_path_leaf=` / `callee_of_gap(...)`）— `_render_digest_p1()`
- [ ] **P1 验证卡** — `library/knowledge_rules.py: render_execution_card()` — `p1-router` 后验行（top1 / top2 + 前 8 个概率）、每条触发的判别规则（`rule_id`、类型、精度、条件、实体、证据 ID）、无规则触发行、topology 行；零标签
- [ ] **digest 进缓存键** — `digest_version` 与 `digest_hash`（渲染后文本哈希）— `library/prompts.py: prompt_cache_key()`
- [ ] **digest 隔离验收** — `python -m library.coverage_runner --stage digest-ab --variant <版本>`（只跑 group E）；`python scripts/checks/check_digest_scale.py --run-dir … --split val --strict`
- [ ] **信号效用只含 D_tr** — `signal_report.{json,md}` 按 manifest 重打 split 并剔除 D_val 行

---

## 4. 策略库（阶段 2）

- [ ] **schema 四个上限** — `library.max_strategies = 8`、`max_steps = 8`、`max_words_per_step = 8`、`prompt_token_budget = 1500`
- [ ] **`Library.problems()` 的检查项** — 无步骤、步数超限、词数超限（`G` 除外）、空步骤、applicability 空（`G` 除外）、重复 `strategy_id`、条目数超限
- [ ] **`G` 的特殊待遇** — 免除 8 词上限与 applicability 非空；`Library.candidates()` 排除 `G`；MERGE / PRUNE 跳过 `G` 与 `S0`
- [ ] **条目字段** — `strategy_id` / `name` / `target_type` / `applicability` / `applicability_pred` / `steps[{index,text,modality}]` / `signature_d1` / `source_operator` / `parent_ids` / `group_key` / `group_success_rate` / `coverage` / `round_index` / `layer` / `mutation_rules`
- [ ] **`prompt_signature()` 不含 `target_type`** — `sha1(id, name, applicability, [[modality, text], …])`；它改路由不改渲染
- [ ] **`library_hash` 覆盖范围** — schema、`digest_version`、四个预算、每条 `prompt_signature()`；评测集文件名带前 8 位
- [ ] **渲染格式** — `### Candidate Analysis Strategies` → `- <id> (<name>)` → `  applies when: <applicability>` → `  <n>. [<modality>] <text>`；`render(only=ids)` 用于 top-k
- [ ] **截断顺序** — `render_budgeted()`：`G` 永不丢 → `exclusive_type_coverage > 0` 保护 → `loo_quad` 两个 F1 下降最小者 → `mean_auc` 打破平局；不按整体平均 AUC 排序
- [ ] **三种 `--init-mode`** — `hypothesis`（G + 5 条 4 步）、`p1_hypothesis`（G + 6 步；aiops2021 加 `H_JVM`，aiops2025 再加 `H_CODE` / `H_PORT`，nezha 用自己的四条）、`mined`（G + GVM 挖出的 `S*`）
- [ ] **`G` 的来源与步数** — `run_dir/optimized_pattern.json`（阶段 2 从 1800 版 self_disc 产物拷入）；`fit_global_steps()` 超 8 步时合并相邻步而不是截断
- [ ] **计划形态** — 每条最后一步是显式判定步；`applicability` 写成可判定的 EG 信号
- [ ] **mined 素材门槛** — `library.mining_min_correct = 30`；每组上限 `max_per_group = 40`（`_evenly_spaced` 均匀抽样）；只留 `score ≥ 1.0`，跳过 `source` 以 `without_gt` 开头的行
- [ ] **mined 条目没有 `target_type`** — 假设路由下拿不到层概率，只能配 `route_target: coverage_ad`
- [ ] **S0 与 ADD 三件成套** — `library.explore.s0_entry`、`--stage explore`、`--stage add`（`source_operator = add`、`parent_ids = [S0]`）；探索与挖掘必须分两个进程
- [ ] **缺口定义** — `composite_score < 0.5` 的样本按 `sig` 做固定 `k = 8`、`random_state = 42` 的 KMeans；保留 `coverage_share < 0.10` 且 `oracle_success_rate < 0.40` 的簇；成功计划 ≥ `gap_min_success_trajectories (5)` 且去重后 ≥ 2 个样本；按簇的主导类型聚合；达不到记 `no_candidate`
- [ ] **`USE_EXPLORE_IT1=1` 测两次** — 先在 `library_it0` 上测 probe 矩阵定缺口，产出 `library_it1` 后再测一次；旧格子按缓存键复用

---

## 5. 覆盖矩阵（阶段 3a）

- [ ] **`CoverageRecord` 字段** — `sample_id` / `strategy_id` / `split` / `pred_is_anomaly` / `pred_type` / `ad_correct` / `ati_correct` / `composite_score` / `seed` / `executor_id` / `block_order` / `select_mode` / `cache_key` / `prefill_respected` / `parse_ok`
- [ ] **`S[m,x]` 只是 `composite_score` 视图** — 预测必须从 `pred_is_anomaly` / `pred_type` 读；按得分逆推会把答对的 NORMAL 翻成误报
- [ ] **确定性采样** — `coverage.samples_per_cell = 1`、`coverage.temperature = 0.0`；格子噪声交给配对分层 bootstrap
- [ ] **缓存键 15 个字段** — `strategy_hash`、`sample_id`、`model_weight_hash`、`prompt_template_hash`、`system_prompt_hash`、`evidence_order`、`digest_version`、`digest_hash`、`library_version`、`decoding_config_hash`、`seed`、`dataset_split_hash`、`parser_version`、`block_order`、`select_mode`
- [ ] **两种形态不能混用** — `cover`（证据在前、库在后、预填）用于矩阵；`eval` 用于消融与评测；A 与 C 组不查 `S` 矩阵，全部实跑
- [ ] **零模型** — `permute_strategy_steps()` 保留每个 `(text, modality)` 对、只换顺序 — `--stage null-cover`
- [ ] **`prefill_miss_rate` 如实记录** — `coverage_*_summary.json`

---

## 6. 路由（阶段 3b）

- [ ] **目标是层不是条目** — N+1 类 softmax；条目概率 = 它 `target_type` 那一层的类概率；`G` 概率恒为 `1 − max P`
- [ ] **两级概率** — 同层多条子策略时第二级用 `MultiLabelModel` 或 `applicability_pred`（含虚拟变量 `p_class`）排序，按 `[0.5, 1] × P(t|x)` 缩放，保持类优势
- [ ] **OOF AUC 口径** — `fit_hypothesis_oof()`：分层 5 折（或时间块），每折由没看过它的模型预测；每条目 AUC = 其 target 层概率的 one-vs-rest 秩 AUC（`_auc_ovr` / `_rank_auc`）
- [ ] **准入门与退化** — `route.min_oof_auc = 0.65`；达标不足 2 条 → `degraded_to_r0 = true`，abstain 关闭 — `gate_hypothesis_entries()`
- [ ] **特征变换按折拟合** — `signed_log1p` → 训练折 `[p01, p99]` winsorize → 标准化；分位数随模型序列化
- [ ] **三分支互斥** — guard（不选策略、不计入 abstain）→ `p* < τ_route` 走 abstain（primary = `G`）→ routed（primary = argmax）
- [ ] **fallback 定义** — 概率次高且 `target_type` **不同**的条目；只记录不切换
- [ ] **`τ_route` 扫法** — 只在 D_probe OOF 上：先保留两个 acc 都不低于 `τ=0` 参照点 0.005 的 τ（`ad_acc` 按 `w_split` 加权），再取 `ati_macro_f1` 最大者，平局取更大的 τ；合格集为空记 `tau_route = none`；逐 τ 记加权与不加权两份四元组
- [ ] **crossfit** — `router_fit --crossfit` 写 `router_fold{0,1}.json`；fold 0 由 fold 1 的模型路由，反之亦然
- [ ] **部署先验校准** — class 0 logit 加 `α·ln(w_test / r_train)`，`r_train` 严格折内；`prior_alpha_grid = [0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]`；`ati_macro_f1` 下降 ≤ `prior_max_ati_drop_abs (0.02)`
- [ ] **混合 PoE** — 3 种子浅层 `HistGradientBoostingClassifier(d=3, l2=5, leaf=20)` 与线性 softmax 在 log-prob 空间融合；`route.hypothesis_hgb_weight` 默认 0.0，现役 `--hgb-weight 0.65`
- [ ] **时间块 OOF** — `--temporal-normal-folds`：`D_tr` NORMAL 按时间连续分块
- [ ] **去无锚定 trace 时延维** — `UNANCHORED_TRACE_DUR_DIMS` = `max_self_time_ratio`、`p1_topo_edge_dur_ms`、`p1_topo_root_dur_ms`、`p1_topo_leaf_self_ms`（47 → 43）；`route.drop_unanchored_trace_dur` 默认 `false`
- [ ] **applicability 蒸馏** — `distill_max_depth = 3`、`min_samples_leaf = max(12, 5%·n)`、只留覆盖率 ≥ 5% 的叶子；假设路由下树的标签是「GT 层 == 条目 `target_type`」；写回 `applicability_pred` 并进 `rules.json`
- [ ] **假设路由超参** — `hypothesis_l2 = 1.0`、`hypothesis_learning_rate = 0.5`、`hypothesis_max_iter = 800`、`oof_folds = 5`、`k_fallback = 2`、`fallback_mode = candidate`、`abstain_fallback = G`、`global_entry_id = G`
- [ ] **诊断量** — `router_summary.json`：`oof_auc`、`class_auc`、OOF accuracy、`top1_agreement`、`ece`、`degraded_to_r0`、`tau_scan`、`tau_route`、`guard`、`guard_fit_scope`、`r0_choice`、`prior_calibration`、`fold_routers`
- [ ] **`R0` 冻结** — `library/ablation.py: r0_choice()`：候选 = 库里每条（含 `G`）；按覆盖表算「全量路由到它」的四元组（加权）；丢掉 `min(ad_f1, ati_macro_f1)` 低于候选中位数一半者；Pareto + 固定次级次序；写 `r0_choice.json`（含不加权对照）

---

## 7. 守卫

- [ ] **`NormalGuard` 字段** — `kind`（`univariate` / `p1_multivariate`）、`dimension` / `dimension_name` / `threshold` / `direction`、`p_norm_threshold` / `require_no_p1_disc_rule`、`trigger_rate`、`normal_precision`、`deploy_normal_precision`、`prior_alpha`、`admitted`、`reason`
- [ ] **单变量守卫** — 阈值只取两个不同取值之间的边界；触发率 ≥ `guard_min_trigger_rate (0.01)` 且 `P(NORMAL|触发) ≥ guard_min_normal_precision (0.95)`；多个合格时选触发率**最小**的 — `fit_normal_guard()`
- [ ] **多维守卫** — `primary` 落在 NORMAL 层 且 `p_NORM ≥ thr` 且无 P1 判别规则触发（规则状态缺失时 fail closed）；网格 `0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.90, 0.85`；严格在 D_tr OOF 上评估；过门者里选触发率**最大**的 — `fit_multivariate_normal_guard()`
- [ ] **在 `route()` 里的位置** — 单变量最先判（不算概率）；多维在算完概率与 primary 之后判，命中仍保留 `primary` / `fallback` / `p_primary` / `probabilities`
- [ ] **守卫不选条目、不计入 abstain、不影响 `[Select]` 的样本外性质**
- [ ] **`--no-guard`** — `NormalGuard(admitted=False, reason="disabled (H_NORM carries normal branch)")`
- [ ] **离线叠加的 `guard_stats`** — `guard_triggered`、`llm_calls_saved_rate`、`overridden_to_normal`、`saved_fp`、`lost_tp` 及按类型拆分
- [ ] **别混淆** — `TestEvalGuard`（测试集计数）与 `--h-norm-guard-p`（S4 反翻盘）都不是 normal_guard

---

## 8. 五组消融与 Gate A（阶段 3.2 / 3.5 / Gate A）

- [ ] **五组只差两个受控块** — `digest_block` 与 `library_block`；`assert_controlled()` 剥掉两块后要求五组逐字节相同；`check_lib_smoke.py` 每次跑这条断言
- [ ] **E 组拿显式空库块** — `LIB_EMPTY_LIBRARY`，不是空字符串
- [ ] **差值含义** — 库净贡献看 `C − A` 与 `D − E`；digest 净贡献看 `B − A` 与 `E − A`；`D − A` 不能报成库的效果
- [ ] **判据阈值预注册** — `gates`：H1 `+0.05 / +0.05`、H2 `+0.02 / +0.02` 且两个 acc 下降 ≤ `max_other_drop_abs (0.005)`、H3 `+0.02 / +0.02`、`min_prob_gain = 0.8`
- [ ] **`H1_vs_null`** — 库的 oracle vs 步骤重排零模型；`--require-null-control` 让缺对照直接阻断
- [ ] **Gate A-cascade 是独立判决** — E→D，`gates_cascade` 单独预注册，不覆盖 `gate_a_verdict.json`；`CASCADE_GATE=1` 才在原 Gate A 失败后运行
- [ ] **消融配置** — `ablation.groups = [A, B, C, D, E]`、`same_executor = true`、`same_decoding = true`；`run_ablation()` 的受控设置必须齐（`model_path` / `temperature` / `top_p` / `max_tokens` / `n_samples`）

---

## 9. S4 训练目标（阶段 4）

- [ ] **样本范围** — 默认 `D_tr \ D_probe`（960）；`--crossfit` 下全部 D_tr（1440）；`--include-probe` 额外纳入 probe
- [ ] **`[Select]` 来源** — 冻结 `router.json`，或 crossfit 下按 `manifest.crossfit_fold_of(sample_id)` 取 `router_fold{0,1}.json`；从不读标签
- [ ] **候选顺序** — `rank_strategies(route, top_k)`：primary 永远第一，再按概率补到 `sft_data.top_k_blind = 2`；guard 分支只发一条无策略 prompt
- [ ] **生成设置** — forced 预填（`LIB_FORCED_PREFILL`）、`coverage.temperature = 0.0`、`sft_data.blind_max_tokens = 2048`
- [ ] **每条 attempt 的四步** — `parse_target()` → `score_attempt()`（`score_cell`）→ 强制策略一致性（选了别的 primary 记错、没写就补上）→ `coerce_step_schema()` → `validate_target()`
- [ ] **`targets` 阶段重解析重校验** — `refresh_attempt()` 用当前解析器与校验器重跑 `blind_rollouts.jsonl`；修解析不需要重跑盲解
- [ ] **A 类校验 10 项** — `<class>` 唯一 A/B、`<type>` 存在、label mismatch、type mismatch、Explanation 非空、引用证据 ID 都在 prompt 里、`select_primary` 等于被实例化的策略、步骤序号 = schema `1..N`、步骤行策略 id 一致、每步模态与引用前缀相符；guard 目标不得选策略、不得实例化步骤
- [ ] **`coerce_step_schema()` 只放行两种形状** — 多写一条末尾总结步（`N+1`）截掉；少写最后一条 `Conclude …` 步时按 `<class>/<type>` 补一条；其它差异仍是错误
- [ ] **判决顺序** — 反翻盘守卫（`--h-norm-guard-p`）→ primary `valid` 且 `ad_correct` 记 `blind_success` → 答对但格式不过走无 GT 的 repair（修好仍算 `blind_success`）→ primary 不成而别的条目解对记 `fallback_success` → guard 分支且 GT 异常丢弃 → 其余走 `gt_rationalization`
- [ ] **`fallback_policy`** — `gt_rationalize`（默认）或 `reject`；`use_topk` 被显式禁止（会写非路由条目进 `[Select]`，需要 V4 放宽 `select_in_router_topk`）
- [ ] **GT 合理化** — prompt 带 `### Reference label` 块；策略按分支（guard 无策略，否则 `route.primary or "G"`）；`gt_max_tokens = 4096`；校验失败最多修 `gt_repair_max = 2` 次；`REPAIR_PROMPT` 要求整篇重写
- [ ] **缓存重校验** — `gt_rollouts.jsonl` 命中时用当前校验器与当前库重新解析校验；路由 primary 变了视为 cache miss；恢复结果写回缓存
- [ ] **训练输入永远重渲染** — `_build_sft_input()` → `render_target_prompt(select_mode=input_mode)`；默认 `self`；guard 窗口也给全库块
- [ ] **写行四条** — `select_reason` 由 `resolve_select_reason()` 生成；P1 开启且缺 `[Verify]` 时用 `build_p1_verify_line(graph, rules, router_probs)` 零 GT 补一行；`normalize_think_steps()` 对 blind 与 GT 做同一套 `<think>` 规范化；`output` 由 `assistant_message()` 拼出
- [ ] **两条产量线** — `target_ratio = |rows| / eligible ≥ min_target_ratio_abs (0.6)`；`gt_fallback_rate = gt_attempted / eligible ≤ max_gt_fallback_rate_abs (0.6)`；分母是 S4 eligible 不是 `|D_tr|`；不满足返回 2，`--allow-below-floor` 可强过
- [ ] **`sft_stats.json` 必备字段** — `blind_pass_rate_at_1`、`topk_pass_rate`、`primary_blind_success_rate`、`fallback_success_rate`、`gt_fallback_rate`（含 `pure_gt_fallback_rate` / `fallback_rationalized_rate`）、`validation_rejection_rate`、`per_type_target_coverage`、`branch_counts`、`select_distribution`、`label_x_source`、`source_imbalance_gap`、`blind_class_a_type_none`、`faithfulness_violations`、`production_lines`
- [ ] **V4 正常路径 20 项** — 目标与输入 8 项（`sft_targets_present`、`one_target_per_sample`、`input_nonempty`、`input_has_evidence`、`input_single_evidence_block`、`input_no_unfilled_placeholders`、`input_no_gt_leak`、`input_form_matches_deploy` 必须 `self` 且 0 条 forced）、`messages_text_aligned`、选择与证据 4 项（`select_matches_frozen_route` 只比 primary、`target_evidence_ids_exist`、`select_reason_nonconstant`、`select_reason_ids_valid`）、统计 7 项（`label_x_source_reported`、`source_imbalance_reported`、`source_breakdown_reported`、`branch_breakdown_reported`、`both_production_lines_recorded`、`target_ratio_d_tr_ok` crossfit 下 ≥ 0.90、`blind_class_a_type_none_low` ≤ 0.02）
- [ ] **产物** — `sft_train.jsonl`、`sft_train_messages.jsonl`、`sft_train_messages_text.jsonl`、`sft_decisions.jsonl`、`sft_stats.json`；缓存 `blind_rollouts.jsonl` / `blind_repairs.jsonl` / `gt_rollouts.jsonl`
- [ ] **`--offline-cache`** — 只用缓存重建，不加载模型；缓存缺行时报错并给重跑命令

---

## 10. S5 训练与同预算对照（阶段 5 / 5b）

- [ ] **数据解析顺序** — `MODE=lib`：优先读数据目录，缺失时读 `LIB_RUN_DIR` 的 `sft_train*.jsonl`；`SFT_DRY_RUN=1` 只解析路径
- [ ] **预算与超参** — `per_device_bs 1 × grad_accum 8 × 2 卡 = global batch 16`、`epochs 3`、`max_length 32768`；LoRA rank 8 / alpha 16 / dropout 0.0，`target_modules q,k,v,o,down,gate,up`，lr 1e-4，warmup 0.15
- [ ] **每轮从基座重训** — STaR，不在上一轮 checkpoint 上继续；merge 后评测
- [ ] **`baseline_1440`** — 从 1800 条 self_disc 数据按 `sample_id = window_start|sha1(traces)[:10]` 过滤出 D_tr 1440；数量不符直接退出
- [ ] **`baseline_1440 + digest`** — 同一批目标、同一预算，只在 `### Step-by-Step Analysis Instructions:` 前插入 digest；注入后断言 `sample_id` 不变、`<ts><ts/>` 计数不变、`### Input Evidence` 之后的文本逐字节不变
- [ ] **三方对照** — `report.md` 的 `Three-way control (D_val, weighted)`；`beats_baseline_with_digest` 要求两个 F1 的 delta 都为正且 `P(Δ>0) ≥ min_prob_gain`

---

## 11. 评测、指标与 Gate B（阶段 5.5 / 6 / 8 / 9）

- [ ] **四元组唯一实现** — `library/metrics.py: compute()`；0–1 存储、报告展示为 pp
- [ ] **加权只乘 FP 与 TN** — `total = (tp + fn) + (fp + tn)`；precision / ad_f1 / ad_acc 变，recall 不变，`ati_*` 不变
- [ ] **不加权分支逐位一致** — 与 `utils/metrics.compute_binary_classification_metrics` 断言一致
- [ ] **`evaluate()` 的拆分** — per-type F1、per-date、precision（主口径）、`normal_fpr`、illegal_types、class_a_type_none；**没有 per-branch 拆分**
- [ ] **非法类型与矛盾标签** — `illegal_types`（count / rate / on_anomaly_count / by_label）仍按真实类的 FN 计入 ATI；`<class>A + <type>None` 记 `class_a_type_none`
- [ ] **解码** — `eval.temperature 0.0`、`top_p 1.0`、`seed 20261207`、`batch_size 64`、`max_tokens 16000`、`max_model_len 65536`；`EVAL_SEEDS` 写 `metrics_<split>_<mode>_seed<id>.json` 并给每份 metrics 加 `seed_deltas`；测试集不多种子
- [ ] **`select_agreement`** — 只比 primary、只算非 guard 行；`missing_select` 单独计
- [ ] **评测集文件名带库哈希** — `..._lib_{split}_{mode}_{hash8}.jsonl`
- [ ] **守卫离线叠加** — `--apply-guard-from`：命中行确定性短路成 NORMAL，非命中行保留冻结预测；测试集仍要 `FINAL_TEST=1`
- [ ] **测试集纪律** — `FINAL_TEST=1` 才放行；`test_eval_calls` 累加进 `run_meta.json`；失败的 SIGKILL 尝试不计入
- [ ] **`--allow-no-gate`** — 跨数据集直测用，仍强制 `FINAL_TEST=1` 与 `TestEvalGuard`
- [ ] **Gate B 五条** — 产量线 → 至少一轮被接受且最终轮 D_val self 过四元组谓词 → 测试集一次且对应最终 checkpoint → 对 `baseline_1440` 非劣（`Δad_f1 ≥ −0.02`、`Δati_macro_f1 ≥ −0.02`、95% CI 下界 ≥ −0.05、`precision ≥ 0.60`）→ 冻结对照组（A–E、R0、R_argmax、R_full、R_oracle）一次补齐 + 规则审计有结论
- [ ] **bootstrap 口径** — `paired_bootstrap()`：传 `target_neg_pos_ratio` 时每次重采样与点估计都按主口径；`--unweighted` 是历史口径，不得用于接受编辑；`--old-seed-files` / `--new-seed-files` 让区间含解码方差

---

## 12. 外循环与 P2 算子（阶段 7）

- [ ] **四阶段编排** — `audit / propose / evaluate / select`；`--eval-command` 可替换 `evaluate`；每个候选在自己的目录里跑 coverage → router → diagnostics → S4 → S5 → D_val；`eval.json` 的 `basis` 不是 `real` 一律拒绝；拒绝即回滚库与 checkpoint
- [ ] **ADD** — 素材来自库模式 rollouts（缺口样本上自拟并解对），不来自「已被现有条目做对的样本」；无合格缺口记 `no_candidate`
- [ ] **MERGE** — 只用 D_probe 的 `ad_correct=True` 集合算 Jaccard（`evolve.merge_jaccard = 0.8`），且第一步模态相同；`G` 与 `S0` 不参与
- [ ] **PRUNE** — `exclusive_type_coverage > 0` 保护 → leave-one-out 两个 F1 下降都要小于容差才进候选 → 其余由接受谓词定；AUC、支配、路由样本数只作诊断
- [ ] **P2 四算子** — `SPLIT@d+1` / `MUTATE` / `RESCOPE` / `CARD`；只读 D_tr OOF 与 `knowledge_rules.json`；先过 P1 静态知识剪枝与两级路由准入；按 `p2.max_candidates_per_round = 2` 截断
- [ ] **层控制 D4** — `stop_abs 0.05`、`deepen_min_gain_abs 0.01`、`layer_max_other_drop_abs 0.005`、`d_max 3`；写进 `decision.json` 与 `rounds/state.json`
- [ ] **接受规则** — `min_f1_gain_abs 0.005`、`max_other_drop_abs 0.005`、两个 F1 的 `P(Δ>0) ≥ corrected_min_prob_gain(min_prob_gain, n_cand)`；合格候选做四维 Pareto；互不支配时按 `ati_macro_f1 → ad_f1 → OOF AUC → 改动小 → 拒绝`，平局 `tie_refused`
- [ ] **成本** — `evaluate` 对每个候选跑完整 S4/S5，成本按 `n_cand` 倍增；`evolve.max_candidates_per_round` 设 1 时门槛就是 `min_prob_gain`
- [ ] **零重训路径** — `p2_live`（alpha=0.60 + 多维守卫 thr=0.95）→ `p2_hybrid`（65% HGB + 时间块 OOF，alpha=0.40、thr=0.85）→ `p2_hybrid_clean`（43 维，alpha=0.25）：都只换 `router.json`

---

## 13. P1 知识层

- [ ] **实体解析** — `pod_name > service_name > node_name`；`canonical_entity()` 去 `.ts:端口`、去 `-grpc/-http`、`.source./.destination.` 取前缀、`node-` 保留；`canonical_service()` 映射到服务词干
- [ ] **正向上升口径** — `_signed_positive_rise()`：窗口分钟与后两分钟，相对窗口之前各点的中位数；`pos_rel = delta/|med|`、`pos_fz = delta / max(stdev, scale_floor)`；峰值低于 D_tr NORMAL 中位数一半时 `fz` 与 `rel` 都 × 0.25
- [ ] **32 维聚合** — 每族最强、关键路径上、同实体纯度、族间 `log1p` 差、拓扑 5 维、网络 6 维等；`p1_entities` 记每类型的实体、证据 ID、指标、`pos_fz`、`pos_rel`、`med`、`val`、`on_lat_path`
- [ ] **规则门槛** — `necessary` 覆盖 ≥ `p1.necessary_coverage_min_abs (0.95)`；`discriminative` 精度 ≥ `0.80` 且支持 ≥ `p1.support_min (10)`；每类最多 `max_discriminative_per_type = 2`；`threshold_grid = 9`；`type_share_min_abs = 0.10`
- [ ] **三段命令** — `python -m library.knowledge_rules --stage fit | audit | check-library --run-dir … --profile 2gpu`（纯 CPU）
- [ ] **B 类忠实性** — `check_faithfulness()` 检查引用 ID、`necessary` 覆盖、跨类矛盾与 `[Verify]` 块；违规数写进 `sft_stats.json: faithfulness_violations`
- [ ] **静态编辑检查** — 类型占比 ≥ 10% 的每个类型，编辑的 `applicability` 至少覆盖一条 `necessary(t)` 家族 — `knowledge_rules_check.json`

---

## 14. P3 RLVR

- [ ] **框架与配置** — `ms-swift 4.5.0` GRPO；`rl.group_size = 4`、`beta 0.02`、`learning_rate 1e-5`、LoRA rank 8 / alpha 16、`max_completion_length 2048`、`max_steps 200`、`save_steps 50`、`use_vllm = false`
- [ ] **奖励三插件** — `rlvr_ans`（答对 1.0；不可解析或非法类型 −0.5；NORMAL 误报 `−lambda_fp`；漏检 `RLVR_FN_PENALTY` 默认 0.0；类型错 `RLVR_WRONG_ATI_REWARD` 默认 0.2）、`rlvr_fmt`、`rlvr_faith`；权重 `1.0 / r_fmt_weight 0.1 / r_faith_weight 0.2`
- [ ] **采样池** — `library.rlvr_data --stage dry-run | sample | build`；只取交叉拟合非守卫 D_tr 且 `r_ans` 有方差的样本；`pass_k_samples 4`、`pass_k_temperature 1.0`、`anchor_ratio 0.2`、`dry_run_prompts 32`
- [ ] **判决** — 6 个 checkpoint 均未过 `P ≥ 0.933`；诊断 D_test 与 `p2_hybrid + guard` 精确持平；按纪律回滚，现役不含 RL 权重

---

## 15. 跨数据集参数化

- [ ] **`--dataset` 出现在** — `library/split.py`、`knowledge/eg_lite.py`、`knowledge/signal_report.py`、`library/build_initial_library.py`、`library/eval_final.py`；其余模块从 `split_manifest.json` 的 `dataset` 字段与证据里的类型集合推断
- [ ] **类型集合两处** — `library/split.py: DATASET_ANOMALY_TYPES` 与 `library/metrics.py: DATASET_ANOMALY_TYPES`
- [ ] **prompt 侧** — `library/prompts.py: ALLOWED_ANOMALY_TYPES_BY_DATASET` 与 `assemble_guidance()` 的类型规格
- [ ] **初始库计划** — `P1_HYPOTHESIS_PLANS_{AIOPS2021,AIOPS2025,NEZHA}` 与 `--dataset` 分支
- [ ] **去日期** — `LIB_STRIP_DATES=1` 全程；产物里 `YYYY-MM-DD = 0`
- [ ] **现役数字以产物为准** — `results/lib/*/metrics_{val,test}_self_guarded.json`

- [ ] **迁移提示词** — `render_deploy_prompt(allowed_types=...)` 裁剪 K1 定义并在库块末尾写明类别空间；`allowed_types=None` 时同域提示词不变
- [ ] **迁移训练数据** — `check_xfer.py s4` 通过：无留出类窗口、答案与真值一致、训练提示词与评测渲染逐字一致（卡片顺序除外）、无超过 `max_length=49152` 的样本，无提及参考标签的目标
- [ ] **迁移评测** — 微调模型开 thinking、基座关 thinking，`max_tokens=4096`，`--max-rounds 12 --keep-invalid`；`metrics_test_self.json` 的 `unparseable` 与 `illegal_types.count` 为 0，不插卡组的 `allowed_types` 不含留出类（见 `docs/analysis/cross_domain_and_lofo.md`）
- [ ] **迁移指标** — `metrics.evaluate_seen_unseen`：`w_split=1.0`；分组 macro-F1 的 precision 按全部异常样本计算；预测取 `</think>` 之后的答案，`tp/fp/fn/tn` 与评测器 `result.json` 一致

---

## 16. self_disc 七阶段与常量

- [ ] **七阶段入口** — `run_pipeline()`：`load_context_records()` → `write_discovery_dataset()` → `analyze_discovery_rationales()` → `mine_optimized_pattern()` → `write_final_split_dataset("train")` → `write_final_split_dataset("test")`
- [ ] **Step 1 采样** — `attach_discovery_rationales_to_batch()`；prompt `INPUT_PROMPT_CANDIDATE_SELF_DISC`；`RATIONALE_CANDIDATE_COUNT = 4`；`build_sampling_params()` temperature 0.7 / top_p 0.9；解析 `parse_and_validate_rationale_candidate()` → `parse_rationale_text()` → `validate_rationale()`；产物 `.<tag>_..._discovery_work.jsonl.tmp`
- [ ] **Step 2 打分** — `score_rationale_candidate()`：检测错 0.0、检测对类型错 0.5、全对 1.0
- [ ] **Step 3 去重** — `deduplicate_rationale_candidates()`；`RationaleEmbedder`（`LLMs/Qwen3-Embedding-8B`，last-token pooling）；`RATIONALE_SIMILARITY_THRESHOLD = 0.85`；嵌入文本只用 CoT Path（`build_rationale_embedding_text()`）；`RATIONALE_EMBEDDING_BATCH_SIZE = 512`、`RATIONALE_EMBEDDING_MAX_LENGTH = 8192`
- [ ] **Step 4 聚类与代表路径** — `cluster_cot_path_embeddings()`（KMeans + silhouette，K ∈ [`COT_CLUSTER_MIN_K = 2`, `COT_CLUSTER_MAX_K = 20`]，`COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE = 2000`，`COT_CLUSTER_RANDOM_STATE = 42`）；multi 走 `select_cluster_paths()`，legacy 走 `select_best_cluster_paths()`（`COT_CLUSTER_TOP_N = 10`）；产物 `*_cluster_selection.json`（schema v2）
- [ ] **multi 常量** — `COT_CLUSTER_SELECTION_MODE = multi`（env `CLUSTER_SELECTION_MODE`）、`COT_CLUSTER_TOTAL_PATHS = 20`、`COT_CLUSTER_QUOTA_BETA = 2.0`、`COT_CLUSTER_PRIOR_STRENGTH = 20.0`、`COT_CLUSTER_POSTERIOR_SAMPLES = 4000`、`COT_CLUSTER_MIN_POSTERIOR = 0.55`、`COT_CLUSTER_MIN_LCB = 0.55`、`COT_CLUSTER_LCB_MARGIN = 0.15`、`COT_CLUSTER_MAX_SELECTED = 8`、`COT_MMR_LAMBDA = 0.7`、`COT_MMR_MIN_SCORE = 0.5`、`COT_MMR_RELEVANCE_SCORE_WEIGHT = 0.7`、`COT_CLUSTER_SELECTION_SEED = 42`
- [ ] **Step 5 挖路径** — `mine_optimized_pattern()`；prompt `COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC` / `..._SELF_DISC`，由 `build_pattern_mining_prompt()` 填充；`parse_optimized_pattern()` 严格（正好 3 段、1 行 Best Path、至少 2 步、每步 ≤ 8 词）；产物 `*_optimized_pattern.json`
- [ ] **Step 6 重写目标** — `write_final_split_dataset()` → `attach_final_sft_rationales_to_batch()`；`build_final_sft_sample()` / `build_final_input_prompt()` / `build_final_rationale_prompt()` / `build_optimized_analysis_steps()`；prompt `INPUT_PROMPT_OPTIMIZED_SELF_DISC` / `RATIONALE_PROMPT_OPTIMIZED_SELF_DISC`；`parse_final_sft_rationale()` → `validate_final_sft_rationale()`（步骤数与顺序一致、每步引用证据 ID、`<class>` 与标签一致、`<type>` 与 `anomaly_type` 一致、正文不泄漏标签字段）
- [ ] **Step 7 测试集** — 同一函数 `include_rationale=False`，只拼 prompt
- [ ] **生成预算与重试** — `DISCOVERY_MAX_NEW_TOKENS = 16384`、`FINAL_RATIONALE_MAX_NEW_TOKENS = 8192`、`PATTERN_MINING_MAX_NEW_TOKENS = 4096`、`MAX_GENERATION_ATTEMPTS = 10`、`DISCOVERY_GENERATION_BATCH_SIZE = 48`、`DISCOVERY_COT_MAX_WORDS = 8`、`DISCOVERY_ON_FAIL = auto|abort|partial`、`DISCOVERY_MAX_FAILED_RATIO = 0.02`、`FINAL_RATIONALE_RETRY_TEMPERATURES = (0.7, 0.8, 0.9, 1.0, 1.0, 1.0)`
- [ ] **断点续跑** — `find_reusable_discovery_dataset()`、`count_existing_jsonl_samples()`、`build_discovery_work_path()`、`build_output_path()`、`build_model_name_slug()`、`build_discovery_result_path()`
- [ ] **模板与解析器必须同步** — 分节标题改 `RATIONALE_SECTION_PATTERN` / `FINAL_SECTION_PATTERN`；步骤编号改 `RATIONALE_STEP_PATTERN` / `parse_analysis_steps()`；`<class>` / `<type>` 改 `parse_class_output()` / `parse_type_output()`；路径分隔符改 `parse_cot_path()`；类型名归一 `canonicalize_anomaly_type()`
- [ ] **环境变量覆盖** — `DATASET_LLM_PATH`、`VALIDATION_LLM_PATH`、以及上面列出的 `DISCOVERY_*` / `CLUSTER_*` / `MMR_*` 全部常量
- [ ] **模式矩阵** — `ad` / `full` / `free`（`models/build_ad_llm_dataset.py --prompt-mode`）与 `self_disc`；`lib` 走 `library/build_sft_targets.py` + `models/rationalization_assemble.py --prompt-mode lib`
- [ ] **纯 CPU 自检** — `python scripts/checks/check_cluster_selection.py`、`python -m library.gvm --selftest`

---

## 17. CLI 与产物速查

### 17.1 入口与关键 flag

- [ ] `python -m library.split --dataset <ds> [--variant pos1_neg6] [--train-evidence] [--test-evidence] [--rollouts …] --out …`
- [ ] `python scripts/checks/check_split_manifest.py --manifest … [--out …] [--markdown …]`
- [ ] `python -m knowledge.eg_lite [--dataset <ds>] [--split train|test] --manifest … [--norm-stats …] --out … [--fit-norm-stats] [--print-digest N]`
- [ ] `python -m knowledge.signal_report 1 --eg … --manifest … --out …`
- [ ] `python -m library.build_initial_library --run-dir … [--profile] --init-mode hypothesis|p1_hypothesis|mined [--dataset <ds>] [--dry-run]`
- [ ] `python -m library.typing_lite --out … --report …`
- [ ] `python -m library.coverage_runner --stage cover|null-cover|ablation|digest-ab --run-dir … [--split probe|val] [--library …] [--limit]`
- [ ] `python -m library.router_fit --run-dir … [--profile] [--library] [--route-target coverage_ad|hypothesis] [--crossfit] [--include-p1] [--no-guard] [--prior-calibration] [--prior-alpha] [--multivariate-guard] [--hgb-weight] [--temporal-normal-folds] [--drop-unanchored-trace-dur] [--exclude-dims] [--no-tau-scan]`
- [ ] `python -m library.gate_a --run-dir … [--library] [--require-null-control]`；`python -m library.gate_cascade --run-dir … --profile …`
- [ ] `python -m library.emb_selector --datasets <ds>:<run_dir> ... [--model-path LLMs/Qwen3-Embedding-8B] [--out-dir results/lib/emb_phase0] [--export-test-routes] [--method E4-kNN-Raw-k5-bal] [--knn-ks 5 11 21] [--force-encode]`
- [ ] `python -m library.build_sft_targets --stage blind|targets|rollouts|all --run-dir … [--model-path] [--max-tokens] [--top-k] [--input-mode self|forced] [--offline-cache] [--include-probe] [--crossfit] [--fallback-policy] [--h-norm-guard-p] [--emb-routes …] [--allow-below-floor] [--limit] [--dry-run]`
- [ ] `python scripts/checks/lib_validation.py --stage all|v1|v2|v3|v4|v5|v6 --run-dir …`
- [ ] `python -m library.baseline_1440 --stage data|eval [--with-digest] [--split val|test] [--model …]`
- [ ] `python -m library.eval_final --split probe|val|test --mode forced|self|both [--model …] [--build-only] [--prompt-variant baseline|system|top2|top4] [--class-prob] [--seed] [--seeds] [--apply-guard-from …] [--router …] [--emb-routes …] [--allow-no-gate] [--baseline-1440-preds] [--baseline-digest-preds]`
- [ ] `python -m library.calibrate --probe … --target <name>:<path> …`；`python -m library.stage1 --stage fit|apply`；`python -m library.eval_variants --stage two-call|summarize --split … --model …`
- [ ] `python -m library.explore --stage explore|add --run-dir …`（两个进程）
- [ ] `python -m library.evolve --stage audit|propose|evaluate|select|run [--rollouts] [--model-path] [--p2] [--prior-calibration] [--offline-cache] [--max-candidates] [--eval-command] [--allow-merge-llm] [--allow-failed-gate]`
- [ ] `python -m library.knowledge_rules --stage fit|audit|check-library --run-dir … --profile …`
- [ ] `python -m library.rlvr_data --stage dry-run|sample|build --run-dir … --out-dir … [--model-path] [--k] [--temperature] [--anchor-ratio]`
- [ ] `python -m library.metrics --preds … [--split-manifest …] [--weight <w>] [--out …]`；`python -m library.bootstrap --old … --new … [--draws] [--seed] [--n-candidates] [--min-f1-gain-abs] [--max-other-drop-abs] [--min-prob-gain] [--weight] [--unweighted] [--old-seed-files] [--new-seed-files]`
- [ ] `python -m data.build_lib_eval_dataset --split … --mode … [--limit]`；`python -m models.build_ad_llm_library_dataset --stage plan [--limit]`；`python -m evaluation.collect_preds --dataset … --exp … --split … --mode …`；`python -m models.rationalization_assemble --input … --prompt-mode ad|full|free|lib`
- [ ] `python scripts/analysis/diagnose_lib_eval.py --preds … --split-manifest …`；`python scripts/checks/check_digest_scale.py --run-dir … --split train|val|test [--strict]`
- [ ] 自检类：`check_env.py`、`check_prepared.py --dataset …`、`check_llm.py`、`check_fast_path.py`、`check_flash_attn.py`、`check_lib_smoke.py`、`check_cluster_selection.py`、`measure_prompt_tokens.py`、`smoke_test.sh`、`python -m library.strategy --selftest`、`python -m library.gvm --selftest`、`python -m library.rlvr_reward --selftest`、`python -m library.evolve_p2 --selftest`

### 17.2 run dir 产物

- [ ] `run_meta.json`（profile、git sha、w、test_eval_calls）、`split_manifest.json`、`split_check.{json,md}`
- [ ] `metric_norm_stats.json`、`eg.jsonl` / `eg_test.jsonl`、`signal_report.{json,md}`
- [ ] `library_it{t}.json`、`library_stats.json`、`typed_rollouts.jsonl`（mined）、`typing_report.json`
- [ ] `coverage_{probe,val}[_null].jsonl`、`coverage_*_summary.json`
- [ ] `router.json`、`router_fold{0,1}.json`、`router_summary.json`、`rules.json`、`r0_choice.json`
- [ ] `knowledge_rules.json`、`knowledge_rules_check.json`、`rules_audit.{json,md}`、`rules_disabled.json`
- [ ] `ablation.json`、`gate_a_verdict.json`、`gate_a.md`、`gate_a_cascade_verdict.json`、`gate_a_cascade.md`
- [ ] `blind_rollouts.jsonl`、`blind_repairs.jsonl`、`gt_rollouts.jsonl`、`rollouts.jsonl`
- [ ] `sft_train.jsonl`、`sft_train_messages.jsonl`、`sft_train_messages_text.jsonl`、`sft_decisions.jsonl`、`sft_stats.json`
- [ ] `eval_data/*_lib_{split}_{mode}_{hash8}.jsonl`
- [ ] `preds_{val,test}_{forced,self}.jsonl`、`metrics_{val,test}_{mode}.json`、`preds_*_guarded.jsonl`、`metrics_*_self_guarded.json`
- [ ] `rounds/r{r}/candidates/{id}/{library.json,coverage_*.jsonl,router.json,sft_*,eval.json,decision.json}`、`rounds/state.json`、`evolve_log.jsonl`
- [ ] `report.md`、`gate_b.md`、`gate_b_verdict.json`、`test_metrics.json`、`checks/v*.md`
- [ ] **开放世界门控** — `python -m library.open_world_gate --selftest` 通过；`NormalEnvelope` 只用 `D_tr` 正常窗口拟合，默认 `q=99.5, tau_norm=0.85, tau_seen=0.85, tau_ent=0.35, tau_ood=0.50`；S4 正常窗口过滤与推理的 `guard_normal` 使用同一条件，含 `knowledge_rules.json` 的判别规则
- [ ] **开放世界评测** — 报告检测收益时同时给出“门控未拦即判异常”的对照（`scripts/analysis/open_world_bootstrap.py` 的 `escalate_all`），区分门控与大模型的贡献
- [ ] **新颖度门控** — `python -m library.novelty_gate --selftest` 通过；分数只在 `D_tr` 上拟合，放行条件 `p_norm < 0.5` 或 `mix_env_knn > 0.95`；融合阈值 `0.85`，第二工作点 `0.75`（`handoff/results/open_world_route2/frozen.json`）
- [ ] **注入分组** — `D_val` 与 `D_tr` 共用故障注入，选方案用 `open_world_route2.py gcv` 的分组折外结果；同一注入为同类型、同实体、间隔 ≤ `1200 s`；bootstrap 按注入重采样
- [ ] **正常样本日期** — aiops2021 与 aiops2025 报告检测结果时并列给出其他日期正常窗口的误报（`open_world_route3.py fresh`）；`FRESH_DAYS` 不参与训练和选择
- [ ] **Route 3 融合** — 未见类阈值 `0.80`，第二工作点 `0.70`；样例相似度截断到 ±3；与样例同属一次注入的窗口不计分（`handoff/results/open_world_route3/frozen.json`）
- [ ] **跨系统工单** — `python -m library.xfer_rl_data --selftest` 通过；工单按注入抽取，与测试集共用的注入不进训练；`open_world_route4_rl.py audit` 输出 `none`
- [ ] **跨系统奖励** — `python -m library.xfer_rl_reward --selftest` 通过；组件 `1.0 / -0.2 / -0.5`，类型 `0.5`，引用 `0.2`，格式 `0.1 / -0.3`，分析上限 120 词
- [ ] **Route 4 冻结参数** — 从基座微调 8 轮直接作答，继续微调 4 轮，离线筛选再微调 4 轮，GRPO 学习率 `2e-4`、KL `0.02`，继续微调后接 GRPO 学习率 `5e-5`（`handoff/results/open_world_route4/frozen.json`）
- [ ] **改名训练** — `python -m library.entity_rename --selftest` 通过；提示词与答案在一次替换里同时改名，数据库、缓存和网关保持原名；`open_world_route5.py audit` 输出 `none`
- [ ] **多路融合** — `python -m library.diagnosis_fusion --selftest`、`library.component_ranker`、`library.type_head` 通过；票数平滑 `0.01`，小模型平滑 `0.02`，三路权重 `0.6`，岭系数 `30`；排序器与分类器的输入不含组件名，只在工单上拟合
- [ ] **两端组件标签** — `entity_match` 默认要求完整标签；报告 aiops2025 的 Entity@1 时写明是否用命中一端的口径
- [ ] **注入日志** — aiops2025 的 `JVM` 窗口含 Byteman / Chaos Mesh 日志；报告该类结果时用 `LIB_DROP_INJECTION_LOGS=1` 重测或并列给出。开关打开后 `eg_lite.strip_injection_logs` 只改动 `JVM` 窗口：训练集 100 条、测试集 9 条
