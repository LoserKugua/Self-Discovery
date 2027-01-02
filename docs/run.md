# 运行流程

本文是日常实验手册：从 pipeline 的 7 个阶段，到 LoRA 训练、断点续训、评测和常用参数。环境准备见 [setup.md](setup.md)，数据文件格式见 [data.md](data.md)。

所有命令都在仓库根目录执行：

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh
```

---

## 1. Pipeline 总览

主入口：

```bash
bash scripts/pipeline/aiops2021_pipeline.sh
```

其他数据集共用同一套阶段，只是 tag、构建器、SFT 脚本不同：

```bash
bash scripts/pipeline/aiops2022_pipeline.sh
bash scripts/pipeline/aiops202203_pipeline.sh
bash scripts/pipeline/aiops2025_pipeline.sh
bash scripts/pipeline/nezha_pipeline.sh
bash scripts/pipeline/aiops2022_4class_pipeline.sh   # aiops2022 四分类（当前主数据集）
```

### 1.0 库版流水线（独立）

Meta-CoT 库版是一条独立流水线，从已有 `context_evidence` 与 rollouts 开始，不重跑阶段 ①②。方法与参数见 [library.md](library.md)，判定见 [analysis/lib_p0_lite_gate_a.md](analysis/lib_p0_lite_gate_a.md)。

```bash
PROFILE=$(python -m library.profile --print)          # 2gpu | cpu
bash scripts/pipeline/aiops2022_library_pipeline.sh    # 阶段 0 → Gate A
DRY_RUN=1 bash scripts/pipeline/aiops2022_library_pipeline.sh   # 20 样本校准
FINAL_TEST=1 bash scripts/pipeline/aiops2022_library_pipeline.sh # 含一次测试集评测
```

Gate A 通过后，同一脚本继续跑阶段 4–9。常用开关：

| 变量 | 作用 |
|---|---|
| `SKIP_SFTDATA` / `SKIP_SFT` / `SKIP_BASELINE` / `SKIP_EVALDATA` / `SKIP_VAL_EVAL` / `SKIP_OUTER` / `SKIP_REPORT` | 跳过对应阶段（1 = 跳过） |
| `FORCE_SFTDATA` / `FORCE_EVALDATA` / `FORCE_REPORT` | 已有产物也重跑 |
| `SFT_NAME` / `SFT_CHECKPOINT` | checkpoint 目录与步数；默认 `aiops2022_ad_ati_lib_<profile>_r0` |
| `SAVE_STEPS` | checkpoint 保存间隔；`DRY_RUN=1` 时自动设 5，否则 125 |
| `ROUNDS` | 覆盖 `outer.max_rounds` |
| `EVOLVE_MAX_CANDIDATES` | 单轮完整评估的候选数；默认 1（每个候选都跑 S4/S5，成本按候选数倍增） |
| `REFERENCE_MODEL` | 阶段 4 的执行器；默认 `dataset_llm_path` |
| `LIB_PATH` | 阶段 3/Gate A 用的库；默认最新的 `library_it<数字>.json` |
| `FINAL_TEST=1` | 只有置 1 才跑阶段 9；只跑一次 |
| `CASCADE_GATE=1` | 原 Gate A 失败后运行 E→D 级联 gate；通过才继续 L0.5。默认 0 |
| `SKIP_PROBE_EVAL` / `SKIP_CALIB` | 跳过 D_probe 打分 / T1 阈值校准；默认都跑 |
| `SKIP_BASELINE_DIGEST=1` | 跳过 I8 的 `baseline_1440 + digest` 对照；Gate B 的 `beats_baseline_with_digest` 会记 `not_run` |
| `T1_STAGE1=1` | 拟合并应用证据层 stage-1 分类器（T1-B），默认 0 |
| `PROMPT_ABLATION=1` | 跑 T2 的 `system`/`top2`/`top4` 三个单调用变体并汇总 |
| `TWO_CALL=1` | 跑 T2 的 select-then-solve 两次调用 |
| `INIT_MODE=hypothesis\|mined` | 阶段 2 的初始库来源，默认 `hypothesis`（固定正交计划，CPU 可跑） |
| `USE_EXPLORE_IT1=1` | 阶段 2 之后插入 `library.explore`，产出含 `S0`/`A1` 的 `library_it1`（先测 it0 矩阵，产出 it1 后重测；旧格子复用缓存） |
| `NULL_CONTROL=1` | 阶段 3 之后跑 `coverage_val_null`，并让 Gate A 要求 `H1_vs_null` |
| `EVAL_SEEDS=a,b` | 阶段 6 的 `D_val` 评测跑多种子，量解码方差；额外种子写 `metrics_val_*_seed<b>.json`，每份 metrics 带 `seed_deltas`。测试集不接受多个种子（`run_split` 直接退出） |
| `METRIC_NORMS=0` | 阶段 1 不拟合 `metric_norm_stats.json`，digest 与 `sig` 回到未加水平门的相对变化；默认 1 |
| `CROSSFIT=0` | 阶段 3 不写 `router_fold{0,1}.json`，阶段 4 只用 D_tr \ D_probe（960 条）；默认 1，用满 1440 条 |
| `FALLBACK_POLICY=reject` | 阶段 4 恢复「primary 失败而 fallback 解对就丢弃」的旧规则；默认 `gt_rationalize` |

算法级验收按阶段接线：阶段 0.5 跑 V1/V2/V5，阶段 1 跑 V1，阶段 2 跑 V2，阶段 3 跑 V3+V5，阶段 4 跑 V4，阶段 5 跑 V5 复核，阶段 7/8 跑 V6。`SKIP_VALIDATION=1` 时必须在报告里说明。`check_lib_smoke.py` 会静态检查这条映射。

Gate A 不通过时脚本在判定后 `exit 0` 并打印原因，不进入训练。日志写在 `logs/aiops2022_lib_<profile>_<ts>.log`。

单独跑某一阶段：

```bash
python -m library.split --rollouts "<rollouts.jsonl>"
python scripts/checks/check_split_manifest.py --markdown results/lib/r0/split_check.md
python -m knowledge.eg_lite --fit-norm-stats \
    --manifest results/lib/r0/split_manifest.json --out results/lib/r0/metric_norm_stats.json
python -m knowledge.eg_lite --split train --out results/lib/r0/eg.jsonl \
    --norm-stats results/lib/r0/metric_norm_stats.json
python -m knowledge.signal_report 1 --eg results/lib/r0/eg.jsonl \
    --manifest results/lib/r0/split_manifest.json --out results/lib/r0/signal_report.json
python scripts/checks/check_digest_scale.py --run-dir results/lib/r0 --split val --strict
python -m library.build_initial_library --init-mode hypothesis --dry-run   # 只看计划，不写文件
python -m library.build_initial_library --init-mode hypothesis             # 五条正交计划
python -m library.typing_lite && \
    python -m library.build_initial_library --init-mode mined              # 旧的 GVM 路径
python -m library.coverage_runner --stage cover --split probe
python -m library.coverage_runner --stage cover --split val
python -m library.coverage_runner --stage null-cover --split val          # 步骤重排零模型
python -m library.gate_a --require-null-control                           # 缺 null 对照即不放行
python -m library.router_fit --library results/lib/r0/library_it1.json
python -m library.router_fit --run-dir results/lib/r0 --crossfit   # 假设路由 + 两折 router
python -m library.router_fit --run-dir results/lib/r0 --route-target coverage_ad  # 旧目标对照
python -m library.explore --stage explore               # 缺口样本上的自拟计划
python -m library.explore --stage add                   # ADD，必须另起进程
python -m library.diagnostics --split val               # 覆盖统计 + coverage_*.npz
python -m library.coverage_runner --stage ablation --library results/lib/r0/library_it1.json
python -m library.gate_a --library results/lib/r0/library_it1.json
python -m library.coverage_runner --stage digest-ab --variant digest-lite-4   # digest 隔离实验
```

Gate A 之后的阶段可单独重跑：

```bash
# S4：盲解 + GT 兜底 + A 类校验
python -m library.build_sft_targets --stage blind   --run-dir results/lib/r0 --model-path LLMs/Qwen3.5-9B
python -m library.build_sft_targets --stage targets --run-dir results/lib/r0 --model-path LLMs/Qwen3.5-9B

# S4 只重建目标行：盲解与 GT 输出已有缓存，不加载模型
python -m library.build_sft_targets --stage targets --run-dir results/lib/r0 --offline-cache
python scripts/checks/lib_validation.py --stage v4 --run-dir results/lib/r0

# S4 用满 D_tr 1440 条：[Select] 由另一折的 router_fold 给，样本外
python -m library.build_sft_targets --stage blind   --run-dir results/lib/r0 --crossfit
python -m library.build_sft_targets --stage targets --run-dir results/lib/r0 --crossfit \
    --fallback-policy gt_rationalize

# 库版评测集（文件名带 library_hash）
python -m library.eval_final --build-only --split val  --mode both
python -m library.eval_final --build-only --split test --mode self

# baseline_1440：同预算 self_disc 对照
python -m library.baseline_1440 --stage data
python -m library.baseline_1440 --stage eval --split val  --model <baseline-merged>
python -m library.baseline_1440 --stage eval --split test --model <baseline-merged>

# I8：同数据同预算，只在 prompt 里多一个 digest-lite-4 块
python -m library.baseline_1440 --stage data --with-digest --run-dir results/lib/r0 --profile 2gpu
python -m library.baseline_1440 --stage eval --split val --run-dir results/lib/r0 \
    --model <baseline-digest-merged>

# D_val：forced 与 self 两份
python -m library.eval_final --split val --mode both --model checkpoints/.../checkpoint-375-merged

# T1：D_probe 记录 class 概率，选阈值后应用
python -m library.eval_final --split probe --mode self --model <merged> --class-prob
python -m library.calibrate --probe results/lib/r0/preds_probe_self.jsonl \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl

# T1-B：证据层 stage-1 分类器
python -m library.stage1 --stage fit
python -m library.stage1 --stage apply \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl

# T2：库块位置 / 条数 / 两调用
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant system --class-prob
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant top2 --class-prob
python -m library.eval_final --split val --mode both --model <merged> --prompt-variant top4 --class-prob
python -m library.eval_variants --stage two-call --split val --model <merged> --class-prob
python -m library.eval_variants --stage summarize --split val

# 外循环 C
python -m library.build_sft_targets --stage rollouts --run-dir results/lib/r0 --model-path <pi_r>
python -m library.evolve --stage audit    --run-dir results/lib/r0
python -m library.evolve --stage propose  --run-dir results/lib/r0 --rollouts results/lib/r0/rollouts.jsonl --allow-merge-llm
python -m library.evolve --stage evaluate --run-dir results/lib/r0 --model-path <pi_r> --exp-prefix lib_2gpu_r1
python -m library.evolve --stage select   --run-dir results/lib/r0 --baseline-preds results/lib/r0/preds_val_self.jsonl

# Gate A-cascade：原 Gate A 失败后的新 gate（不覆盖旧判决）
python -m library.gate_cascade --run-dir results/lib/r0 --profile 2gpu

# 报告与 Gate B
python -m library.report --run-dir results/lib/r0

# 测试集：只在最终 checkpoint 定稿后跑一次
FINAL_TEST=1 python -m library.eval_final --split test --mode self --model <final-merged>
```

`--stage digest-ab` 只跑 group E、只改 digest 文本，用来判定 digest 改动。

A8/A9/A10 的独立入口（CPU 可测，不依赖 Gate A）：

```bash
# 评测集：库版 prompt + library_hash 文件名
python -m data.build_lib_eval_dataset --split val --mode both --limit 1
python -m data.build_lib_eval_dataset --split test --mode self

# S4：只看 prompt 计划，不生成
python -m models.build_ad_llm_library_dataset --stage plan --limit 5

# generated_answer.json → preds.jsonl + metrics
python -m evaluation.collect_preds \
    --dataset results/lib/r0/eval_data/aiops2022_lib_val_self_<hash8>.jsonl \
    --exp lib_2gpu_val_self --split val --mode self

# 只读诊断：per-type / per-date / 混淆矩阵（按 w_split 加权，并印出不加权对照）
python scripts/analysis/diagnose_lib_eval.py --preds results/lib/r0/preds_val_self.jsonl \
    --split-manifest results/lib/r0/split_manifest.json

# 口径复核：同一份 preds 的加权主口径与不加权对照
python -m library.metrics --preds results/lib/r0/preds_val_self.jsonl \
    --split-manifest results/lib/r0/split_manifest.json

# 配对 bootstrap：delta 分布按主口径（w_test 来自 manifest）
python -m library.bootstrap \
    --old results/lib/r0/preds_val_forced.jsonl \
    --new results/lib/r0/preds_val_self.jsonl \
    --split-manifest results/lib/r0/split_manifest.json

# 多种子 bootstrap：每次重采样同时抽窗口与种子，CI 含解码方差
python -m library.bootstrap \
    --old-seed-files "20261207=preds_val_forced_seed1.jsonl,20261208=preds_val_forced_seed2.jsonl" \
    --new-seed-files "20261207=preds_val_self_seed1.jsonl,20261208=preds_val_self_seed2.jsonl" \
    --split-manifest results/lib/r0/split_manifest.json

# MODE=lib：优先读 dataset 目录，其次读 LIB_RUN_DIR
MODE=lib LIB_RUN_DIR=results/lib/r0 SFT_DRY_RUN=1 \
    bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh pos1_neg6 aiops2022_ad_ati_lib_2gpu_r0

# P1 知识层（CPU）
python -m library.knowledge_rules --stage fit
python -m library.knowledge_rules --stage audit
python -m library.knowledge_rules --stage check-library

# P2 构造器/层控制（CPU，合成向量）
python -m library.evolve_p2 --selftest

# 库版 rationalization 拼装（保留 <think> 内的 [Select]/步骤行）
python -m models.rationalization_assemble \
    --input results/lib/r0/sft_train.jsonl --prompt-mode lib
```

`SFT_DRY_RUN=1` 只解析数据路径与参数，不启动 swift。

### 1.1 跨数据集迁移与未见故障（LOFO）

`scripts/pipeline/xfer_plan.py` 定义 6 个源模型（3 个跨系统源域、3 组 LOFO）和全部评测。提示词不含路由后验、不含 P1 规则卡、不含日历日期。

```bash
python scripts/pipeline/xfer_plan.py prep            # CPU：run dir、策略库、路由器、B0、评测提示词
python scripts/checks/check_xfer.py prep             # CPU：划分、库、路由器、配对提示词核查
python scripts/pipeline/xfer_plan.py s4 src25 ours   # GPU：S4 目标（ours | b3）
python scripts/checks/check_xfer.py s4 src25 ours    # 训练文本核查，不通过就不要训练
python scripts/pipeline/xfer_plan.py groups          # 评测分组
python scripts/pipeline/xfer_plan.py eval src25_ep2  # GPU：一组评测
python scripts/pipeline/xfer_plan.py report          # seen / unseen 汇总
```

训练沿用 `scripts/lora/Qwen3.5-9B-swift-nezha.sh`：`MODE=lib`、`LIB_TRAIN_DATA=<run>/sft_train_messages_text.jsonl`、`SFT_NAME=xfer_<源>_<ours|b3>`、`NUM_TRAIN_EPOCHS=2`、`SAVE_STRATEGY=epoch`、`MAX_LENGTH=49152`。评测组按该名字下的 `MERGED_ep1` / `MERGED_ep2` 找合并权重。

| 参数 / 变量 | 作用 |
|---|---|
| `LIB_NO_P1_CARD=1` | digest 只保留无监督信号摘要，S4 不写 `[Verify]` 行 |
| `build_initial_library --include-types / --exclude-types / --global-only / --out` | 按 `target_type` 取通用策略卡，或只留 `G` |
| `build_sft_targets --allowed-types` | 写进每条提示词的类别与策略空间 |
| `build_sft_targets --exclude-types` | 留出类样本不进 S4 / S5 |
| `build_sft_targets --shuffle-library` | 训练输入里非 `G` 卡片按样本打乱 |
| `library.eval_transfer` | 目标域 `D_test` 单次评测，输出 `metrics_test_self.json`（`w_split=1.0`） |
| `evaluate_qwen_models --anomaly-types` | 覆盖按文件名推断的标签集 |

路由器基线 B0 只在目标域类别与 `NORMAL` 之间取最高分，与大模型各组看到的类别清单一致。

迁移评测的固定设置，改动会让各组不可比：

| 设置 | 值 |
|---|---|
| thinking | 微调模型 `on`；基座模型 `off`，开启时它写满长度也不给答案 |
| `max_tokens` | 4096 |
| 重试 | `--max-rounds 12 --keep-invalid`；仍无法解析的样本计为无异常，数量记在指标的 `unparseable` |

`no_p1_card` 模式下，S4 的训练目标不允许提到参考标签，正常窗口的目标不允许带类型；违反的目标被丢弃。

跨系统的训练与评测都不使用 `metric_norm_stats.json`；LOFO 是同域实验，两端都用源域 `D_tr` 正常窗口拟合的统计量。`s4` / `eval` 的 `--limit` 试跑写到 `results/lib/_smoke/`。

#### 1.1.1 开放世界门控与难负例重训

`scripts/pipeline/open_world_plan.py` 沿用上面三组 LOFO 的划分和归一化统计量，需要先跑完 `xfer_plan.py prep` 和 LOFO 各组评测。`SRC` 取 `lofoa | lofob | lofoc`，加后缀 `_bal` 是正负 1:1 的训练集。

```bash
python scripts/pipeline/open_world_plan.py prep                   # CPU：证据、路由器、P1 规则、门控、D_val 审计
python scripts/pipeline/open_world_plan.py s4 lofoa               # GPU：S4 目标
python scripts/pipeline/open_world_plan.py check lofoa            # 训练文本核查，不通过就不要训练
python scripts/pipeline/open_world_plan.py eval lofoa 2 withcard  # GPU：检查点 1 | 2，nocard | withcard
python scripts/pipeline/open_world_plan.py zfix src25             # GPU：跨系统重测，src25 | src22
python scripts/pipeline/open_world_plan.py report                 # 各方案套门控后的汇总
python scripts/analysis/open_world_bootstrap.py                   # 配对 bootstrap
```

训练在 `check` 与 `eval` 之间，参数与 §1.1 相同，另设 `PER_DEVICE_BS=1 GRAD_ACCUM=8`，`SFT_NAME=ow_<SRC>`，训练文本在 `open_world_plan.py dir <SRC>` 打印的目录里。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `open_world_gate --quantile` | `99.5` | 正常包络的逐维分位数，只用 `D_tr` 正常窗口拟合 |
| `open_world_gate --tau-norm / --tau-ood` | `0.85 / 0.50` | 正常概率达到前者、包络超出量低于后者且无 P1 判别规则触发，才直接判正常 |
| `open_world_gate --tau-seen / --tau-ent` | `0.85 / 0.35` | 已见类高置信分支的概率下限和归一化熵上限 |
| `open_world_gate --stage combine --seen-confident-source` | `llm` | 高置信分支由大模型还是路由器回答 |
| `open_world_gate --no-envelope` | 关 | 消融：不用正常包络 |
| `build_sft_targets --skip-guard-normals` | 关 | 丢弃门控能拦下的正常窗口 |
| `build_sft_targets --guard-p-thr` | `0.85` | 上一项使用的正常概率阈值 |
| `build_sft_targets --max-normal-ratio` | 不限 | 按难度保留正常窗口，上限为异常数的倍数 |

注意：`--skip-guard-normals` 会让正常窗口只剩异常的约 5%，此时 `--max-normal-ratio 1.0` 不起作用。

#### 1.1.2 零重训诊断

依赖 §1.1.1 `prep` 产出的 `results/lib/ow_<tag>/`；`zfix_v2` 需要 `xfer_<SRC>_ours/MERGED_ep2` 指向的合并权重。

```bash
python scripts/pipeline/open_world_plan.py base_v2 lofoa   # CPU+GPU：重抽证据、重拟合门控、评测基座；lofoa | lofob | lofoc
python scripts/pipeline/open_world_plan.py base_v2 lofob --drop-injection-logs   # 对照：隐藏注入工具日志
python scripts/pipeline/open_world_plan.py zfix_v2 src25   # GPU：跨系统重测，src25 | src22
python scripts/analysis/open_world_v2_diag.py              # CPU：门控组合、对照与配对 bootstrap
```

| 参数 / 变量 | 默认值 | 作用 |
|---|---|---|
| `open_world_gate --max-dim-oof-fpr` | `0.02` | 正常包络丢弃跨日期块超标率高于此值的维度；`1.0` 关闭裁剪 |
| `LIB_DROP_INJECTION_LOGS` | `0` | 设为 `1` 时读取证据即删掉故障注入工具写的日志，摘要与提示词都看不到；`base_v2 --drop-injection-logs` 会设置它，输出到 `ow_v2_noinj_<tag>` |

#### 1.1.3 Route 2：干净折、新门控、归因与根因实体

环境变量由脚本设置（去注入日志、去日期、不含路由信息与 P1 规则卡）。输出在 `results/lib/r2/`，已有结果会跳过，删除对应输出即可重跑。`TAG` 是 `<数据集>__<留出类型>`，由 `routers` 列出。

```bash
P=scripts/pipeline/open_world_route2.py; A=scripts/analysis
python $P data aiops2022                     # CPU：证据图与归一化统计，四个数据集各一次
python $P router aiops2022__CPU              # CPU：不含留出类的路由器，约 20 s
python $P audit                              # CPU：注入残留、划分重叠、留出类泄漏
python $P scores val aiops2022__CPU          # CPU：路由概率与新颖度
python $P gcv aiops2022__CPU                 # CPU：按注入分组的折外结果，约 2 min
python $P arms val aiops2022                 # CPU：慢通道提示词；分组口径另需 arms train
python -m library.open_world_infer results/lib/r2/arms/val/aiops2022   # GPU：作答
python $P second val aiops2022               # CPU：成对比较与投票的第二轮提示词
python $P sft CPU named                      # CPU：归因训练文本
python $P cards-gen                          # CPU：自动卡片请求，作答后运行 cards-eval
python $P cards-eval val aiops2022
python $A/open_world_route2_gate.py --source gcv      # 选门控
python $A/open_world_route2_system.py select --source gcv   # 选融合规则
python $A/open_world_route2_final.py         # 冻结后的测试集对比与 bootstrap
python $A/open_world_route2_crossday.py extract aiops2021 2021-03-09   # 换天误报：抽取、score、multiday
```

注意：测试集提示词与分数只有在 `results/lib/r2/frozen.json` 写好选定方案后才会生成。样例见 `handoff/results/open_world_route2/frozen.json`。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `open_world_route2_gate.py --source` | `val` | `gcv` 用按注入分组的折外结果，选方案用它 |
| `open_world_route2_gate.py --max-loss` | `0.015` | 每个数据集允许的 AD F1 损失 |
| `open_world_route2_system.py --max-seen-loss` | `0.02` | 允许的已见类型正确率损失 |
| `open_world_infer --chunk / --stall-seconds` | `200 / 900` | 每多少行落盘一次；多久没有进展就以状态码 75 退出，重新运行会续跑 |

#### 1.1.4 Route 3：多天正常样本、样例相似度融合、只定位组件

依赖 §1.1.3 的 `results/lib/r2/` 数据、策略卡与换天抽取结果。输出在 `results/lib/r3/`，已有结果会跳过。

```bash
P=scripts/pipeline/open_world_route3.py; A=scripts/analysis
export LIB_OW_ROOT=r3
python $A/open_world_route2_crossday.py extract aiops2021 2021-03-07   # CPU：留作测试的新日期
python $P data aiops2021                     # CPU：多天正常样本，四个数据集各一次
python scripts/pipeline/open_world_route2.py router aiops2021__CPU     # CPU
python scripts/pipeline/open_world_route2.py gcv aiops2021__CPU        # CPU
python $P cards-eval val aiops2021           # CPU：train 与 val 各一次，再用 open_world_infer 作答
python $P entity val aiops2021               # CPU：组件提示词
python $P entity-sft CPU hint                # CPU：组件训练文本
python $A/open_world_route2_gate.py --source gcv --per-dataset   # 选门控
python $A/open_world_route3_system.py select # 选融合规则
python $A/open_world_route3_entity.py        # 选组件模型
python $P fresh aiops2021__CPU               # 冻结后：新日期误报；LIB_OW_ROOT=r2 再跑一次作对照
python $A/open_world_route3_system.py final  # 冻结后：测试集对比
```

注意：`fresh`、`cards-eval test`、`entity test` 与 `scores test` 需要先写好 `results/lib/r3/frozen.json`，样例见 `handoff/results/open_world_route3/frozen.json`。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `LIB_OW_ROOT` | `r2` | `results/lib/` 下的结果目录；`open_world_route3.py` 自动设为 `r3` |
| `open_world_route2_gate.py --per-dataset` | 关 | 每个数据集各选一个门控，以 AD F1 为目标 |
| `open_world_route2_gate.py --min-gain` | `0.08` | 与 `--per-dataset` 合用，未见召回至少比路由器高多少 |

#### 1.1.5 Route 4：跨系统小样本适应与 GRPO

依赖 §1.1.4 的 `results/lib/r3/data/`。输出在 `results/lib/r4/`，已有结果会跳过。`RUN` 的格式是 `<源>-<目标>-<方法>-k<次数>-s<种子>[-<变体>]`，例如 `25-21-grpo-k5-s0-lr20`；源与目标取 `25`、`22`、`21`、`nz`，`k0` 表示全部注入。

```bash
P=scripts/pipeline/open_world_route4_rl.py; A=scripts/analysis
RUN=25-21-grpo-k5-s0-lr20
python $P data aiops2021            # CPU：多天指标尺度，四个数据集各一次
python $P prompts aiops2021 pool    # CPU：工单提示词；dev 用于 aiops2022，test 需要 frozen.json
python $P source aiops2025          # CPU：源域训练文本，再用 xfer-sft.sh 训练
python $P stats                     # CPU：组内奖励差异
python $P adapt $RUN                # CPU：一次适应的训练文本
eval "$(python $P settings $RUN)"   # 起点模型、步数、学习率等变量
MODEL_PATH=$START GRPO_DATA=results/lib/r4/adapt/$RUN/train.jsonl MAX_STEPS=$STEPS \
  BETA=$BETA_KL LEARNING_RATE=$LR XFER_CALLER_PENALTY=$CALLER \
  bash scripts/lora/Qwen3.5-9B-swift-xfer-grpo.sh r4_$RUN    # GPU，swift 环境
python $P detect aiops2021 5 0 test # CPU：同一套工单的检测器
python $P audit                     # CPU：泄漏检查
python $A/open_world_route4_eval.py test      # 样本效率与配对差
python $A/open_world_route4_system.py test    # 端到端
python $A/open_world_route4_detector.py       # 指标尺度对比
```

注意：vLLM 与训练共用一张卡时推理引擎偶尔停住，日志长时间没有新步时需要重启该次训练。`handoff/results/open_world_route4/slurm/run.slurm` 会自动处理，并串起训练、合并和测试集作答。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `MAX_STEPS` | `60` | GRPO 步数；`settings` 按 k 给出 30、60、100、150、300 |
| `GROUP_SIZE` | `8` | 每条提示词的回答数 |
| `BETA` | `0.02` | KL 系数 |
| `LEARNING_RATE` | `1e-5` | GRPO 学习率；测试用变体 `lr20`，即 `2e-4` |
| `MAX_COMPLETION` | `384` | 回答 token 上限 |
| `XFER_CALLER_PENALTY` | `0.2` | 选中上游调用方的扣分 |
| `XFER_TYPE_REWARD` | `0.5` | 类型正确的得分 |

#### 1.1.6 Route 5：改名训练与多路融合

依赖 §1.1.5 的 `results/lib/r4/`，包括源域模型、`cont` 的适配器和检测器。输出在 `results/lib/r5/`，已有结果会跳过。`RUN` 的格式是 `<源>-<目标>-<配方>-k<次数>-s<种子>`，配方为 `cont` 或用 `_` 连接的 `bal`、`ren`、`star`、`rep`、`nrm`。`held` 是工单之外的留出注入，`test` 是 `D_test`，需要 `frozen.json`。

```bash
P=scripts/pipeline/open_world_route5.py; A=scripts/analysis
RUN=25-21-ren-k5-s0
python $P prompts aiops2021 held     # CPU：原提示词与 8 份改名副本
python $P hints aiops2021            # CPU：只有配方 star 需要
python $P detect aiops2021 5 0 held  # CPU：路由器得分；test 直接读 Route 4 的结果
python $P features aiops2021 pool    # CPU：组件特征；D_test 用 test
python $P rank aiops2021 held        # CPU：组件排序器
python $P types aiops2021 held       # CPU：类型分类器
python $P adapt $RUN                 # CPU：一次适应的训练文本
eval "$(python $P settings $RUN)"    # 起点模型、轮数、学习率
MODEL_PATH=$START DATA=results/lib/r5/adapt/$RUN/train.jsonl EPOCHS=$EPOCHS LEARNING_RATE=$LR \
  bash scripts/lora/Qwen3.5-9B-swift-xfer-sft.sh r5_$RUN    # GPU，swift 环境
python $P audit                      # CPU：泄漏检查
python $A/open_world_route5_eval.py held --recipes cont,ren   # 归因
python $A/open_world_route5_baselines.py held                 # 与两个更强的基线比较
python $A/open_world_route5_system.py held                    # 端到端
```

| 常量 | 默认值 | 作用 |
|---|---|---|
| `HELD_WINDOWS` | `3` | 每次留出注入最多取的窗口数 |
| `VIEWS` | `8` | 每个窗口的改名副本数 |
| `RIDGE` | `30` | 组件排序器与类型分类器的岭系数 |
| `SURE` | `0.85` | 训练排序器时工单类型的概率 |
| 融合权重 | `0.6` | 写在解码器名里：`all+r0.6+e0.6+t0.6` |

#### 1.1.7 Route 6 Stage 0：采样开销、解耦融合与事件级基准（CPU）

直接复用 `handoff/results/open_world_route4/` 与 `handoff/results/open_world_route5/` 归档预测运行，输出至 `handoff/results/open_world_route6/stage0_summary.json`；在持有原始 `results/lib/r5/` 的远端机器上加 `--raw-r5-root` 可补算 `N = 3, 5, 9` 精确子采样曲线。

```bash
python -m baselines.eval_utils --selftest
python scripts/analysis/open_world_route6_stage0.py --selftest
python scripts/analysis/open_world_route6_stage0.py \
    --out handoff/results/open_world_route6/stage0_summary.json
# 远端补齐 N={3,5,9}
python scripts/analysis/open_world_route6_stage0.py \
    --raw-r5-root results/lib/r5 \
    --out handoff/results/open_world_route6/stage0_summary.json

# Baseline 1：Nezha（ESEC/FSE 2023），独立实现在 baselines/nezha/
python -m baselines.data_adapter --selftest
python -m baselines.nezha --selftest
python scripts/analysis/open_world_route6_nezha.py --all

# Baseline 3：BARO（FSE 2024）与 TraceRCA（IWQoS 2021），独立实现在 baselines/baro/ 与 baselines/tracerca/
python -m baselines.baro --selftest
python -m baselines.tracerca --selftest
python scripts/analysis/open_world_route6_baseline3.py --selftest
python scripts/analysis/open_world_route6_baseline3.py --all

# Baseline 4：免微调 Few-Shot RAG + SOP Agent（Qwen3.5-9B），独立实现在 baselines/rag_sop/
python -m baselines.rag_sop --selftest
python scripts/analysis/open_world_route6_rag_sop.py --selftest
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/open_world_route6_rag_sop.py --select-held
python scripts/analysis/open_world_route6_rag_sop.py --prep-test
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/open_world_route6_rag_sop.py --infer-test --files cot,cot-draws --max-num-seqs 160
CUDA_VISIBLE_DEVICES=1 python scripts/analysis/open_world_route6_rag_sop.py --infer-test --files views --max-num-seqs 160
python scripts/analysis/open_world_route6_rag_sop.py --eval-test

# Baseline 2：DiagFusion / Eadro 关系图注意力网络，独立实现在 baselines/diagfusion/
python -m baselines.diagfusion --selftest
python scripts/analysis/open_world_route6_diagfusion.py --selftest
CUDA_VISIBLE_DEVICES=0 python scripts/analysis/open_world_route6_diagfusion.py --audit --select-held --eval-test --device cuda:0
```

### 1.2 七个阶段

| 阶段 | 内容 | 资源 | 何时自动跳过 |
|---|---|---|---|
| ① | 全量 context evidence 抽取 | CPU，2–8 h | `dataset/data/context_evidence/<tag>_sampled/<variant>/` 已存在 |
| ② | 一致性校验 + 采样（122B） | GPU，4–8 h | 同上 |
| ③ | 数据合成（9B 自发现） | GPU，1–6 h | `*_no_train.jsonl` 和 `*_no_test.jsonl` 已存在 |
| ④ | rationalization 拼装 | CPU，几分钟 | `*_messages_text.jsonl` 已存在 |
| ⑤ | zero-shot 基线评测 | GPU，每模型 1–3 h | `SKIP_ZEROSHOT=1`（默认） |
| ⑥ | LoRA SFT + merge | GPU，约 2 h | `SKIP_SFT=1` |
| ⑦ | 评测 merged 模型 | GPU，约 12 min–3 h | `SKIP_EVAL=1` |

自动跳过只看产物在不在，不需要手动加 `SKIP_*`。产物路径与格式见 [data.md](data.md)。

### 1.3 常用开关

```bash
# 跳过某个 GPU 阶段
SKIP_SFT=1 bash scripts/pipeline/aiops2021_pipeline.sh
SKIP_EVAL=1 bash scripts/pipeline/aiops2021_pipeline.sh

# 重跑
FORCE_EXTRACT=1 ...    # 重跑 ① ②
FORCE_BUILD=1 ...      # 重跑 ③
SKIP_ZEROSHOT=0 ...    # 打开第 ⑤ 阶段

# 资源与实验命名
GPU_IDS=0,1
TEST_POSITIVE=1 TEST_NEGATIVE=6
SFT_NAME=myexp
SFT_CHECKPOINT=checkpoint-375
PER_DEVICE_BS=1 GRAD_ACCUM=8
```

### 1.3 推荐训练配置

```bash
PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh
```

- 全局 batch 仍是 `1 × 2 GPU × 8 = 16`，375 步、`checkpoint-375` 都不变
- `bs=1` 消除 batch 内 padding（平均样本 8.8k，但 bs=4 时要 pad 到批内最长 20k+）
- 显存只用约 26 GB / 96 GB

判据：**prompt 长度 p99/p50 > 2 用 `PER_DEVICE_BS=1`，否则用更大的 batch**。实测：

| 数据集 | min | p50 | p90 | p99 | 推荐 |
|---|---|---|---|---|---|
| aiops2021 | 7142 | 8847 | 12396 | 26763 | `PER_DEVICE_BS=1 GRAD_ACCUM=8` |
| aiops2022 | 3735 | 11404 | 12004 | 12602 | `PER_DEVICE_BS=4 GRAD_ACCUM=2`（默认） |

先量再跑：

```bash
python scripts/checks/measure_prompt_tokens.py --dataset <tag> --source evidence
```

---

## 2. 数据模式（消融）

`MODE` 是环境变量，pipeline 据此选择构建脚本、数据文件名、rationalization 格式和 checkpoint 目录：

```bash
# 主结果
bash scripts/pipeline/aiops2021_pipeline.sh

# 消融：只改一个环境变量
MODE=free bash scripts/pipeline/aiops2021_pipeline.sh
MODE=full bash scripts/pipeline/aiops2021_pipeline.sh
MODE=ad   bash scripts/pipeline/aiops2021_pipeline.sh
```

| 模式 | 构建脚本 | 分析步骤 | 输出 |
|---|---|---|---|
| `ad` | `models.build_ad_llm_dataset --prompt-mode ad` | 人工写死 5 步 | Explanation + `<class>`，**无类型识别** |
| `full` | `models.build_ad_llm_dataset --prompt-mode full` | 人工写死 5 步（按模态） | + `<type>` |
| `free` | `models.build_ad_llm_dataset --prompt-mode free` | 自适应 | + `<type>` |
| `self_disc` | `models.build_ad_llm_self_discovery_dataset` | 从模型采样中挖出 | Step-by-step + Explanation + `<class>` + `<type>` |

`MODE` 会连带影响 4 处，互不覆盖：

| 受影响 | self_disc | free | full |
|---|---|---|---|
| 构建器 | self-discovery builder | `build_ad_llm_dataset --prompt-mode free` | `--prompt-mode full` |
| 数据文件 | `<tag>_self_disc_llm_*` | `<tag>_free_llm_*` | `<tag>_full_llm_*` |
| checkpoint | `<tag>_ad_ati_self_disc/` | `<tag>_ad_ati_free/` | `<tag>_ad_ati_full/` |
| rationalization | `free` | `free` | `full`（固定 5 步） |

`SFT_NAME` 默认由 `TAG + MODE` 派生：

```text
checkpoints/Qwen3.5-9B-swift/<tag>_ad_ati_<MODE>/
```

优先级：位置参数 `$2` > 环境变量 `SFT_NAME` > 自动派生。

`MODE=ad` 只输出 `<class>`，评测会自动只算二分类指标，不能和另外三个模式放在同一张表里比。

各 pipeline 的默认模式：

| 数据集 | 默认模式 |
|---|---|
| aiops2021 | `self_disc` |
| aiops2022 | `free` |
| aiops202203 | `free` |
| aiops2025 | `self_disc` |
| nezha | `full` |
| aiops2022_4class | `self_disc`（4 类） |

---

## 3. LoRA SFT

pipeline 第 ⑥ 阶段会调用对应的训练脚本；也可以单独跑：

```bash
bash scripts/lora/Qwen3.5-9B-swift-aiops21.sh [VARIANT] [SFT_NAME]
bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh  [VARIANT] [SFT_NAME]
bash scripts/lora/Qwen3.5-9B-swift-aiops2203.sh
bash scripts/lora/Qwen3.5-9B-swift-aiops25.sh
bash scripts/lora/Qwen3.5-9B-swift-nezha.sh
```

### 3.1 训练参数

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODE` | 各脚本默认 | 选择 `<tag>_<mode>_llm_..._messages_text.jsonl` |
| `SFT_NAME` | `<tag>_ad_ati_<MODE>` | 优先级：`$2` > env > 派生 |
| `MODEL_PATH` | `LLMs/Qwen3.5-9B` | 基座 |
| `PER_DEVICE_BS` / `GRAD_ACCUM` | `4` / `2` | 全局 batch = `bs × 2 GPU × ga`，保持 16 |
| `MAX_LENGTH` | `32768` | 必须覆盖 prompt + target，否则样本被丢弃 |
| `NUM_TRAIN_EPOCHS` | `3` | 2000 样本 / 全局 batch 16 ≈ 375 步 |
| `ATTN_IMPL` | 自动 | 有 flash-attn 用 `flash_attn`，否则 `sdpa` |
| `LIGER` | `true` | fused cross-entropy，省几十 GB 显存 |
| `GROUP_BY_LENGTH` / `PACKING` | `false` | `PACKING` 需要 flash-attn |
| `MAX_STEPS` | 未设置 | 冒烟测试，例如 `MAX_STEPS=5` |
| `RESUME_FROM` | 未设置 | 例如 `checkpoint-125` |

### 3.2 断点续训

`save_steps 125`。标准 2000 条训练集、全局 batch 16 时是 **375 步**，会保存 `checkpoint-125 / 250 / 375`。4 分类 1800 条训练集是 **339 步**，保存 `checkpoint-125 / 250 / 339`；`aiops2022_4class_pipeline.sh` 会自动选择最新的 checkpoint 去 merge 和评测，不需要手改 `SFT_CHECKPOINT`。Ctrl+C 安全：

```bash
# 中断
pkill -f "swift/cli/sft.py"

# 从第 125 步继续
RESUME_FROM=checkpoint-125 bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh
```

续训要求 checkpoint 保留：

```text
checkpoint-125/
├── optimizer.states.pt     ← 优化器状态
├── scheduler.pt            ← 学习率调度器
├── trainer_state.json      ← global_step / epoch
└── adapter_model.safetensors + adapter_config.json + args.json
```

`scripts/maintenance/archive_and_shrink.sh --strip-optimizer` 会删掉前三个文件，之后**不能再续训**，只能从头训或合并后评测。

---

## 4. 评测

### 4.1 pipeline 自动评测

第 ⑦ 阶段自动完成：合并 LoRA → 评测 → 写结果。无需额外操作。

### 4.2 通用评测入口

```bash
bash scripts/eval/run_eval.sh <tag> <mode> [额外参数...]
```

| 想评测 | 命令 |
|---|---|
| aiops2022 free 的 SFT 后模型 | `bash scripts/eval/run_eval.sh aiops2022 free` |
| aiops2021 self_disc 主结果 | `bash scripts/eval/run_eval.sh aiops2021 self_disc` |
| 基座 zero-shot | `MODEL=LLMs/Qwen3.5-9B bash scripts/eval/run_eval.sh aiops2022 free` |
| 中间 checkpoint | `SFT_CHECKPOINT=checkpoint-250 bash scripts/eval/run_eval.sh aiops2022 free` |
| 改采样参数 | `bash scripts/eval/run_eval.sh aiops2022 free --temperature 0.6 --batch-size 64` |
| 只打印命令 | `bash scripts/eval/run_eval.sh aiops2022 free --dry-run` |

可覆盖变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `VARIANT` | `pos1_neg6` | 测试集变体 |
| `MODEL` | `checkpoints/Qwen3.5-9B-swift/<tag>_ad_ati_<mode>/checkpoint-375-merged` | `LLMs/Qwen3.5-9B` 即基座 |
| `SFT_NAME` | `<tag>_ad_ati_<mode>` | checkpoint 目录名 |
| `SFT_CHECKPOINT` | `checkpoint-375` | 用哪个步数 |
| `EXP` | 自动 | `results/zero-shot/` 下的输出目录名 |
| `GPU_IDS` | `0,1` | |

### 4.3 路径速查

```text
测试集: dataset/data/aiops_align/<tag>/<variant>/<tag>_<mode>_llm_Qwen3.5-9B_1000_no_test.jsonl
merged: checkpoints/Qwen3.5-9B-swift/<tag>_ad_ati_<mode>/<checkpoint>-merged
结果:   results/zero-shot/<exp>/
```

例（aiops2022 + free）：

```text
dataset/data/aiops_align/aiops2022/pos1_neg6/aiops2022_free_llm_Qwen3.5-9B_1000_no_test.jsonl
checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_free/checkpoint-375-merged
```

### 4.4 评测参数

| 参数 | 说明 |
|---|---|
| `--model` | 本地路径；`LLMs/Qwen3.5-9B` 为基座 |
| `--thinking-mode on/off` | 必须和 SFT 目标格式一致（本流程用 `on`） |
| `--batch-size` | 默认 128，也作为 `max_num_seqs` |
| `--max-model-len` / `--max-tokens` | 覆盖 `config/llm_context_limits.yaml`；merged 模型走 `defaults` |
| `--temperature` / `--max-rounds` | 格式不合法时升温重试，默认 6 轮后报错 |
| `--seed` | 采样种子，默认 `20261207`，写进 `run_config.json` 与每条 `generated_answer.json` 记录 |
| `--exp` | 输出目录名，不同实验必须区分 |

`--temperature 0` 走贪婪解码：此时 `top_p` 固定 1.0、`top_k` 固定 -1，nucleus 与截断参数不参与。格式重试会把温度抬 `--rerun-temperature-step`（默认 0.05），被接受那条的温度与种子逐样本记在 `generated_answer.json` 的 `sampling_temperature` / `sampling_seed` 里；`run_config.json` 记的是启动参数。库版的 gate 评测从 profile 读 `eval.temperature`（0.0）、`eval.top_p`（1.0）、`eval.seed`（20261207），并在命令行显式传 `--seed`。

**输入上限 = `max_model_len - max_tokens`**（默认 65536 − 16000 = 49536）。超了直接抛异常，不会静默截断。先量：

```bash
python scripts/checks/measure_prompt_tokens.py --dataset <tag> --source evidence --n 30
```

### 4.5 结果判读

`results/zero-shot/<exp>/`：

| 文件 | 内容 |
|---|---|
| `result.json` | tp/fp/fn/tn、precision/recall/f1/accuracy、`anomaly_type_*`、`format_retry_*` |
| `generated_answer.json` | 每题原始输出 + `attempt_count` + `num_tokens` + `sampling_temperature` + `sampling_seed` |
| `run_config.json` | 本次运行完整参数 |
| `run_<时间戳>.log` | 日志 + `[WRONG PREDICTIONS]` 错例 |

判读顺序：

1. `result.json` 的 `f1` / `recall` / `anomaly_type_macro_f1`，**别只看 accuracy**（测试集负样本 6/7，“全判正常”也有 0.857）
2. `format_retry_samples` ≠ 0 → SFT 的 `MAX_LENGTH` 可能截断了 assistant 尾部
3. `generated_answer.json` 的 `num_tokens` 接近 `max_tokens` → 输出被截断
4. `run_*.log` 的 `[WRONG PREDICTIONS]` → 逐类分析
5. 需要更细的分层诊断时：

```bash
python scripts/analysis/diagnose_self_disc_eval.py --run results/zero-shot/<exp>
```

---

## 5. 常用工作流

```bash
# 冒烟 → 正式跑
bash scripts/checks/smoke_test.sh
PER_DEVICE_BS=1 GRAD_ACCUM=8 bash scripts/pipeline/aiops2021_pipeline.sh

# 在已有数据集上做消融
MODE=free bash scripts/pipeline/aiops2021_pipeline.sh
MODE=free SFT_NAME=aiops2021_free_seed2 bash scripts/pipeline/aiops2021_pipeline.sh

# 只重训，不重跑数据
SKIP_BUILD=1 bash scripts/pipeline/aiops2022_pipeline.sh

# 只重新评测
SKIP_SFT=1 bash scripts/pipeline/aiops2022_pipeline.sh
SFT_CHECKPOINT=checkpoint-250 bash scripts/eval/run_eval.sh aiops2022 free

# 续训
RESUME_FROM=checkpoint-125 bash scripts/lora/Qwen3.5-9B-swift-aiops22.sh

# 基座 vs 训练后，单卡评测
MODEL=LLMs/Qwen3.5-9B GPU_IDS=0 bash scripts/eval/run_eval.sh aiops2022 free
GPU_IDS=0 bash scripts/eval/run_eval.sh aiops2022 free

# 2022 四分类（去掉 POD_FAILURE）
bash scripts/pipeline/aiops2022_4class_pipeline.sh
```

失败时脚本返回非零，可以用 `&&` 串联。`run_eval.sh --dry-run` 只打印命令。

---

## 6. Discovery 阶段参数

只用于 `MODE=self_disc`，由 `models/build_ad_llm_self_discovery_dataset.py` 读取：

| 变量 | 默认 | 说明 |
|---|---|---|
| `DISCOVERY_MAX_NEW_TOKENS` | `16384` | 8192 会在 `</think>` 前截断，看起来像格式错误 |
| `FINAL_RATIONALE_MAX_NEW_TOKENS` | `8192` | Step 6 输出预算 |
| `PATTERN_MINING_MAX_NEW_TOKENS` | `4096` | Step 5 输出预算 |
| `DISCOVERY_GENERATION_BATCH_SIZE` | `48` | 每次 vLLM 的 prompt 数；`n=4` 时是 192 条序列 |
| `MAX_GENERATION_ATTEMPTS` | `10` | 每阶段重试上限 |
| `DISCOVERY_ON_FAIL` | `auto` | `auto` / `abort` / `partial` |
| `DISCOVERY_MAX_FAILED_RATIO` | `0.02` | `auto` 下失败样本占全数据集比例上限 |
| `DISCOVERY_COT_MAX_WORDS` | `8` | CoT Path 每步词数；实体名长时设 `12` |

调参影响和失败现象见 [verification_checklist.md](verification_checklist.md) 与 [operations.md](operations.md)。

---

## 7. 退出码与日志

- 每个脚本失败时返回非零，方便 `&&` 串联
- pipeline 日志写到 `logs/<tag>_<mode>_pipeline_<时间戳>.log`
- 统计结果写 `results/`；只把结论性报告汇总到 `docs/analysis/`
- 训练日志由 ms-swift 输出，同时被 `tee` 到 `logs/`
