# 数据层与文件格式

本文说明数据放在哪、每层文件是什么、如何命名、四种模式如何映射到文件。环境准备见 [setup.md](setup.md)，运行命令见 [run.md](run.md)。

---

## 1. 目录契约

物理位置在数据盘，仓库内是软链：

```text
物理：      /root/autodl-tmp/dataset/...
访问：      /root/autodl-tmp/proj/Self-Discovery/dataset/...
            └────────────── 软链 ──────────────┘
```

`scripts/setup/autodl_setup.sh` 创建：

```bash
ln -sfn "$DATA_ROOT/dataset" "$REPO_ROOT/dataset"
```

验证：

```bash
cd /root/autodl-tmp/proj/Self-Discovery
ls -la dataset          # dataset -> /root/autodl-tmp/dataset
readlink -f dataset     # /root/autodl-tmp/dataset
```

写文件时用哪个路径都行（同一份），但**代码只认仓库根下的相对路径**，所以命令必须在仓库根执行。

### 1.1 完整布局

```text
/root/autodl-tmp/dataset/                        ← 物理根（= 仓库里的 dataset/）
│
├── data/                                        ← 流水线产物（代码自动创建）
│   ├── context_evidence/
│   │   ├── aiops2021/                           ← ① 全量证据（--mode full）
│   │   └── aiops2021_sampled/pos1_neg6/         ← ② 采样 + 一致性校验
│   │       ├── aiops2021_trace_evidence_sample_2000_train.jsonl
│   │       ├── aiops2021_trace_evidence_sample_1000_test.jsonl
│   │       └── aiops2021_trace_evidence_consistency_candidates.jsonl
│   └── aiops_align/                             ← ③④ 数据集
│       └── aiops2021/pos1_neg6/
│           ├── aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_train.jsonl
│           ├── aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_train_messages.jsonl
│           ├── aiops2021_self_disc_llm_Qwen3.5-9B_2000_no_train_messages_text.jsonl
│           └── aiops2021_self_disc_llm_Qwen3.5-9B_1000_no_test.jsonl
│
├── AIOps_Challenge_2021/                        ← 原始数据（重跑 ① 才需要）
│   ├── groundtruth.csv
│   └── data/2021-06-01/{metric,log,trace}/*.csv
├── AIOps_Challenge_2022/
├── AIOps_Challenge_2022train/                   ← aiops202203 使用
├── AIOps_Challenge_2025/
└── nezha/
```

### 1.2 三个坑

| 坑 | 后果 | 正确做法 |
|---|---|---|
| 仓库里建真实 `dataset/` 目录（不是软链） | 打包上传会带走它并覆盖服务器软链，数据看起来“消失” | 本地不要有 `dataset/`；服务器用 `autodl_setup.sh` 建软链 |
| 从其他目录执行命令 | `FileNotFoundError: config/datagen_config.yaml` | `cd` 到仓库根 |
| 把数据放 `/root/...` 系统盘 | 30 GB 写满 | 一律放 `/root/autodl-tmp/` |

`python scripts/checks/check_prepared.py --dataset aiops2021` 会打印根目录真实路径（内部 `.resolve()` 会穿过软链）。

---

## 1.9 库版产物布局

库版流水线的产物全部在 `results/lib/r<round>/`，不进 `dataset/`：

```text
results/lib/r0/
├── run_meta.json            profile / git sha / 库 hash / test_eval_calls / w
├── split_manifest.json      sample_id / date / type / split / rollout / normal_weight
├── split_check.md           20 条硬门
├── metric_norm_stats.json   每个 metric_name 的 D_tr NORMAL med_val / p90_val / scale_floor
├── eg.jsonl                 sig（15 维）+ digest 源 + lookahead 行，1800 行；行上的 split 字段全是 train
├── signal_report.{json,md}  两阶段信号效用，按 split_manifest 过滤后只含 D_tr 1440 行
├── typed_rollouts.jsonl     步骤模态标注
├── library_it0.json         初始库：G + H_NORM/H_CPU/H_MEM/H_NET/H_DISK（`--init-mode hypothesis`）
├── library_stats.json       构建记录：`init_mode`、计划文本、渲染 token 与告警
├── library_it1.json         R2 库（+ A1 与常驻 S0），含 applicability_pred 与覆盖字段
├── coverage_{probe,val}.jsonl   CoverageRecord 逐格记录
├── coverage_{probe,val}_null.jsonl  步骤重排零模型（`--stage null-cover`，与真矩阵同样本同形态）
├── coverage_{probe,val}.npz     S[m,x] 矩阵视图（NaN = 无记录）
├── library_diagnostics_val.json 覆盖统计 + PRUNE 顺序
├── router.json              heads + guard + τ + 维度名 + route_target / target_by_strategy
├── router_fold{0,1}.json    crossfit 路由：在另一折上拟合，路由本折（阶段 4 --crossfit 用）
├── rules.json / rules_audit.md   normal_guard + applicability(m) 与审计
├── r0_choice.json           冻结的 best-single
├── ablation.json            五组四元组（含 n_val_rows 与 R0）
├── exploration.jsonl / exploration_report.json   S0 自拟计划与 ADD
├── digest_{ab,bootstrap}_*.json  digest 候选判定
├── preds_digest_*.jsonl / preds_group_*.jsonl    逐样本预测
├── gate_a.md / gate_a_verdict.json
├── gate_a_cascade.md / gate_a_cascade_verdict.json / cascade_preds.jsonl
├── archive/ablation_digest-lite-1/  B2 重跑前的消融与 Gate A 快照
├── subset_ceiling_analysis.json  缩小库规模的上界分析
├── eg_test.jsonl           测试集 EG（阶段 9 首次构建后缓存）
├── blind_rollouts.jsonl    S4 盲解逐次输出（含 prompt / ad_correct / valid / errors）
├── rollouts.jsonl          每轮 ADD 素材（π_r，T=1.0）
├── sft_train.jsonl         每样本一条目标：input / output / select_primary / source；input 是部署形态（无标签块、无 forced 预填）
├── sft_train_messages_text.jsonl  SFT 输入（占位符已填）
├── sft_stats.json          来源、分支、产量线、select 分布与 input_mode
├── eval_data/aiops2022_lib_{split}_{mode}[_{variant}]_{hash8}.jsonl  库版评测集
├── preds_{val,test}_{forced,self}[_{variant}].jsonl / metrics_{val,test}_{mode}[_{variant}].json
├── preds_probe_self.jsonl / metrics_probe_self.json        T1 阈值选择集
├── calibration.{json,md} / preds_*_calibrated.jsonl         T1 冻结阈值与校准结果
├── t2_ablation_val.{json,md} / two_call_val.json            T2 汇总
├── rounds/r{r}/candidates/{id}/   每个候选的 coverage/router/S4/S5/D_val
├── rounds/state.json       轮次、接受/回滚、停止原因
├── rules_audit_r{r}.json   规则审计（D_probe）
├── rules_disabled.json     被停用的规则
├── knowledge_rules.{json,md} / knowledge_rules_audit.{json,md} / knowledge_rules_check.json
│                           P1 necessary/discriminative 规则与 D_val 审计
├── baseline_1440/          同预算 self_disc 对照：train_1440、aiops2022_baseline_val_360、
│                           aiops2022_baseline_test_972、preds_{val,test}、metrics_{val,test}
├── baseline_1440_digest/   I8 对照：同数据同预算，prompt 多一个 digest-lite-4 块
│                           baseline_stats.json 记 with_digest / digest_version
├── report.md / gate_b.md / gate_b_verdict.json
└── checks/v*.md              算法级验收
```

库版评测集的文件名必须带 `library_hash` 前 8 位；`eval_data/*_meta.json` 记录 `block_order=eval`、`select_mode`、分支占比与 prompt token 估计。T2 变体在文件名里多一段 `system|top2|top4`；system 变体的数据集行带 `system` 字段，评测器把它拼成 system message。`preds_*.jsonl` 的 `class_prob` 是最终 `<class>` 位置的 `P(A|A or B)`，只在 `--class-prob` 时写入，缺失记为 `null`。

独立入口：`python -m data.build_lib_eval_dataset` 生成 `eval_data/`，`python -m models.build_ad_llm_library_dataset` 生成 S4 文件，`python -m evaluation.collect_preds` 把 `generated_answer.json` 转成 `preds_*.jsonl`。三者都复用 `library.eval_final` / `library.build_sft_targets`，不另写格式。

**`sample_id` 的定义**：现有划分没有 id 字段，取 `hash(window_start, traces)`。`window_start` 在 1800 行里有 1 个重复，渲染出的 trace 块把那一对分开，因此拼接后唯一。

**`eg.jsonl` 的行内容**：`signature`（15 维）、`dimension_names`、`signals`（每信号的 `value` / `extras` / `entity` / `metric_name` / `evidence_ids` / `digest_line`）、`lookahead_line` 与 `lookahead_series_id`。`extras` 在拟合了 `metric_norm_stats.json` 时额外带 `floored_z`、`above_normal_median`、`level_gate_admitted`、`normal_med_val`、`normal_p90_val`、`scale_floor`。`source`（原始证据）不序列化，所以 lookahead 必须在建 `eg.jsonl` 时算好写进行里。

**`eg.jsonl` 的 `split` 字段不可信**：它由 1800 行训练池构建，每行都写 `split: train`，其中 360 行属于 `D_val`。凡是读 `eg.jsonl` 的统计都要先过 `load_eg_split(eg, manifest)` 或 `tag_splits(graphs, manifest)`，再只保留 `split == "train"` 的行；`signal_report.json` 的 `split_scope` 记录所用 manifest、剔除数与 D_val 交集（必须为 0）。V1 的 `signal_report_no_val_leak` / `signal_report_matches_d_tr` 检查这一点。

**`metrics_*.json` 的 `illegal_types`**：`pred_type` 不在 `{CPU, MEMORY, NETWORK, DISK, None}` 的行数与分布，schema `{"count", "rate", "on_anomaly_count", "by_label"}`。评测器侧同义字段是 `result.json:illegal_type_count` / `illegal_type_counts`。它不改变四元组与 4 类 ATI 分母（IMP-018）。

**`split_manifest.json` 里的 `normal_weight`**：由 `D_test` 实测标签算一次（`857/115 = 7.452174`），全流程只有这一个 `w_test`。被评集合的权重是 `w_split = w_test × n_pos_split / n_neg_split`，`metrics_*.json` 的 `effective_normal_weight` 记的就是它（`D_val` 5.961739、`D_test` 1.0）。`metrics_*.json` 的 `primary` 是按 `w_split` 加权的四元组，`unweighted` 是不加权对照，`precision` 随主口径，`normal_fpr = FP/(FP+TN)`。

---

## 2. 四层数据

| 层 | 路径 | 一行是什么 | 产生方式 | 重建代价 |
|---|---|---|---|---|
| ① 证据 | `context_evidence/<tag>/` | metrics（含 `<ts><ts/>` 槽位）/ logs / traces / label | `--mode full` | 2–8 h CPU |
| ② 采样 | `context_evidence/<tag>_sampled/<variant>/` | 同上，已过一致性过滤 | `--mode sampled` | 4–8 h GPU |
| ③ 合成 | `aiops_align/<tag>/<variant>/*_no_train.jsonl` | `{input, output(完整 CoT), label, timeseries}` | 数据合成 | 3–6 h GPU |
| ④ 拼装 | 同目录 `*_messages*.jsonl` | `{messages:[user,assistant]}` | `rationalization_assemble` | 几分钟 CPU |

### 2.1 三件套是链式的

```text
*_no_train.jsonl                    ← ③ 的产出（带 CoT 的 output）
   │  rationalization_assemble（纯 CPU）
   ├─> *_no_train_messages.jsonl          保留 <ts><ts/> 占位符 + timeseries
   └─> *_no_train_messages_text.jsonl     ← SFT 真正吃这个
```

| 手上有什么 | 要做什么 |
|---|---|
| `*_messages_text.jsonl` | 什么都不用做 |
| 只有 `*_no_train.jsonl` | 跑一次 ④（几分钟 CPU），`check_prepared.py` 会打印命令 |
| 什么都没有 | 跑 ③（GPU 3–6 h） |

`--prompt-mode` 的选择：原始 output **固定 5 步用 `full`，步数可变用 `free`**。

---

## 3. 文件命名

```text
{数据集}_{prompt_mode}_llm_{生成模型}_{样本数}_{编码方式}_{split}.jsonl
```

例：

```text
aiops2021 · self_disc · Qwen3.5-9B · 2000 · no · train
```

`Qwen3.5-9B` 只是 slug（= `dataset_llm_path` 的 basename）。**文件内容一致时重命名/软链即可**，代码只看路径。

注意：builder 按**实际行数**命名。2022 删除 POD_FAILURE 后是 `1800` / `972`，不是 `2000` / `1000`。`scripts/data/pick_dataset_file.py` 会按标签集合选择正确文件，避免训练到旧的 5 分类数据。

---

## 4. 中间文件格式

| 文件 | 何时产生 | 一行是什么 | 代码位置 |
|---|---|---|---|
| `<tag>_trace_evidence_sample_2000_train.jsonl` | ② | `{label, metrics, logs, traces, timeseries, window_*}` | `load_context_records` `:1597` |
| `.<tag>_..._discovery_work.jsonl.tmp` | Step 1 | 同上 + `rationale_candidates: [4 条原始文本]` | `build_discovery_work_path` `:1629` |
| `<tag>_..._cluster_selection.json` | Step 4 | `CotClusterSelection` 的 JSON | `save_cluster_selection` `:1643` |
| `<tag>_..._optimized_pattern.json` | Step 5 | `{optimized_path, optimized_steps}` | `save_optimized_pattern` `:1664` |
| `<tag>_..._2000_no_train.jsonl` | Step 6 | `{input, output, label, timeseries}` | `build_output_path` `:1616` |
| `<tag>_..._1000_no_test.jsonl` | Step 7 | 同上但 `output=""` | 同上 |
| `..._messages_text.jsonl` | ④（`models/rationalization_assemble.py`） | `{"messages":[user, assistant]}` | 不在主文件 |

`.tmp` 是**断点续跑的关键**：`find_reusable_discovery_dataset()` `:1731` 会在重启时复用它，`count_existing_jsonl_samples()` `:1699` 计数后跳过已完成样本。

---

## 5. 模式矩阵

### 5.1 代码支持

| 模式 | 构建脚本 | 检测 | 类型识别 |
|---|---|---|---|
| `ad` | `models.build_ad_llm_dataset --prompt-mode ad` | ✅ | ❌ |
| `full` | `models.build_ad_llm_dataset --prompt-mode full` | ✅ | ✅ |
| `free` | `models.build_ad_llm_dataset --prompt-mode free` | ✅ | ✅ |
| `self_disc` | `models.build_ad_llm_self_discovery_dataset --dataset <tag>` | ✅ | ✅ |
| `skill_disc` | MindLog v2 另一条线，**本仓库无对应模块** | ✅ | ✅ |

`BUILD_SPECS` 覆盖 5 个数据集（aiops2021 / aiops2022 / aiops202203 / aiops2025 / nezha）。评测脚本会自动识别任务类型：`input` 里含 `3. Anomaly Type Identification:` 就评分类，否则（`ad` 模式）只评二分类检测。

### 5.2 模板差异

| mode | 分析步骤 | 输出格式 |
|---|---|---|
| `ad` | 人工写死 5 步（判定标准→理解遥测→跨模态证据链→过/漏检→定论） | Explanation + `<class>`，**无类型识别** |
| `full` | 人工写死 5 步（trace→metric→log→归并→最终核查） | Explanation + `<class>` + `<type>` |
| `free` | 不写死，让模型自适应 | 同上 |
| `self_disc` | 从模型自己的采样里挖出的最优路径 | Step-by-step + Explanation + `<class>` + `<type>` |

### 5.3 各数据集默认模式

| 数据集 | 默认模式 |
|---|---|
| aiops2021 | `self_disc` |
| aiops2022 | `free` |
| aiops202203 | `free` |
| aiops2025 | `self_disc` |
| nezha | `full` |

Drive 的 `aiops_align/aiops2021/` 里同时有 `skill_disc / self_disc / full / free`，但没有 `ad`，说明 `ad` 是早期版本，未进最终实验。

---

## 6. 预处理流程

`preprocessing/` 覆盖 AIOps2021、AIOps2022、AIOps2022-03、AIOps2025 和 Nezha。原始格式不同，但流程一致：

```text
读取原始数据 → 按 trace 抽取上下文 → 清洗证据 → 校验并采样
```

### 6.1 按 trace 抽取

1. 按日期读取原始 trace、metric、log 和 ground truth
2. 将一条完整 trace 作为一个样本，用 trace 的开始/结束时间作为检测窗口
3. 根据 trace 中的 span 找到相关服务、Pod 或节点，只抽取这些实体在窗口附近的指标和日志；指标保留窗口前后少量数据用于判断趋势
4. 将 trace 的时间和实体与故障标注匹配：匹配到故障标为异常，记录异常类型、受影响实体和故障时间；否则标为正常

### 6.2 清洗

指标：

- 统一时间戳、时区、实体名和数值格式
- 删除空值、单点、静态配置、全零或几乎不变化的低信息指标
- 合并时间/值完全相同的重复序列，折叠同类指标

日志：

- 只保留与 trace 实体和时间相关的日志
- 清理 UUID、动态 ID、冗余字段和过长内容
- 同一时间段内重复/相似日志聚合，保留次数、严重级别和关键异常信息

### 6.3 一致性校验与采样

全量证据生成后，先过采样候选记录，再用验证模型判断指标和日志是否支持当前标签。只有验证响应有效且证据与标签一致的记录才进入最终采样。

### 6.4 采样规则

- 固定随机种子 `42`
- 训练 `2000` 条，测试 `1000` 条
- 测试集异常:正常 = `1:6`
- AIOps 训练集异常:正常 = `1:1`
- 异常样本在各类型间均匀抽取，兼顾日期、故障阶段和调用拓扑
- 同一次故障注入产生的样本只进入 train 或 test 之一

采样后可以用下面的脚本检查分布和泄漏：

```bash
python scripts/data/analyze_dataset_distribution.py --dataset aiops2022
```

---

## 7. 数据集来源

原始数据可从分享的 Google Drive 获取，放在仓库根（实际是数据盘）。也可以直接使用别人预处理好的 `context_evidence/` + `aiops_align/`，跳过 ①②③④：

```bash
python scripts/checks/check_prepared.py --dataset aiops2021
```

它会打印从第几步开始、缺什么、补齐命令是什么。

## 正常窗口的日期分布

aiops2021 的正常窗口全部来自 2021-03-04，aiops2022 全部来自 2022-05-01，aiops2025 来自 2025-06-06 与 06-07，nezha 来自 4 天；故障分布在 4–17 天。用单天正常样本训练的检测器会把“换了日期”当作异常。`results/lib/r3/data/<数据集>/` 是 aiops2021 与 aiops2025 的多天版本，生成方式见 [run.md](run.md) §1.1.4。
