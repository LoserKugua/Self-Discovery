# Evolving Meta-CoT Library：实现方案与进度

> 本文件是**工作文档**：开头是进度与待办，下面只保留还没做完部分的规格。
> 已实现的要求在 [docs/README.md](docs/README.md) 里可追溯，正文不再重复。

---

## 0. 进度与待办

### 0.1 当前位置

**P0 lite 的两卡训练闭环已跑完；Gate A 失败、E→D 级联 gate 通过、Gate B 失败。**

| 项 | 结果 |
|---|---|
| H1 库有增量 | **通过**：`Δad_f1 +7.89pp`、`Δati_macro_f1 +21.14pp`，`P(Δ>0)=1.000`。覆盖表仍是 `digest-lite-1`，见下方说明 |
| H2 路由可学 | 不通过：`Δad_f1 −9.56pp`、`Δati_macro_f1 −7.17pp`（`P=0.047 / 0.045`） |
| H3 增益来自库 | 不通过：`Δad_f1 −25.28pp`、`Δati_macro_f1 −30.89pp`（`P=0.000`） |
| Gate A | **失败**；E→D 级联的新 gate **通过**（独立记录，见 §0.2 C1） |
| Gate A-cascade | **通过**：级联 `ad_f1 71.86pp`、`ati_macro_f1 54.21pp`；H3c 对 E `+7.30/+4.22pp`，H2c 对 A `+23.02/+27.95pp` |
| L0.5 | 完成：S4 692/960 目标、库版 SFT、`baseline_1440`、D_val forced/self |
| L0.6 | 完成 1 轮：`no_candidate`，0 个接受轮次 |
| L0.7 / Gate B | 报告与测试集一次完成；**Gate B 失败**，测试集 `ad_f1 30.70pp` vs baseline `67.39pp` |
| T1 两段判定 | **方案 A 无增益**（`tau=0.0601`，self `+0.15pp`，`P=0.544`）；**方案 B 只改善 AD**（self `+5.00pp`，`P=0.979`，ATI `−5.00pp`），未过四元组谓词 |
| T2 库块消融 | **`system` 与 `top2` 在 D_val self 过四元组谓词**：`system +4.06/+8.04pp`（`P=0.933/0.967`），`top2 +2.39/+10.81pp`（`0.820/0.998`）；`top4` 也过；两次调用 `72.21→76.74pp` |

H1 的 `R0(sim)` / `R_oracle(sim)` 来自覆盖矩阵，矩阵在 `digest-lite-1` 下生成；B2 只按 §1 的要求把五组消融重跑到 `digest-lite-4`，因此 H2/H3 已对齐当前默认，H1 未重估。两套数字都写在 `docs/analysis/lib_p0_lite_gate_a.md`。

判决与证据：`docs/analysis/lib_p0_lite_gate_a.md`。

本轮 `results/lib/r0/` 与 `checkpoints/` 已按清理要求删除；下面出现的 results 路径是产物约定，不是现存文件。数字与结论保留在 `docs/analysis/lib_p0_lite_gate_b.md`。

### 0.2 已完成，正文已折叠

| 原章节 | 内容 | 追溯位置 |
|---|---|---|
| §1 验证边界、数据使用纪律 | 五行边界表、四条硬规则 | `docs/library.md` §4、§10；代码 `knowledge/eg_lite.assert_no_val/assert_no_test`、`library/coverage.load_coverage(allow_val=)`、`library/enforce.TestEvalGuard` |
| §3.1 profile | 2 卡预算、自动检测、global batch | `config/lib_2gpu.yaml`、`library/profile.py`、`docs/library.md` §2 |
| §3.2 阶段 0/0.5/1–3 | 划分硬门、V 回放、EG、初始库、覆盖+路由+规则 | `scripts/pipeline/aiops2022_library_pipeline.sh`、`docs/library.md` §3、§6、§7、§8 |
| §3.4 缓存与产物 | 缓存键全字段、产物清单、`run_meta` 必填项 | `library/prompts.prompt_cache_key`、`docs/data.md` §1.9、`docs/library.md` §9 |
| L0.1 工程骨架 | profile、模块骨架、CPU smoke | `scripts/checks/check_lib_smoke.py`（12 项）、`scripts/checks/check_split_manifest.py`（20 项） |
| L0.2 EG-lite | 8 个信号、`sig`、digest、两阶段信号报告 | `knowledge/signals.py`、`knowledge/eg_lite.py`、`knowledge/signal_report.py`、`docs/library.md` §6 |
| L0.3 初始库 | 类型化、分组挖掘、`G` 常驻、覆盖字段 schema | `library/typing_lite.py`、`library/build_initial_library.py`、`library/gvm.py`、`docs/library.md` §8.1 |
| L0.4 覆盖+路由+规则+消融 | `CoverageRecord`、`p_m`、`τ_route` 扫描、`normal_guard`、五组实跑、Gate A | `library/coverage*.py`、`library/router*.py`、`library/rules.py`、`library/ablation.py`、`library/gate_a.py`、`docs/library.md` §7、§8 |
| A5 / A6 | ADD/MERGE/PRUNE 算子、规则审计、接受谓词、`n_cand` 校正、Pareto 选优 | `library/evolve.py`；`docs/library.md` §8.2；`docs/improvements.md` IMP-003 |
| A7 | 阶段 4/6/8/9 入口：S4 目标、D_val/测试集评测、报告与 Gate B | `library/build_sft_targets.py`、`library/eval_final.py`、`library/report.py`；`docs/library.md` §8.2 |
| A11 | pipeline 的 V 阶段映射：阶段 3 V3+V5、阶段 4 V4、阶段 5 V5 复核、阶段 7/8 V6 | `scripts/pipeline/aiops2022_library_pipeline.sh`；`check_lib_smoke.py:check_pipeline_validation_mapping` |
| B2 | 用 `digest-lite-4` 重跑五组消融，并把 Gate A 更新到当前默认 | `results/lib/r0/ablation.json`、`gate_a_verdict.json`；旧产物在 `results/lib/r0/archive/ablation_digest-lite-1/`；`docs/analysis/lib_p0_lite_gate_a.md` §7.3 |
| L0.5 | S4 + S5 + `baseline_1440` + D_val 双形态 | `results/lib/r0/sft_*`、`baseline_1440/`、`metrics_val_*`；`docs/analysis/lib_p0_lite_gate_b.md` §1–2 |
| L0.6 | 外循环 1 轮：rollouts、propose、select | `results/lib/r0/rollouts.jsonl`、`rounds/r1/`、`evolve_log.jsonl`；`docs/analysis/lib_p0_lite_gate_b.md` §3 |
| L0.7 | Gate B 与测试集一次 | `report.md`、`gate_b_verdict.json`、`test_metrics.json`、`bootstrap_test.json`；`docs/analysis/lib_p0_lite_gate_b.md` §4–5 |
| A8 | 独立 CLI：`data/build_lib_eval_dataset.py`、`models/build_ad_llm_library_dataset.py`、`evaluation/collect_preds.py`、`scripts/analysis/diagnose_lib_eval.py` | 薄封装 `library.eval_final` / `library.build_sft_targets`；`docs/run.md` §1.0 |
| A9 | `MODE=lib`：从 `LIB_RUN_DIR` 读 S4 产物，数据目录 glob 优先 | `scripts/lora/Qwen3.5-9B-swift-aiops22.sh`；`SFT_DRY_RUN=1` 可验证解析 |
| A10 | `--prompt-mode lib`：保留 `<think>` 的 `[Select]`/步骤行，校验 1/2/3 三段 | `models/rationalization_assemble.py`；`--selftest` |
| C1 | Gate A-cascade：E→D 级联（E 判 NORMAL 才调完整库）；H2c/H3c 预注册并判定 | `library/gate_cascade.py`；`config/lib_*.yaml: cascade/gates_cascade`；`results/lib/r0/gate_a_cascade_verdict.json`；`docs/analysis/lib_p0_lite_gate_a.md` §10 |
| T1 | 两段判定：class 概率阈值（无增益）与证据层 stage-1（AD 增益、ATI 下降） | `evaluation/evaluate_qwen_models.py` 的 `--class-prob`；`library/calibrate.py`、`library/stage1.py`；`docs/improvements.md` IMP-008；`docs/analysis/lib_p0_lite_t1_t2.md` |
| T2 | 库块位置/条数消融与两次调用：`system`/`top2`/`top4` 在 D_val self 过谓词 | `library/prompts.py`、`library/eval_final.py --prompt-variant`、`library/eval_variants.py`；`docs/improvements.md` IMP-009；`docs/analysis/lib_p0_lite_t1_t2.md` |
| §5 V1–V6 | 六条算法级验收 | `scripts/checks/lib_validation.py`，产物 `results/lib/r0/checks/v*.md` |
| digest 的五个版本 | 候选拆分与接受判定 | `docs/improvements.md` IMP-002、`docs/analysis/lib_p0_lite_gate_a.md` §7 |

### 0.3 待完成

P0 lite 已完成；T1/T2 已落地并实测，见 §0.8。

### 0.3.1 维护规则

- 一项做完：从 §0.3 移到 §0.2，并在「追溯位置」写清 `docs/` 的哪一节与哪个文件承载它。
- 一项的规格在正文里已无用处：正文删除，只留 `docs/` 指针；本文件不重复 `docs/` 的推导与参数表。
- 判定数字变化（例如用新的 digest 版本重跑 Gate A）：同时改 §0.1 与本文件里引用该数字的地方，
  并把新的产物路径写进 `docs/analysis/`。

### 0.4 Gate B 失败后的位置

P0 lite 已经跑完，结论是**库版 SFT 不如同预算的普通 self_disc 基线**：D_val self 71.93pp vs 89.39pp，测试集 30.70pp vs 67.39pp。外循环第 1 轮 `no_candidate`。按方案停在 lite，不继续加库条目/调路由；下一步是 P1 知识层（实体级归因、`discriminative`、跨模态印证）。P1/P2 的 CPU 基础设施已经落地，但规则 gate 与 P2 gate 未过。

### 0.5 下一步的走法

| 走法 | 内容 | 依据 |
|---|---|---|
| P1 知识层（下一步） | 用 `library/knowledge_rules.py` 的 CPU 规则做实体级 `discriminative`；当前 DISK 的 z 规则在 D_val 精度 0.607，CPU/MEMORY 无规则 | §6 |
| P2 演化加强 | `library/evolve_p2.py` 的层控制与算子进入真实库演化；依赖 P1 与 P0 最终库 | §7 |
| 收尾（已完成） | B2 + A11 + L0.5–L0.7 已完成；Gate B 失败，结果见 `docs/analysis/lib_p0_lite_gate_b.md` | §1、§5 |

**E→D 级联**（先跑 digest-only，E 判 NORMAL 时才调完整库）已实现并判定：`library/gate_cascade.py` 写 `gate_a_cascade_verdict.json`，H2c/H3c 均通过，H3c 对 E 为 `+7.30pp ad_f1 / +4.22pp ati_macro_f1`（`P=0.999/0.998`），H2c 对 A 为 `+23.02pp / +27.95pp`。这是**新的预注册 gate**，原 Gate A 仍 FAIL；pipeline 需 `CASCADE_GATE=1` 才继续到 L0.5。运行时级联属于 P0 的「未验证 Switch」边界，报告必须声明。详见 `docs/analysis/lib_p0_lite_gate_a.md` §10。


### 0.6 两卡闭环的实际耗时

| 阶段 | 实际耗时 |
|---|---|
| S4 盲解（960×2，2048 tokens） | 约 22 min |
| S4 GT 兜底（539 条） | 约 49 min |
| 库版 SFT（692 目标，132 步） | 约 62 min |
| D_val forced / self | 各约 7 min |
| `baseline_1440` SFT（1440 目标，270 步） | 约 126 min |
| `baseline_1440` D_val / 测试集 | 约 7 / 18 min |
| 外循环 rollouts / propose | 约 19 / 3 min |
| 测试集库版（batch 8） | 约 28 min |

总计约 7 h 20 min（含一次测试集 SIGKILL 重试）。

### 0.7 Gate B 失败分析

**结论：库版模型不是“漏检”，而是把大量 NORMAL 判成异常。**

| split | 库版正确 | baseline 正确 | 库版独有正确 | baseline 独有正确 | 库版 FP | baseline FP |
|---|---|---|---|---|---|---|
| D_val | 239/360 | 327/360 | 19 | 107 | 116/200 | 12/200 |
| test | 489/972 | 882/972 | 27 | 420 | 475/857 | 68/857 |

- NORMAL 误报率在 D_val 和测试集都约 55–58%，baseline 只有 6–8%。这不是测试集分布漂移，而是库版模型的决策边界整体偏“异常”。
- 库版异常召回并不差：D_val 上 FN 只有 5（baseline 21），测试集 FN 只有 8（baseline 22）。F1 低是因为 FP 把 precision 压到 0.184。
- forced 也有同样问题：D_val forced FP 64、precision 0.689；self FP 116、precision 0.572。库块本身就会抬高误报，不只是 `[Select]` 没学会。
- `select_agree` self 只有 0.1201；forced 77.60pp、self 71.93pp，内化选择损失 5.67pp，但 forced 仍比 baseline 低 11.79pp。
- per-type：库版测试集 CPU recall 0.517（baseline 0.897）、DISK 0.143（0.571），MEMORY 0.828（0.621）、NETWORK 0.586（0.345）。库版把 MEMORY/NETWORK 拉高，但 CPU/DISK 明显退化。
- S4 只有 692 条目标，是 baseline 1440 的 48%；A 类校验拒绝 268 条，blind 拒绝率 0.5126。数据量不足会同时伤害校准和类型稳定性。

因此 Gate B 失败的主因按影响排序：① NORMAL 误报/校准；② 库块 prompt 的干扰；③ S4 目标数量与质量；④ `[Select]` 没内化；⑤ 类型相关的 strategy 覆盖（DISK/CPU）。

T1/T2 对这一排序的修正（完整数字见 `docs/analysis/lib_p0_lite_t1_t2.md`）：

- 误报不是低置信度行。模型对每行都近似确定（D_probe 只有 13 个不同概率值，`B ≤0.0601`、`A=1.0`），阈值校准只能动 0.15pp。换证据层 stage-1 后 AD +5.00pp（`P=0.979`）、FP 86→53，但类型通道掉 5pp，说明**误报与类型通道要分开修**。
- 库块干扰是 prompt 形态问题，不是库内容问题。同一个 checkpoint 只把库块移到 system 段，self 就 `+4.06pp ad_f1 / +8.04pp ati_macro_f1`（`P=0.933/0.967`），FP 86→54；压缩到 top-2 把 ATI 提到 68.07。S4/SFT 不变。
- `two_call` 说明模型自己的 `[Select]` 与冻结路由只有 1/358 一致，但按模型选择 forced 后从 72.21 升到 76.74；`[Select]` 没内化仍是独立问题。

### 0.8 TODO（按优先级）

T1/T2 已完成并实测，不再列在这里；结果与后续在 §0.7、`docs/analysis/lib_p0_lite_t1_t2.md`。下一步先固定 `system` 在测试集跑一次，再决定 type-only 二段。

| # | 改进 | 依据 | 预计 |
|---|---|---|---|
| T3 | 提高 S4 目标数量与 A 类通过率：top_k=4、修复截断/缺步、允许显式 `fallback_success` 单独统计；目标数接近 1440 | 归档 692/960，重建 596/960；blind 拒绝 0.5126 |
| T4 | 让 `[Select]` 内化：在 SFT 目标里混入 self 形态，或用拒绝采样/DPO 对 primary 选择做偏好优化 | 重建 r0 self `select_agree=0.0028`；two-call 模型选择与路由 1/358；self −6.33pp vs forced |
| T5 | 按类型补 strategy：DISK/CPU 的 strategy 覆盖与类型条件；把 P1 的 `discriminative` 做到实体级 | 测试集 DISK recall 0.143、CPU 0.517 |
| T6 | 跑测试集冻结对照组 A–E、R0、R_argmax、R_full、R_oracle | Gate B 第 4 条 `not_run` |
| T7 | 补 `contam` 两版、B 类忠实性检查 | P0 边界未验证 |
| T8 | P2 层控制与算子进入真实演化 | P2 gate 未跑 | P1 后 1–2 h CPU |
| T9 | P3 RLVR（暂缓）：先做框架调研；2 卡若做 G=4、减步数 | 4 卡方案已删，2 卡未评估 | 调研 1–2 天；训练待评估 |

---

## 1. lite 要回答的问题与判据


| 假设 | 含义 | 判据（不通过就停） |
|---|---|---|
| **H1 库有增量** | K 条 strategy 的 best-of-K 明显高于最好的单条 | **在 D_val 上**（查表模拟，两边同表）：R_oracle(sim) 与 R0(sim) 的四元组对比，`ad_f1 ≥ +0.05` 且 `ati_macro_f1 ≥ +0.05`（5 个百分点）。否则库没有信息增量 |
| **H2 路由可学** | 不看标签也能把样本送到对的那条 | **在 D_val 上**（实跑）：完整路由（guard + abstain→G + 候选 fallback，**不执行切换**）vs best-single，`ad_f1 ≥ +0.02` 且 `ati_macro_f1 ≥ +0.02`，且 `ad_acc / ati_acc 下降 ≤ 0.005`。否则只能做 oracle，方法不成立 |
| **H3 增益来自库而非 digest** | EG digest 本身就是漏检的主要解药 | **在 D_val 上**：消融组 D（库+路由+digest）vs 组 E（无库+digest），`ad_f1 ≥ +0.02` 且 `ati_macro_f1 ≥ +0.02`。否则重心转到证据层，库降级为副产品 |

验证边界（忠实性 / 深度 / 知识约束 / Switch / S0 五项不验证）见 `docs/library.md` §10。
数据使用纪律的四条硬规则见 `docs/library.md` §4，代码里以 `assert_no_val` / `assert_no_test` / `TestEvalGuard` 强制。

**指标纪律**（仍然约束 L0.5–L0.7 的每一张表）：

- **不存标量目标。** 报告固定输出四元组 `(ad_f1, ad_acc, ati_acc, ati_macro_f1)`，
  任何 gate、算子接受、外循环接受都写成四元组谓词。代码里 `J` / `J_val` / `delta_J` / `objective`
  这类命名由 `check_lib_smoke.py` 用 AST 静态禁止。
- **单位统一 0–1**：阈值与指标以 0–1 存储（`0.05` = 5 个百分点），配置项带 `_abs` 后缀；
  只有报告展示层转百分数（`xx.x pp`）。
- **两种 AD 口径，不许混用**：
  - **主口径 = 不加权**（所有 Gate、接受谓词、Pareto 排序只用这一版）：在**完整 split（含 NORMAL）**
    上按 `utils/metrics.compute_binary_classification_metrics` 算，`library/metrics.py` 在非加权分支
    里逐位断言一致。这样才能与历史基线（F1 0.7188 / P 0.6525）直接对照。
  - **副口径 = 加权 AD**（只回答"按测试集真实代价对齐后还剩多少"，不进任何 gate）：
    `w = n_neg / n_pos`，乘到 NORMAL 样本贡献的计数上，因此只影响 FP 与 acc。
    `w` 由阶段 0 从 `D_test` 实测标签算一次（`857/115 = 7.452174`）并写进 `run_meta.json`；
    **D_val 用同一个 `w`，不许 D_val 取 1:6、test 取 7.45**。历史基线也要用同一 `w` 重算，
    否则加权版不给结论。
  - `ati_acc` / `ati_macro_f1`：只在**真实异常样本**子集上算，公式与现有实现逐字一致
    （GT 为异常的样本上，4 类各算 per-label F1 再对 4 类取算术平均；不许改成"只在出现的类上平均"）。
  - `oracle_coverage`：两个口径都报（全量 / 正样本子集），正样本子集只回答"异常样本有多少能被某条
    strategy 解出"，**不得用它代替 AD-F1**。
- 统一接受谓词（lite 版）：`Δad_f1 ≥ min_f1_gain_abs 且 Δati_macro_f1 ≥ min_f1_gain_abs 且
  Δad_acc ≥ −max_other_drop_abs 且 Δati_acc ≥ −max_other_drop_abs`（默认 0.005 / 0.005），
  即"两个 F1 都要略有提升，另外两个不显著下降"；
  **并且两个 F1 各自的配对分层 bootstrap `P(Δ > 0) ≥ min_prob_gain`（默认 0.8，见 §5 V3）**。
- **多候选怎么选（禁止平均值）**：先用接受谓词过滤出合格候选集，再在合格集上做 **Pareto 支配判定**
  （四维逐维比较）；若存在唯一非支配候选则接受它；若多个互不支配，按固定次级准则排序：
  ① `ati_macro_f1` 高者优先 → ② `ad_f1` 高者优先 → ③ 路由可分性（OOF AUC）高者优先 →
  ④ 改动更小者优先（MERGE/PRUNE 优先于 ADD，编辑步数少者优先）→ ⑤ 仍平局则**拒绝**（不做随机选择，保证可复现）。
  禁止用加权和/平均值做排序。
- 每次报告除四元组外必须给：per-type recall（4 类）、NORMAL 误报数与 precision、per-date 指标、
  oracle coverage（两个口径）。
- **`contam` 标记本轮不落地**（`contam_tagged: false`）：现有分析里"30.3% 的负样本有单类型信号 > 50z"
  只是诊断结论，没有可复现的打标口径。P0 报告里必须写明"contam 两版未做"，
  **不许**自己临时定一个阈值就当成两版报告；这条留到下一轮和证据层一起修。
- **Gate 阈值预注册**：所有 gate 阈值在正式跑之前写进 `config/lib_*.yaml: gates`，跑完不许改。
- **多重比较**：Gate A 的 H1/H2/H3 各自预注册、各判一次，不做校正。**外循环的候选选择必须校正**：
  第 r 轮实际评估 `n_cand` 个候选时，接受要求
  `P(Δ > 0) ≥ 1 − (1 − min_prob_gain)/n_cand`（`min_prob_gain=0.8`，6 个候选 → 0.967）。
  报告写明每轮实际候选数与校正后的门槛。
- **测试集纪律**：外循环内部**只跑 D_val**；测试集只在整个 phase 的最终 checkpoint 确定后跑**一次**，
  且必须对应**最终被接受的那个 checkpoint**；测试集不参与算子选择、不调阈值、不决定继续还是停止。

**证据可分性是独立风险**，已在 L0.2 判过：`D_tr` 上 CPU 0.832、MEMORY 0.880、DISK 0.777、NETWORK 0.819
（`edge.latency`），四个类型都有可分信号。NETWORK 与历史 0.548 的差别来自旧口径丢了 istio 边，
见 `docs/analysis/lib_p0_lite_gate_a.md` §5。真正的瓶颈不是可分性而是实体归因（`docs/improvements.md` IMP-002）。

---

## 2. Phase 总览

状态：P0 lite 已完成（Gate B 失败）；P1/P2 的 CPU 基础设施已落地，正式 gate 未过。

| Phase | 一句话 | 训练 | 规则 | 演化 | GPU 成本（2 卡） | Gate |
|---|---|---|---|---|---|---|
| **P0 lite** | 端到端闭环：库 + 路由 + S4/S5 + **外循环 C** | SFT ×(1+R) | normal_guard + applicability(m) | ADD / MERGE / PRUNE | 实测约 7.3 h | V1–V6 + Gate A + Gate B（已判，失败） |
| **P1 知识层** | necessary / discriminative + 实体归因 + 边信号 | SFT ×1 | + 视结果 | 不变 | 9–12 h | 加了之后过 §1 接受谓词（见 §6） |
| **P2 演化加强** | SPLIT / MUTATE / CARD / RESCOPE + **层控制（d≤3）** | 无 | 用 P1 | 7 算子 | 5–8 h 每轮 | 演化后按 §1 接受谓词**严格优于** P0（见 §7） |
| **P3 RLVR（暂缓）** | 先做框架调研；2 卡若做必须 G=4、步数相应减少，不在 P0/P1 之前启动 | RL | 用 P1 | 不变 | 未评估 | 过 §1 接受谓词（见 §8） |

**P0 lite 细分**（外循环 C 是重点，放在 L0.6）：

| 子阶段 | 内容 | 成本（2 卡） |
|---|---|---|
| L0.1 | 工程骨架：profile 自动检测、pipeline.sh、模块骨架、CPU 侧 smoke | 0.5 天 CPU |
| L0.2 | EG-lite（简化）+ 节点/边信号独立开关 + 信号效用报告 | 0.5–1 天 CPU |
| L0.3 | 初始库 L0：模态粗类型 + 复用 GVM 挖掘（挖掘调 LLM：每组 1 次，约 4–8 组 → 0.2–0.5 h） | 0.5 天 CPU + 0.2–0.5 h GPU |
| L0.4 | 覆盖矩阵（D_probe ∪ D_val）+ 路由 + applicability/normal_guard + 五组消融（全部实跑）→ **Gate A** | 6–9 h |
| L0.5 | S4（盲解 top-k 全额生成 + GT 兜底 + 校验）+ S5 SFT（含 `baseline_1440`）+ **D_val 双形态评测** | 实测约 3.5 h |
| L0.6 | **外循环 C**：rollouts → 覆盖重估 → ADD/MERGE/PRUNE → 规则审计 → S4/S5 → D_val 评测 → 接受判据 | 每轮 4–6 h（本轮 no_candidate 约 22 min） |
| L0.7 | 报告：四元组 + S4 趋势 + 误差分解 + 规则审计结论 → **Gate B** → **最终测试集评测（仅一次）** | 0.5 天 |

成本是粗估（盲解与 rollouts 是大头）。P0 合计 = L0.1–L0.3 + L0.4 + L0.5 + R×L0.6 + L0.7，
`max_rounds=2`；若 Gate B 在第 1 轮就过，按实际轮次报。
**第一次必须先跑 `DRY_RUN=1` 按实测吞吐校准**，dry run 覆盖阶段 0–8（含一次极小的 SFT）；
`DRY_RUN=1` 时 `per_device_bs=1`、20 个样本、`MAX_STEPS=5`，单卡即可跑通全链路。

---

> 状态：L0.1–L0.4 完成；L0.5 起被 Gate A 挡住。逐项状态见 §0。

---

## 3. 工程骨架

§3.1 profile、§3.4 缓存与产物已实现，正文折叠，追溯见 §0.2。本节只留还需要照着做的部分：
§3.2 pipeline 的阶段与关键约定、§3.3 文件分工现状、§3.5 编码约定。

### 3.2 pipeline 的阶段与关键约定

- `PROFILE=$(python -m library.profile --print)`，所有阶段统一 `--profile "$PROFILE"`。
- **阶段 0 的划分一致性校验（硬门）**：生成 `split_manifest.json`，每条记录
  `sample_id / date / anomaly_type / split / rollout_file / rollout_count`。
  集合定义（互斥关系必须与这里的⊎/⊆一致）：

  | 集合 | 含义 | 与其它集合的关系 |
  |---|---|---|
  | `train_pool` | 原始训练池 1800（1000 NORMAL + 4×200） | `train_pool = D_tr ⊎ D_val`（**D_val 从 train_pool 切出**） |
  | `D_tr` | 真正用于训练/挖掘的 1440 | `⊂ train_pool`，`⊃ D_probe` |
  | `D_probe` | 480 子集 | `⊆ D_tr`（**不是独立集**，不参与互斥检查） |
  | `D_val` | 验证集 360（200 NORMAL + 4×40） | `⊂ train_pool`，`D_val ∩ D_tr = ∅` |
  | `D_test` | 测试集 972（115 正 / 857 负） | 与 `train_pool` 整体互斥 |
  | `D_tr \ D_probe` | 960 | `= D_tr − D_probe`，只用于产出 SFT 目标 |

  `scripts/checks/check_split_manifest.py` 必须验证并全部通过，否则退出：
  1. **互斥**：`D_tr ∩ D_val = ∅`、`train_pool ∩ D_test = ∅`、`D_val ∩ D_test = ∅`；
     **包含**：`D_probe ⊆ D_tr`、`D_tr ⊎ D_val = train_pool`
     （D_probe 与 D_tr **本来就有交集**，不许写成互斥；D_val 与 train_pool **不许**写成互斥）；
  2. rollouts 的 `sample_id` 全部能匹配到某个 split；初始库挖掘与路由拟合的输入里没有 D_val 样本
     （挖掘函数入口再断言一次）；无 `POD_FAILURE`；同一 `sample_id` 没有关联到多个日期 / rollout 文件。
  3. 每类数量符合预期：`train_pool` 1800（1000 NORMAL + 4×200）、`D_tr` 1440（800 + 4×160）、
     `D_val` 360（200 + 4×40）、`D_probe` 480、`D_test` 972。
  4. **正负比只记不改**：从 `D_test` 实测标签算 `115 正 / 857 负`，把加权 AD 的 `w = n_neg/n_pos ≈ 7.45`
     写进 `run_meta.json`；**全流程只有这一个 `w`**（历史"1:6"只是目录名，不是口径）。
- **评测顺序固定**：初始 SFT → D_val 评测 → 外循环每轮（rollouts → 演化库 → 重建覆盖 → 重建 SFT 数据 →
  训练 SFT → **D_val 评测** → 接受/回滚）→ 最终 checkpoint 确定 → **测试集评测仅一次**。
- **外循环内部绝不调用测试集**：阶段 7 的循环体里没有阶段 9；测试集评测入口要求 `FINAL_TEST=1`，
  且在 `run_meta.json` 里累加 `test_eval_calls`（预期为 1，>1 直接报错退出）。
- 阶段 7 接受判据不通过就 `break` 并回滚到上一轮的库与 checkpoint；最终阶段 9 用的必须是
  **最终被接受的那个 checkpoint**（路径与库 hash 写进 `run_meta.json`）。
- `DRY_RUN=1`：只取 20 个样本、`MAX_STEPS=5`、覆盖矩阵 2×20、rollouts n=1、盲解 top-1，
  用来在正式跑之前校准吞吐并验证全链路（第一次必须先跑 dry run）。
- `EXP_TAG` / `SFT_NAME` 带上 profile 名（例：`aiops2022_ad_ati_lib_2gpu`），避免不同运行互相覆盖。
- 日志：`logs/aiops2022_lib_<profile>_<ts>.log`。

### 3.3 文件分工：现状

「现状」列：**完成**（可删，追溯位置见 §0.2）／**部分**／**缺失**（对应 §0.3 的编号）。

| 文件 | 现状 | 职责 |
|---|---|---|
| `config/lib_2gpu.yaml` | 完成 | 2 卡预算 + 预注册 gate 阈值 + `eg.digest_version` |
| `library/profile.py` | 完成 | 检测、解析、`--print` / `--dump` / `--selftest` |
| `knowledge/signals.py` | 完成 | 信号注册表，8 个信号可单独开关；`value_at_window`/`baseline_median` 供 digest 渲染绝对量 |
| `knowledge/eg_lite.py` | 完成 | `build_eg`、`sig`、五个 digest 版本、`load_eg_split` 按 manifest 重写 split |
| `knowledge/signal_report.py` | 完成 | 两阶段；stage 1 只读 `D_tr`，入口带 `assert_no_val`+`assert_no_test` |
| `knowledge/rules.py` | **缺失**（功能在 `library/rules.py`） | 规则 schema、θ 拟合、程序化判定、审计 |
| `library/typing_lite.py` | 完成 | 模态标注，判不了落 `X`；`--stage executed|path` 两种切步 |
| `library/strategy.py` | 完成 | schema、渲染、hash、预算截断、`leave_one_out`、覆盖类字段 |
| `library/mining.py` | **缺失**（功能在 `library/gvm.py`） | GVM 薄封装、按组挖一条 |
| `library/gvm.py` | 完成（分工表外的合并件） | IMP-001 选择器逐字搬入 + `mine_group` + `closed_think_template` |
| `library/coverage.py` | 完成 | `CoverageRecord`、打分、缓存键、`Executor` |
| `library/coverage_runner.py` | 完成（分工表外） | `--stage cover|ablation|digest-ab` 驱动 |
| `library/router.py` | 完成 | K 个 sigmoid 头、guard/abstain/routed、`τ` 扫描、`distill_applicability` |
| `library/router_fit.py` | 完成（分工表外） | 拟合、R0 冻结、谓词写回库、`router_summary.json` |
| `library/ablation.py` | 完成 | 五组受控组装、`assert_controlled`、`judge`、`attribution`、`r0_choice` |
| `library/metrics.py` | 完成 | 四元组、加权副口径、`accept_quad`、`select_pareto`、`corrected_min_prob_gain` |
| `library/bootstrap.py` | 完成 | 配对分层 bootstrap、Wilson CI、候选数校正 |
| `library/diagnostics.py` | 完成（分工表外） | 覆盖类字段填充、`coverage_*.npz`、PRUNE 顺序 |
| `library/gate_a.py` | 完成（分工表外） | H1/H2/H3 判定，自带 bootstrap，缺概率即拒绝出判决 |
| `library/enforce.py` | 完成（分工表外） | `TestEvalGuard`、`ValUsageLog` |
| `library/explore.py` | 完成 | S0 条目、缺口聚类、自拟计划、ADD |
| `library/evolve.py` | 完成（A5/A6） | ADD/MERGE/PRUNE 编排、规则审计、接受谓词、Pareto 选优、轮次状态 |
| `library/report.py` | 完成（A7） | 阶段 8 报告与 Gate B 清单 |
| `library/eval_final.py` | 完成（A7） | 阶段 6/9；`eval_val` 可重复，`eval_test` 只跑一次 |
| `library/build_sft_targets.py` | 完成（A7） | 阶段 4 S4：盲解 + GT 兜底 + A 类校验 + `sft_stats.json` |
| `library/baseline_1440.py` | 完成（L0.5 数据/评测） | D_tr 1440 过滤、D_val 360 与 972 测试集、同预算基线评测；SFT 由阶段 5b 跑 |
| `models/build_ad_llm_library_dataset.py` | 完成（A8） | 独立 S4 CLI；薄封装 `library.build_sft_targets` |
| `data/build_lib_eval_dataset.py` | 完成（A8） | 独立评测集 CLI；薄封装 `library.eval_final` |
| `evaluation/collect_preds.py` | 完成（A8） | `generated_answer.json` → `preds.jsonl` + 指标 |
| `scripts/analysis/diagnose_lib_eval.py` | 完成（A8） | per-type/per-date/混淆矩阵，只读 |
| `models/rationalization_assemble.py` | 完成（A10） | `--prompt-mode lib`，保留 `<think>` 选择与步骤行 |
| `helper/prompt.py` | 完成 | `LIB_INPUT` / `LIB_FORCED_PREFILL` / `LIB_RATIONALE` / `LIB_EMPTY_LIBRARY` / `RULE_AUDIT` |
| `utils/llm_utils.py` | 复用（未改） | `LLMClient.llm_batch_generate` |
| `evaluation/evaluate_qwen_models.py` | 复用（未改） | 测试集评测 |
| `scripts/lora/Qwen3.5-9B-swift-aiops22.sh` | 完成（A9） | `MODE=lib` 读 `LIB_RUN_DIR` 的 S4 产物；`SFT_DRY_RUN=1` 只解析路径 |
| `scripts/pipeline/aiops2022_library_pipeline.sh` | 完成（A11） | 阶段 0–9 已接线；Gate A 不通过时在判定后退出 |
| `scripts/checks/check_lib_smoke.py` | 完成 | 12 项：禁标量目标（AST）、五组受控块、划分守卫、测试集守卫、pipeline 的 V 映射 |
| `scripts/checks/check_split_manifest.py` | 完成 | 20 条硬门 + `w` |
| `scripts/checks/lib_validation.py` | 完成 | V1–V6；缺 pipeline 里的按阶段接入（A11） |
| `scripts/analysis/diagnose_lib_eval.py` | **缺失**（A8） | per-type/per-date/混淆矩阵，只读 |

改动现有文件时保持向后兼容：新增 `MODE=lib` / `--prompt-mode lib` 分支，不改 `self_disc` 现有行为。

### 3.5 编码约定

- 阈值、规模、采样数一律走 profile yaml 或 CLI，不散落在脚本里；阈值命名带 `_abs` 后缀（0–1 绝对差）。
- 所有新增模块用 `python -m <pkg>.<mod>` 可执行，参数风格对齐现有脚本（`argparse`、相对路径、仓库根执行）。
- 新增的 schema（strategy / rule / coverage）写 dataclass + `to_dict/from_dict`，并放进 smoke 检查做往返测试。
- 指标实现必须与 `evaluation/evaluate_qwen_models.py` 逐项对齐（**未加权口径**，同一批预测算出来的
  `ad_f1` / `ad_acc` / `ati_acc` / `ati_macro_f1` 要逐位一致），不要各写一份；
  加权 AD 只是 `metrics.compute(..., weighted=True)` 的附加输出，不参与对齐。
- 指标一律走 `Quad` + `accept_quad()`，多候选走 `select_pareto()`（细则见 §1，不要在这里重写一遍）。
- 评测入口分两个：`eval_val(...)`（可任意调用）与 `eval_test(...)`（要求 `FINAL_TEST=1`，
  并在 `run_meta.json` 里累加调用次数，>1 直接报错）。
- **覆盖矩阵必须落 `CoverageRecord`**（见 `docs/library.md` §7）：`S[m,x] = composite_score` 只是视图，
  原始预测与 AD/ATI 独立正确性必须同时保留，否则后续 AD/ATI 各自的建模与指标都会丢信息。

---

## 4. P0 lite：已完成部分与 L0.5 之后的规格

L0.1–L0.4 的做法、参数与判定已全部落在代码与文档里：

| 子阶段 | 追溯 |
|---|---|
| L0.1 工程骨架 | `docs/library.md` §2、`scripts/checks/check_lib_smoke.py` |
| L0.2 EG-lite 与信号 | `docs/library.md` §6、`knowledge/signals.py` |
| L0.3 初始库 | `docs/library.md` §8.1、`library/build_initial_library.py` |
| L0.4 覆盖/路由/规则/消融/Gate A | `docs/library.md` §7、§8、`library/gate_a.py` |

**Gate A 的不通过分支**（当前正处在此分支的第二项）：

- H1 不成立 → 停，转证据层。
- H1 成立 H2 不成立 → 先看 top-1 一致率与 abstain 分布（是概率不可比、阈值不对，还是库本身不可分），
  再试两阶段（先粗分是否异常，再选 strategy）或减小库规模，仍不行就停在 oracle 结论不训练。
- H3 不成立 → 结论改写为「证据层 + digest」，库降级为可选组件。

本轮的实测与这三条分支的对应关系：H1 通过、H2 与 H3 不通过。H2 的两个补救路径（减小库规模、
两阶段路由）已用现有覆盖表判过上限——最优 routed 子集 `k=4` 为 47.51pp，oracle 上限 53.66pp，
都低于 digest-only 在 `digest-lite-4` 下的 64.57pp，因此 H3 的分支生效：库降级为可选组件。
分析见 `docs/analysis/lib_p0_lite_gate_a.md` §8.2，产物 `results/lib/r0/subset_ceiling_analysis.json`。

### L0.5 S4 + S5：第一次端到端

**S4：盲解优先 + GT 兜底 + 校验 + 丢弃**（这是方案的核心思想，不能简化成"直接 GT 生成"）

目标：让模型学的是**它自己就能走通的推理路径**，而不是持续依赖 GT 帮它合理化。

每个 D_tr 样本的流程（**冻结路由决定 primary；盲解只用于找可监督的成功轨迹**）：

1. **先算冻结路由**：`route(x)` 给出分支（guard / abstain / routed）与 `primary`（+ 候选 `fallback`）。
   这个决策是**唯一合法的 `[Select]` 标签来源**。
2. **盲解**：对 top-`top_k_blind`（2 卡 profile 为 2）条 strategy，用 π_r **不看标签**各生成一次
   （prompt 里不得出现标签词）。
   **不要指望复用覆盖矩阵的缓存**：覆盖矩阵用 `block_order=cover`（evidence 在前、库在后），
   盲解用 `block_order=eval`（task + K1 + digest + 库 + evidence，按 html 的输入格式），
   两者的 `prompt_template_hash` / `block_order` 不同，缓存键必然不匹配；
   但**两边都是 `select_mode=forced`**。成本按 `|D_tr| × top_k_blind`
   **全额计入**（2 卡约 960×2=1920 次）。
3. **选目标（三种结果，不许混用）**：
   - `primary` 盲解成功 → 直接用 **primary 自己的**成功轨迹，`source = blind_success`；
   - `primary` 失败但 `fallback`（或 top-k 内其他条）成功 → 该轨迹**不能伪装成 primary 成功**：
     要么丢弃该样本的盲解结果（`source = rejected`，P0 默认），要么显式标为 `fallback_success` 并单独统计。
     **P0 不实现 Switch**，所以不把它写成 `[Select] primary`；
   - 全部失败 → GT 条件 rationalization 兜底，`source = gt_rationalization`。
   报告必须分别给出 `blind_success(primary)` / `fallback_success` / `rejected` / `gt_rationalization` 四个计数。
4. **GT 兜底必须按路由分支分别处理**（不能统一用 `argmax_m p_m`）：
   - `guard` 分支：不选任何异常分析 strategy，直接生成"正常性确认 + NORMAL"目标；
   - `abstain` 分支：`[Select] G`（全局 meta-cot）；
   - `routed` 分支：`[Select] primary`（即 `argmax_m p_m`，此时 `p* ≥ τ_route`）。
5. **校验分两类，边界必须写清楚**：
   - **A. 训练目标完整性检查（P0 做）**：格式可解析；引用的证据 ID 真实存在；输出标签与 GT 一致；
     步骤数与顺序符合所选 strategy 的 schema；步骤类型元数据与引用 ID 的模态前缀格式一致
     （**这只是元数据格式一致性，不是"证据支持结论"**）。
   - **B. 推理证据忠实性检查（P0 不做）**：证据是否真的支持结论、是否满足领域必要条件、跨模态是否形成印证。
     `normal_guard` / `applicability` 在 P0 只用于**路由与数据分支管理**，不得描述成推理正确性验证。
   - A 不通过 → LLM 修正最多 `gt_repair_max` 次（lite 默认 1，opus 为 2），仍不通过 → 丢弃（`source = rejected`）。
   - 另有一条**数据分支规则**（不是忠实性验证）：GT 为异常但 `normal_guard` 命中 → 视为证据不足，丢弃。
6. `<think>` 内只放 `[Select]` + 步骤实例化，`<think>` 之外保持现有三段格式不变（评测脚本几乎不用改）。
   输入 prompt 与 Gate A 同形：`task + K1 + [digest] + 库 + evidence`，**默认带 digest**（D9）。
   覆盖矩阵用的是另一种 prompt 形态（evidence 在前、库在后、预填），两者不可互推：
   覆盖矩阵的格子衡量的是"在 cover 形态下这条 strategy 能不能解对"，SFT 目标是 eval 形态，
   **报告里必须把这条差异写出来**，第 2 步的盲解也一律用 eval 形态生成，不许拿覆盖表顶替。
   **V4 的"`[Select]` 与冻结路由逐条一致"是对第 1 步的硬约束**，不允许用盲解结果改写标签。

**必须落盘与报告的 S4 统计（`sft_stats.json`，比 SFT loss 有价值得多）**

| 统计项 | 定义 | 意义 |
|---|---|---|
| `blind_pass_rate@1` | 只试 top-1 时盲解正确的比例 | 模型当前能力 |
| `topk_pass_rate` | 试完 top-k 后至少一条盲解正确的比例 | 库的可达上限 |
| `primary_blind_success_rate` | **primary** 盲解成功的比例（可直接当目标） | 与路由一致性 |
| `fallback_success_rate` | primary 失败但其他条成功（P0 默认丢弃） | Switch 的潜在价值 |
| `gt_fallback_rate` | 需要 GT 兜底的比例 | 对 GT 的依赖程度 |
| `validation_rejection_rate` | 送进 A 类检查被拒的比例（分 blind / gt 两类报） | 目标可信度 |
| `per_type_target_coverage` | 4 类 + NORMAL 各自实际拿到多少训练目标（含丢弃数） | 是否某类被系统性丢弃 |
| 分支占比 | guard / routed / abstain 三类目标占比 | 与 D_val 路由分布是否一致 |
| `select_distribution` | D_probe 与 `D_tr \ D_probe` 两边的分支占比、primary 分布 | 冻结路由外推到 960 条时有没有漂移（任一分支配比差 > 10 pp 标红） |

**产量下限与止损（B6，跑之前先定，跑完不许改）**

`primary` 盲解失败即 `rejected`，所以 `sft_train` 的规模≈`|D_tr| × P(primary 盲解成功)`。P0 定死两条线：

- **产量下限**：`|sft_train| ≥ 0.6 × |D_tr \ D_probe|`。S4 只在 `D_tr \ D_probe`（960）上产目标，`D_probe`
  从不产目标；用 `|D_tr|=1440` 作分母会把线抬到 864/960=90%，在构造上不可达。报告同时给
  `target_ratio_d_tr = |sft_train|/|D_tr|` 作参考，但不作为止损线。低于 eligible 的 0.6 → `top_k_blind`
  加到 4 重跑一轮；仍不到 → 停，不许用"少而精"当理由继续训练。
- **GT 蒸馏上限**：`gt_fallback_rate ≤ 0.6`。高于这条线 → 训练目标一半以上来自 GT 合理化，
  外循环的"自我改进"叙事不成立，停并转 P1（用 necessary 规则先把路由做准）。

两条线都满足才进 S5；两个判定都写进 `sft_stats.json` 与报告的"P0 验证边界"一节。

**S5**：复用 `scripts/lora/Qwen3.5-9B-swift-aiops22.sh`（`MODE=lib`），bs/accum/max_length 来自 profile；
每轮从 base 重新 SFT（STaR）。merge 后**只跑 D_val 评测**，不碰测试集。
产物走现有命名约定（`MODE=lib`），沿用现有按类型集合挑文件的校验。

**D_val 评测要跑两种 `select_mode`，两份结果都留着**

- `forced`：用冻结路由预填 `[Select] primary`，与 Gate A 同形 → 与 Gate A 的数字直接可比；
- `self`：同 prompt 但不预填，模型自己写 `[Select]` → 这一版才是最终要部署的形态，
  也是 Gate B（测试集）用的形态。
两份的差 = "内化选择"的损失；`self` 版额外报 `select_agree`（模型选的 primary 与冻结路由一致的比例）。

**`baseline_1440` 同预算对照（B7 的前提）**

历史 merged 基线是在 **1800** 条训练数据上训的，P0 只用 **1440** 条（D_val 被切走），直接对比会把
"少 20% 数据"算成"方法无效"。所以 L0.5 必须额外训一个 `MODE=self_disc` 的 **1440 同预算基线**
（同样的 bs/accum/epochs、同样的评测），Gate B 的非劣性判定以它为准，历史 0.7188 只作参照。
成本 +2 h，L0.5 的预算里要算上。

### L0.6 外循环 C（S7）——P0 的重点

每轮 r → r+1 的固定步骤（全部可断点续跑）：

1. **生成 rollouts**：用 π_r 在 D_tr 上按库模式生成（`rollout_n`、T=1.0），得到两类数据：
   盲解正确轨迹（新 SFT 目标候选，也是 ADD 的轨迹来源）、失败轨迹（诊断与规则审计用）。
   **lite 不实现 S0，因此没有"自拟计划"这个来源**；若将来要恢复自拟计划（≤10%），
   必须同时加回 S0 条目、SFT 占比控制与 ADD-from-S0 通道，不许只加一半。
2. **规则库不更新**（S7 第 2 点在 lite 里不做），但**每轮做一次规则审计**：
   对每条已有规则算触发率、触发样本上的标签分布、与 GT 的冲突率、以及"规则说适用但 S[m,x]=0 的比例"，
   分三类标记（阈值与入库口径一致，**从严**）：
   - **错误**（停用，进 `rules_disabled.json`）：
     `normal_guard` 的 `1 − P(NORMAL | 触发) > 0.05`；或 `applicability` 的"规则说适用但 primary 解不对"
     比例 > 0.50 且触发率 ≥ 10%；
   - **misleading**（停用或降级为纯提示）：触发率 ≥ 10% 但 `P(NORMAL | 触发)` 与先验之差的绝对值 < 0.02
     （guard），或 `applicability` 触发样本上的成功率与全库平均之差 < 0.05；
   - **有效**：保留。
   审计只读不改库，且只用 D_probe / D_tr，**不许用 D_val 和测试集**。
   （上一版的"冲突率 > 20% 停用"已废：20% 意味着允许把 1/5 的真实异常压成 NORMAL，和 opus 的
   `P(NORMAL) ≥ 0.95` 入库门槛互相矛盾。）
3. **A 环热启动**（S3 lite，只有三个算子）：
   - `ADD`：**缺口簇必须重新定义**（否则自相矛盾：若所有 strategy 都解不了，就不可能有"现有策略产生的正确轨迹"）。
     缺口 = **覆盖率低但存在成功轨迹**的样本簇，判据全部在 **D_probe** 上算（数值写死在 profile）：
     ① 按 `sig(x)` 用固定 k=8 的 KMeans（`random_state` 固定）聚簇；
     ② 保留 `coverage_share < gap_share_max`（0.10）**且** 簇内 `oracle_success_rate < gap_oracle_max`（0.40）的簇；
     ③ 每个这种簇里至少要有 5 条 `ad_correct=True` 的轨迹（没有就没有可挖的素材 → 跳过该簇）。
     ADD 从这些**真实存在的成功轨迹**里用 GVM 挖掘，簇内 `sig` 的均值差作为适用条件草稿的输入。
     若某轮确实没有合格候选，就如实记 `no_candidate`，**不许为了通过验收强行造一个编辑**。
     （后续扩展方案 B：对缺口样本让 π_r 不受库限制地自由探索，成功后过 GT + 程序化检查再交给 GVM；
     那相当于恢复部分 S0 的探索功能，但不把 S0 作为正式库条目——P0 不做。）
   - `MERGE`：两条 strategy 在 **D_probe 上的覆盖集合**（`CoverageRecord.ad_correct=True` 的 `sample_id` 集合）
     Jaccard ≥ `merge_jaccard`（0.8）且第 1 步模态相同 → LLM 合并。
     **不许用 D_val 行算覆盖集合**（会直接把验证集信息带进编辑决策）。
   - `PRUNE`：判定顺序与 L0.4 的 leave-one-out 完全一致（不允许两处不同）：
     ① `exclusive_type_coverage > 0` → 不进候选；② `loo_quad` 两个 F1 下降 ≥ 0.005 → 不进候选；
     ③ 剩下的才进候选，最终由接受谓词决定。
     `AUC 低` / `被支配` / `路由到的样本太少` / `答对但违反 normal_guard 比例高` 全部只作**诊断信号**，
     单独任何一条都不构成删除理由。
   - 接受谓词与多候选选优**只按 §1 的定义执行**（四元组谓词 + Pareto + 固定次级准则，禁止加权和），
     本处不重复阈值；唯一额外要求：`P(Δ>0)` 的门槛按本轮候选数校正（见 §1 多重比较）。
   - 每轮最多评估 `max_candidates_per_round` 个候选。
   - 诊断只看 D_probe（聚簇、缺口、支配关系全部禁止读 D_val 行），D_val 只负责接受/拒绝。
4. **覆盖矩阵必须重估**（执行器换成 π_r，缓存键按 3.4 的完整定义）。重估后路由、概率校准与阈值
   也要在 **D_probe 上重新拟合后冻结**（仍不许碰 D_val），再用冻结的路由到 D_val 上判定接受。
   **D_val 反复参与候选选择会产生适应性过拟合**（见下），因此候选搜索应尽量放在 D_tr 内部的嵌套交叉验证里。
5. **以 π_r 为实例化引擎重跑 S4 → S5**（仍然是盲解优先 + GT 兜底 + 校验 + 丢弃）。
   每轮必须检查两个趋势并写进报告：
   - `blind_pass_rate@1` / `topk_pass_rate` 应**逐轮提升**（模型越来越能自己走通）；
   - `gt_fallback_rate` 应**逐轮下降**（对 GT 合理化的依赖减少）。
   若连续两轮都不改善，说明外循环没有产生正反馈 → 按下面的停止条件停。
6. **接受判据（callback）**：走 §1 的四元组接受谓词（含按候选数校正的 `P(Δ>0)`），不看平均。
   不满足 → **回滚库与 checkpoint 到上一轮**。**停止与接受是两件事**，三条停止条件互斥并列：
   - 轮次上限（profile：2 轮）；
   - 有候选但都没过谓词，连续 `no_accept_patience`（2）轮；
   - S4 趋势（`blind_pass_rate@1` / `gt_fallback_rate`）连续两轮不改善。
   `no_candidate` 不计入 patience（没有候选不等于被拒），但连续两轮 `no_candidate`
   时按第三条处理（库已饱和）。
7. **本循环内部不调用测试集**：每轮只跑 D_val 评测；测试集在整个 phase 结束、
   最终 checkpoint 确定之后只跑一次（见 3.2 阶段 9）。

**关于 D_val 反复使用（适应性过拟合）**

bootstrap 只估计"给定两个模型比较"的样本不确定性，**不能消除"在同一验证集上反复挑最优"的选择偏差**：
6 个候选 × 3 轮 = 18 次比较，即使每次都是碰巧变好，持续挑最优也会把 D_val 变成训练集。因此：

- **D_probe（OOF）** 负责一切诊断、预筛选、路由拟合、阈值与校准；
  **D_tr 内部嵌套 CV**（按类型分层折）承担尽量多的候选搜索；
  **D_val** 每轮只接受/拒绝**一次**，且只做二元接受，不用于排序；**D_test** 全冻结后一次性评估。
- 360 的 D_val 不再拆成开发/确认两半（每类 40 个，拆完没有统计功效）。替代手段是两个：
  ① 候选数校正（§1）；② 接受后回滚的轮次计入"过拟合信号"，≥2 次就在报告里标红。
- **最终测试一次性跑完整冻结对照组**（A–E、R0、R_argmax、R_full、R_oracle），拿完不再改（见 Gate B）。

### L0.7 报告 → **Gate B**

报告必须包含：每轮 D_val 四元组（测试集只在最终一次）、oracle coverage（两个口径）、per-type recall、
NORMAL 误报数与 precision、per-date、信号效用表、规则审计结论（错误 / misleading / 有效）、
每轮接受/回滚记录与原因，以及：

- **五组消融表**（A–E 各组的四元组 + 两两差值 + 归因结论），不是一句"H3 成立"；
- **路由统计**：abstain / guard / fallback / 实际路由覆盖率、top-1 一致率、per-branch 四元组；
- **还有多少没学到**，分两段报、不许相减：① `R_oracle(sim) − R0(sim)` = 库的覆盖上界；
  ② `R_full(real) − R0(real)` = 路由 + 库实际拿到多少。两段的差不能直接相减成“路由损失”，
  因为前者是 cover 形态、后者是 eval 形态；要量路由损失用 `select_agree` + 同形态的
  `R_full(forced)` vs `R_full(self)` 对比。
- **S4 趋势**：`blind_pass_rate@1` / `topk_pass_rate` / `gt_fallback_rate` / `validation_rejection_rate` /
  `per_type_target_coverage` 的**逐轮序列**（这是外循环是否真的在自我改进的直接证据）；
- **信号两阶段结论**：L0.2 的硬失效筛查 + L0.4 之后的互信息与 ablation（每个被关掉的信号写明依据）；
- **库的覆盖结构**：每条 strategy 的 `coverage_share` / `per_type_coverage` / `exclusive_type_coverage` /
  `loo_quad`，以及 token 截断前后的 per-type recall 变化与被截断条目；
- **P0 验证边界声明**（按 §1 的表逐行写）：未验证推理忠实性（S4 只做 A 类检查）、
  未验证“深度 / 层”、未验证“知识约束”、未实现运行时 Switch、未做 contam 两版；
- **统计可靠性**：`coverage_estimation_n`、`route_oof_variance`、`per_strategy_success_rate_ci`；
  明确声明不同 profile 的覆盖矩阵估计精度不同，**不得把不同 profile 的 strategy AUC / top-1 一致率 / 路由表现当作完全可比**；
- **D_val 使用次数与用途**（每个候选评估、每轮接受都记一笔），以及嵌套 CV 的折划分；
- 每组 prompt token 的均值 / p99，以及受控变量校验结果。

**Gate B（判定全部用未加权四元组；加权版只作为并列报告，不参与判定）**

0. **前置**：`sft_stats.json` 的两条产量线（`|sft_train| ≥ 0.6·|D_tr|`、`gt_fallback_rate ≤ 0.6`）都满足，
   否则 Gate B 无效（说明这一轮的目标本身就是 GT 蒸馏，测出来的数字不代表"库驱动的自我改进"）。
1. 至少有一轮被接受，且最终轮在 D_val 上 `ad_f1` 与 `ati_macro_f1` 都略高于 r=0 的库条件 SFT
   （用 §1 的四元组接受谓词，`select_mode=self`）。
2. **测试集仅评一次**，对应**最终被接受的那个 checkpoint**（路径与库 hash 记进 `run_meta.json`，
   `test_eval_calls == 1`），评测 prompt = `task + K1 + digest + 库 + evidence`、`block_order=eval` + `select_mode=self`
   （**不预填**，这才是部署形态），且必须与 `baseline_1440` 用同一份 972 jsonl、同一解码参数、同一 `metrics.py`。
3. **判定用非劣性 + 配对 bootstrap，不用"不低于历史数字"**（B7）：
   - `Δad_f1 ≥ −0.02` 且 `Δati_macro_f1 ≥ −0.02`（对 `baseline_1440`），
     且两个 F1 的 95% bootstrap CI 下界 ≥ −0.05；
   - `precision ≥ gate_b_min_precision`（0.60，不许靠多报异常换召回）；
   - 历史 merged 基线（1800 训练：F1 0.7188 / type macro-F1 0.6975 / P 0.6525）只作**参照列**，
     不作为判定门槛——训练集规模不同（1440 vs 1800），拿它当门槛会把"少 20% 数据"判成方法无效。
   - 报告里必须同时给：`baseline_1440`、历史 merged、本方案三列，以及后两者的差与其 CI。
4. **测试集一次性跑完整冻结对照组**（A–E、R0、R_argmax、R_full、R_oracle），拿完不再改；
   若发现问题必须重开一轮并重新计一次测试（报告里写明 `test_eval_calls` 的变化原因）。
5. 规则审计能给出明确结论（哪些规则错误 / misleading），并说明停用后四元组的变化。
6. S4 趋势可解释：`gt_fallback_rate` 没有逐轮上升。
7. 报告显式包含 P0 验证边界声明：未验证推理忠实性、未验证"深度/层"、未验证"知识约束"
   （见 §1 的五行边界表）。

不通过就停在 lite，把"库 / digest / 路由 / 外循环"各自的贡献拆清楚再决定下一步。

---

---

## 5. 算法级验收：已实现

V1–V6 全部实现并跑过：`scripts/checks/lib_validation.py`，产物 `results/lib/r0/checks/v*.md`。
唯一的欠账是 pipeline 没有把 V 按阶段接进去（§0.3 A11），对应关系如下。

### 与各 phase 的对应

| 阶段（pipeline） | 必须通过的 V | 为什么在这里判 |
|---|---|---|
| 1（L0.2 EG-lite） | V1 | 证据 ID / 手算对照不对，后面全部不信 |
| 2（L0.3 初始库） | V2 | 类型标注与分组错了，库就是错的 |
| 3（L0.4 覆盖 + 路由） | V3 + **V5** | Gate A 的数字全靠这两个；指标不可信则 Gate A 作废 |
| 4（L0.5 S4） | V4 | 训练目标的 `[Select]` 与冻结路由一致 |
| 5（S5） | V5 复核 | 从基座重训后再验一次指标实现（防止中途改动） |
| 7/8（L0.6 外循环 / L0.7 报告） | V6 | 端到端集成（V6-a）+ 真实演化留痕（V6-b） |
| P1 / P2 | 复用同一套 V（新增规则/算子时补对应测试向量） | 不重复建工具 |

---

## 6. P1 知识层（视 P0 结果决定做多少）

- **necessary / discriminative 加不加，取决于 L0.7 的误差分解**：
  漏检仍集中在某类型 → 试 `necessary(t)`；DISK↔MEMORY 之类混淆仍在 → 试 `discriminative`；
  两者都不明显就直接跳过，不为"方案完整"而做。

  P0 已经给出的先验：**MEMORY 是唯一没被证据层改进的类型**（recall 0.15），原因是 digest 报的实体
  在 88% 的 MEMORY 窗口里不是标注实体。四种实体选择规则（相对偏离 0.21 / z 0.23 / 绝对量级 0.24 /
  绝对变化量 0.26）都不可用，因此 P1 的第一件事应当是让 `discriminative` 承担归因，而不是继续调选行规则
  （`docs/improvements.md` IMP-002「剩余瓶颈」）。
- 补齐边信号与拓扑谓词（`callee_of`、`on_lat_path`）——只有当规则确实需要时才做，仍然逐个信号评估效用。
- 完整步骤本体（模态 × 检查类型 × 作用域）：确定性规则优先，判不了的少量步骤交给 LLM。
- 执行卡（discriminative 写进对应步骤类型的卡）与 think 内的 `[Verify]` 块。
- 规则来源仍然先用"手工 + 统计拟合"，不引入 LLM 归纳闭环。
- **从这一阶段开始才做 B 类（推理证据忠实性）检查**：证据是否支持结论、是否满足领域必要条件、
  跨模态是否形成印证；P0 的 A 类检查（训练目标完整性）不变。

**当前 CPU 实现**：`library/knowledge_rules.py` + `config/lib_*.yaml: p1` 已实现 necessary/discriminative 拟合、
D_val 审计和静态编辑检查（`fit` / `audit` / `check-library` 三个 stage，纯 CPU）。`digest-lite-4`、2gpu 实测：
25 条规则（21 necessary / 4 discriminative），D_val 审计 24/25 通过；CPU、MEMORY 没有一维规则达到 0.8，
DISK 的 `robust_z_disk_io` 规则在 D_val 精度降到 0.607；`check-library` 8 条策略中 6 条通过。因此
**P1 的规则 gate 仍未通过**，`necessary` 只保证证据族存在，实体归因仍未解决；下一步是在 `discriminative`
里加同实体跨模态条件与拓扑谓词（`callee_of` / `on_lat_path`）。细节见 `docs/library.md` §8.4、
`docs/improvements.md` IMP-005。

**Gate**：与 P0 的判定口径完全一致（§1 的四元组接受谓词 + 按候选数校正的 `P(Δ>0)`），
**不许用"不低于 / 不退"这种模糊说法代替谓词**；规则本身在 D_val 上成立
（`necessary` 对 GT 的成立率 ≥ 0.95、`discriminative` 精度 ≥ 0.8 且支持样本 ≥ 10，否则是规则错了不是数据错了）。
**P1 才开始做的静态知识检查**：编辑先过 necessary 谓词（占比 ≥10% 的类型 t 必须至少有一处覆盖
necessary(t) 的信号族），不调模型、不花 GPU；P0 没有这一步，所以 P1 之后不能把 P0 的
"编辑收益"与"知识约束收益"混在一起说。

---

## 7. P2 库演化加强

在 ADD / MERGE / PRUNE 之上补齐：

- `SPLIT@d+1` + 层控制。**层控制在四元组下的定义（D4，不许再留 `τ_abs` / `δ` 这种 J 时代的符号）**：
  设第 d 层的参考点是 P0 的最终库（记作 `B0`，用它的四元组做基线），每层收敛后按顺序判：
  1. **停止**：`ad_f1 ≥ B0.ad_f1 + 0.05` 且 `ati_macro_f1 ≥ B0.ati_macro_f1 + 0.05`
     且两个 acc 都不低于 `B0` − 0.005（= `stop_abs` 规则，对应 opus 的 `τ_abs = J(0)+5pp`）；
  2. **进入第 d+1 层**：**至少一个 F1 提升 ≥ `deepen_min_gain_abs`（0.01），且另一个 F1
     不退低于 0.005**（对应 opus 用单个 `J` 写的 `δ = 1pp`）；
  3. 否则 **回滚到历史最佳层并停止**。`D_max = 3`，每层 `t_max` 按 profile。
  三个数写进 `config/lib_*.yaml: p2`，判定用 §1 的 bootstrap 门槛，不用单点比较。
- `MUTATE`（适用区域内反复失败，最多改 2 步，每处修改注明依据的规则 ID）；
- `CARD`（依赖 P1 规则）、`RESCOPE`（重写适用条件，只用 EG 谓词）；
- 静态知识检查（用 P1 的 necessary 剪掉不合格编辑，不调模型；调用点与 P1 的 Gate 同一份代码）；
- 配对 bootstrap 已在 P0 启用（见 §5 V3 与 3.1 的 `bootstrap_*`），P2 只沿用，不重复引入。
- **PRUNE 准则与 P0 保持一致**（不许两处不同）：AUC 低 / 被支配 / 路由样本少 / 违反 normal_guard
  都只作为**诊断信号**；是否删除一律过 leave-one-out，`exclusive_type_coverage > 0` 优先保护，
  最终由接受谓词决定。

**当前 CPU 实现**：`library/evolve_p2.py` + `config/lib_*.yaml: p2` 已实现层控制 D4、SPLIT/MUTATE/RESCOPE/CARD
构造器；`Strategy` 新增 `layer` / `mutation_rules`，旧库缺省 `layer=1`。`--selftest` 覆盖层控制三个分支与四个
构造器。P2 未接入外循环候选生成，正式 gate 仍未跑（需要 P0/P1 最终库与 D_val）。细节见 `docs/library.md` §8.5、
`docs/improvements.md` IMP-006。

**Gate**：演化后按 §1 的四元组接受谓词**严格优于** P0 的最终库（不是"不低于"），
且"接受后又回滚"≤ 2 次（多了说明在接受规则上过拟合 D_val）。

---


## 8. P3 RLVR（暂缓，保留方案）

**状态**：暂缓。原方案写的是“仅 4 卡”，4 卡 profile 已删除；2 卡要做 RLVR，必须把 group size 提到 4 并相应减少步数，先做框架调研，不在 P0/P1 之前启动。这里保留方案，避免把“暂不跑”误写成“没有这个方法”。

**P3.0 框架调研（1–2 天 CPU/少量 GPU）**：候选 ms-swift GRPO / verl / TRL GRPOTrainer / OpenRLHF。
统一 dry run（同一批 32 个 prompt、同一 LoRA 配置、100 步、同一 2 卡 profile）比较：

1. 吞吐（tokens/s/GPU）与显存峰值；
2. 是否原生支持外部可编程 reward（ORM），不用改框架源码；
3. rollout 是否复用 vLLM；
4. 2 卡能否启动并支持断点续跑；
5. LoRA + 自定义 chat template（`[Select]` 块）是否兼容。

产出 `docs/analysis/grpo_framework_survey.md`；选定框架写进 `config/lib_2gpu.yaml: rl.framework`。

**P3.1 训练（2 卡路径）**：

- group size = 4，步数按显存从 300 降到可用值，β≈0.02，LoRA，按四元组选 checkpoint（不用平均）。
- 训练 prompt 用 `select_mode=self`（不预填），否则学不到“自己选”。
- 训练 prompt：SFT 模型 pass@k ∈ (0,1) 的样本 + 约 20% 已稳定答对的样本防遗忘。
- 奖励 `R = r_ans + 0.1·r_fmt + 0.2·r_faith·[r_ans>0]`；NORMAL 误报在 `r_ans` 里给 −λ_fp。
  `λ_fp` 只能在 D_probe 上调，报告给 D_val 上 {0.5, 1, 2} 三档敏感性。
- `r_faith` 依赖 P1 规则层；规则不可靠时**宁可不做 RL**，不要用不可靠奖励训练。

**Gate**：与 §1 一致（两个 F1 各 ≥ +0.005、两个 acc 下降 ≤0.005、`P(Δ>0)` 按候选数校正）；测试集只评一次且对应最终 checkpoint。

## 9. 风险与止损

只列"会改变结论"的风险；每条的动作都在正文对应位置有定义，这里不重复规则本身。

| 风险 | 早期信号 | 动作 |
|---|---|---|
| 证据层不可分（NETWORK `AUC_rel` ≈ 0.55） | L0.2 在 `D_tr` 上仍复现不出可分性；某类型 recall 怎么都不动 | 该类型从 H1/H2 的结论对象里单列，先修证据层；**不许靠加库复杂度硬救** |
| 信号噪声 / 互补信号被误删 | 大量 `weak_univariate`；或关掉某信号后路由变差 | 只标 `weak_univariate` 进 ablation 队列，关不关由 L0.4 的 downstream ablation 决定 |
| niche strategy 被 PRUNE 或截断 | 平均 AUC 低但 `exclusive_type_coverage > 0` / `loo_quad` 退化明显 | 按 L0.3 的三级顺序判，AUC 只做平局打破 |
| ADD 数据饥饿（无 S0、无探索通道） | 连续两轮 `no_candidate`；或 `sig` 上只有已覆盖的簇 | 记“库已饱和”并停（不许硬造编辑）；恢复探索通道就是加回 S0，必须成组加 |
| D_val 适应性过拟合（含"接受后回滚"） | 候选越搜越多、回滚 ≥2 次、"最好"的候选在测试集不灵 | 候选搜索移到 `D_tr` 嵌套 CV；D_val 每轮只二元接受一次；按 §1 的候选数校正 |
| 口径混用 | 同一张表里出现加权 / 未加权、`w` 有多种取值、或 `1:6` 与 `7.45` 并存 | 阶段 0 只算一个 `w` 写进 `run_meta`；主口径不加权，加权版单独标注列 |
| 覆盖矩阵只存标量 / 读回旧结果 | `coverage.jsonl` 只有 `composite_score`；换执行器后数字不变 | 强制 `CoverageRecord`；缓存键按 3.4 全字段，`block_order` / `select_mode` 必须进键 |
| 库版评测数据没带库 hash | 阶段 6/9 报"找不到 val/test jsonl"，或复用旧文件名 | `data/build_lib_eval_dataset.py` 强制把 `{hash8}` 写进文件名；阶段 0 校验文件存在 |
| 划分与 rollouts 不对应 | 阶段 0 硬门失败 | 直接退出，先修划分 |
| 规则错误 / misleading | guard 的 `1−P(NORMAL\|触发) > 0.05`；applicability 的"说适用却解不对" > 50% | 停用并写 `rules_disabled.json`，报告停用前后四元组 |
| 污染负样本（30.3% 信号 > 50z） | 误报集中在高信号负样本上（现有 17 个 FP 里 12 个属此类） | 本轮只诊断不打标（见 §1）；结论里写明"未做 contam 两版"，下一轮再定口径 |
| 第 0 轮执行器偏差 | 预填失效比例 > 10%，或覆盖矩阵与 SFT 后行为差距大 | 先快速 SFT 一个"会照 strategy 执行"的模型当 r=0 执行器（约 1 h） |
| 库挤掉证据 | prompt p99 逼近 `max_model_len − max_tokens` | 收紧 `prompt_token_budget`、digest 降到 4 行、库移到 system 段 |
| 收益被 digest 解释 | H3 不成立 | 结论改写为"证据层 + digest"，库降级为可选组件 |
| 路由硬塞 strategy / 概率不可比 | NORMAL 被路由到异常 strategy；或 AUC 高但 top-1 一致率低 | guard + abstain→G；报 top-1 一致率、ECE、per-branch 四元组；D_val 与 D_probe 的 abstain rate 差 >10 pp 标红 |
| 消融组信息泄漏 | 某组多拿 K1 / 证据 / 模板 | 五组同一组装函数 + smoke diff 断言 + token 均值/p99 并报 |
| S4 退化成 GT 蒸馏 | `gt_fallback_rate` 不降、`blind_pass_rate@1` 不升、`|sft_train|` 不足 | 命中 L0.5 的两条产量线就停，查盲解 prompt 是否泄标签、`top_k_blind` 是否被设成 1 |
| 指标实现与现有评测不一致 | V5 未加权向量不过 | 停；指标不可信则所有结论作废 |
| 测试集泄漏 | `test_eval_calls > 1`，或测试集进了算子/阈值/停止决策 | 入口只允许 `FINAL_TEST=1`，计数 >1 直接报错 |
| 2 卡结论被过度解读 | 分格 `coverage_estimation_n=1`、CI 很宽 | 允许判 Gate，但必须带 CI；涉及库内容的结论必须补采样 |
| 预算失控 | dry run 吞吐远低于预期 | 按实测重估：2 卡优先砍 `probe_size` / 每格采样 / `rollout_n` / `top_k_blind` / 轮次 |

---

## 10. 约束索引（不再是第 2 份规则清单）

上一版这里有 26 条"必须保留的细节"，与正文逐条重复，已删除。下表只做**定位**：每条约束的
唯一定义处在这里，正文改了就以下表指向的那节为准。已折叠的章节指向 `docs/`。

| 约束 | 唯一定义处 |
|---|---|
| 四元组、口径（加权/未加权）、Gate 阈值、准入谓词、Pareto、候选数校正 | §1 指标纪律 + `library/metrics.py` |
| 数据使用边界、`D_tr \ D_probe` 的用法、`assert_no_val`/`assert_no_test` | `docs/library.md` §4 |
| P0 的五行验证边界（忠实性 / 深度 / 知识约束 / Switch / S0） | `docs/library.md` §10 |
| profile 只改预算、global batch 一致 | `docs/library.md` §2 |
| 划分集合与 4 组硬门、`w` 的唯一来源 | `docs/library.md` §3 + `docs/data.md` §1.9 |
| 缓存键全字段（含 `block_order` / `select_mode`）、`run_meta` 必填项、评测文件名带库 hash | `docs/library.md` §9 |
| 指标与现有评测逐位一致（未加权）、`Quad` / `accept_quad` / `select_pareto` | §3.5 + `library/metrics.py` |
| 库的 8 条 / 8 步 / 8 词 / 1.5k token、截断顺序 | `docs/library.md` §8.1 |
| `p_m = P(ad_correct)`、`τ_route` 扫描准则、三分支互斥、fallback 只记录不切换 | `docs/library.md` §8 |
| R0 选定规则、五组全部实跑、Gate A 的评测形态与判定 | `docs/library.md` §7 + `library/gate_a.py` |
| digest 的五个版本与接受记录 | `docs/improvements.md` IMP-002 |
| 盲解全额计入成本、两条产量线、`forced`/`self` 双形态、`baseline_1440` | L0.5（本文） |
| ADD 缺口簇数值定义、MERGE 的 Jaccard 在 D_probe、PRUNE 三级顺序 | L0.6（本文）+ `docs/library.md` §8.1 |
| 规则审计的三类阈值 | L0.6 第 2 点（本文）+ `library/rules.py` |
| Gate B 的非劣性 + 三列对照 + 测试集只一次 | L0.7（本文） |
| V1–V6 与 phase 的对应、V 先于 Gate | §5（本文）+ `scripts/checks/lib_validation.py` |
| 层控制（P2）在四元组下的 stop / deepen / rollback | §7（本文） |
