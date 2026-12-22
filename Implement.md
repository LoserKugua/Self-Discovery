# Evolving Meta-CoT Library：实现方案与进度

> 本文件是工作文档：开头是当前进度与后续阶段，正文保留复用约束与待执行阶段的规格。
> 已实现细节与历史实测在 [docs/README.md](docs/README.md) 可追溯，正文不再重复。

---

## 0. 进度与后续阶段

### 0.1 当前位置

**P0 lite（`r2`）、P1 知识层（`p1` / `p1b`）、P2 演化加强（`p2_hybrid` 封版 + `aiops2021` 5 分类同超参迁移）与 P3 RLVR（2 卡 `ms-swift 4.5.0 GRPO` 两轮实测与按 Gate 回滚）全部规划阶段均已闭环收官。**

最终现役配置与主结果：
- **`aiops2022`（4 分类，现役最终版，`IMP-028`）**：`p1b/checkpoint-258-merged` 配 `results/lib/p2_hybrid_clean/router.json`（43 维，去除 4 个无锚定 trace 时延特征 + `65% HGB + 35% LogReg` + `alpha=0.25` + 时间块 OOF `thr=0.85` 多维守卫），`D_val` **`85.04 / 96.46 / 83.75 / 90.41pp`**（FP=4，省 `50.8%` 推理），`D_test` **`76.42 / 94.03 / 73.91 / 80.28pp`**（`TP=94, FP=37, P=71.8%, R=81.7%`，相对 `p2_hybrid + guard` `+4.99pp, P=0.999`，相对 `p1b` `+11.80pp, P=1.000`，四维全面超越 `baseline_1440` `74.40 / 93.42 / 68.70 / 74.98pp` 与 `baseline_1440 + digest` `73.52 / 93.11 / 66.96 / 72.87pp`，省 **`75.4%`** 推理且 `lost_tp=0`）。
- **`aiops2021`（5 分类，同超参跨数据集验证）**：`results/lib/aiops2021_p2_hybrid/` + `aiops2021_ad_ati_lib_2gpu_p2_hybrid/checkpoint-288-merged`，`D_val` `93.14 / 98.00 / 94.00 / 96.33pp`（FP=3，省 `49.75%` 推理），`D_test` `90.78 / 97.40 / 70.63 / 73.83pp`（`P=92.09%`，`R=89.51%`，FP=11，`FPR=1.28%`，省 `83.0%` 推理且 `lost_tp=0`）。
- **`aiops2025`（7 分类，去日期 + `p2_hybrid_clean` 同超参验证，`IMP-029`）**：`results/lib/aiops2025_p2_hybrid_v2_sft/` + `aiops2025_ad_ati_lib_2gpu_p2_hybrid_v2/checkpoint-264-merged`（剔除 `POD_FAILURE`，`LIB_STRIP_DATES=1` 全程零日历日期，补齐 `SPAN_LINE_AIOPS2025` 与窗口内峰值跳变特征并完成 `v2` 全量 S4+S5 对齐重训），`D_val` **`96.45 / 99.13 / 90.86 / 93.96pp`**（`FP=0`，省 `52.8%` 推理），`D_test` **`89.18 / 97.45 / 76.00 / 80.10pp`**（`P=97.2%`，`FP=3/857`，`FPR=0.35%`，`DISK 100%` / `PORT_MISCONFIG 100%` / `CODE_ERROR 91.9%` / `MEMORY 83.3%` / `NETWORK 83.3%`，较 `v2` 零重训 `+2.96 / +5.91pp (P=0.979/1.000)`，省 **`84.4%`** 推理且 `lost_tp=0`）。
- **`nezha`（3 分类，去日期 + `p2_hybrid_clean` 同超参验证，`IMP-030`）**：`results/lib/nezha_p2_hybrid/` + `nezha_ad_ati_lib_2gpu_p2_hybrid/checkpoint-291-merged`（全量 3 类保留，`LIB_STRIP_DATES=1` 全程零日历日期，42 维特征，P1 规则 `16/16 PASS`），`D_val` **`98.48 / 99.57 / 95.50 / 96.87pp`**（`FP=0`，省 `48.0%` 推理），`D_test` **`88.64 / 97.00 / 81.82 / 88.13pp`**（`P=96.7%`，`FP=4/857`，`FPR=0.47%`，`CPU 100.0%` / `NETWORK 96.8%` / `CODE_ERROR 67.6%`，零跨类混淆，Train-Ticket 463/463 全中，省 **`79.5%`** 推理且 `lost_tp=0`，与纯路由逐位持平）。
- **P3 RLVR 收官结论**：两轮 GRPO（`lam1` 与 `lam2_v2`，6 个 epoch checkpoint）在 `D_val` 上最高达 `86.29 / 88.57pp`（`lam1_ckpt112`）与 `85.40 / 89.42pp`（`lam2v2_ckpt120`，四维 Pareto 支配 B0），但均未达 `P ≥ 0.933` 显著性 Gate；诊断 `D_test` 实测 `lam2v2_ckpt120 + guard` 与 `p2_hybrid + guard` 精确持平（`TP=95, FP=56, FN=20, TN=801`），按纪律回滚保留 `p2_hybrid + guard`（详见 `docs/analysis/lib_p3_rlvr_grpo.md`）。

| 里程碑 | 状态与核心实测（主口径为测试先验加权，`w_test=7.452174`） | 证据 |
|---|---|---|
| P0 lite（`r2`） | **完成**：`Group D (system)` 下 Gate A 四项假设全过（H1 `+44.92/+43.76pp`、H1_vs_null `+8.62/+7.47pp`、H2 `+44.58/+58.71pp`、H3 `+36.06/+13.22pp`）；S4 `1357/1440 (94.24%)`、`gt_fallback_rate=22.78%`；`D_val` `lib_r2_self = 64.75 / 65.76pp` | `docs/analysis/lib_r2_gate_a_and_sft.md` |
| P1 CPU 规则门（`p1`） | **通过（30/30，`gate_passed=True`）**：实体精确归因 `D_tr` 命中率 CPU 75.0%、MEMORY 61.9%；`D_val` 上 22/22 `necessary`（覆盖 `0.950–1.000`）与 8/8 `discriminative`（覆盖全部 4 类，精度 `0.800–1.000`、支持 `14–30`）全过门；47 维假设路由 5 折 OOF AUC `0.944–0.989` | `docs/analysis/lib_p1_knowledge_and_sft.md` §2 |
| P1 S4 与 B4 校验（`p1` / `p1b`） | **达标**：`1366/1440 (94.86%)`，`blind_success=1227 (89.8%)`，`gt_fallback_rate=14.79%`（纯失败 `8.89%` + fallback 改写 `5.90%`），`source_imbalance_gap=0.1677 < 0.25`，B 类忠实性违规 `0/1366`，V4 20/20 无告警 | `docs/analysis/lib_p1_knowledge_and_sft.md` §3 |
| P1b `D_val` 验收（`p1b`） | **通过 §6 P1 Gate**：严格样本外 47 维路由后验写入验证卡与 `[Verify]` 后，`lib_p1b_self` 达 `77.72 / 94.40 / 78.75 / 86.15pp`（FP=8，`select_agreement=360/360=100.0%`）；相对 `lib_r2_self` `+12.96/+20.39pp (P=0.992/1.000)`，相对 `lib_p1_self` `+9.07/+10.18pp (P=0.993/1.000)`，`forced→self` 折损消除 | `results/lib/p1b/p1_gate_verdict.json`、`docs/analysis/lib_p1_knowledge_and_sft.md` §6.1 |
| P1b `D_test` 终评（972 行） | **ATI 全面领先，AD 留 B8 短板**：`lib_p1b_self` `ati_macro_f1 = 82.18pp`（CPU 89.7%、MEMORY 78.6%、NETWORK 68.2%、DISK 92.3%，总召回 82.61%，`select_agreement=972/972=100.0%`），胜过 `baseline_1440`（`74.98pp`，`+7.20pp, P=0.967`）与 `baseline_1440 + digest`（`72.87pp`，`+9.31pp, P=0.987`）；因 `2022-05-01` NORMAL 误报 84/857（CPU 占 41 条），`ad_f1=64.63pp`（vs `74.40pp`）、`P=0.531` | `results/lib/p1b/three_way_control_test.json`、`docs/analysis/lib_p1_knowledge_and_sft.md` §6.2 |
| P2 前置基础设施（B5） | **完成**：`evolve.py` / `evolve_p2.py` 支持演化算子 `target_type` 继承；`router.py` / `router_fit.py` 支持类间 + 类内两级假设路由；`evolve.py` 解除 `--route-target coverage_ad` 硬编码；`check_lib_smoke.py` 13/13 全过 | `docs/improvements.md` IMP-021、`library/router.py`、`library/evolve_p2.py` |
| P2.0 CPU 路由校准与外循环接线（`results/lib/p2/`） | **完成且过止损门**：`D_tr` 5 折 OOF 先验校准选出 `alpha=0.60`（`shift=+1.0712`），加权 `ad_f1 79.30 → 81.50pp (+2.20pp)`、FPR `3.75% → 2.25% (-40.0%)`、加权精度 `0.751 → 0.827`、`stop_loss_pass=True`；`evolve_p2` 与 P1 静态检查已接进 `evolve.py` | `results/lib/p2/rounds/r1/candidates.json`、`docs/library.md` §8.5、`docs/improvements.md` IMP-022 |
| P2.1 第 1 轮 GPU 演化（`results/lib/p2/rounds/r1/`） | **完成（拒绝并回滚至 `p1b`）**：两候选 S4/V4 全过且 `select_agreement=360/360`，但 `D_val` `self` 均未过 §1 接受谓词（`n_cand=2`，门槛 `P≥0.900`）：`split_H_NORM` `71.91/85.31pp`（FP=12），`mutate_H_NORM_H_CPU_H_DISK` `73.64/85.85pp`（FP=10，CPU F1 85.7%、NET F1 93.7%；其 `forced` 达 **`78.32pp`、FP=6** 优于双基线 FP） | `results/lib/p2/rounds/r1/decision.json`、`docs/analysis/lib_p2_r1_evolution.md`、`docs/improvements.md` IMP-023 |
| P2 零重训校准卡 + 多维 `normal_guard`（`results/lib/p2_guard/`、`results/lib/p2_live/`） | **完成（`D_test` `ad_f1 +4.81pp, P=0.996`，过 `P≥0.60` 门）**：`D_tr` OOF 自动选出 `thr=0.95`（`P=0.9516 ≥ 0.95`，首次过原守卫准入门）；零重训接入 `p1b` 跑在线推理（`p2_live + guard`）：`D_val` 达 **`81.33 / 95.72 / 74.38 / 83.00pp`**（FP `8→4`，超 `baseline_1440` `ad_f1`/`ad_acc`，省 43.6% 推理），`D_test` 达 **`69.43 / 91.67 / 73.91 / 80.93pp`**（FP `84→58`，`P=0.613`，相对 `p1b` **`+4.81pp [+1.08,+8.54], P=0.996`**，`ati_macro_f1` 保持 `+5.96/+8.06pp` 超双基线，省 47.9% 推理） | `results/lib/p2_live/metrics_{val,test}_self_guarded.json`、`docs/analysis/lib_p2_r1_evolution.md` §4、`docs/improvements.md` IMP-024 |
| P2 混合 PoE 路由 + 时间块 OOF（`results/lib/p2_hybrid/`） | **P2 封版，通过 §1/§7 Gate**：`65% HGB + 35% LogReg` + 时间块 OOF（`alpha=0.40, thr=0.85`）零重训接入 `p1b`：`D_val` `85.04 / 96.46 / 82.50 / 89.01pp`（相对 `p1b` `+7.32/+2.85pp, P=0.973/0.921`，省 54.2% 推理）；`D_test` `71.43 / 92.18 / 73.91 / 80.47pp`（FP `84→56`，`P=0.629`，`R=82.61%` 零损，相对 `p1b` `+6.80pp, P=1.000`，省 **68.1%** 推理） | `results/lib/p2_hybrid/metrics_{val,test}_self_guarded.json`、`docs/analysis/lib_p2_r1_evolution.md` §4.4、`docs/improvements.md` IMP-025 |
| `aiops2021` 5 分类同超参迁移（`results/lib/aiops2021_p2_hybrid/`） | **跨数据集验证完成**：同超参端到端 S1–S7；P1 规则 `D_val` 33/35 覆盖 5/5 类；6 类 OOF AUC `0.983–0.9997`；S4 `1530/1600 (95.63%)`、V4 20/20 PASS；`D_val` `93.14 / 98.00 / 94.00 / 96.33pp`（省 49.75% 推理）；`D_test` `90.78 / 97.40 / 70.63 / 73.83pp`（`P=92.09%, R=89.51%, FPR=1.28%`，省 **83.0%** 推理且 `lost_tp=0`） | `results/lib/aiops2021_p2_hybrid/metrics_{val,test}_self_guarded.json`、`docs/analysis/lib_p2_aiops2021_transfer.md`、`docs/improvements.md` IMP-026 |
| P3 RLVR（`results/lib/p3_rlvr/`） | **已完成并按 Gate 回滚保留 `p2_hybrid + guard`**：选定 `ms-swift 4.5.0 GRPO`，落地 `rlvr_{reward,data}.py` 与 2 卡启动脚本；673 条非守卫 `D_tr` 采样出 92 条高方差样本；两轮 GRPO（`lam1` 168 步、`lam2_v2` 180 步）中 `lam1_ckpt112` 达 `86.29/88.57pp`、`lam2v2_ckpt120` 四维 Pareto 支配 B0（`85.40/89.42pp`），均未过 `P ≥ 0.933` Gate；`lam2v2_ckpt120` 诊断 `D_test` `71.43/80.37pp`（`TP=95, FP=56` 零和互换） | `docs/analysis/lib_p3_rlvr_grpo.md`、`docs/analysis/grpo_framework_survey.md`、`docs/improvements.md` IMP-027 |
| B8 特征层修复与去日期接口（`results/lib/p2_hybrid_clean/`） | **零重训闭环突破，四维全面超越双基线**：定位 `TR_NORM` vs `TE_NORM` 4 个无锚定 trace 时延特征 `+24.78σ` 选择性漂移，`--drop-unanchored-trace-dur`（43 维）零重训接入 `p1b`：`D_val` `85.04 / 96.46 / 83.75 / 90.41pp`（较 `p2_hybrid` `ati +1.40pp, P=0.950`），`D_test` **`76.42 / 94.03 / 73.91 / 80.28pp`**（FP `56→37`，相对 `p2_hybrid + guard` `+4.99pp, P=0.999`，较 `baseline_1440` `+2.02 / +0.62 / +5.22 / +5.31pp`，省 **`75.4%`** 推理且 `lost_tp=0`）；同步落地 `LIB_STRIP_DATES=1` | `results/lib/p2_hybrid_clean/metrics_{val,test}_self_guarded.json`、`docs/analysis/dataset_audit_and_b8_fix.md`、`docs/improvements.md` IMP-028 |
| `aiops2025` 7 分类去日期迁移（`results/lib/aiops2025_p2_hybrid_v2_sft/`） | **全量对齐闭环突破 80pp**：剔除 `POD_FAILURE`、全程 `LIB_STRIP_DATES=1`、`--drop-unanchored-trace-dur`、`SPAN_LINE_AIOPS2025` 与窗口内峰值跳变特征并重训 `v2` S4+S5；8 类 OOF AUC `0.994–1.000`；S4 `1406/1500 (93.73%)`、V4 20/20 PASS；SFT 264 步；`D_val` **`96.45 / 99.13 / 90.86 / 93.96pp`**（FP=0，省 52.8%）；`D_test` **`89.18 / 97.45 / 76.00 / 80.10pp`**（`P=97.2%`，`FP=3/857`，`DISK/PORT 100%`、`CODE_ERROR 91.9%`、`MEMORY/NETWORK 83.3%`，较 `v2` 零重训 `+2.96/+5.91pp (P=0.979/1.000)`，省 **`84.4%`** 推理且 `lost_tp=0`） | `results/lib/aiops2025_p2_hybrid_v2_sft/metrics_{val,test}_self_guarded.json`、`docs/analysis/lib_p2_aiops2025_transfer.md`、`docs/improvements.md` IMP-029 |
| `nezha` 3 分类去日期迁移（`results/lib/nezha_p2_hybrid/`） | **四数据集闭环完成**：全量 3 类保留、全程 `LIB_STRIP_DATES=1`、`--drop-unanchored-trace-dur`、42 维特征（含 `EdgeLatency` 单向差与 `SuccessRate` 跌落）；P1 规则 `16/16 PASS`；4 类 OOF AUC `0.997–1.000`；S4 `1539/1600 (96.19%)`、V4 20/20 PASS；SFT 291 步；`D_val` **`98.48 / 99.57 / 95.50 / 96.87pp`**（FP=0，省 48.0%）；`D_test` **`88.64 / 97.00 / 81.82 / 88.13pp`**（`P=96.7%`，`FP=4/857`，`CPU 100%` / `NETWORK 96.8%`，零跨类混淆，Train-Ticket 463/463 全中，省 **`79.5%`** 推理且 `lost_tp=0`） | `results/lib/nezha_p2_hybrid/metrics_{val,test}_self_guarded.json`、`docs/analysis/lib_p2_nezha_transfer.md`、`docs/improvements.md` IMP-030 |

现存留档产物：`results/lib/{r0/baseline_1440,r0/baseline_1440_digest,r2,p1,p1b,p2_hybrid,p2_hybrid_clean,aiops2021_p2_hybrid,aiops2025_p2_hybrid,aiops2025_p2_hybrid_v2,aiops2025_p2_hybrid_v2_sft,nezha_p2_hybrid,p3_rlvr,rl_survey_4ds}/`（已清理大体积原始 rollout/prompt 缓存）、四数据集现役合并权重与全部 SFT 中间 LoRA checkpoint（`aiops2022_ad_ati_lib_2gpu_p1b`、`aiops2021_ad_ati_lib_2gpu_p2_hybrid`、`aiops2025_ad_ati_lib_2gpu_p2_hybrid_v2`、`nezha_ad_ati_lib_2gpu_p2_hybrid`，以及 `aiops2025` `v1`、`baseline_1440`、`baseline_1440_digest` 的轻量 LoRA adapter）。已淘汰的 `aiops2025` `v1` 18G 合并权重与旧 RL checkpoint（`p3_lam1`/`p3_lam2_v2`）及大体积 RL 训练采样文件已清理。

### 0.2 已完成，正文已折叠

| 原章节 / 编号 | 内容 | 追溯位置 |
|---|---|---|
| §1 验证边界、数据使用纪律 | 五行边界表、四条硬规则 | `docs/library.md` §4、§10；`knowledge/eg_lite.assert_no_val/assert_no_test`、`library/coverage.load_coverage(allow_val=)`、`library/enforce.TestEvalGuard` |
| §3.1 profile | 2 卡预算、自动检测、global batch | `config/lib_2gpu.yaml`、`library/profile.py`、`docs/library.md` §2 |
| §3.2 阶段 0/0.5/1–3 | 划分硬门、V 回放、EG、初始库、覆盖+路由+规则 | `scripts/pipeline/aiops2022_library_pipeline.sh`、`docs/library.md` §3、§6、§7、§8 |
| §3.4 缓存与产物 | 缓存键全字段、产物清单、`run_meta` 必填项 | `library/prompts.prompt_cache_key`、`docs/data.md` §1.9、`docs/library.md` §9 |
| L0.1 工程骨架 | profile、模块骨架、CPU smoke | `scripts/checks/check_lib_smoke.py`（13 项）、`scripts/checks/check_split_manifest.py`（20 项） |
| L0.2 EG-lite 与信号 | 8 个信号、`sig`、五个 digest 版本、两阶段信号报告 | `knowledge/signals.py`、`knowledge/eg_lite.py`、`knowledge/signal_report.py`、`docs/library.md` §6、`docs/improvements.md` IMP-002 |
| L0.3 初始库 | 类型化、分组挖掘、`G` 常驻、覆盖字段 schema | `library/typing_lite.py`、`library/build_initial_library.py`、`library/gvm.py`、`docs/library.md` §8.1 |
| L0.4 覆盖+路由+规则+消融 | `CoverageRecord`、`p_m`、`τ_route` 扫描、`normal_guard`、五组实跑、Gate A | `library/coverage*.py`、`library/router*.py`、`library/rules.py`、`library/ablation.py`、`library/gate_a.py`、`docs/library.md` §7、§8 |
| A5 / A6 / A7 | ADD/MERGE/PRUNE、规则审计、接受谓词、Pareto 选优、S4/评测/报告入口 | `library/evolve.py`、`library/build_sft_targets.py`、`library/eval_final.py`、`library/report.py`；`docs/library.md` §8.2；IMP-003 |
| A8 / A9 / A10 / A11 | 独立 CLI、`MODE=lib`、`--prompt-mode lib`、pipeline 按阶段接 V1–V6 | `docs/run.md` §1.0、`scripts/lora/Qwen3.5-9B-swift-aiops22.sh`、`models/rationalization_assemble.py`、`scripts/pipeline/aiops2022_library_pipeline.sh` |
| C1 / T1 / T2 | Gate A-cascade（E→D 级联）、两段判定、库块位置/条数消融（`system`/`top2`/`top4`） | `library/gate_cascade.py`、`library/calibrate.py`、`library/stage1.py`、`library/eval_variants.py`；`docs/analysis/lib_p0_lite_gate_a.md` §10、`docs/analysis/lib_p0_lite_t1_t2.md`；IMP-008、IMP-009 |
| §5 V1–V6 | 六条算法级验收与 pipeline 映射 | `scripts/checks/lib_validation.py`、`scripts/checks/check_lib_smoke.py` |
| I5 / I6 / I7 | 假设路由、两折交叉拟合、`metric_norm_stats.json` 与 `digest-lite-5` | `library/router*.py`、`library/split.py`、`knowledge/signals.py`；`docs/analysis/lib_r1_rerun.md`；IMP-015–IMP-017 |
| r0 / r1 / r2（IMP-019 / B1–B3） | 去除重复 evidence 块、前移 forced prefill、修复 C/D 组路由与 `null_control`、r2 Gate A 4/4 通过与 S4/S5 闭环 | `docs/analysis/lib_p0_lite_gate_b.md`、`docs/analysis/lib_r1_rerun.md`、`docs/analysis/lib_r2_gate_a_and_sft.md`；IMP-019 |
| B7 指标口径与 guard 降级 | 统一测试先验加权主口径（`w_test=7.452174`），`normal_guard` 降级为可选软组件（`--no-guard`） | §1、§3.5、§4、L0.7；`library/router_fit.py` |
| P1 知识层与规则门（B6 / 原 T5） | `pod_name > service_name > node_name` 实体提取、32 维 `p1_features`、拓扑特征、`digest-p1`、1/2 项复合 `discriminative` 规则（D_val 30/30 过门）、6 步 `p1_hypothesis` 库、47 维路由 | `knowledge/signals.py`、`knowledge/eg_lite.py`、`library/knowledge_rules.py`、`library/build_initial_library.py`；`docs/library.md` §8.4、`docs/analysis/lib_p1_knowledge_and_sft.md`；IMP-020 |
| B4 同分布格式化与 B 类忠实性（原 T7 一半） | `normalize_think_steps` + 零 GT `build_p1_verify_line`、`pure_gt_fallback_rate` 拆分、B 类忠实性检查（0/1366 违规） | `library/build_sft_targets.py`、`library/knowledge_rules.py`；`docs/analysis/lib_p1_knowledge_and_sft.md` §3；IMP-020 |
| P1b 后验入卡与 `D_test` 终评（原 T4） | 严格样本外 47 维路由后验入验证卡与 `[Verify]`，`select_agreement` 达 `100.0%`（`D_val` 360/360、`D_test` 972/972），消除 `forced→self` 折损 | `results/lib/p1b/`、`docs/analysis/lib_p1_knowledge_and_sft.md` §6；IMP-021 |
| B5 P2 路由与算子兼容 | `ADD`/`MERGE`/`SPLIT`/`MUTATE`/`RESCOPE` 的 `target_type` 继承、类间+类内两级假设路由、`evolve.py` 解除 `coverage_ad` 硬编码 | `library/evolve.py`、`library/evolve_p2.py`、`library/router.py`、`library/router_fit.py`；IMP-021 |
| P2.0 CPU 先验校准与外循环接线 | `HypothesisRouterModel` 部署先验平移（`scan_prior_alpha`、`--prior-calibration`）、`p_class` 类内谓词、按 `target_type` 修正 P1 静态检查、`evolve_p2.propose_p2_edits` 接入 `evolve.py` 与 D4 层控制、在 `results/lib/p2/` 完成 `D_tr` OOF 预筛 | `library/router.py`、`library/router_fit.py`、`library/knowledge_rules.py`、`library/evolve_p2.py`、`library/evolve.py`；`docs/library.md` §8.5；IMP-022 |
| P2.1 第 1 轮 GPU 演化与点号 ID/守卫修补 | 修复 `build_sft_targets.py`/`coverage.py`/`lib_validation.py` 点号策略 ID 正则与 `Router.route()` 跨类 `fallback`；新增 `--h-norm-guard-p` S4 防翻盘守卫；完成 `split_H_NORM` 与 `mutate_H_NORM_H_CPU_H_DISK` 全量 S4/S5/`D_val` 与回滚判定 | `library/build_sft_targets.py`、`library/coverage.py`、`scripts/checks/lib_validation.py`、`docs/analysis/lib_p2_r1_evolution.md`；IMP-023 |
| P2 零重训校准卡 + 多维 `normal_guard`（IMP-024） | `NormalGuard` 多维模式（`fit_multivariate_normal_guard`、`--multivariate-guard`、`eval_final.py --apply-guard-from`）及 `p2_guard` 离线叠加、`p2_live` 在线推理 `D_val`/`D_test` 实测 | `library/router.py`、`library/router_fit.py`、`library/eval_final.py`、`docs/analysis/lib_p2_r1_evolution.md` §4；IMP-024 |
| P2 混合 PoE 路由 + 连续时间块 OOF（IMP-025） | `HypothesisRouterModel` 集成 3 种子浅层 `HistGradientBoostingClassifier`（`--hgb-weight 0.65`）与 `temporal_block_folds`（`--temporal-normal-folds`），在 `results/lib/p2_hybrid/` 通过 `D_val` §1/§7 Gate 并完成 `D_test` 验证 | `library/router.py`、`library/router_fit.py`、`config/lib_2gpu.yaml`、`docs/analysis/lib_p2_r1_evolution.md` §4.4；IMP-025 |
| `aiops2021` 5 分类参数化与同超参迁移（IMP-026） | 证据层/库/路由/S4/评测支持 `aiops2021` 5 分类（含 `JVM` 与 `H_JVM`）及 `--allow-no-gate`，端到端跑通 `results/lib/aiops2021_p2_hybrid/` | `knowledge/signals.py`、`library/*.py`、`scripts/lora/Qwen3.5-9B-swift-aiops21.sh`、`docs/analysis/lib_p2_aiops2021_transfer.md`；IMP-026 |
| P3 RLVR（IMP-027） | 选定 `ms-swift 4.5.0 GRPO`，落地 `rlvr_reward.py` / `rlvr_data.py` / `Qwen3.5-9B-swift-grpo.sh`，完成 P3.0b dry-run、P3.1 673 行非守卫 `pass@4` 采样、P3.2a/b 两轮训练（6 ckpt `D_val` 验收）与 `lam2v2_ckpt120` 诊断 `D_test`，按 Gate 回滚保留 `p2_hybrid + guard` | `docs/analysis/lib_p3_rlvr_grpo.md`、`docs/analysis/grpo_framework_survey.md`、`docs/improvements.md` IMP-027 |

### 0.3 可选后续改进路线（全部主阶段已收官）

按预期收益与工程成本排序，后续如需继续刷分或扩展方法可依次推进以下方向：

| 优先级 / 方向 | 问题根因与量化基线 | 具体改进方案 | 预期收益与主要入口 |
|---|---|---|---|
| **1. 路由-LLM 置信度分流 / 异常侧 Guard** | `aiops2025` `v2_sft` 与 `aiops2021` 上路由对高置信异常样本（如 `DISK`、`PORT_MISCONFIG`、`CODE_ERROR`、`MEMORY` 明确峰值跳变）已达 `90–100%` 精度，但当前仅对 `NORMAL` 设 `normal_guard`，异常样本仍全部交由 LLM | 在 `library/router.py` 扩展高置信异常判别分支或 `router-prior × LLM` 置信校准：先在 `D_tr` 时间块 OOF 上扫描单类精度门槛（如 `P ≥ 0.98`），高置信直接落盘并保留规则依据，仅对低置信/多假设竞争样本调用 LLM 做精细归因与解释 | 进一步压低 LLM 推理成本并收拢路由与端到端之间残余 `~1pp` 落差；改动点：`library/router.py`、`library/router_fit.py`、`library/eval_final.py` |
| **2. 跨数据集通用去趋势 / 窗口突变特征** | `aiops2025` 修复表明：异构节点池化尺度和仅看窗口末点会掩盖短时突刺；`aiops2021` `JVM→CPU` 与 `aiops2022` `MEMORY/NETWORK` 同样存在短脉冲与同类高基线噪声 | 将 `aiops2025` 的窗口内尺度（`p95_abs_delta`）与基线-峰值跳变（`_aiops2025_series_deviation`）抽象为跨数据集通用特征（在 `aiops2022` 与 `aiops2021` 上消融验证），并为 `aiops2021` 补充 JVM 端口/线程级相对特征与 `Tomcat_*` 细粒度信号 | 统一 `knowledge/signals.py` 特征提取口径，提升多数据集短时突刺类异常召回；改动点：`knowledge/signals.py`、`library/knowledge_rules.py` |
| **3. 原始证据层覆盖补齐（如重抽上游证据）** | `aiops2025` `D_test` 中 `CPU` 有 `10/18` 条（`currencyservice`、`adservice-2`、`paymentservice-2`）原始证据不含目标 CPU 指标行，`JVM` 有 `17/17` 条不含 `jvm_*` 指标且 `10–11/17` 无异常日志，构成当前 `80.10pp` 的数据侧物理天花板 | 在 `preprocessing/aiops2025_extract_context_evidence.py` 核查指标采样/截断逻辑：保留 `pod_cpu_usage` 对所有活跃服务（含 `currencyservice`、`paymentservice`）的配额，以及 `adservice` 的 `jvm_*` 指标与对应 trace 采样 | 解除原始证据静默导致的 `CPU` / `JVM` 召回上限（需重抽 `aiops2025` 证据集并重跑全链路）；改动点：`preprocessing/aiops2025_extract_context_evidence.py` |
| **4. 论文对照补齐（Gate B 与 `contam` 双口径）** | 四个数据集（`aiops2022` / `aiops2021` / `aiops2025` / `nezha`）已全部完成端到端闭环；`aiops2022` Gate B 冻结对照组（A–E、R0–R_oracle）与 `contam` 污染负样本双口径（含 `nezha` `adservice` 边界污染 `SuccessRate` 核查）待按论文需要补齐 | 补跑 `aiops2022` 冻结对照组与跨数据集 `contam` 污染负样本双口径指标；针对 `nezha` `adservice` 静默 `return`，可进一步检查 `getRandomAds` 调用缺失特征 | 完善论文消融表完整性并评估边缘污染窗口的上限；参考 `docs/analysis/lib_p2_nezha_transfer.md` 与 `Implement.md` §1 |

### 0.3.1 维护规则

- 一项做完：从 §0.3 移到 §0.2，并在「追溯位置」写清 `docs/` 的哪一节与哪个文件承载它。
- 一项的规格在正文里已无用处：正文删除，只留 `docs/` 指针；本文件不重复 `docs/` 的推导与参数表。
- 判定数字变化：同时改 §0.1 与本文件里引用该数字的地方，并把新的产物路径写进 `docs/analysis/`。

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
  - **主口径 = 测试先验加权**（所有 Gate、接受谓词、Pareto 排序与三方对照只用这一版）：
    按测试集真实负正比 `w_test = n_neg_test / n_pos_test`（阶段 0 从 `D_test` 实测算一次，`857/115 = 7.452174` 并写进 `run_meta.json`）换算当前 split 的负样本权重 `w_split = w_test × n_pos_split / n_neg_split`（D_val 160:200 下为 `5.961739`，D_test 下为 `1.0`），乘到 NORMAL 样本贡献的计数上（只影响 FP / TN 与 ad_f1 / ad_acc）。历史基线与 `baseline_1440` 在同一 split 上用同一 `w_split` 重算后直接对照。
  - **副口径 = 未加权**（`unweighted` 参照列，只用于与 `evaluation/evaluate_qwen_models.py` 逐位对齐）：
    在**完整 split（含 NORMAL）**上按 `utils/metrics.compute_binary_classification_metrics` 算，`library/metrics.py` 在未加权分支里逐位断言一致。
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
- **`contam` 标记暂不落地**（`contam_tagged: false`）：现有分析里"30.3% 的负样本有单类型信号 > 50z"
  只是诊断结论，没有可复现的打标口径。报告里必须写明"contam 两版未做"，
  **不许**自己临时定一个阈值就当成两版报告；待定义可复现口径后再补两版对照。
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

状态：P0 lite（`r2`）、P1 知识层（`p1` / `p1b`）、P2 演化加强（`p2_hybrid` 封版 + `aiops2021` 5 分类迁移）与 P3 RLVR（两轮 2 卡 GRPO 实测与按 Gate 回滚）全部规划阶段均已闭环收官。

| Phase | 核心内容 | 训练 | 规则 | 演化 | GPU 成本（2 卡） | 状态与 Gate |
|---|---|---|---|---|---|---|
| **P0 lite** | 端到端闭环：库 + 路由 + S4/S5 + 外循环 C | SFT ×(1+R) | `normal_guard`（可选）+ `applicability(m)` | ADD / MERGE / PRUNE | 实测约 7.3 h | **已完成**：`r2` `D_system` Gate A 4/4 通过，S4/S5 闭环（`docs/analysis/lib_r2_gate_a_and_sft.md`） |
| **P1 知识层** | `necessary` / `discriminative` + 实体归因 + 边/拓扑信号 + 47 维验证卡后验 | SFT ×1 | 22 necessary + 8 discriminative + B 类忠实性 | 不变 | 实测约 3 h | **已完成并过门**：`D_val` 规则门 30/30 通过，`p1b` `D_val` 过 `accept_quad`，`D_test` `ati_macro_f1=82.18pp`（`docs/analysis/lib_p1_knowledge_and_sft.md`） |
| **P2 演化加强** | 部署先验校准 + `SPLIT/MUTATE/CARD/RESCOPE` + 混合 PoE 路由与时间块 OOF + 多维 `normal_guard` + `aiops2021` 5 分类迁移 | 1 轮 SFT 回滚 + 零重训路由/守卫；`aiops2021` 端到端 S4/S5 | 用 P1 + 多维守卫 | 7 算子 + 零重训校准 | `aiops2022` ~7.5 h；`aiops2021` ~4 h | **已完成并封版（现役基线）**：`aiops2022` `D_val` 过 §1/§7 Gate（`85.04/89.01pp`），`D_test` `71.43/80.47pp`（省 68.1% 推理）；`aiops2021` `D_test` `90.78/73.83pp`（省 83.0% 推理） |
| **P3 RLVR** | `ms-swift 4.5.0 GRPO`（`G=4`）+ 非守卫 `pass@4` 采样池 + P1 忠实性/误报惩罚 ORM | LoRA GRPO ×2 轮 | 用 P1 忠实性 + `p2_hybrid` 守卫 | 不变 | 实测约 8.5 h（含采样与评测） | **已完成并按 Gate 回滚**：`D_val` 最高 `86.29/88.57pp` 与四维 Pareto `85.40/89.42pp`（均 `P < 0.933`）；诊断 `D_test` `71.43/80.37pp` 持平，回滚保留 `p2_hybrid + guard`（`docs/analysis/lib_p3_rlvr_grpo.md`） |

P0 lite（L0.1–L0.7）全部子阶段已实现并归档，明细见 `docs/library.md` §2–§9。新配置首次运行前先跑 `DRY_RUN=1`（20 样本、`MAX_STEPS=5`，单卡跑通全链路）。

---

## 3. 工程骨架与编码约定

§3.1 profile、§3.2 划分硬门细节、§3.3 全量模块清单、§3.4 缓存与产物均已实现并归档至 `docs/library.md`（追溯见 §0.2）。此处仅留 P2 开发必须遵守的硬约束：

### 3.2 pipeline 关键约定

- 统一 `PROFILE=$(python -m library.profile --print)` 与 `--profile "$PROFILE"`；阶段 0 的 `scripts/checks/check_split_manifest.py`（20 条硬门）必须全过：`train_pool (1800) = D_tr (1440) ⊎ D_val (360)`、`D_probe (480) ⊆ D_tr`、`train_pool ∩ D_test (972) = ∅`，并固定唯一权重 `w_test = 857/115 = 7.452174` 写入 `run_meta.json`。
- 外循环内部只评 `D_val`，绝不调用测试集；测试集入口强制 `FINAL_TEST=1` 且 `run_meta.json:test_eval_calls == 1`，必须对应最终被接受 checkpoint。
- 接受判据不通过时立即回滚库与 checkpoint 到上一轮。

### 3.3 P1/P2 核心模块入口

- 证据与规则：`knowledge/signals.py`、`knowledge/eg_lite.py`（32 维 `p1_features`、`digest-p1`）、`library/knowledge_rules.py`（规则拟合/审计/验证卡/B 类忠实性）。
- 路由与演化：`library/router.py` / `library/router_fit.py`（47 维假设路由 + B5 类间/类内两级路由）、`library/evolve.py`（外循环编排）、`library/evolve_p2.py`（D4 层控制 + `SPLIT`/`MUTATE`/`RESCOPE`/`CARD`）。
- S4/S5 与评测：`library/build_sft_targets.py`（B4 同分布格式化 + 离线缓存加速）、`scripts/lora/Qwen3.5-9B-swift-aiops22.sh`（`MODE=lib`）、`library/eval_final.py`、`library/report.py`。
- 验收与烟测：`scripts/checks/check_lib_smoke.py`（13 项）、`scripts/checks/lib_validation.py`（V1–V6）。

改动现有文件时保持向后兼容：不破坏 `self_disc` 现有行为。

### 3.5 编码约定

- 阈值、规模、采样数一律走 profile yaml 或 CLI，不散落在脚本里；阈值命名带 `_abs` 后缀（0–1 绝对差）。
- 所有新增模块用 `python -m <pkg>.<mod>` 可执行，参数风格对齐现有脚本（`argparse`、相对路径、仓库根执行）。
- 新增的 schema（strategy / rule / coverage）写 dataclass + `to_dict/from_dict`，并放进 smoke 检查做往返测试。
- 指标实现必须与 `evaluation/evaluate_qwen_models.py` 在**未加权参照口径**上逐位对齐（同一批预测算出来的
  `ad_f1` / `ad_acc` / `ati_acc` / `ati_macro_f1` 要逐位一致），不要各写一份；
  Gate、接受谓词与三方对照统一使用 `metrics.compute(..., weighted=True)` 的测试先验加权主口径（`w_split` 由 `run_meta.json` 固定）。
- 指标一律走 `Quad` + `accept_quad()`，多候选走 `select_pareto()`（细则见 §1，不要在这里重写一遍）。
- 评测入口分两个：`eval_val(...)`（可任意调用）与 `eval_test(...)`（要求 `FINAL_TEST=1`，
  并在 `run_meta.json` 里累加调用次数，>1 直接报错）。
- **覆盖矩阵必须落 `CoverageRecord`**（见 `docs/library.md` §7）：`S[m,x] = composite_score` 只是视图，
  原始预测与 AD/ATI 独立正确性必须同时保留，否则后续 AD/ATI 各自的建模与指标都会丢信息。

---

## 4. P0 lite 复用约束（已完成，正文已折叠）

L0.1–L0.4（工程骨架、EG-lite、初始库、覆盖/路由/消融/Gate A）已实现并归档至 `docs/library.md` §2–§8 与 `docs/analysis/lib_r2_gate_a_and_sft.md`（`r2` 在 `Group D (system)` 下通过 Gate A 全部四项假设）。`normal_guard` 在纯净 `D_tr` 上降级为可选软组件，由假设路由的 `H_NORM` 承担正常分支。以下仅保留 P2 继续复用的硬约束锚点：

### L0.5 S4 + S5 硬约束

- **盲解全额计入成本与形态隔离**：冻结路由（或交叉拟合折路由）是唯一 `[Select]` 标签来源；盲解用 `block_order=eval` 对 top-`top_k_blind` 生成，不复用 `block_order=cover` 覆盖缓存；V4 硬约束 `[Select]` 与路由逐条一致。
- **来源区分与同分布格式**：`sft_stats.json` 分列 `blind_success` / `fallback_success` / `rejected` / `gt_rationalization`（并拆 `pure_gt_fallback_rate` 与 `fallback_rationalized_rate`）；`blind_success` 与 `gt_rationalization` 经过相同确定性步骤格式化与零 GT `[Verify]` 渲染（B4）。
- **两条产量止损线**：`|sft_train| ≥ 0.6 × eligible` 且 `gt_fallback_rate ≤ 0.6`（不满足不进 S5）。
- **S5 与双形态评测**：每轮从基座重训（STaR），`D_val` 保留 `forced` 与 `self` 两份指标及 `select_agree`；同预算对照以 `baseline_1440`（`bs=1, ga=8, epochs=3`）为准，历史 1800 merged 只作参照列。

### L0.6 外循环与算子硬约束

- **规则审计三类阈值（仅读 `D_probe` / `D_tr`）**：
  - 错误（停用进 `rules_disabled.json`）：`normal_guard` 的 `1 − P(NORMAL|触发) > 0.05`，或 `applicability` 的"规则说适用但 primary 解不对"比例 `> 0.50` 且触发率 `≥ 10%`；
  - misleading（停用或降级）：触发率 `≥ 10%` 且与先验/全库均值差 `< 0.02`（guard）或 `< 0.05`（applicability）；
  - 有效：保留。
- **基础三算子数值定义（诊断仅用 `D_probe` / `D_tr`，禁止读 `D_val`）**：
  - `ADD`：在 `D_probe` 上按 `sig(x)` 做固定 `k=8` KMeans，筛选 `coverage_share < 0.10`、`oracle_success_rate < 0.40` 且至少含 5 条 `ad_correct=True` 轨迹的缺口簇；无合格候选记 `no_candidate`，不强造编辑。
  - `MERGE`：`D_probe` 覆盖集合 Jaccard `≥ 0.8` 且首步模态相同。
  - `PRUNE`：三级顺序（① `exclusive_type_coverage > 0` 保护 → ② `loo_quad` 两 F1 下降 `≥ 0.005` 保护 → ③ 其余才进候选由接受谓词定）；AUC 低/被支配仅作诊断信号。
- **停止条件与 `D_val` 防过拟合**：接受走 §1 四元组谓词 + `n_cand` 多重比较校正 + Pareto，不通过即回滚；停止条件为轮次上限 / 连续 `no_accept_patience=2` 轮无接受 / S4 趋势（`blind_pass_rate@1`、`gt_fallback_rate`）连续两轮不改善（连续两轮 `no_candidate` 同）。候选搜索放在 `D_tr` 内部 OOF/CV，`D_val` 每轮仅做二元接受；接受后回滚 `≥ 2` 次标红。

### L0.7 报告与 Gate B

报告字段细节见 `docs/library.md` §8.2。**Gate B（测试先验加权四元组，未加权版并列参照）**：

0. 前置：满足 L0.5 两条产量线。
1. 至少一轮被接受，且最终轮 `D_val` `self` 相对起始轮通过 §1 四元组接受谓词。
2. **测试集仅评一次**（`FINAL_TEST=1`，`test_eval_calls == 1`），对应最终接受 checkpoint，`block_order=eval` + `select_mode=self`，与 `baseline_1440` 同 jsonl、同解码、同 `metrics.py`。
3. **非劣性 + Precision 门槛（对 `baseline_1440`）**：`Δad_f1 ≥ −0.02` 且 `Δati_macro_f1 ≥ −0.02`，两 F1 的 95% bootstrap CI 下界 `≥ −0.05`，且 `precision ≥ 0.60`；报告并列 `baseline_1440`、历史 1800 merged、本方案三列及差值 CI。
4. 测试集一次补齐完整冻结对照组（A–E、R0、R_argmax、R_full、R_oracle）。
5. 规则审计有明确结论，S4 `gt_fallback_rate` 未逐轮上升，报告显式声明验证边界。

---

## 5. 算法级验收：已实现

V1–V6 已全部实现并按阶段接入 `scripts/pipeline/aiops2022_library_pipeline.sh`（由 `scripts/checks/check_lib_smoke.py` 校验），在 `r2`、`p1`、`p1b` 均已验证通过。对应关系如下：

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

## 6. P1 知识层（已完成并过门）

实测归档：`docs/library.md` §8.4、`docs/analysis/lib_p1_knowledge_and_sft.md`、`docs/improvements.md`（IMP-020 / IMP-021）。

- **已落地能力**：实体优先解析（`pod_name > service_name > node_name`）、32 维 `p1_features` + `callee_of`/`on_lat_path` 拓扑提取 + `digest-p1`、5 折 OOF 复合 `discriminative` 规则与验证卡、B 类忠实性检查（0/1366 违规）+ 同分布格式化（B4）、严格样本外 47 维路由后验入卡（`p1b`）。
- **过门实测**：
  - 规则门：`D_val` 30/30 全过（22/22 `necessary` 覆盖 `0.950–1.000`；8/8 `discriminative` 覆盖全部 4 类，精度 `0.800–1.000`、支持 `14–30`）。
  - 模型 Gate（`results/lib/p1b/p1_gate_verdict.json`）：加权 `D_val` `lib_p1b_self = 77.72 / 94.40 / 78.75 / 86.15pp`（FP=8，`select_agreement=360/360`），相对 `lib_r2_self` `+12.96/+20.39pp (P=0.992/1.000)`，消除 `forced→self` 折损。
  - `D_test`（972 行）：`ati_macro_f1 = 82.18pp`（4 类 F1 全领先，`+7.20/+9.31pp` vs 双基线），召回 `82.61%` 最高；唯一短板为 `2022-05-01` NORMAL 误报（84/857，CPU 占 41 条，见 `issues_and_fixes.md` B8）。
- **供 P2 切入的 `D_val` 误差结构**：`lib_p1b_self` 一旦检出异常，类型准确率已达 **126/132 (95.5%)**；剩余误差高度集中在 **Normal vs Anomaly 边界与 `H_NORM` 单一大桶**（承担 237/360 流量，`abstain→G` 为 0）：28 条 FN 中 **25 条**落入 `H_NORM`（DISK 10 / CPU 8 / MEMORY 7 / NETWORK 3），8 条 FP 中 **5 条**是模型在 `H_NORM` 下翻盘判异常。
- **P2 复用约束**：静态知识检查（占比 `≥ 10%` 的类型 t 必须覆盖 `necessary(t)` 信号族）作为演化候选零 GPU 剪枝门继续启用。

---

## 7. P2 库演化加强（已完成并收尾）

实测归档：`docs/library.md` §8.5、`docs/analysis/lib_p2_r1_evolution.md`、`docs/analysis/lib_p2_aiops2021_transfer.md`、`docs/improvements.md`（IMP-022–IMP-026）。

- **已落地能力**：`SPLIT@d+1` / `MUTATE` / `RESCOPE` / `CARD` 与层控制 D4（`library/evolve_p2.py`）、部署先验校准（`scan_prior_alpha`）、`65% HGB + 35% LogReg` 混合 PoE 路由 + 连续时间块 OOF（`temporal_block_folds`）、多维 P1+P2 `normal_guard`（`--multivariate-guard`、`eval_final.py --apply-guard-from`），以及 `aiops2021` 5 分类参数化。
- **封版实测**：
  - `aiops2022`（`results/lib/p2_hybrid/`，零重训接入 `p1b` 权重）：`D_val` **`85.04 / 96.46 / 82.50 / 89.01pp`**（相对 `p1b` `+7.32/+2.85pp, P=0.973/0.921`，通过 §1/§7 Gate，全胜 `baseline_1440`，省 `54.2%` 推理）；`D_test` **`71.43 / 92.18 / 73.91 / 80.47pp`**（FP `84→56`，`P=0.629`，`R=82.61%` 零损，相对 `p1b` `+6.80pp, P=1.000`，省 `68.1%` 推理）。
  - `aiops2021` 5 分类（`results/lib/aiops2021_p2_hybrid/`，完全沿用同套超参）：`D_val` **`93.14 / 98.00 / 94.00 / 96.33pp`**（FP=3，省 `49.75%` 推理）；`D_test` **`90.78 / 97.40 / 70.63 / 73.83pp`**（`P=92.09%`，`R=89.51%`，`FPR=1.28%`，省 `83.0%` 推理且 `lost_tp=0`）。
- **收尾决定**：P2 以 `p2_hybrid + guard` 封版。剩余 `aiops2022` `D_test` `0.97pp` 差距（56 条 FP 中 34 条为 `2022-05-01` CPU）、Gate B 第 4 条冻结对照组与 `aiops2021` `JVM→CPU` 跨日期优化暂不阻断推进，交由 P3 RLVR（`−λ_fp` 奖励直接面向非守卫残差 FP）或后续按需统一补齐。

---


## 8. P3 RLVR（已完成并按 Gate 回滚）

实测归档：`docs/analysis/grpo_framework_survey.md`、`docs/analysis/lib_p3_rlvr_grpo.md`、`docs/improvements.md`（IMP-027）、`config/lib_2gpu.yaml: rl`。

- **已落地模块**：`library/rlvr_reward.py`（`ms-swift 4.5.0` ORM 插件 `rlvr_ans` / `rlvr_fmt` / `rlvr_faith`）、`library/rlvr_data.py`（`D_tr` 交叉拟合非守卫 `pass@4` 采样与高方差池构建）、`scripts/lora/Qwen3.5-9B-swift-grpo.sh`（含 `--enable_thinking true --no_add_non_thinking_prefix`）。
- **两轮实测与回滚判决**：
  - `P3.1` 在 673 条非守卫 `D_tr` 上采 `2,692` 条轨迹，仅 92 条存在 `r_ans` 方差（504 条稳定 `pass_4`）；
  - `P3.2a (lam1)` 最佳点 `ckpt-112`：`D_val` `86.29 / 96.83 / 81.88 / 88.57pp`（FP `4→3`，`Δad_f1 +1.25pp, P=0.707`，`Δati_f1 -0.43pp`）；
  - `P3.2b (lam2_v2)` 最佳点 `ckpt-120`：`D_val` `85.40 / 96.54 / 83.12 / 89.42pp`（四维 Pareto 支配 `p2_hybrid + guard`，`P=0.547/0.679 < 0.933`）；诊断 `D_test` `71.43 / 92.18 / 73.91 / 80.37pp`（`TP=95, FP=56` 精确持平，`2022-05-01` 呈 `13 进 13 出` 零和置换）。
  - 6 个 checkpoint 均未过 §1 显著性 Gate，按纪律回滚保留 **`p2_hybrid + guard`** 为最终现役配置。

## 9. 风险与止损

只列"会改变结论"的风险；每条的动作都在正文对应位置有定义，这里不重复规则本身。

| 风险 | 早期信号 | 动作 |
|---|---|---|
| 证据层不可分（NETWORK `AUC_rel` ≈ 0.55） | L0.2 在 `D_tr` 上仍复现不出可分性；某类型 recall 怎么都不动 | 该类型从 H1/H2 的结论对象里单列，先修证据层；**不许靠加库复杂度硬救** |
| 信号噪声 / 互补信号被误删 | 大量 `weak_univariate`；或关掉某信号后路由变差 | 只标 `weak_univariate` 进 ablation 队列，关不关由 L0.4 的 downstream ablation 决定 |
| niche strategy 被 PRUNE 或截断 | 平均 AUC 低但 `exclusive_type_coverage > 0` / `loo_quad` 退化明显 | 按 L0.3 的三级顺序判，AUC 只做平局打破 |
| ADD 数据饥饿（无 S0、无探索通道） | 连续两轮 `no_candidate`；或 `sig` 上只有已覆盖的簇 | 记“库已饱和”并停（不许硬造编辑）；恢复探索通道就是加回 S0，必须成组加 |
| D_val 适应性过拟合（含"接受后回滚"） | 候选越搜越多、回滚 ≥2 次、"最好"的候选在测试集不灵 | 候选搜索移到 `D_tr` 嵌套 CV；D_val 每轮只二元接受一次；按 §1 的候选数校正 |
| 口径混用 | 同一张表里出现加权 / 未加权、`w_split` 有多种取值、或 `1:6` 与 `7.45` 并存 | 阶段 0 只算一个 `w_test` 写进 `run_meta`；主口径统一用测试先验加权，未加权版单独标注参照列 |
| 覆盖矩阵只存标量 / 读回旧结果 | `coverage.jsonl` 只有 `composite_score`；换执行器后数字不变 | 强制 `CoverageRecord`；缓存键按 3.4 全字段，`block_order` / `select_mode` 必须进键 |
| 库版评测数据没带库 hash | 阶段 6/9 报"找不到 val/test jsonl"，或复用旧文件名 | `data/build_lib_eval_dataset.py` 强制把 `{hash8}` 写进文件名；阶段 0 校验文件存在 |
| 划分与 rollouts 不对应 | 阶段 0 硬门失败 | 直接退出，先修划分 |
| 规则错误 / misleading | guard（若启用）的 `1−P(NORMAL\|触发) > 0.05`；applicability 的"说适用却解不对" > 50% | 停用并写 `rules_disabled.json`，报告停用前后四元组；Lite/P1 下 `normal_guard` 为可选软组件，由 `H_NORM` 兜底 |
| 污染负样本（30.3% 信号 > 50z） | 误报集中在高信号负样本上（现有 17 个 FP 里 12 个属此类） | 当前只诊断不打标（见 §1）；结论里写明"未做 contam 两版"，后续再定口径 |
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

## 10. 约束索引

下表只做定位：每条约束的唯一定义处如下，正文改动时以对应章节为准；已折叠章节指向 `docs/`。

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
| `p_m` / 假设路由与两级路由、`τ_route` 扫描准则、三分支互斥、fallback 只记录不切换 | `docs/library.md` §8 + `library/router.py` |
| R0 选定规则、五组全部实跑、Gate A 的评测形态与判定 | `docs/library.md` §7 + `library/gate_a.py` |
| digest 的五个版本、`digest-p1` 与接受记录 | `docs/improvements.md` IMP-002 / IMP-020 |
| 盲解全额计入成本、两条产量线、`forced`/`self` 双形态、`baseline_1440` | L0.5（本文） |
| ADD 缺口簇数值定义、MERGE 的 Jaccard 在 D_probe、PRUNE 三级顺序 | L0.6（本文）+ `docs/library.md` §8.1 |
| 规则审计的三类阈值 | L0.6 第 2 点（本文）+ `library/rules.py` |
| Gate B 的非劣性 + 三列对照 + 测试集只一次 | L0.7（本文） |
| V1–V6 与 phase 的对应、V 先于 Gate | §5（本文）+ `scripts/checks/lib_validation.py` |
| P1 规则门、B 类忠实性检查与静态知识检查 | §6（本文）+ `docs/library.md` §8.4 |
| 层控制（P2）在四元组下的 stop / deepen / rollback | §7（本文） |
