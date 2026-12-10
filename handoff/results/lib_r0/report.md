# Meta-CoT library: P0 lite report

- run dir: `results/lib/r0`
- profile: `2gpu`
- git sha: `c3c8988`
- normal weight `w`: `7.452174` (from D_test labels, the only w in the phase)
- library: `results/lib/r0/library_it0.json`
- final checkpoint: `checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_r0/checkpoint-114-merged`
- test_eval_calls: `0`

## 1. Verdicts

| gate | result | evidence |
|---|---|---|
| Gate A | FAIL | `gate_a_verdict.json` |
| Gate B | FAIL | `gate_b_verdict.json` |

Neither Gate A nor Gate A-cascade passed, so stages 4-9 are not legitimately runnable on this run. The missing rows below are marked `not_run`; they are not zeroes.

## 2. Split and data discipline

| split | NORMAL | CPU | MEMORY | NETWORK | DISK | total |
|---|---|---|---|---|---|---|
| train_pool | 1000 | 200 | 200 | 200 | 200 | 1800 |
| train | 800 | 160 | 160 | 160 | 160 | 1440 |
| probe | 267 | 54 | 53 | 53 | 53 | 480 |
| val | 200 | 40 | 40 | 40 | 40 | 360 |
| test | 857 | 29 | 29 | 29 | 28 | 972 |

- D_probe ⊆ D_tr, D_tr ⊎ D_val = train_pool, train_pool ∩ D_test = ∅; `split_check.md` carries the 20 hard gates.
- D_val is read for accept/reject only. The round artifacts record each read; no fitting function receives a `split=val` row.

## 3. Gate A and the five groups


### Oracle coverage (D_val, two denominators)

- `coverage_val.jsonl` is missing; oracle coverage not computed.

## 4. D_val by round

| round | mode | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | precision | FP | select_agree |
|---|---|---|---|---|---|---|---|
| r0 | forced | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.7485714285714286 | 44 | 1.0 |
| r0 | self | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.6160714285714286 | 86 | 0.0028 |

`forced` prefills the frozen route and is directly comparable to Gate A; `self` is the deployment shape and is the one Gate B judges. Their difference is the cost of internalizing the selection.

### T1 calibrated decision (threshold from D_probe)

- tau = `0.060087`, precision floor = `0.6`, feasible = `True`; selection split = D_probe.
| target | arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | precision | FP |
|---|---|---|---|---|---|---|
| val_self | argmax | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.6160714285714286 | 86 |
| val_self | calibrated | 72.02pp | 70.00pp | 55.62pp | 57.26pp | 0.6150442477876106 | 87 |
| val_forced | argmax | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.7485714285714286 | 44 |
| val_forced | calibrated | 78.44pp | 80.00pp | 60.62pp | 65.69pp | 0.7528735632183908 | 43 |

### T1 stage-1 evidence classifier

- tau = `0.336694`; fitted on D_probe with OOF predictions; the LLM supplies the type only.
| target | arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | precision | FP |
|---|---|---|---|---|---|---|
| val_self | LLM | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.6160714285714286 | 86 |
| val_self | stage1 | 76.88pp | 77.78pp | 50.62pp | 55.42pp | 0.7150537634408602 | 53 |
| val_self | P(Δ>0) | 0.979 | 0.999 | 0.000 | 0.087 | | |
| val_forced | LLM | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.7485714285714286 | 44 |
| val_forced | stage1 | 76.88pp | 77.78pp | 55.00pp | 62.03pp | 0.7150537634408602 | 53 |
| val_forced | P(Δ>0) | 0.321 | 0.226 | 0.000 | 0.005 | | |
| val_self_system | LLM | 75.94pp | 76.94pp | 58.75pp | 65.30pp | 0.7081081081081081 | 54 |
| val_self_system | stage1 | 76.88pp | 77.78pp | 53.12pp | 62.61pp | 0.7150537634408602 | 53 |
| val_self_system | P(Δ>0) | 0.641 | 0.610 | 0.000 | 0.026 | | |
| val_self_top2 | LLM | 74.27pp | 73.06pp | 65.00pp | 68.07pp | 0.6451612903225806 | 77 |
| val_self_top2 | stage1 | 76.88pp | 77.78pp | 56.88pp | 62.23pp | 0.7150537634408602 | 53 |
| val_self_top2 | P(Δ>0) | 0.849 | 0.954 | 0.000 | 0.000 | | |
| val_self_top4 | LLM | 74.30pp | 71.94pp | 62.50pp | 62.29pp | 0.6266094420600858 | 87 |
| val_self_top4 | stage1 | 76.88pp | 77.78pp | 56.25pp | 59.87pp | 0.7150537634408602 | 53 |
| val_self_top4 | P(Δ>0) | 0.835 | 0.979 | 0.000 | 0.068 | | |

### T2 library-block ablation (D_val)

| variant | mode | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | precision | FP | select_agree |
|---|---|---|---|---|---|---|---|
| baseline | forced | 78.21pp | 79.72pp | 60.62pp | 65.69pp | 0.7485714285714286 | 44 | 1.0 |
| baseline | self | 71.88pp | 70.00pp | 55.62pp | 57.26pp | 0.6160714285714286 | 86 | 0.0028 |
| system | forced | 79.41pp | 80.56pp | 66.25pp | 71.78pp | 0.75 | 45 | 1.0 |
| system | self | 75.94pp | 76.94pp | 58.75pp | 65.30pp | 0.7081081081081081 | 54 | 0.0 |
| top2 | forced | 79.53pp | 80.56pp | 63.12pp | 67.07pp | 0.7472527472527473 | 46 | 1.0 |
| top2 | self | 74.27pp | 73.06pp | 65.00pp | 68.07pp | 0.6451612903225806 | 77 | 0.4022 |
| top4 | forced | 78.81pp | 80.28pp | 63.12pp | 69.00pp | 0.7542857142857143 | 43 | 1.0 |
| top4 | self | 74.30pp | 71.94pp | 62.50pp | 62.29pp | 0.6266094420600858 | 87 | 0.0615 |
- system/forced vs baseline: P(Δ ad_f1>0) = `0.717`, P(Δ ati_macro_f1>0) = `0.972`.
- system/self vs baseline: P(Δ ad_f1>0) = `0.933`, P(Δ ati_macro_f1>0) = `0.967`.
- top2/forced vs baseline: P(Δ ad_f1>0) = `0.731`, P(Δ ati_macro_f1>0) = `0.643`.
- top2/self vs baseline: P(Δ ad_f1>0) = `0.820`, P(Δ ati_macro_f1>0) = `0.998`.
- top4/forced vs baseline: P(Δ ad_f1>0) = `0.609`, P(Δ ati_macro_f1>0) = `0.782`.
- top4/self vs baseline: P(Δ ad_f1>0) = `0.843`, P(Δ ati_macro_f1>0) = `0.919`.

- two-call: stage1 self `72.21pp` -> stage2 forced `76.74pp`; model selections `358/358`.

## 5. S4 targets and trends

| round | eligible | targets | blind@1 | top-k | gt_fallback | validation_rejection(blind/gt) |
|---|---|---|---|---|---|---|
| r0 | 960 | 596 | 0.6396 | 0.8115 | 0.4219 | 0.6351/0.3827 |

Production lines are fixed before S5: `|sft_train| >= 0.6*|D_tr \ D_probe|` (eligible) and `gt_fallback_rate <= 0.6`; `target_ratio_d_tr` is a reference column.
- final source counts: `{'blind_success': 348, 'fallback_success': 207, 'gt_rationalization': 248, 'rejected': 364}`
- final branch counts: `{'guard': 1, 'abstain': 0, 'routed': 595}`
- select distribution: `{'probe': {'n': 480, 'branch_counts': {'guard': 6, 'abstain': 0, 'routed': 474}, 'branch_share': {'guard': 0.0125, 'abstain': 0.0, 'routed': 0.9875}, 'primary_counts': {'S4': 451, 'S3': 19, '__none__': 6, 'S1': 2, 'S5': 2}}, 'train_minus_probe': {'n': 960, 'branch_counts': {'guard': 18, 'abstain': 0, 'routed': 942}, 'branch_share': {'guard': 0.0187, 'abstain': 0.0, 'routed': 0.9812}, 'primary_counts': {'S4': 889, 'S3': 43, '__none__': 18, 'S2': 2, 'S5': 4, 'S1': 4}}, 'branch_share_delta': {'guard': 0.0062, 'abstain': 0.0, 'routed': -0.0063}, 'warning': False, 'rule': 'any branch share difference above 10 pp is flagged'}`

## 6. Rule audit

`not_run`: `rules_audit.json` / `rules_audit.md` is missing.

## 7. Signals (two stages)

| signal | missing rate | AUC CPU/MEMORY/NETWORK/DISK | p99 |
|---|---|---|---|
| node.M.cpu | 0.0 | 0.8315/0.8063/0.6067/0.8454 | 479.960192 |
| node.M.mem | 0.000556 | 0.6855/0.8798/0.5145/0.8117 | 8.636532 |
| node.M.disk_io | 0.027222 | 0.49/0.5804/0.4888/0.7772 | 1422.0 |
| node.M.latency | 0.102778 | 0.5551/0.4224/0.7145/0.4971 | 434.274499 |
| node.T.err_span | 0.0 | 0.5289/0.5165/0.6938/0.5289 | 0.333636 |
| node.T.self_time | 0.002222 | 0.7178/0.5635/0.7573/0.5539 | 121.792627 |
| node.L.severity | 0.0 | 0.5389/0.5414/0.7289/0.5464 | 4.0 |
| edge.latency | 0.104444 | 0.6423/0.4545/0.8192/0.4149 | 578.901889 |

- hard failures: `[]`
- weak univariate: `['edge.latency', 'node.L.severity', 'node.M.disk_io', 'node.M.latency', 'node.M.mem', 'node.T.err_span', 'node.T.self_time']`
- action: `no signal is switched off here; hard_failure means fix the extractor, weak_univariate means queue for the L0.4 downstream ablation`

## 8. Routing

- OOF AUC: `{'G': 0.563109243697479, 'S1': 0.4703998447204969, 'S2': 0.5254054054054054, 'S3': 0.49291537267080743, 'S4': 0.5391908279131298, 'S5': 0.5214265171124532}`
- OOF variance: `{'G': 0.0005358775305037442, 'S1': 0.00020827895373383312, 'S2': 0.0004508658482377228, 'S3': 0.00039591864813053805, 'S4': 0.00022919051373245913, 'S5': 0.0002212845093430475}`
- top-1 agreement: `{'top1_agreement': 0.7928, 'comparable_samples': 222, 'note': 'samples no strategy solves are excluded: there is no right choice there'}`
- ECE: `0.0192`
- guard: `{'dimension': 0, 'dimension_name': 'max_rel_dev_cpu', 'threshold': 0.177683, 'direction': 'below', 'trigger_rate': 0.0125, 'normal_precision': 1.0, 'admitted': True, 'reason': 'trigger rate 0.013 >= 0.01 and P(NORMAL|trigger) 1.000 >= 0.95'}`
- tau_route: `0.65`
- abstain rate at the chosen tau: `0.0`; scan reason: ati_macro_f1 0.5975 is the best among 14 qualified tau values

- probe: cells=1440, coverage_estimation_n=1, parse_failures=7, prefill_miss_rate=0.0
- 覆盖矩阵的估计精度由 profile 的 probe_size 决定；不同 profile 的 strategy AUC 与 top-1 一致率不能当作完全可比。

## 9. Library coverage structure

| entry | source | routed share | exclusive | loo Δad_f1 | loo Δati_macro_f1 | AUC |
|---|---|---|---|---|---|---|
| G | init | None | 0 | None | None | None |
| S1 | init | None | 0 | None | None | None |
| S2 | init | None | 0 | None | None | None |
| S3 | init | None | 0 | None | None | None |
| S4 | init | None | 0 | None | None | None |
| S5 | init | None | 0 | None | None | None |

Truncation order: exclusive coverage first, then the two F1 drops, then mean AUC. AUC never decides on its own.

## 10. How much is still not learned

The two segments are reported separately and are not subtracted from each other: the first is measured under the `cover` prompt shape, the second under `eval`.

## 11. Reliability and D_val usage

- coverage_estimation_n: probe=`1` val=`None`
- route_oof_variance: `{'G': 0.0005358775305037442, 'S1': 0.00020827895373383312, 'S2': 0.0004508658482377228, 'S3': 0.00039591864813053805, 'S4': 0.00022919051373245913, 'S5': 0.0002212845093430475}`
- per_strategy_success_rate_ci: `{'G': [0.6479, 0.7622], 'S1': [0.7092, 0.8157], 'S2': [0.7136, 0.8195], 'S3': [0.7092, 0.8157], 'S4': [0.7493, 0.8494], 'S5': [0.7048, 0.8119]}`
- evolve history: `None`
- stop reason: `not stopped`
- D_val reads: Gate A (H1/H2/H3), the ablation, and one binary accept/reject per round. Candidate search is on D_probe; nested CV folds are recorded by the round procedure when it runs.

## 12. P0 verification boundary

- 推理忠实性未验证：S4 只做 A 类目标完整性检查（格式、证据 ID 存在、标签一致、步骤数与模态前缀），不判断证据是否支持结论。
- 深度/层未验证：P0 的 d 固定为 1，步骤只用模态粗分类，没有层控制。
- 知识约束未验证：P0 没有 necessary / discriminative 规则，编辑前没有 EG 谓词静态检查。
- 运行时 Switch 未实现：只记录候选 fallback，只报离线 fallback 增益。
- S0 自拟计划在 lite 中不作为数据源；ADD 只用库模式 rollouts 的成功轨迹。
- contam 两版未做：本轮没有可复现的打标口径，报告不把 50z 诊断当成两版结果。

## 13. Gate B checklist

| check | status | detail | evidence |
|---|---|---|---|
| gate_a_passed | fail | neither Gate A nor Gate A-cascade passed | `gate_a_verdict.json / gate_a_cascade_verdict.json` |
| accepted_round_exists | not_run | the outer loop never started because Gate A failed | `evolve_log.jsonl` |
| production_lines | pass | target_ratio=0.6208 gt_fallback_rate=0.4219 | `sft_stats.json` |
| test_evaluated_once | not_run | test_eval_calls=0 | `run_meta.json` |
| final_val_improves_over_r0 | fail | informational when no round was accepted | `metrics_val_self.json` |
| test_results_present | not_run | FINAL_TEST=1 has not been run | `test_metrics.json` |
| final_checkpoint_matches_test | not_run | no test run to bind to the final checkpoint | `run_meta.json` |
| noninferiority_vs_baseline_1440 | not_run | baseline_1440 test predictions are missing | `baseline_1440/preds_test.jsonl` |
| frozen_test_controls | not_run | 0 frozen control files | `test_controls/` |
| rule_audit_conclusion | fail | 0 audited rules, 0 disabled | `rules_audit.json` |
| s4_trend_explainable | not_run | fewer than two S4 rounds | `sft_stats.json` |
| verification_boundary_declared | pass | the report carries the five boundary lines plus the contam note | `report.md` |

Gate B: **FAIL** (2 pass / 3 fail / 7 not_run).

## 14. Artifact index

- `split_manifest.json`
- `split_check.md`
- `signal_report.json`
- `library_it*.json`
- `coverage_probe.jsonl`
- `coverage_val.jsonl`
- `router.json`
- `rules.json`
- `rules_audit.json`
- `ablation.json`
- `gate_a_verdict.json`
- `evolve_log.jsonl`
- `sft_stats.json`
- `metrics_val_self.json`
- `metrics_val_forced.json`
- `report.md`
- `gate_b_verdict.json`
- `test_metrics.json`

