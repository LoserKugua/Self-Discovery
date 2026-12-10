# Gate B

- passed: **False**
- pass/fail/not_run: 2/3/7

| check | status | detail |
|---|---|---|
| gate_a_passed | fail | neither Gate A nor Gate A-cascade passed |
| accepted_round_exists | not_run | the outer loop never started because Gate A failed |
| production_lines | pass | target_ratio=0.6208 gt_fallback_rate=0.4219 |
| test_evaluated_once | not_run | test_eval_calls=0 |
| final_val_improves_over_r0 | fail | informational when no round was accepted |
| test_results_present | not_run | FINAL_TEST=1 has not been run |
| final_checkpoint_matches_test | not_run | no test run to bind to the final checkpoint |
| noninferiority_vs_baseline_1440 | not_run | baseline_1440 test predictions are missing |
| frozen_test_controls | not_run | 0 frozen control files |
| rule_audit_conclusion | fail | 0 audited rules, 0 disabled |
| s4_trend_explainable | not_run | fewer than two S4 rounds |
| verification_boundary_declared | pass | the report carries the five boundary lines plus the contam note |

