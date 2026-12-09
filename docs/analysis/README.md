# 分析报告

这些报告由 `scripts/data/*` 和 `scripts/analysis/*` 生成，用于决定 aiops2022 是否删除 `POD_FAILURE` 类。原始数据与结论说明见 [../operations.md](../operations.md) 第 9 节。

> 2026-12-04 实验的 merged 模型、checkpoint 和原始 `results/` 已按清理要求删除；用于复算的分析副本（generated answers、逐样本特征、训练日志、复现脚本）保留在 [`analysis/aiops2022_4class/`](../../analysis/aiops2022_4class/)。

| 报告 | 内容 |
|---|---|
| [aiops2022_4class_results.md](aiops2022_4class_results.md) | 2026-12-04 完整实验：基座 vs 4-class LoRA 指标、结论、产物 |
| [aiops2022_4class_deep_analysis.md](aiops2022_4class_deep_analysis.md) | 数据分布、错误分解、证据层诊断与下一步改进建议 |
| [aiops2022_4class_step1_signals.md](aiops2022_4class_step1_signals.md) | Step 1 证据信号离线评估：per-type AUC、NETWORK trace、校准漂移、混合 verifier |
| [aiops2022_4class_signal_prompt_experiment.md](aiops2022_4class_signal_prompt_experiment.md) | 信号注入 prompt 的完整实验：结果、与外部 verifier 的对比、最终建议 |
| [dryrun_pod_failure_evidence.md](dryrun_pod_failure_evidence.md) | 全量候选池 + sampled split 的 POD_FAILURE 证据充足度 |
| [dryrun_4class_pos1_neg6.md](dryrun_4class_pos1_neg6.md) | 删除 POD_FAILURE 后的 4 分类证据 dry-run |
| [drop_pod_failure_pos1_neg6.md](drop_pod_failure_pos1_neg6.md) | 删除前后的行数、正负样本、注入数对比 |
| [distribution_4class_pos1_neg6.md](distribution_4class_pos1_neg6.md) | 4 分类 train split 的类别/日期/注入分布与泄漏检查 |
| [lib_p0_lite_gate_a.md](lib_p0_lite_gate_a.md) | Meta-CoT 库 P0 lite 的 Gate A：两轮实验、H1/H2/H3、digest 候选判定、阶段结论 |
| [lib_p0_lite_gap_audit.md](lib_p0_lite_gap_audit.md) | P0 lite 缺口审计：未做完的工程项、未达标的判定、文档欠账 |

重新生成：

```bash
python scripts/data/analyze_dataset_distribution.py --dataset aiops2022
python scripts/data/dryrun_pod_failure_evidence.py --glob "dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/*.jsonl"
python scripts/data/drop_pod_failure.py --train <train.jsonl> --test <test.jsonl> --dry-run
```
