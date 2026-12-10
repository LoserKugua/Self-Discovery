# P0 lite r0 结果包

这是 T1/T2 实测那一轮 r0 的可复算结果。原始 `results/lib/r0/` 会随数据盘清理消失，这个目录只保留小体积、对下一步有用的产物；权重与大数据集不在这里。

## 来历

| 项 | 值 |
|---|---|
| profile | `2gpu` |
| library | `library_it0.json`，hash `2d39f49f81ae...`，digest `digest-lite-4` |
| S4 目标 | `596 / 960`（blind 348、fallback 207、GT 248、rejected 364） |
| checkpoint | `checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_r0/checkpoint-114` |
| adapter SHA256 | `652fdffffda11453fcac5a0c1bef39a5d4679910f1756470628d423261376b65`（58 MB） |
| merged | `checkpoint-114-merged`（18 GB，可用 `swift export` 从 adapter 重建） |

这一轮跳过 Gate A 的五组消融和测试集（`SKIP_ABLATION=1 SKIP_GATEA=1`，`FINAL_TEST` 未置 1），因此没有新的 `gate_a_verdict.json` / `test_metrics.json`。Gate A/B 的正式判决与归档数字在 [../../../docs/analysis/lib_p0_lite_gate_a.md](../../../docs/analysis/lib_p0_lite_gate_a.md)、[../../../docs/analysis/lib_p0_lite_gate_b.md](../../../docs/analysis/lib_p0_lite_gate_b.md)；它们的原始 `results/` 已被清理，只剩报告里的数字。

## 内容

| 文件 | 内容 |
|---|---|
| `run_meta.json` | profile、git sha、最终 checkpoint、`w`、评测次数 |
| `split_manifest.json` / `split_check.json` | 四个集合、`sample_id`、20 条硬门 |
| `library_it0.json` / `library_stats.json` / `rules.json` / `r0_choice.json` | 初始库、G 与 S1–S5、规则、R0 |
| `router.json` / `router_summary.json` | 路由 head、guard、`tau_route`、OOF AUC |
| `sft_stats.json` | S4 来源、拒绝率、产量线、select 分布 |
| `compressed/sft_train.jsonl.gz` | 596 条 SFT 目标（复现 SFT 或做 T3/T4） |
| `compressed/blind_rollouts.jsonl.gz` / `blind_repairs.jsonl.gz` / `gt_rollouts.jsonl.gz` | S4 盲解与 GT 兜底原始输出 |
| `compressed/coverage_probe.jsonl.gz` | D_probe 覆盖矩阵（1440 行 = 240 样本 × 6 条策略） |
| `preds/` | 所有 D_val 预测（baseline、T2 变体、calibrated、stage1、two-call） |
| `dval_generated/` | probe self、baseline self/forced、system self、top2 self 的原始回答（gzip，含 prompt 与 `class_prob`） |
| `metrics_*.json` | 对应的四元组、per-type、per-date、select agreement |
| `calibration.json` / `.md` | T1-A：`tau=0.0601`、argmax/calibrated 对比、bootstrap |
| `stage1_calibration.json` / `stage1_apply.json` / `stage1_model.pkl` | T1-B：证据层 stage-1 与对比 |
| `t2_ablation_val.json` / `.md` / `two_call_val.json` | T2：system/top2/top4 与两次调用 |
| `report.md` | `library.report` 生成的 D_val 报告（不含 Gate B 结论） |
| `checkpoint_manifest.json` | adapter 路径、大小、SHA256 |

`preds/*.jsonl` 只含逐样本预测与 label；`dval_generated/*.gz` 是 D_val/probe 的原始回答，用于逐样本误差分析。S4 的盲解/GT 原始输出在 `compressed/*.jsonl.gz`。

## 不在这里的东西

- `checkpoints/**/*-merged`：18 GB，重建即可。
- `eval_data/`：99 MB，`python -m library.eval_final --build-only` 可重建。
- `eg.jsonl`、`typed_rollouts.jsonl`：7 MB / 21 MB，可由 `knowledge.eg_lite`、`library.typing_lite` 重算。
- `sft_train_messages*.jsonl`：与 `sft_train.jsonl` 同源，拼装脚本可重建。
- 测试集预测：这一轮没有跑 `FINAL_TEST=1`。

## 怎么用

```bash
RUN=handoff/results/lib_r0

# 复算四元组
python -m library.metrics --preds "$RUN/preds/preds_val_self.jsonl"

# 重新做 T1-A（只读，输出到 /tmp）
python -m library.calibrate --probe "$RUN/preds/preds_probe_self.jsonl" \
    --target val_self:"$RUN/preds/preds_val_self.jsonl" --out-dir /tmp/cal

# 重新汇总 T2（读取 metrics_val_*.json）
python -m library.eval_variants --stage summarize --run-dir "$RUN"

# 看 SFT 目标来源
zcat "$RUN/compressed/sft_train.jsonl.gz" | head
```

配对 bootstrap 用 `python -m library.bootstrap --old <preds A> --new <preds B>`；两组必须来自同一 `split_manifest.json`。

## 归档

同内容打包在 `/root/autodl-tmp/keep/lib_p0_lite_r0_results.tar.gz`（数据盘，git 不跟踪）；对应的 LoRA adapter 存在 `/root/autodl-tmp/keep/lib_p0_lite_r0_adapter/`（58 MB，SHA256 与 `checkpoint_manifest.json` 一致）；D_val/probe 的原始回答同时打包在 `/root/autodl-tmp/keep/lib_p0_lite_r0_dval_generated.tar.gz`（12 MB）；如果实例释放，先恢复 keep 里的结果包与 adapter，再用 `swift export` 从 adapter 重建 merged 即可复算上表并做逐样本误差分析。
