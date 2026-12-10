# 分析报告

这里只保留仍然支撑当前代码的实测报告。历史 4-class / POD_FAILURE 的清理分析、下一阶段的架构评估和缺口清单已删除；对应结论已经进入 `docs/improvements.md` 或 `Implement.md`，不再单独保留推导文档。

| 报告 | 内容 |
|---|---|
| [lib_p0_lite_gate_a.md](lib_p0_lite_gate_a.md) | P0 lite 的 Gate A：两轮实验、H1/H2/H3、digest 候选判定、E→D 级联 gate |
| [lib_p0_lite_gate_b.md](lib_p0_lite_gate_b.md) | P0 lite 训练闭环：S4、库版 SFT、baseline_1440、D_val/测试集、Gate B |
| [lib_p0_lite_t1_t2.md](lib_p0_lite_t1_t2.md) | T1 两段判定与阈值校准、T2 库块 prompt 消融的 D_val 实测 |
| [handoff/results/lib_r0/](../../handoff/results/lib_r0/) | 支撑上述 T1/T2 与 r0 指标的逐样本 preds、metrics、校准/消融 JSON、压缩后的 S4 目标与覆盖矩阵 |

报告的原始产物在 `results/lib/r0/`（数据盘，git 不跟踪）；数字与命令在各报告内。复现入口见 [../run.md](../run.md) 的库版章节。
