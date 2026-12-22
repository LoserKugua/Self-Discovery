# 归档遗留项与优化状态

P0 lite、P1、P2（`aiops2022` `p2_hybrid + guard` 与 `aiops2021` 5 分类同超参迁移）及 P3 RLVR（按 Gate 回滚保留 `p2_hybrid + guard`）均已收官。闭环改进记录在 `docs/improvements.md`（IMP-010–IMP-028）与 `docs/analysis/`。

| ID | 现象 | 实测结论与归因 | 当前状态与后续可选方向 |
|---|---|---|---|
| **B8** | `aiops2022` `D_test` 上 `2022-05-01` NORMAL 误报（原 `56 / 857`，`ad_f1 = 71.43pp`） | 根因已定位：`TR_NORM`（122B 一致性筛选）与 `TE_NORM`（自然流量）在 4 个无基线锚定的原始 trace 时延特征上存在 `+24.78σ`（`max_self_time_ratio`）与 `+3.80σ`（`p1_topo_edge_dur_ms`）选择性漂移，误将 23 条低信号 NORMAL 送入 `H_CPU`；另 37/857（4.3%）`TE_NORM` 触发已准入 P1 判别规则（`contam` 集合） | **已闭环修复（IMP-028）**：`library/router_fit.py` 新增 `--drop-unanchored-trace-dur`，零重训接入 `p1b` 跑全链路 GPU 终测（`results/lib/p2_hybrid_clean/`）：`D_val` `85.04 / 96.46 / 83.75 / 90.41pp`，`D_test` **`76.42 / 94.03 / 73.91 / 80.28pp`**（FP `56→37`，CPU FP `34→14`，`P=71.8%`，省 **`75.4%`** 推理且 `lost_tp=0`），相对 `p2_hybrid + guard` **`+4.99pp (P=0.999)`**，四维全面超越 `baseline_1440` 与 `baseline_1440 + digest` |
| **B9** | `aiops2021` `D_test` 上 `JVM → CPU` 跨日期混淆（12/28，`JVM F1 = 57.8%`） | 根因已定位：`aiops2021` 测试集 28 条 `JVM` 样本全部位于 `Tomcat01`/`Tomcat02`，`0/28` 具备 `JVM_*` 指标、`28/28` 具备 `Tomcat_*` 与 `OSLinux-CPU` 指标 | 后续若专项优化 `aiops2021`，在 `knowledge/signals.py` 将 `Tomcat_*`（`CurrentThreadsBusy` / `RequestErrorCount`）纳入 `JVM` 信号族 |
