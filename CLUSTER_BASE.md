# `cluster` 基线说明

- 本分支 = **aiops2022 4-class（删除 POD_FAILURE 后）**，无 `Type Signal Summary` 注入、
  无 `helper/type_signals.py`、无信号校准配置、无 `--seed`、无信号实验工具/报告。
- 与信号实验分支的完整差异：`git diff signal cluster`；改动与结论见 `signal` 分支的 `SIGNAL.md`。
- 基线数字（旧 merged，无信号 prompt）：F1 0.7188 / 类型 acc 0.6348（TP 92 / FP 49 / FN 23）。
  逐样本输出保留在 `analysis/aiops2022_4class/merged/`；权重已删除，不能直接复跑。

## 已验证

```bash
python -m compileall -q helper models evaluation scripts utils preprocessing   # OK
python scripts/checks/check_env.py                                            # 2 × sm_120
python scripts/checks/check_prepared.py --dataset aiops2022                   # OK
bash scripts/checks/smoke_test.sh                                             # 9B + Embedding PASS
# 三类 prompt 均不含 "Type Signal Summary" / "{signal_text}"
# 重建的 discovery prompt 与 .tmp 首行逐字节一致（26909 chars）
```

`check_dataset.py --dataset aiops2021` 报原始数据不存在是预期（本机只有派生数据）。

## 重要：dataset 里的 4-class 文件仍是 signal 时代产物

本分支代码已不注入信号，但 `dataset/data/aiops_align/aiops2022/pos1_neg6/` 下现有的
`..._1800_no_train*.jsonl`、`..._972_no_test*.jsonl` 仍带旧信号块（`Type Signal Summary`）。
如果直接 SFT 或 `SKIP_BUILD=1`，会读到这些旧 `messages_text`，等于在 cluster 分支上继续用信号输入。

在 cluster 上重建无信号数据：

```bash
# 1) 确认要重建 4-class 数据（会覆盖现有 1800/972 文件）
# 2) 删除旧派生物，尤其是 messages_text（stage 4 见文件存在会跳过）
rm -f dataset/data/aiops_align/aiops2022/pos1_neg6/aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_train*
rm -f dataset/data/aiops_align/aiops2022/pos1_neg6/aiops2022_self_disc_llm_Qwen3.5-9B_972_no_test*
# 3) 保留 .aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp
#    （已验证：它的 input 不含信号块，且与 cluster 重建的 discovery prompt 逐字节一致）
# 4) 跑 4-class pipeline（stage 3 复用 .tmp，重新生成 prompt + rationale）
FORCE_BUILD=1 bash scripts/pipeline/aiops2022_4class_pipeline.sh
```

重建后检查：新 prompt 中不应出现 `Type Signal Summary`，`TRAIN_DATA` 行数应为 1800、`TEST_DATA` 为 972。

## IMP-001 实施暂存（完成后删除本节）

> 目标：Step 4 多簇贝叶斯选择 + 配额 + MMR。技术细节见 `docs/improvements.md` IMP-001。
> 批准默认值：mode=multi, T=20, β=2.0, m=20, margin=0.15, min_post=min_lcb=0.55,
> max_selected=8, λ=0.7, mmr_min_score=0.5, rel=0.7*score+0.3*centrality, seed=42。

- [ ] `ClusterSelectionConfig` / `ClusterStat` / `CotClusterSelection` 扩展
- [ ] 后验：Dirichlet 先验 + 后验均值 + 5% LCB（4000 采样，固定 seed）
- [ ] 过滤：绝对 posterior/LCB + 相对 max_LCB margin；空集 fallback
- [ ] 配额：sqrt(eligible)*exp(β*q)，整数最大余数，min 1，cap eligible
- [ ] MMR：rel=0.7*score+0.3*centrality；sim=max cosine；λ=0.7；只选 score≥0.5
- [ ] `select_cluster_paths()`；`analyze_discovery_rationales(config=...)`；legacy 路径保留
- [ ] `build_pattern_mining_prompt()` 多簇分支 + 新 prompt 模板
- [ ] `save_cluster_selection()` schema v2（保留旧字段）
- [ ] CLI 参数 + `--cluster-k` 诊断开关
- [ ] `scripts/checks/check_cluster_selection.py` 单元测试
- [ ] 真实 `.tmp` dry run：K=2、两簇保留、配额 13/7、selected score≥0.5、MMR 多样性
- [ ] legacy dry run：Top-N 与旧 `cluster_selection.json` 逐字一致
- [ ] 回填 `docs/improvements.md` §6；删除本节
- [ ] commit on `cluster`
