# P0 lite 缺口审计

对照 `Implement.md` 逐条核对当前分支 `lib` 的状态。结论：**判定链闭环，工程闭环未完成**。Gate A 的判决有效，但 pipeline 还不能端到端跑完，L0.5 之后的阶段全部缺失。

审计口径：只记录「要求了但没有」和「做了但不达标」，通过的项不展开。命令都在仓库根执行。

---

## A. 要求了但未做完（按影响排序）

| # | 缺口 | 依据 | 现状 | 影响 |
|---|---|---|---|---|
| A1 | `apply` 应用：`applicability_pred` 从未产出 | L0.4「lite 规则库」：谓词由 `router.distill_applicability()` 蒸馏，`rules.json` 里两者冲突以树为准、冲突率写进 `rules_audit.md` | 函数写好但**从未被调用**；`rules.json` 只有 1 条 `normal_guard`；库里 `applicability_pred` 全空 | 规则库只有一半；「库的适用条件」在结构上不可判定 |
| A2 | `rules_audit.md` 从未生成 | L0.6 第 2 点、Gate B 第 5 条 | `library.rules.audit()` 已实现且有单测，但 pipeline 没有调用点 | Gate B 第 5 条无法判定 |
| A3 | `loo_quad` / `exclusive_type_coverage` / 截断从未在真实库上跑 | L0.3「每条 strategy 必须记录覆盖类指标」、L0.4「leave-one-out 填 `loo_quad`」 | `Library.leave_one_out` 与 `exclusive_type_coverage` 已实现，但 `library_it1.json` 里所有条目的 `coverage` 字段为空 | L0.3 的 schema 要求未达到；L0.4 的截断依据不存在 |
| A4 | `coverage.npz` 未落盘 | §3.4 产物清单 | `CoverageMatrix.to_npz()` 已实现，从未调用 | `S[m,x]` 矩阵视图缺失，报告无法指回矩阵 |
| A5 | MERGE / PRUNE 算子未实现 | §2「P0 的演化算子是 ADD / MERGE / PRUNE」、L0.6 第 3 点 | ADD 在 `library/explore.py`；MERGE 只有 `lib_validation` 里的 Jaccard 判据单测；PRUNE 只有 `truncate_by_rule` 的条目上限裁剪 | 外循环「演化库」只有 1/3 |
| A6 | `library/evolve.py` 不存在 | §3.3 文件分工 | pipeline shell 里 `python -m library.evolve` 是**悬空引用** | 阶段 7 无法执行 |
| A7 | 阶段 5.5 / 9 的模块不存在 | §3.2 阶段表 | `library.report`、`library.eval_final`、`library.build_sft_targets` 都没有；shell 里是占位打印 | pipeline 无法端到端跑完（0→9） |
| A8 | `data/build_lib_eval_dataset.py`、`models/build_ad_llm_library_dataset.py`、`evaluation/collect_preds.py`、`scripts/analysis/diagnose_lib_eval.py` 全部缺失 | §3.3 | 不存在 | L0.5 及其后阶段的入口都没有；`preds.jsonl` 目前由 `coverage_runner` 直接写，与 §3.3 的分工不同 |
| A9 | `MODE=lib` 未实现 | §3.3、L0.5 S5 | `scripts/lora/Qwen3.5-9B-swift-aiops22.sh` 里 `MODE` 只认 `self_disc|free|full|ad` | 无法训练库版 checkpoint |
| A10 | `models/rationalization_assemble.py --prompt-mode lib` 未实现 | §3.3 | 未改 | S4 目标无法按库版格式组装 |
| A11 | pipeline 的 V 阶段映射不完整 | §5 对应表、§3.2 阶段 0.5 | shell 只跑 v1/v2/v5（0.5）、v1、v2、v3、v4；**从未跑 v6**，阶段 5 的「V5 复核」与阶段 7/8 的 V6 都没接 | 算法级验收没有按阶段推进，只在事后一次性跑过 |
| A12 | DRY_RUN 的语义未落地 | §3.2「`DRY_RUN=1` 只取 20 个样本、`MAX_STEPS=5`、覆盖矩阵 2×20、rollouts n=1、盲解 top-1」 | `STEPS=(--limit 20 --max-steps 5)` 定义后**从未使用**；只有 ablation 的 `--limit 20` 生效 | dry run 校准不了吞吐 |
| A13 | 日志与命名约定未实现 | §3.2「日志 `logs/aiops2022_lib_<profile>_<ts>.log`」「`EXP_TAG`/`SFT_NAME` 带 profile 名」 | 没有 `tee` 日志；`EXP_TAG`/`SFT_NAME` 出现 0 次 | 产物可能跨 profile 互相覆盖 |

## A'. 补齐过程中新发现的问题（本轮已修）

补 A1/A2/A3/A4 时又暴露出四个真问题，都已修，且属于「要求了但实现有洞」：

| 问题 | 依据 | 现象 | 修法 |
|---|---|---|---|
| `eg.jsonl` 的 `split` 字段无法区分 `D_tr` / `D_val` | §3.4「任何拟合/聚类/阈值搜索函数在读入时必须断言不含 `split=val`」 | EG 建在整个 1800 训练池上，全部行 `split=train`，其中 360 行其实是 `D_val`；`assert_no_val` 在这批行上**永远通过** | 新增 `load_eg_split()` / `tag_splits()`，按 `split_manifest.json` 重写字段。修复后行数为 train=1440 / val=360，第一次规则审计就是在错范围上跑的 |
| `applicability_pred` 被挖矿草稿文本覆盖 | L0.4「两者冲突时**以树为准**（可判定），文本只作渲染」 | 蒸馏出的谓词写进了 summary，但库里的 `applicability_pred` 为空 | `router_fit` 现在把谓词写回库文件；填充不影响 `Library.hash()`（签名只覆盖 id/name/applicability/steps），已验证 hash 不变 |
| 蒸馏出的 `applicability` 谓词几乎恒真 | L0.4 要求谓词可判定且能区分 | 8 条里 5 条的触发率 0.85–0.99，审计判为 `misleading`；原因是路由 head 的 `p_m ≥ 0.5` 覆盖几乎所有样本 | 已如实写入 `rules_audit.md`。这是 P0 的真实限制，不是 bug：head 的**排序**可用但**绝对值**不校准 |
| `normal_guard` 在 D_tr 上被判 `wrong` | L0.6 第 2 点：`1 − P(NORMAL|触发) > 0.05` 即停用 | 触发 24 行（1.7%），其中含异常行，误差 > 0.05 | 如实记录。门槛在 1.7% 触发率下只有 24 个样本，判定不稳定；这一点写进审计报告，不调阈值去“修”它 |

## B. 做了但不达标

| # | 项 | 依据 | 实际 |
|---|---|---|---|
| B1 | **Gate A 的 H1 判定曾缺概率门槛** | L0.4 Gate A：「H1：…且两者 `P(Δ>0) ≥ 0.8`」 | 首次判定传了 `bootstrap=None`，`prob_checks={}`，H1 是在**只比 Δ** 的情况下判 PASS 的。已修：`library/gate_a.py` 现在自己算 bootstrap，**拒绝在无概率的情况下写判决**。重判后 H1 的 `P(Δ>0)=1.000`，结论不变（`results/lib/r0/gate_a.md`） |
| B2 | 五组消融与当前默认 digest 不同源 | §1「报告里的每个数字都要能指回文件 + 命令 + profile」 | `ablation.json` 是 `digest-lite-1` 下产出，当前默认是 `digest-lite-4`。H2/H3 的数值需要重跑才与默认配置一致 |
| B3 | 4gpu profile 从未实跑 | §3.1 两套 profile 的意义是互相印证 | 本机 2 卡，所有数字都是 `2gpu`。4gpu 只做过 `--selftest` 与 dry run |
| B4 | `knowledge/rules.py`、`library/mining.py` 的位置与分工表不符 | §3.3 文件分工 | 功能实现放在 `library/rules.py` 与 `library/gvm.py`。不是缺功能，但改代码的人按分工表找不到 |
| B5 | 阶段 0.5 的 `SKIP_VALIDATION` 分支里有死代码 | — | `coverage_runner` 那行末尾有 `${SKIP_VALIDATION:+}`，展开为空，无害但应删除 |

## C. 文档欠账（AGENTS.md 硬性要求）

AGENTS.md 规定「改代码同步改文档：阶段或参数变 → `docs/run.md`；数据路径或格式变 → `docs/data.md`；方法、默认常量、公式变 → `docs/method.md`；排错与收尾 → `docs/operations.md`」。

| 文件 | 提及库版/digest 的行数 | 应写内容 |
|---|---|---|
| `docs/run.md` | **0** | 库版 pipeline 的阶段表、开关、`digest-ab` 命令、profile 参数 |
| `docs/data.md` | **0** | `results/lib/r<r>/` 产物布局、`split_manifest.json` 的 `sample_id` 与 `w` |
| `docs/method.md` | **0** | 库/路由/digest 的方法与代码位置 |
| `docs/operations.md` | **0** | 122B 缺失只影响阶段 ②、`LLMClient` 拆掉后不能同进程重建、`digest-ab` 的排错 |
| `docs/analysis/README.md` | — | 未登记 `lib_p0_lite_gate_a.md`、`lib_p0_lite_gap_audit.md` |

已写的只有 `docs/library.md` 与 `docs/analysis/lib_p0_lite_gate_a.md`，以及 `docs/README.md` 的入口行。

## D. 被 Gate A 挡住、按方案不应做的（不算缺口）

这些是方案的硬约束，列出是为了区分「没做」与「不该做」：

- L0.5 S4（盲解 + GT 兜底 + 校验）、S5（`MODE=lib` SFT）、`baseline_1440`
- L0.6 每轮 rollouts（用 π_r）、覆盖重估、S4/S5 重跑
- L0.7 `report.md`、Gate B、**测试集评测**（`test_eval_calls=0`，测试集一次都没跑）

## E. 建议的补齐顺序

| 批次 | 内容 | 为什么先做 | 代价 |
|---|---|---|---|
| 1 | ~~A1 / A2 / A3 / A4~~ **已完成** | `library/diagnostics.py`、`router_fit` 的谓词蒸馏、`rules_audit.md`、`coverage_*.npz` 全部产出 | 0 GPU |
| 2 | ~~C（四篇文档 + analysis 索引）~~ **已完成** | run/data/method/operations 四篇与两份 analysis 索引都已写 | 0 GPU |
| 3 | A13 / A12 / B5 **已完成**；A6 / A7 / A11 待做 | 日志按 `<profile>_<ts>` 落盘、`DRY_RUN` 用 `DRY_LIMIT` 传给接受 `--limit` 的阶段、死代码已删 | 0 GPU |
| 4 | B2 | 用 `digest-lite-4` 重跑五组消融，把 Gate A 更新到当前默认 | 1 轮消融，约 45 min |
| 5 | A5 / A8 / A9 / A10 | 只在 Gate A 通过后才需要（MERGE/PRUNE、S4/S5、库版评测集） | 大，且被 D 挡住 |

第 1–3 批不改变任何实验结论，只补齐工程与文档；第 4 批会更新 Gate A 的数字；第 5 批在 Gate A 不通过的前提下不应开始。
