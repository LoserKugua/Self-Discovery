# nezha 库版 p2_hybrid 复现结果

样本为作者提供的抽样证据，划分与作者一致。对照 `docs/analysis/lib_p2_nezha_transfer.md` 第 3 节。
作业：library 41321454、sft 41321455、eval 41321456。产物在
`/scratch3/<user>/self_discovery/{results/lib/nezha_p2_hybrid,checkpoints/Qwen3.5-9B-swift}`。

| 切分（guard 后） | | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | TP/FP/FN/TN | 节省调用 |
|---|---|---:|---:|---:|---:|---|---:|
| D_val | 本机 | 97.96 | 99.43 | 95.50 | 97.35 | 192/0/8/200 | 48.0% |
| D_val | 作者 | 98.48 | 99.57 | 95.50 | 96.87 | 194/0/6/200 | 48.0% |
| D_test | 本机 | 87.64 | 96.70 | 81.82 | 88.13 | 117/7/26/850 | 79.5% |
| D_test | 作者 | 88.64 | 97.00 | 81.82 | 88.13 | 117/4/26/853 | 79.5% |

- 纯路由（按 `eval_data` 的 `route_primary` 计）：D_test `117/4/26/853`，与作者一致；D_val `194/0/6/200`，类型全对。
- 模型与路由不一致：D_val 3 条（2 条异常判成正常，1 条 CODE_ERROR 判成 CPU）；D_test 4 条（正常判成异常，guard 去掉 1 条）。
- S4 目标 1542/1600（作者 1539），blind 1499（1494），GT 回退 43（45），rejected 58（61）。
- 环境差异：vLLM 0.22、transformers 5.16.1（训练环境）、fla 0.6.2。单次训练、单个种子。
