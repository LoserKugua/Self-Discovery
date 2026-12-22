# 跨数据集分布审计与 B8/B9 根因优化报告

本报告记录三项独立分析与工程改动：
1. **B8 / B9 根因定位与特征层优化**：定位 `aiops2022` `2022-05-01` NORMAL 误报的选择性分布漂移（`+24.78σ`）并落地 `--drop-unanchored-trace-dur`；定位 `aiops2021` `JVM → CPU` 混淆的物理遥测缺失。
2. **`aiops2025` 类别平衡与去留诊断**：基于 `groundtruth_id` 独立故障数、子故障漂移、模态完整度与去日期线性可分 AUC 给出类别裁剪建议。
3. **四数据集日历日期泄漏审计与去日期接口**：量化 `aiops2021`、`aiops2022`、`aiops2025`、`nezha` 的日期捷径上界，并在 `library/prompts.py` 落地可开关的 `strip_calendar_dates`。

---

## 1. B8 与 B9 根因诊断及特征优化

### 1.1 B8：`aiops2022` `TR_NORM` vs `TE_NORM` 选样分布漂移

`aiops2022` 训练集 NORMAL（1,000 行，`2022-05-01`）经过 122B 一致性校验筛选，而测试集 NORMAL（857 行，`2022-05-01`）来自未过滤的原始自然流量。对比两者的 47 维特征分布，发现在 4 个无基线锚定的原始 trace 时延特征上存在极端偏移：

| 特征名 | `TR_NORM` 均值 | `TE_NORM` 均值 | 偏移（σ） | 说明 |
|---|---:|---:|---:|---|
| `max_self_time_ratio` | 1.201 | 10.937 | **+24.78σ** | `>3` 占比从 `0.5%` 升至 `10.4%` |
| `p1_topo_edge_dur_ms` | 6.87 ms | 101.87 ms | **+3.80σ** | `max_dur` p99 从 `90.4 ms` 升至 `792.0 ms`（8.8×） |
| `p1_topo_root_dur_ms` | — | — | 正向拖尾 | 原始毫秒绝对值，无指标基线归一化 |
| `p1_topo_leaf_self_ms` | — | — | 正向拖尾 | 原始毫秒绝对值，无指标基线归一化 |

其他三个数据集（`aiops2021`、`aiops2025`、`nezha`）的 `TE_NORM / TR_NORM` p99 时延比仅为 `1.3–1.7×`。`p2_hybrid`（47 维）依赖这 4 个维度后，将 23 条 `max_p1_fz < 10` 且零 P1 判别规则触发的 `D_test` NORMAL 误送进 `H_CPU`（占 56 条 FP 的 `41.1%`）。此外，`D_test` 857 条 NORMAL 中有 `37` 条（`4.3%`）触发了 `D_tr` 拟合的已准入 P1 判别规则（`contam` 集合），分别覆盖 `p2_hybrid` 22/56 条 FP 与 `baseline_1440` 20/42 条 FP。

### 1.2 工程改动与双数据集验证

在 `library/router_fit.py` 新增常量 `UNANCHORED_TRACE_DUR_DIMS` 与 CLI 开关 `--drop-unanchored-trace-dur` / `--exclude-dims`，在 `config/lib_2gpu.yaml` 新增 `route.drop_unanchored_trace_dur: false`（默认关闭保持兼容）。推理端 `knowledge/eg_lite.py:graph_vector_for_dimensions` 按 `router.dimension_names` 名称对齐向量，无需重训权重。

复现命令：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m library.router_fit \
  --run-dir results/lib/p2_hybrid_clean \
  --route-target hypothesis --crossfit --include-p1 \
  --prior-calibration --hgb-weight 0.65 \
  --temporal-normal-folds --multivariate-guard \
  --drop-unanchored-trace-dur
```

纯路由（43 维 vs 47 维）及零重训全链路 GPU 评测（`p1b/checkpoint-258-merged` + `results/lib/p2_hybrid_clean/router.json`，`LIB_P1_MODE=1`）结果：

| 数据集与口径 | 方案 | `ad_f1` | `ad_acc` | `ati_acc` | `ati_macro_f1` | FP | 守卫跳过率 (`lost_tp`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `aiops2022` `D_val`（w=7.452，纯路由） | `p2_hybrid` (47d, α=0.40) | 87.02 | 96.98 | 83.75 | 90.02 | 3 | 54.2% (11) |
| `aiops2022` `D_val`（w=7.452，纯路由） | `p2_hybrid_clean` (43d, α=0.25) | 85.04 | 96.46 | 83.75 | **90.44** | 4 | 50.8% (10) |
| `aiops2022` `D_test`（972，纯路由） | `p2_hybrid` (47d) | 70.76 | 91.67 | 75.65 | 81.22 | 64 | 68.1% (5) |
| `aiops2022` `D_test`（972，纯路由） | **`p2_hybrid_clean` (43d)** | **75.29** (+4.53) | **93.52** | 74.78 | 80.41 | **44** (−20) | **75.4%** (8) |
| `aiops2022` `D_val`（GPU 全链路，w=7.452） | `p2_hybrid + guard` (47d) | 85.04 | 96.46 | 82.50 | 89.01 | 4 | 54.2% (0) |
| `aiops2022` `D_val`（GPU 全链路，w=7.452） | **`p2_hybrid_clean + guard` (43d)** | **85.04** | **96.46** | **83.75** (+1.25) | **90.41** (+1.40) | 4 | 50.8% (0) |
| `aiops2022` `D_test`（GPU 全链路，972） | `p1b_self` | 64.63 | 89.30 | 75.65 | 82.18 | 84 | — |
| `aiops2022` `D_test`（GPU 全链路，972） | `baseline_1440` | 74.40 | 93.42 | 68.70 | 74.98 | 42 | — |
| `aiops2022` `D_test`（GPU 全链路，972） | `baseline_1440 + digest` | 73.52 | 93.11 | 66.96 | 72.87 | 45 | — |
| `aiops2022` `D_test`（GPU 全链路，972） | `p2_hybrid + guard` (47d) | 71.43 | 92.18 | 73.91 | 80.47 | 56 | 68.1% (0) |
| `aiops2022` `D_test`（GPU 全链路，972） | `p2_hybrid_clean` raw (43d) | 74.90 | 93.52 | 73.91 | 80.28 | 42 | — |
| `aiops2022` `D_test`（GPU 全链路，972） | **`p2_hybrid_clean + guard` (43d)** | **76.42** (+4.99) | **94.03** (+1.85) | **73.91** | **80.28** | **37** (−19) | **75.4%** (0) |
| `aiops2021` `D_val`（纯路由） | 63d → 59d (`drop_unanchored`) | 94.79 → **95.05** | — | — | 97.10 → **97.39** | — | — |
| `aiops2021` `D_test`（纯路由） | 63d → 59d (`drop_unanchored`) | 92.91 → **92.96** | — | — | — | 9 | — |

配对分层 bootstrap（1,000 次）与误差拆解：
- `D_val`：`p2_hybrid_clean + guard`（`results/lib/p2_hybrid_clean/metrics_val_self_guarded.json`）在 `ati_macro_f1` 上较 `p2_hybrid + guard` 提升 **`+1.40pp`（`P=0.950`）**、CPU F1 从 `83.78%` 升至 **`87.67%`**；相对 `p1b_self` 四维均达统计显著（`+7.32 / +2.06 / +5.00 / +4.25pp`，`P = 0.976 / 0.975 / 0.984 / 0.988`）；
- `D_test`：`p2_hybrid_clean + guard`（`results/lib/p2_hybrid_clean/metrics_test_self_guarded.json`，`TP=94, FP=37, FN=21, TN=820`，`P=71.8%`，`R=81.7%`，`FPR=4.32%`，`illegal_type=0`，`a_none=0`）：
  - 相对 `p2_hybrid + guard`：**`ad_f1 +4.99pp [+1.54, +8.36] (P=0.999)`**、**`ad_acc +1.85pp [+0.72, +2.98] (P=1.000)`**，FP 从 `56` 降至 **`37`（−33.9%）**，其中 CPU FP 从 `34` 降至 **`14`（−58.8%）**；
  - 相对 `p1b_self`：**`ad_f1 +11.80pp [+7.62, +16.22] (P=1.000)`**、**`ad_acc +4.73pp (P=1.000)`**，FP 降幅 **`−56.0%`**；
  - 相对 `baseline_1440` 四维全面领先：**`+2.02pp ad_f1 / +0.62pp ad_acc / +5.22pp ati_acc / +5.31pp ati_macro_f1`**，且零召回损失跳过 **`75.4%`（`733/972`）** LLM 推理；
  - 相对 `baseline_1440 + digest` 四维全面领先：**`+2.90pp ad_f1 (P=0.874) / +0.93pp ad_acc / +6.96pp ati_acc (P=0.965) / +7.41pp ati_macro_f1 (P=0.980)`**；
  - 剩余 37 条 FP 中 `20/37`（`54.1%`）落入触发 P1 判别规则的 `contam` 高信号负样本集（类型分布：`CPU 14 / NETWORK 11 / DISK 10 / MEMORY 2`）。
- 同一特征过滤在 `aiops2021` 的 `D_val` 与 `D_test` 同步录得正增益（`+0.26pp / +0.05pp`）。

### 1.3 B9：`aiops2021` `JVM → CPU` 物理根因

审计 `aiops2021` 证据记录发现：
- 训练集 `JVM`（200 行）：`72/200`（`36.0%`）携带 `JVM_*` 指标（全部来自 `MG02`），`105/200`（`52.5%`）携带 `Tomcat_*` 指标（`Tomcat02`）；
- 测试集 `JVM`（28 行）：**`0/28`（`0.0%`）携带 `JVM_*` 指标**（全部落在不采集 `JVM_*` 的 `Tomcat01`/`Tomcat02`），而 **`28/28`（`100.0%`）携带 `Tomcat_*` 与 `OSLinux-CPU` 指标**。

`High JVM CPU load` 在 `Tomcat01`/`Tomcat02` 上缺乏 `JVM_*` 指标，物理上表现为宿主 `OSLinux-CPU` 飙升并发 `Tomcat_7441_http-nio-8003`（`CurrentThreadsBusy` / `RequestErrorCount`）异常。若后续专攻 `aiops2021`，需在 `knowledge/signals.py` 将 `Tomcat_*` 线程/错误指标归入 `JVM` 信号族。

---

## 2. `aiops2025` 类别平衡与裁剪诊断

原始切分统计：`train = 2,000`（`1,000 NORMAL` + `8 × 125` 异常，跨 17 个日期），`test = 1,000`（`857 NORMAL` + `143` 异常，每类 `17–18` 行），训练与测试集之间 `groundtruth_id` 零重叠。使用 21 维去日期统计特征（不含任何日期或 ID 特征）拟合逻辑回归，测得 5 折 OOF 与测试集可分 AUC：

| 类别 | Train/Test 行数 | 独立注入数 (`gt_id`) | OOF vs NORM AUC | Test vs NORM AUC | OOF 1vRest AUC | Test 1vRest AUC | 关键遥测与分布特征 | 处置建议 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`POD_FAILURE`** | 125 / 18 | 13 / 5 | 0.998 | 0.921 | 0.936 | **0.581** | 实体在日志/trace 出现率仅 `4.0% / 4.8%`，`sevERR` 从 `74.4%` 骤降至 `22.2%` | **剔除** |
| `CPU` | 125 / 18 | 20 / 8 | 0.973 | 0.923 | 0.954 | 0.833 | 训练集 `86.4%` 为 `node cpu stress`，测试集 `100%` 为 `pod/service cpu stress` | **保留**（合并 `node_cpu` + `pod_cpu`） |
| `MEMORY` | 125 / 18 | 21 / 9 | 0.977 | 0.957 | 0.898 | 0.874 | 节点/容器内存指标完整 | **保留** |
| `DISK` | 125 / 18 | 13 / 6 | 0.940 | 0.974 | 0.916 | 0.939 | 100% 为 `node disk fill`，跨切分一致 | **保留** |
| `NETWORK` | 125 / 18 | 62 / 18 | 0.956 | 0.993 | 0.896 | 0.890 | 覆盖 16 个日期，样本多样性最高 | **保留** |
| `JVM` | 125 / 18 | 31 / 12 | 0.984 | 0.956 | 0.969 | 0.928 | 无 `jvm_*` 指标，无实体 trace，`47%` 依赖 GC 日志关键词 | **保留** |
| `CODE_ERROR` | 125 / 17 | 13 / 6 | 0.969 | 0.984 | 0.919 | 0.922 | 100% 在纯异常日；测试集 `sevERR=0%`，信号在 trace 与 `pod_processes`/错误指标 | **保留**（必须去日期） |
| `PORT_MISCONFIG` | 125 / 18 | 10 / 5 | 1.000 | 1.000 | 0.968 | 0.983 | 100% 在纯异常日；测试集 `94.4%` 具 `network_log severity=ERROR` | **保留**（必须去日期） |

结论：
- 行级样本均衡（每类 125 / 17–18），但独立故障注入数差异大（10–62 次）；
- **仅剔除 `POD_FAILURE`**（测试集 1vRest AUC 塌缩至 `0.581`，与 `aiops2022` `POD_FAILURE` 同源：容器失效后自身无日志和 trace 留存）；
- 推荐采用 **7 分类口径**（`CPU / MEMORY / DISK / NETWORK / JVM / CODE_ERROR / PORT_MISCONFIG`，`train_pool = 1,875`、`D_test = 982`），并将 `node_cpu` 与 `pod_cpu` 统一映射进同一 CPU 信号通道。

---

## 3. 四数据集日历日期泄漏审计与去日期实现

### 3.1 日期分布与零遥测日期捷径上界

统计四个数据集测试集的日期结构，以及“只看日历日期、完全不看遥测”规则（若日期属于训练期纯异常日则判异常）在 `D_test` 上的上界：

| 数据集 | NORMAL 所在日期数 | 纯异常日期数 | 测试集每行 `YYYY-MM-DD` 均值 | 零遥测日期规则 `D_test` `ad_f1 / ad_acc` | 风险评估 |
|---|---:|---:|---:|---:|---|
| `aiops2021` | 1 (`2021-03-04`) | 8 | 95.0 | **94.5pp / 98.5pp** | 高（全天级日期分离） |
| `aiops2022` | 1 (`2022-05-01`) | 4 | 106.3 | **88.3pp / 97.5pp** | 高（但已训模型在 `05-01` 召回 `87.5%` > 其余日期 `79.1%/81.3%`，未依赖日期捷径） |
| `aiops2025` | 2 (`06-06, 06-07`) | 15 | 154.4 | **94.1pp / 98.4pp** | 极高（`CODE_ERROR` 与 `PORT_MISCONFIG` 100% 落在纯异常日） |
| `nezha` | 4（全部日期） | 0 | 149.4 | **0.0pp** | 无日期捷径 |

注：`aiops2021` 的去日期路由器在纯异常日与 `2021-03-04` 之间仍有 `+35.3pp` 召回差（`95.3%` vs `60.0%`），根因是跨天指标基线漂移而非字符串日期本身。

### 3.2 去日期实现与全量校验

在 `library/prompts.py` 实现 `strip_calendar_dates(text)`，清除 `YYYY-MM-DD `、`YYYY-MM-DDT`、`YYYY-MM-DD[` 与日志正文中的独立 `YYYY-MM-DD`/`YYYY/MM/DD`（替换为 `<DATE>`），完整保留 `HH:MM:SS(.mmm)` 与 `[HH:MM, ...]` 窗口内相对时序对齐：

- **控制入口**：`PromptSpec.strip_dates: bool = False`、`render_deploy_prompt(..., strip_dates=...)`、环境变量 `LIB_STRIP_DATES=1`、`config/lib_2gpu.yaml: prompts.strip_dates: false`；
- **向后兼容**：默认 `False` 时 `PromptSpec.key_fields()` 与既有缓存键逐字节一致；开启 `True` 时将 `"strip_dates": True` 写入缓存键防止混用；
- **元数据保留**：`split_manifest.json` 与 `eg.jsonl` 中的 `date` 字段保持不变，继续支持 `per_date` 评测拆解与 `temporal_block_folds`。

在四个数据集全部 3,972 条测试样本上的校验结果：

| 数据集 | 校验行数 | 原始日期 token 总数 | 清洗后残留日期数 | 证据 ID (`[M/T/L]`) 差异 | `HH:MM:SS` 时序差异 |
|---|---:|---:|---:|---:|---:|
| `aiops2021` | 1,000 | 95,025 | **0** | **0** | **0** |
| `aiops2022` | 972 | 103,330 | **0** | **0** | **0** |
| `aiops2025` | 1,000 | 154,416 | **0** | **0** | **0** |
| `nezha` | 1,000 | 149,402 | **0** | **0** | **0** |
