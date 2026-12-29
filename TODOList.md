# Route 1.1 GPU 零重训诊断验证 TODOList（IMP-032）

目标：**不重训 SFT**，在 GPU 节点（预计 `< 1 GPU 时`）直接验证 `IMP-032` 三项工程修复对开放世界 LOFO 归因与跨系统零样本误报的独立增益，并据此决定下一轮是否需要重训慢通道 LLM。

- 上一轮实测基线：[docs/analysis/open_world_lofo_route1.md](docs/analysis/open_world_lofo_route1.md)（`af56112`）
- 修复详情与纯 CPU 离线审计：[docs/improvements.md](docs/improvements.md) `IMP-032`

---

## 1. 已合入代码并验证的修复（纯 CPU 通过，`check_lib_smoke.py` 13/13 PASS）

1. **`knowledge/signals.py`**：
   - 新增 `_uncalibrated_series_floor()`，补修 `_aiops2021_series_deviation()` / `_aiops2025_series_deviation()` 在无 `norm_stats` 时的 `1e-6` 除零爆炸（有 `norm_stats` 时逐位不变）。
   - `_best_metric_deviation_aiops2025()` 补齐 `entity / index / normal_med_val / normal_p90_val / scale_floor`。
   - `extract_err_span()` 优先展示具体错误码（`14, 13, 1, 2, 4, 9`）并追加 `[codes: ...]`。
   - 扩展 `AIOPS2025_JVM_KW_RE`；补齐 `p1_entities["CODE_ERROR"]` 的 `PodResource.Processes` / `ServiceTraffic.Timeout` 实体与数值。
2. **`knowledge/eg_lite.py`**：
   - `_render_digest_p1()` 在有 `norm_stats` 时开启 `with_norm=True / with_levels=True`；无统计量时标签改为 `z_win=`。
   - `p1-entities` 按 `z` 降序保留 Top-4；仅离散日志/span 计数信号使用 `pos_fz >= 1.0`，连续指标统一要求 `pos_fz >= 3.0`；无显著家族且已校准时输出 `all families quiet (z_norm < 3.0)`。
3. **`library/open_world_gate.py`**：
   - `NormalEnvelope.fit()` 改为按日期块（或连续时间块）计算跨块 OOF 超标率，默认裁剪 `> 0.02` 的漂移维度并写入 `dropped_unstable_dims`（`from_dict` 向后兼容）。

**离线 CPU 审计基线**（修复前 → 修复后）：
- `aiops2025` `digest-p1`：`PORT_MISCONFIG` `port@` `0/18 → 18/18`（`status=14` `15/18`、`[codes:` `16/18`）；`CODE_ERROR` `code@` `1/18 → 8/18`；`JVM` `jvm@` `1/17 → 9/17`；`DISK` `disk@` `18/18`；`NORMAL` 前 100 条 `all families quiet` `98/100`（`code@` `2/100`、`cpu@` `2/100`）。
- `aiops2025` 跨系统（无 `norm_stats`）：`NORMAL` 前 100 条 `z=500` `0/100`、`+5000%` `0/100`；`DISK` `disk@` `12/18`、`z=500` `0/18`。
- `aiops2021` 域内：`NORMAL` 前 100 条 `all families quiet` `17/100 → 52/100`（`jvm@` 噪声 `74/100 → 0/100`）。
- `NormalEnvelope`（严格 `D_tr NORMAL` 800 条，`tau_ood=0.50`）：
  - `LOFO-A`：跨天 OOF FPR `27.37% → 4.62%`（裁剪 `p1_disk_jump_z/pos_fz/pure_fz, p1_net_lat_fz`），`PORT_MISCONFIG 18/18`、`CODE_ERROR 18/18`、`NORMAL 58/857 (6.8%)`。
  - `LOFO-B`：`DISK 18/18`、`JVM 3/17 (17.6%) → 10/17 (58.8%)`（9/10 命中 `p1_jvm_sig`）、`NORMAL 58/857 (6.8%)`。
  - `LOFO-C`：裁剪 0 维，跨块 OOF FPR `4.13%`，`JVM 20/28 (71.4%)`、`NORMAL 38/857 (4.4%)`。

---

## 2. 执行步骤（全部在仓库根运行）

前置环境变量：

```bash
export LIB_P1_MODE=1 LIB_NO_P1_CARD=1 LIB_HIDE_ROUTER_INFO=1 LIB_STRIP_DATES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/root/autodl-tmp/conda/mindlog/bin/python
```

### Phase 1：三组 LOFO 零重训 Base+lib（插卡 + 门控融合）

- [ ] 依次运行 `lofoa`、`lofob`、`lofoc`（重抽 `eg.jsonl` / `eg_test.jsonl` 到 `results/lib/ow_v2_<tag>/`，不覆盖上一轮产物；重拟合漂移裁剪后的 `open_world_gate.json`；评测 `Qwen3.5-9B` 基座 `B2` 插卡 `withcard` 并输出 `llm` 与 `router` 两种 `seen_confident_source` 的门控融合指标）：
  ```bash
  "$PY" scripts/pipeline/open_world_plan.py base_v2 lofoa
  "$PY" scripts/pipeline/open_world_plan.py base_v2 lofob
  "$PY" scripts/pipeline/open_world_plan.py base_v2 lofoc
  ```
- [ ] 补充纯 CPU `--no-envelope` 消融对照（直接复用 Phase 1 产出的 `preds_test_self.jsonl`）：
  ```bash
  for TAG_SEEN_UNSEEN in \
    "ow_v2_lofo_a_25_port_code|CPU,MEMORY,NETWORK,DISK,JVM|PORT_MISCONFIG,CODE_ERROR" \
    "ow_v2_lofo_b_25_jvm_disk|CPU,MEMORY,NETWORK,CODE_ERROR,PORT_MISCONFIG|JVM,DISK" \
    "ow_v2_lofo_c_21_jvm|CPU,MEMORY,NETWORK,DISK|JVM"; do
    IFS='|' read -r DNAME SEEN UNSEEN <<< "$TAG_SEEN_UNSEEN"
    for SC in llm router; do
      "$PY" -m library.open_world_gate --stage combine \
        --run-dir "results/lib/${DNAME}" \
        --eg-test "results/lib/${DNAME}/eg_test.jsonl" \
        --preds "results/lib/${DNAME}/base_withcard/preds_test_self.jsonl" \
        --seen-types "$SEEN" --unseen-types "$UNSEEN" \
        --seen-confident-source "$SC" --no-envelope \
        --out-metrics "results/lib/${DNAME}/base_withcard/metrics_test_gate_${SC}_noenv.json"
    done
  done
  ```
  注：`base_v2` 依赖 `results/lib/ow_<tag>/` 下的 `split_manifest.json`、`metric_norm_stats.json`、`router.json`、`router_fold{0,1}.json`、`knowledge_rules.json`；若该目录已清理，可先从 `handoff/results/open_world/ow_<tag>/` 与 `handoff/results/xfer_lofo/<tag>/` 拷入。

### Phase 2：跨系统 `zfix_v2` 重测（2 个配对）

- [ ] 复用已有 `checkpoints/Qwen3.5-9B-swift/xfer_{src22,src25}_ours/MERGED_ep2`（若已删 merge 权重则先 `swift export --merge_lora true`，测完删除临时 merge）：
  ```bash
  "$PY" scripts/pipeline/open_world_plan.py zfix_v2 src22
  "$PY" scripts/pipeline/open_world_plan.py zfix_v2 src25
  ```
  输出位于 `results/lib/ow_zfix_v2_src22_to_aiops2025/ours_ep2/` 与 `results/lib/ow_zfix_v2_src25_to_aiops2021/ours_ep2/`。

### Phase 3：汇总报告与回传

- [ ] 撰写实测对比报告 `docs/analysis/open_world_route1_1_v2_diag.md`，包含：
  - 三组 LOFO 修复前后 `B2` 无门控 / 完整门控 / 仅路由器门控对照（`AD F1 / 已见类型正确 / 未见检出 / 未见类型正确 / 省调用`）；
  - 未见逐类正确率：`PORT_MISCONFIG`、`CODE_ERROR`、`aiops2025 JVM`、`DISK`、`aiops2021 JVM`；
  - `NORMAL` 无门控误报率（核验是否大幅下降，判断 S4 是否仍需 92% GT 补写）；
  - `src22→aiops2025` 与 `src25→aiops2021` 的 `TP/FP/FN/TN` 与误报类型分布。
- [ ] 将轻量产物（`metrics_test*.json`、`preds_test_self.jsonl`、`open_world_gate.json`）归档到 `handoff/results/open_world_v2/`，更新 `docs/README.md` 与 `handoff/README.md`。
- [ ] 运行 `compileall` 与 `scripts/checks/check_lib_smoke.py`（13/13 PASS），提交并推送到 `origin/main`。

---

## 3. 对照基线与决策门槛

| 观察项 | 旧基线（`open_world_lofo_route1.md`） | 关键判据 |
|---|---:|---|
| `LOFO-A` `PORT_MISCONFIG` 正确率 | `11.1%`（16/18 误判 `CODE_ERROR`） | 因 `port@ 18/18`、`status=14 15/18` 是否显著抬升 |
| `LOFO-A` `CODE_ERROR` 正确率 | `5.6%` | 因 `code@ 8/18` 是否脱离随机 |
| `LOFO-B` `JVM` 检出 / 正确率 | `17.6%` / `0.0%` | 因包络 `58.8%`、`jvm@ 9/17` 是否突破零点 |
| `LOFO-B` 完整门控 `AD F1` | `73.2`（`B2` 基座） | 漂移裁剪后是否回升并接近 `router_only` |
| `aiops2025` 无门控 `NORMAL` 误报率 | `~98%`（S4 仅 7/21 条自答对） | 因 `all families quiet 98/100` 是否明显改善 |
| `src22 → aiops2025` `AD F1` | `19.3`（486 个 `MEMORY` FP） | 消除 `z_norm=500` 后是否显著回升 |
| `src25 → aiops2021` `AD F1` | `26.8`（276 个 `JVM` FP） | 对比无统计量回退后的恢复幅度 |

**后续决策**：
- 若修复后 **基座 `NORMAL` 盲解率大幅改善 且 未见类型显著抬升**：基于新 `digest-p1` 与裁剪门控重做一轮精简 SFT（重点提升已见类 + `open_world` 归因，避免全量失衡 GT 补写）。
- 若修复后 **`PORT_MISCONFIG / CODE_ERROR / aiops2025 JVM` 仍明显受益而 `NORMAL` 仍高误报**：正式固定“**门控 + 路由器负责检测与高置信已见类，LLM 仅在 `open_world` 窗口做开放式归因**”的双层分工，不再用 LLM 替代阈值做 `NORMAL` 判别。
