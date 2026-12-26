# Route 1 实验 TODOList：开放世界门控 + 可插拔策略库推理（Open-World Gate + Pluggable Strategy LLM）

目标：不再让 LLM 赤手空拳替代统计模型做数值阈值异常检测（AD），也不再让封闭集合 GBDT 替 LLM 决定答案。本方案采用**两级三分支开放世界协同架构**——轻量门控负责**零损省算力 + 无监督未见故障捕获**，策略库 LLM 负责**难例精判 + 零样本未见故障归因（`0` 训练样本、动态插卡）**。

上一轮 77.1 GPU 时跨系统与 LOFO 原始结果见 [docs/analysis/cross_domain_and_lofo.md](docs/analysis/cross_domain_and_lofo.md)。

---

## 1. 上一轮审计定位的根因与已完成的代码修复

### 1.1 四项问题诊断
1. **无 `norm_stats` 时的 `1e-6` 除零爆炸**：`knowledge/signals.py:_signed_positive_rise()` 在 `scale_floor == 0` 时退化为 `divisor = max(stdev, 1e-6)`，导致 `aiops2021/aiops2025` 平坦指标（如 `61.0 -> 61.1`）打出十万级 `z_norm`，引发跨系统大量假阳性。
2. **S4 `NORMAL` 严重依赖 GT 强行补写**：拔掉路由后，基座在 `NORMAL` 上的盲解成功率极低（`LOFO-C` `3/800`、`LOFO-A` `9/800`、`src25` `44/800`），`95%–99.6%` 正常样本靠看标签补写（`source_imbalance_gap = 0.39–0.60`），致使模型在 `LOFO-A/B` 中倾向全判 `H_NORM`（`927/982`）。
3. **`H_CODE` 首步模态过严**：`nezha` / `aiops2025` 的 `H_CODE` 步骤 0 强制仅允许 `"L"`（纯日志），导致 `nezha` 丢弃了约 37% 仅体现 `SuccessRate`/span 报错的 `CODE_ERROR` 训练样本（`98/267`）。
4. **封闭路由器漏检未见资源/运行时故障**：`LOFO-B` 中仅在已见类训练的 `B0` 路由器对未见 `DISK/JVM` 的检出率只有 **`31.4%`**；若直接只用 `B0` 做前置门控，将近 7 成未见故障在进入 LLM 前就被吞掉。

### 1.2 已落地并通过自检的修复（可直接进入 GPU 实验）
- [x] **`knowledge/signals.py`**：`_signed_positive_rise()` 增加无 `norm_stats` 回退保底（百分比/利用率类 `max(0.05*|med|, 0.5)`，其余 `max(0.05*|med|, 0.05)`）；有 `norm_stats`（`floor > 0`）分支逐位不变。实测：`[61,61,61,61.1]` `fz` 由 `~100,000` 降至 **`0.0328`**，`[0,0,0,80]` 仍为 **`160.0`**。
- [x] **`library/build_initial_library.py`**：放宽 `H_CODE` 模态约束——`aiops2025` 步骤 0/3 改为 `LT`，`nezha` 步骤 0 改为 `LM`。
- [x] **`library/build_sft_targets.py`**：新增向后兼容的慢通道难负例过滤参数（默认关闭，不改变旧行为）：
  - `--skip-guard-normals`（丢弃被一级门控稳拦的易判 `NORMAL`）
  - `--guard-p-thr <float>`（默认 `0.85`）
  - `--open-world-gate <json>`（接入 `NormalEnvelope` 避免误删带 OOD 尖峰的难负例）
  - `--max-normal-ratio <float>`（按硬度 `1 - p_NORM` / `ood_excess` 截断保留难负例上限，如 `1.0` 表示难负例:已见异常 = `1:1`）
- [x] **新增 `library/open_world_gate.py`（纯 CPU / 零未见类标签）**：
  - `NormalEnvelope`：仅在 **`D_tr NORMAL`** 的 `p1_features` 上拟合逐维 `q=99.5` 分位上界与缩放尺度（代码强制 `assert_no_val` / `assert_no_test`）；
  - `OpenWorldGate`：实现 `guard_normal` / `seen_confident` / `open_world` 三分支分流与 `combine_open_world_predictions()`；
  - 已通过 `python -m library.open_world_gate --selftest`、`build_sft_targets --selftest`、`compileall`、`scripts/checks/check_lib_smoke.py`（**13/13 PASS**）。

### 1.3 已验证的 `NormalEnvelope` `D_val` 摸底结果（纯 CPU、`tau_ood=0.50`、零 `D_test` 访问）

| 组别 | 留出未见类 | `NORMAL` 误升率 | `SEEN_ANOM` 触发率 | **`UNSEEN_ANOM` 触发率** | 未见类 `top_ood_family` 命中 |
|---|---|---:|---:|---:|---|
| **`LOFO-A`** (`aiops2025`, 59 维) | `PORT_MISCONFIG, CODE_ERROR` | **`2.0%`** (4/200) | `88.8%` | **`100.0%`** (50/50) | `PORT_MISCONFIG: 100%`, `CODE_ERROR: 100%` |
| **`LOFO-B`** (`aiops2025`, 59 维) | `JVM, DISK` | **`2.0%`** (4/200) | `92.0%` | **`92.0%`** (46/50) | `DISK: 100% (23/25 命中 DISK)`, `JVM: 84% (16/25 命中 JVM)` |
| **`LOFO-C`** (`aiops2021`, 48 维) | `JVM` | **`3.0%`** (6/200) | `73.1%` | **`75.0%`** (30/40) | `JVM: 75% (16/40 命中 JVM)` |

`NormalEnvelope` 仅靠 `D_tr NORMAL` 无监督拟合，就以 `2%–3%` 误报率把 `LOFO-B` 的未见类检出上限从 `B0` 路由器的 `31.4%` 拉升到了 **`92.0%`**。

---

## 2. Route 1 核心架构：两级三分支开放世界协同

对任意窗口 $x$（已见类路由器 $R_{\text{seen}}$ 严格仅在已见类 + `NORMAL` 上训练，`NormalEnvelope` 严格仅在 `D_tr NORMAL` 上拟合）：

| 分支 | 触发条件 | 执行动作 | 目标 |
|---|---|---|---|
| **`guard_normal`** | `p_NORM >= tau_norm` **且** 无 P1 判别规则触发 **且** `ood_excess < tau_ood` | 直接判 `NORMAL`，**跳过 LLM 调用** | 零损省掉 `~75%` 正常窗算力，保住高 `AD F1` |
| **`seen_confident`** | 非 guard，`seen_top1 != H_NORM`，`p_seen_top1 >= tau_seen`，`norm_entropy <= tau_ent`，且（`ood_excess < tau_ood` 或 `top_ood_family == seen_top1_family`） | 进入已见类高置信复核通道 | 保住已见类高精度（`73%–80%+`） |
| **`open_world`** | 其余全部非 guard 窗口（低置信 / 高熵 / **超出 `D_tr NORMAL` 包络且与路由器预测族不一致**） | **剥离已见类路由概率**（`LIB_HIDE_ROUTER_INFO=1 LIB_NO_P1_CARD=1`），挂载**含未见类策略卡片的完整策略库**交给慢通道 LLM 自主 `[Select]` 与归因 | 消除已见类先验偏置，释放零样本未见故障识别能力 |

**慢通道 LLM（`OW-SFT-Lib`）训练关键变更**：
- 不再喂 800 条强行补写的安静 `NORMAL`；
- 启用 `--skip-guard-normals --open-world-gate open_world_gate.json --max-normal-ratio 1.0`，仅保留**难负例 `NORMAL`（约等于已见异常总数）+ 全部已见异常**；
- 同步对比 `LIB_HIDE_ROUTER_INFO=1 LIB_NO_P1_CARD=1 LIB_STRIP_DATES=1`，保证训练与 `open_world` 推理分布完全一致；
- `PER_DEVICE_BS=1 GRAD_ACCUM=8`、`NUM_TRAIN_EPOCHS=2`、`SAVE_STRATEGY=epoch`、`MAX_LENGTH=49152`。

---

## 3. 实验矩阵与对照基线

### 3.1 主实验组（3 组同域 LOFO）

| 组别 | 数据集 | 留出未见类（训练严禁出现） | 已见训练类 | 动态插入卡片 |
|---|---|---|---|---|
| **LOFO-A** | `aiops2025` | `PORT_MISCONFIG, CODE_ERROR` | `NORMAL + CPU, MEMORY, NETWORK, DISK, JVM` | `H_PORT, H_CODE` |
| **LOFO-B** | `aiops2025` | `JVM, DISK` | `NORMAL + CPU, MEMORY, NETWORK, CODE_ERROR, PORT_MISCONFIG` | `H_JVM, H_DISK` |
| **LOFO-C** | `aiops2021` | `JVM` | `NORMAL + CPU, MEMORY, NETWORK, DISK` | `H_JVM` |

### 3.2 每组必报对照线（`D_test` 原始分布 `w=1.0`，同时报 `AD F1 / Seen ATI / Unseen AD Recall / Unseen ATI / 省调用率`）
1. `B0-Seen-Router`：纯已见类路由器（已有结果：AD F1 `86.5`，Unseen ATI **`0.0`**）。
2. `B1-Base-Lib`：未微调 `Qwen3.5-9B` + 完整策略库（已有结果）。
3. `B2-SFT-Single`：已见类单路径微调（已有结果：AD F1 `42.3`，Unseen ATI **`9.5`**）。
4. `B3-NoGate-SFT-Lib`：上一轮无门控 + 全量 `NORMAL` 微调策略库（已有结果：AD F1 `38.7`，Unseen ATI `30.4`）。
5. **`Ours-OW-Gate + HardNormal-SFT-Lib (No-Card)`**：三分支门控 + 难负例重训 LLM，测试时不插未见卡片（配对消融下界）。
6. **`Ours-OW-Gate + HardNormal-SFT-Lib (With-Card)`**：**主方法**，测试时仅插入未见策略卡片与 K1 定义（0 参数更新）。
7. **门控消融（纯 CPU 离线组合）**：`仅 Seen-Router 门控（无 NormalEnvelope）` vs `完整 Open-World Gate（含 NormalEnvelope）`，直接量化包络在 `LOFO-B`（`DISK/JVM`）上的召回增益。

### 3.3 验收目标
- 相比 `B0-Seen-Router`：保住高 `AD F1`（目标 `80–90pp`，省调用 `~70%–80%`），同时将 `Unseen ATI` 从 **`0.0%`** 显著拉升（目标均值 **`≥ 45%`**，且 `LOFO-A` 脱离此前全判 `H_NORM` 塌缩）。
- 相比 `B3-NoGate-SFT-Lib`：整体 `AD F1` 提升 **`+40pp`** 以上，`Seen ATI` 与 `Unseen ATI` 同步抬升。

### 3.4 可选补充实验（修复 `1e-6` 后验证跨系统恢复幅度）
- [ ] **可选-1**：用修复后的 `knowledge/signals.py` 重抽 `aiops2025 → aiops2021` 与 `aiops2022 → aiops2025` 两组的 `eg.jsonl`（不传目标域 `norm_stats`），仅做推理评测对比旧报告 `26.8 / 19.3pp`，验证 `1e-6` 除零修复对跨系统误报的独立改善。

---

## 4. 分阶段执行清单与运行命令

### Phase 1：准备目录并拟合 `open_world_gate.json`（纯 CPU，< 5 分钟）
- [ ] 为 `lofo_a_25_port_code`、`lofo_b_25_jvm_disk`、`lofo_c_21_jvm` 建立独立目录 `results/lib/ow_<tag>/`（软链只读 `eg.jsonl`、`eg_test.jsonl`、`split_manifest.json`、`metric_norm_stats.json`、以及仅已见类的 `router.json / router_fold{0,1}.json`；`H_CODE` 已修复的组需重新生成 `library_it0.json`）。
- [ ] 拟合无监督 `D_tr NORMAL` 包络并审计 `D_val`（**禁止读 `D_test`**）：
  ```bash
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  PY=/root/autodl-tmp/conda/mindlog/bin/python

  for TAG in lofo_a_25_port_code lofo_b_25_jvm_disk lofo_c_21_jvm; do
    "$PY" -m library.open_world_gate --stage fit \
      --run-dir "results/lib/ow_${TAG}" \
      --quantile 99.5 --tau-norm 0.85 --tau-seen 0.85 --tau-ent 0.35 --tau-ood 0.50
  done
  ```
- [ ] 若使用本地 `sklearn 1.9.1`，需重新运行一次 `library.router_fit` 生成版本一致的 `router_seen`（纯 CPU，单组 `< 1 分钟`），避免与 `1.10.0` pickle 版本冲突。

### Phase 2：慢通道 S4 难负例构造与 S5 LoRA 训练（GPU，3 组约 `4–5 小时`）
- [ ] 依次在 `LOFO-A` → `LOFO-B` → `LOFO-C` 上执行 S4（由于过滤了大部分安静 `NORMAL`，单组 S4 预计仅 **`35–50 分钟`**，S5 `2ep` 仅 **`35–45 分钟`**）：
  ```bash
  LIB_P1_MODE=1 LIB_NO_P1_CARD=1 LIB_HIDE_ROUTER_INFO=1 LIB_STRIP_DATES=1 \
  "$PY" -m library.build_sft_targets --stage all \
    --run-dir "results/lib/ow_${TAG}" --profile 2gpu \
    --crossfit --allow-below-floor --shuffle-library \
    --exclude-types "${HELD_OUT}" \
    --skip-guard-normals --guard-p-thr 0.85 \
    --open-world-gate "results/lib/ow_${TAG}/open_world_gate.json" \
    --max-normal-ratio 1.0
  ```
- [ ] 断言 `sft_stats.json` 中 `s4_normal_filter` 正负均衡（`kept_normals <= kept_anomalies`）、`excluded_count` 精确匹配留出类数，且 `sft_train_messages_text.jsonl` 中 `0 p1-router / 0 DIS_ / 0 YYYY-MM-DD / 0 held-out`。
- [ ] S5 LoRA 训练（`PATH="/root/autodl-tmp/conda/swift/bin:$PATH"`）：
  - `LOFO-A/B`：`Qwen3.5-9B-swift-aiops25.sh`；`LOFO-C`：`Qwen3.5-9B-swift-aiops21.sh`；
  - 统一 `MODE=lib LIB_RUN_DIR=results/lib/ow_${TAG} PER_DEVICE_BS=1 GRAD_ACCUM=8 NUM_TRAIN_EPOCHS=2 MAX_LENGTH=49152`。
  - 分别 merge `ep1` 与 `ep2` checkpoint。

### Phase 3：`D_val` 门控阈值冻结 + `D_test` 终测与三分支融合（GPU，3 组约 `1.5 小时`）
- [ ] 先在 `D_val` 上用 `library.open_world_gate --stage audit-val` 核验 `guard_normal`、`seen_confident`、`open_world` 三分支占比与 `NORMAL` 误升率（目标 `≤ 3%`），冻结 `(tau_norm, tau_seen, tau_ent, tau_ood)`。
- [ ] 对每组用 `library.eval_transfer` 跑 `D_test` 的 `No-Card` 与 `With-Card`（`LIB_P1_MODE=1 LIB_NO_P1_CARD=1 LIB_HIDE_ROUTER_INFO=1 LIB_STRIP_DATES=1`）。
- [ ] 调用 `library.open_world_gate.combine_open_world_predictions()` 合成：
  - `guard_normal` → `NORMAL`；
  - `seen_confident` → 已见类高置信复核结果（同时对比直接采信 `seen_router` vs LLM 复核）；
  - `open_world` → `With-Card` LLM（完全不注入已见路由概率）结果。
- [ ] 评测完毕立即删除临时 18G `*-merged` 权重，保留轻量 LoRA adapter、`open_world_gate.json`、`sft_stats.json` 与逐样本 `preds_*.jsonl`。

### Phase 4：报告与收尾
- [ ] 撰写实测报告 `docs/analysis/open_world_lofo_route1.md`，并在 `docs/README.md` 与 `README.md` 中更新入口和结论表。
- [ ] 跑 `compileall` 与 `scripts/checks/check_lib_smoke.py`（13/13 PASS），提交并推送至 `origin/main`。
