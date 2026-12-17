# P0 lite：T1/T2 评测侧改进

**口径说明**：本文的四元组是不加权口径。`library/metrics.py` 已改为按测试先验加权（`D_val` 的 `w_split=5.961739`），不加权值现在记在 `unweighted` 字段；按旧口径读本文数字会高估 AD-F1 约一倍。口径改动与实测见 [../improvements.md](../improvements.md) IMP-010。

**解码口径**：本文所有变体都是 `temperature 1.0`、每条采样一次，同一 checkpoint 的种子间差未测（I9）。当前 profile 的 gate 评测改为 T=0，`library.eval_final --seeds` 可量出种子间差（IMP-012）；T2 的 +2.9 到 +8.7pp 没有扣除解码噪声，要按新口径重测后才能写成结论。

T1（两段判定 + 阈值校准）和 T2（库块 prompt 消融）的实测。逐样本 preds、metrics、校准与消融 JSON 保存在 [handoff/results/lib_r0/](../../handoff/results/lib_r0/)，不依赖 `results/`。两者都只改评测侧：S4 目标与 SFT 数据不动，T2 的四个单调用变体与两调用共用同一个 checkpoint。

归档的 `results/lib/r0` 与 `checkpoints/` 已清理，因此用一条裁剪版 pipeline 重建了 r0：S4 `596/960` 目标（归档轮为 692），D_val `ad_f1` self 71.88pp、forced 78.21pp（归档轮 71.93 / 77.60pp）。下面的比较都在同一条 pipeline 的同一批 360 行上做，阈值与变体选择不读 D_val 标签。

---

## 1. T1：NORMAL/异常二段判定

### 1.1 方案 A：模型 class 概率阈值

`evaluation/evaluate_qwen_models.py --class-prob` 在生成时记录最终 `<class>` 位置的 `P(class A | A or B)`。字母常与标记合并成一个 token（`>A`），代码从该 token 的候选分布里按字符位置取 A/B 概率，不依赖 BPE 边界。`library/calibrate.py` 在 D_probe 上选阈值：保留 `precision ≥ 0.60` 的点，取 F1 最大者，冻结后应用到 D_val。

| 项 | 值 |
|---|---|
| 选中阈值 `tau` | 0.0601 |
| D_probe（240 行，107 正） | P 0.655 / R 0.869 / F1 0.747 / FP 49 |
| D_val self，argmax | 71.88 / 70.00 / 55.62 / 57.26pp，P 0.616，FP 86 |
| D_val self，calibrated | 72.02 / 70.00 / 55.62 / 57.26pp，P 0.615，FP 87 |
| D_val forced，argmax | 78.21 / 79.72 / 60.62 / 65.69pp，P 0.749，FP 44 |
| D_val forced，calibrated | 78.44 / 80.00 / 60.62 / 65.69pp，P 0.753，FP 43 |

配对 bootstrap：self `Δad_f1 +0.15pp`（`P=0.544`），forced `+0.23pp`（`P=0.625`）。**没有效果。**

原因是概率饱和：D_probe 240 行只出现 13 个不同的四舍五入取值，`B` 全部落在 `≤0.0601`，`A` 全部是 `1.0`。模型对每一行都是确定性的，FP 不是低置信度行，阈值无法把 FP 从 TP 中分开。这条路径本身有效，换一个校准更好的模型才可能有增益；当前 SFT 格式下没有。

### 1.2 方案 B：证据层 stage-1 分类器

`library/stage1.py`：对 EG 的 15 维 `signature` 做标准化 + 逻辑回归，5 折 OOF 预测 NORMAL/异常；D_probe 上按同一精度下限选 `tau=0.3367`；D_val 上用 stage-1 决定 NORMAL/异常，LLM 只提供 `<type>`。

| target | arm | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP |
|---|---|---|---|---|---|---|---|
| D_probe OOF | stage1 | — | — | — | — | 0.806 | — |
| val_self | LLM | 71.88 | 70.00 | 55.62 | 57.26 | 0.616 | 86 |
| val_self | stage1 | **76.88** | **77.78** | 50.62 | 55.42 | 0.715 | **53** |
| val_forced | LLM | 78.21 | 79.72 | 60.62 | 65.69 | 0.749 | 44 |
| val_forced | stage1 | 76.88 | 77.78 | 55.00 | 62.03 | 0.715 | 53 |

- self：`Δad_f1 +5.00pp`（`P=0.979`）、`Δad_acc +7.78pp`（`P=0.999`），但 `Δati_acc −5.00pp`、`Δati_macro_f1 −1.84pp`（`P=0.087`）；
- forced：`Δad_f1 −1.33pp`（`P=0.321`），ATI 同样下降。

AD 侧确实把 NORMAL 误报从 86 压到 53，但 stage-1 判为异常、LLM 判为 NORMAL 的行没有类型，stage-1 漏掉的异常又丢掉了 LLM 本来正确的类型，所以四元组谓词不通过（两个 F1 没有同时上升）。在 `system` self 上再叠加 stage-1：AD 76.88 对 75.94（`P=0.641`），ATI 反而从 65.30 掉到 62.61。**不采纳为 Gate B 的替代口径；保留为诊断与后续 type-only 二段的起点。**

---

## 2. T2：库块 prompt 消融

四个单调用变体在 D_val 360 行、temperature 1.0、同一 checkpoint 上实跑；`two_call` 先跑 self 取模型自己的 `[Select]`，再用该选择跑 forced。配对 bootstrap 以同模式 baseline 为参照。

| variant | mode | ad_f1 | ad_acc | ati_acc | ati_macro_f1 | P | FP | prompt tokens | select agree |
|---|---|---|---|---|---|---|---|---|---|
| baseline | self | 71.88 | 70.00 | 55.62 | 57.26 | 0.616 | 86 | 8216 | 0.0028 |
| baseline | forced | 78.21 | 79.72 | 60.62 | 65.69 | 0.749 | 44 | 8230 | 1.0 |
| system | self | **75.94** | 76.94 | 58.75 | 65.30 | 0.708 | **54** | 8249 | 0.0 |
| system | forced | 79.41 | 80.56 | 66.25 | 71.78 | 0.750 | 45 | 8263 | 1.0 |
| top2 | self | 74.27 | 73.06 | **65.00** | **68.07** | 0.645 | 77 | 7789 | 0.4022 |
| top2 | forced | **79.53** | 80.56 | 63.12 | 67.07 | 0.747 | 46 | 7803 | 1.0 |
| top4 | self | 74.30 | 71.94 | 62.50 | 62.29 | 0.627 | 87 | 7968 | 0.0615 |
| top4 | forced | 78.81 | 80.28 | 63.12 | 69.00 | 0.754 | 43 | 7982 | 1.0 |
| two_call | self→forced | 76.74 | 77.78 | 57.50 | 60.37 | 0.717 | 52 | — | — |

配对 bootstrap（vs 同模式 baseline）：

| 对比 | Δad_f1 | P(Δad_f1>0) | Δati_macro_f1 | P(Δati_macro_f1>0) | 四元组谓词 |
|---|---|---|---|---|---|
| system self | +4.06pp | 0.933 | +8.04pp | 0.967 | 通过 |
| top2 self | +2.39pp | 0.820 | +10.81pp | 0.998 | 通过 |
| top4 self | +2.42pp | 0.843 | +5.03pp | 0.919 | 通过 |
| system forced | +1.20pp | 0.717 | +6.09pp | 0.972 | 未过（ad_f1 概率） |
| top2 forced | +1.32pp | 0.731 | +1.38pp | 0.643 | 未过 |
| top4 forced | +0.60pp | 0.609 | +3.31pp | 0.782 | 未过 |
| two_call vs self | +4.86pp | 0.974 | +3.11pp | 0.839 | 通过 |
| two_call vs forced | −1.47pp | 0.288 | −5.32pp | 0.088 | 未过 |

**结论**：

- 库块移到 system 段是收益最大的单点改动：self 上 AD `+4.06pp`、ATI macro `+8.04pp`、FP 86→54，且两个 F1 的 `P(Δ>0)` 都 ≥0.8。
- 压缩到 top-2 把 ATI 拉到最高（68.07），AD 也过谓词，但 precision 只有 0.645、FP 77；top-4 居中。
- 两调用把 self 从 72.21 提到 76.74，但低于 forced 78.21；模型自己的 `[Select]` 与冻结路由只有 1/358 一致，预填（forced）本身贡献了大部分增益。
- 这些是 D_val 上的探索性比较；变体选择看过了 D_val，正式判定必须在测试集上只跑一次。

---

## 3. 建议

1. **T2 采纳 `system` 作为部署候选**：AD 与精度都最好，ATI 也过谓词；`top2` 作为 ATI 优先的备选。两者都不改 S4/SFT，改动只在 prompt 组装。
2. **T1 方案 A 关闭**：模型 class 概率饱和，阈值无杠杆。保留 `--class-prob` 与 `library.calibrate`，等换模型或换 score（自一致性、多次采样）再判。
3. **T1 方案 B 不直接采纳**：AD 有 +5pp 的显著增益，但 ATI 掉 5pp；要进判定，需要让 stage-1 判异常的行单独走一次 type-only 调用，再重判四元组。

---

## 4. 复现

```bash
# r0 重建（跳过 Gate A/消融/baseline/外循环）
CASCADE_GATE=0 SKIP_VALIDATION=1 SKIP_VAL_COVER=1 SKIP_ABLATION=1 SKIP_GATEA=1 \
SKIP_BASELINE=1 SKIP_OUTER=1 SKIP_REPORT=1 \
bash scripts/pipeline/aiops2022_library_pipeline.sh

# T1-A：D_probe 记录概率 + 校准
python -m library.eval_final --split probe --mode self --model <merged> --class-prob
python -m library.calibrate --probe results/lib/r0/preds_probe_self.jsonl \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl

# T1-B：证据 stage-1
python -m library.stage1 --stage fit
python -m library.stage1 --stage apply \
    --target val_self:results/lib/r0/preds_val_self.jsonl \
    --target val_forced:results/lib/r0/preds_val_forced.jsonl

# T2
for V in system top2 top4; do
  python -m library.eval_final --split val --mode both --prompt-variant $V --class-prob --model <merged>
done
python -m library.eval_variants --stage two-call --split val --model <merged> --class-prob
python -m library.eval_variants --stage summarize --split val
python -m library.report --run-dir results/lib/r0
```
