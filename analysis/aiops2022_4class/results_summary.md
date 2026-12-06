# aiops2022 4-class 实验记录

- 日期：2026-12-04
- 数据：`dataset/data/aiops_align/aiops2022/pos1_neg6/`
  - train：`aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_train.jsonl`（1800 条，800 正 / 1000 负）
  - test：`aiops2022_self_disc_llm_Qwen3.5-9B_972_no_test.jsonl`（972 条，115 正 / 857 负）
- 类别：CPU / MEMORY / DISK / NETWORK（已删除 POD_FAILURE）
- 运行命令：

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh
MODE=self_disc PER_DEVICE_BS=1 GRAD_ACCUM=8 SKIP_BUILD=1 \
    bash scripts/pipeline/aiops2022_4class_pipeline.sh
```

- 日志：`logs/aiops2022_4class_20261204_115710.log`
- SFT：`checkpoint-339`，339 步，2 h 37 min，train loss 0.365，显存约 30 GB
- 基线评测：50 min；merged 评测：17 min；全流程约 3 h 53 min

## 结果

| 指标 | 基座 Qwen3.5-9B | 4-class LoRA merged |
|---|---:|---:|
| precision | 0.7500 | 0.6525 |
| recall | 0.4435 | **0.8000** |
| F1 | 0.5574 | **0.7188** |
| accuracy | 0.9167 | 0.9259 |
| type accuracy | 0.3043 | **0.6348** |
| type macro-F1 | 0.3710 | **0.6975** |
| format retries | 0 | 0 |
| TP / FP / FN / TN | 51 / 17 / 64 / 840 | 92 / 49 / 23 / 808 |

### 分类别 type F1

| 类型 | 基座 | merged |
|---|---:|---:|
| CPU | 0.5862 | 0.7937 |
| MEMORY | 0.1176 | 0.6786 |
| DISK | 0.6512 | 0.6667 |
| NETWORK | 0.1290 | 0.6512 |

## 深入分析

数据分布、错误分解、证据层诊断和下一步改进建议见 [aiops2022_4class_deep_analysis.md](aiops2022_4class_deep_analysis.md)。

## 结论

1. **自发现 SFT 的主要收益是召回和类型识别**：recall 0.4435 → 0.8000，type macro-F1 0.371 → 0.6975，格式重试保持 0。
2. **代价是误报增加**：FP 17 → 49，precision 0.75 → 0.6525。模型更倾向判异常。
3. **MEMORY / NETWORK 提升最大**，分别从 0.118 / 0.129 提到 0.679 / 0.651；DISK 基本持平。
4. **NETWORK 仍是证据层瓶颈**：诊断脚本给出相对变化列 AUC 0.548，直接指标几乎不区分正负样本。继续调 prompt / SFT 之前应先修证据（指标选择、窗口对齐、负样本过滤）。
5. **负样本全部来自 2022-05-01**，正样本分布在 5 天。precision 与 recall 实际测在不同日期分布上，跨天可比性有限；49 个误报里有 19 个证据信号 > 50z，可能是被标为正常的真实异常。

## 文件

| 内容 | 路径 |
|---|---|
| 基座结果 | `analysis/aiops2022_4class/base/result.json` |
| merged 结果 | `analysis/aiops2022_4class/merged/result.json` |
| merged 模型 | 已按清理要求删除（分析时不再需要） |
| LoRA adapter | 已按清理要求删除（adapter_config / trainer_state 保留在 `analysis/aiops2022_4class/sft/`） |
| 分层诊断 | `analysis/aiops2022_4class/merged/diagnosis/summary.md` |
| 错例 | `analysis/aiops2022_4class/merged/diagnosis/error_cases.jsonl` |
