# P3.0 RLVR / GRPO 框架调研与 2 卡执行准备

本文基于当前双卡主机环境与已有 `p1b` / `p2_hybrid` 资产，完成 `Implement.md` §8 要求的 P3.0 框架选型、数据与奖励设计规格，并确定 2 卡 GRPO 的可执行 dry-run 路径。

---

## 1. 硬件与现有环境基线

- **GPU**：2× NVIDIA RTX PRO 6000 Blackwell（`sm_120`，单卡 `95 GiB`，总显存 `190 GiB`）。
- **已装环境与版本**：
  - `swift` 环境（`/root/autodl-tmp/conda/swift`）：`ms-swift 4.5.0`、`trl 0.29.1`、`peft 0.19.1`、`accelerate 1.16.0`、`liger_kernel`、`torch 2.15.0+cu132`、`transformers 5.16.1`；未安装 `vllm`、`deepspeed`、`verl`、`openrlhf`、`ray`。
  - `mindlog` 环境（`/root/autodl-tmp/conda/mindlog`）：`vllm 0.34.0`、`accelerate 1.16.0`、`torch 2.14.0+cu130`、`transformers 5.22.2`；未安装 `swift` / `trl` / `peft`。
- **SFT 起点与 prompt 长度特征**：
  - `aiops2022` 基线权重：`checkpoints/Qwen3.5-9B-swift/aiops2022_ad_ati_lib_2gpu_p1b/checkpoint-258-merged`（`18G` bf16），现役路由与多维守卫：`results/lib/p2_hybrid/router.json`（`65% HGB + 35% LogReg`、`alpha=0.40`、`thr=0.85`）。
  - `p1b` 训练集（`results/lib/p1b/sft_train_messages_text.jsonl`，1366 行）字符长度：`input p50=34,773 / p95=43,498 / max=50,167`（约 `9k–13k tokens`），`output p50=2,391 / p95=2,908`（约 `650–900 tokens`）。因此 GRPO 的 `max_completion_length=2048` 足以覆盖 99%+ 推理链，瓶颈在于 `~10k token` 长上下文下的 rollout 吞吐与显存。

---

## 2. 四个候选框架对比

| 评估维度 | `ms-swift 4.5.0 GRPO`（**选定**） | `TRL 0.29.1 GRPOTrainer` | `verl` | `OpenRLHF` |
|---|---|---|---|---|
| **环境现状** | **已预装于 `swift` 环境**，零新增依赖即可启动 | 已预装于 `swift` 环境（`ms-swift` 底层复用其算法接口） | 未安装（需补装 `ray` + `verl` + 匹配 `sm_120`/`cu132` 的 `vllm`） | 未安装（需补装 `ray` + `deepspeed` + `vllm` + `openrlhf`） |
| **Qwen3.5 + LoRA + Chat Template 兼容** | 原生支持 `qwen3_5` 模板、`--freeze_vit true --freeze_aligner true`、`--use_liger_kernel true` 与 S5 完全同栈 | 需手写 Qwen3.5 视觉分支冻结、chat template 拼接与 LoRA 包装 | 需单独适配 Qwen3.5 多模态配置与 `[Select]` 格式 | 需单独适配 Qwen3.5 + LoRA 与多模态权重结构 |
| **外部可编程 Reward（ORM）** | 原生 `--external_plugins` + `from swift.rewards import ORM, orms` + `--reward_funcs` / `--reward_weights`，支持按样本附加列传入 GT / 证据 ID / P1 规则 | 支持自定义 Python reward 函数，但样本附加字段路由与日志工具需自行封装 | 支持 custom reward function，但需接入 Ray worker 序列化 | 偏向外部 RM 服务，规则型 ORM 接入代码重 |
| **Rollout 方式与 vLLM** | 原生支持 `--use_vllm false`（HF `generate`，零新依赖即跑）以及 `--use_vllm true --vllm_mode colocate/server`（需在 `swift` 环境装匹配 `cu132` 的 `vllm`） | 同上，且无内置 `swift rollout` 独立服务 | 强依赖 Ray + vLLM | 强依赖 Ray + vLLM |
| **2 卡启动与断点续跑** | `NPROC_PER_NODE=2 swift rlhf --rlhf_type grpo`，支持 `--resume_from_checkpoint` 与 DDP | `accelerate launch` 2 卡可跑，断点续跑与模型保存需自配 | 偏多卡集群调度，2 卡收益不抵运维成本 | 偏多卡多节点，2 卡显存拆分复杂 |

**选型结论**：选定 **`ms-swift 4.5.0 GRPO`**，写入 `config/lib_2gpu.yaml: rl.framework = ms-swift`。

- **优先零新依赖路径**：先用 `swift rlhf --rlhf_type grpo --use_vllm false`（2 卡 DDP + LoRA + Liger Kernel + gradient checkpointing）在 32 条 prompt 上跑通 10 步 dry-run，实测 `tokens/s/GPU`、单步秒数与显存峰值；
- **加速备选**：若 10k 上下文下 HF `generate` 单步超过 `120 s/step`（导致 200 步超 6 小时），再评估在 `swift` 独立副本环境中对齐 `vllm` 以启用 `--use_vllm true --vllm_mode server`（GPU 0 跑 `swift rollout`，GPU 1 跑 LoRA 训练，或 2 卡 `colocate`）。

---

## 3. P3 RLVR 数据池与奖励函数规格

### 3.1 与 `p2_hybrid + guard` 对齐的采样池构建（`D_tr` 内部，严禁触碰 `D_val`/`D_test`）

`p2_hybrid + guard` 在 `D_tr` 上已以 `P(NORMAL|trig)=0.9558` 直接跳过 `51.8%` 的安静正常窗口（`D_test` 上跳过 `68.1%` 且 `lost_tp=0`）。因此部署态下进入 LLM 的仅有**非守卫残差样本**（约 48% `D_tr`），所有剩余 FP（`2022-05-01` CPU/DISK 边界）与 FN 均落在此集合内：

1. 使用 `mindlog` 环境 vLLM 对 `p1b/checkpoint-258-merged` 在 `D_tr` 全部非守卫窗口（约 700 条，叠加 `p2_hybrid` 验证卡、`select_mode=self`）按 `T=1.0` 采样 `k=4` 条轨迹（约 `2,800` 条生成，双卡约 10–15 分钟）；
2. 计算每条样本的 `pass@4`（`NORMAL` 看 `ad_correct`，异常看 `ad_correct & ati_correct`）：
   - **主训练池**：`pass@4 ∈ (0, 1)` 的不确定样本（模型能偶尔答对但尚不稳定，GRPO 组内方差最大）；
   - **边界补充**：高价值 `NORMAL` 误报样本（`pass@4 == 0` 但 `D_tr` 中为非守卫 NORMAL）纳入小比例配额，供 `−λ_fp` 奖励直接修正 FP；
   - **防遗忘锚点**：从 `pass@4 == 1` 的稳定答对样本中按类别分层抽样 `20%` 并入训练集。
3. 导出为 `ms-swift` GRPO JSONL（字段：`messages` 仅含 user prompt、`solution` 存 JSON 元数据 `{gt_is_anomaly, gt_type, sample_id, evidence_ids, p1_nec_families, p1_disc_types, strategy_ids}`）。

### 3.2 可验证奖励函数（`ms-swift` ORM 插件）

遵循 `Implement.md` §8：

$$
R(y \mid x) = r_{\text{ans}} + 0.1 \cdot r_{\text{fmt}} + 0.2 \cdot r_{\text{faith}} \cdot \mathbb{I}[r_{\text{ans}} > 0]
$$

- **$r_{\text{ans}}$（答案正确性与误报惩罚）**：
  - `GT = 异常`：AD 与 ATI 全对 `+1.0`；AD 对但 ATI 错 `+0.2`；漏报（判 NORMAL）`0.0`；非法 `<type>` 或 `<class>A + <type>None` 给 `−0.5`；
  - `GT = NORMAL`：正确判 NORMAL `+1.0`；误报异常给 **`−λ_fp`**（`λ_fp ∈ {0.5, 1.0, 2.0}` 仅在 `D_probe` 上选型，`D_val` 报三档敏感性）。
- **$r_{\text{fmt}} \in [0, 1]$（结构合规）**：复用 `library/build_sft_targets.py:parse_target` 校验 `[Select]` 行、步骤编号与三段输出标签完整性，零正则漂移。
- **$r_{\text{faith}} \in [0, 1]$（P1 规则与引用忠实性，仅在 `r_ans > 0` 时给分，防止刷分）**：复用 `library/knowledge_rules.py:check_faithfulness` 检查证据 ID 全部存在于输入窗口、`necessary(t)` 家族覆盖与无跨类矛盾（`p1` 规则门已在 `D_val` `30/30` 过门，满足 §8 启用前提）。

---

## 4. P3.0b 实测 Dry-Run 基准（2× 95 GiB Blackwell）

使用 `library/rlvr_data.py --stage dry-run`（交叉拟合折路由跳过 `767/1440 (53.3%)` 安静正常窗口，保留 `673` 条非守卫残差，分层取 32 条：`16 NORMAL + 4×4 异常`，`prompt_chars p50=35,289 / max=44,405`）、`library/rlvr_reward.py` 与 `scripts/lora/Qwen3.5-9B-swift-grpo.sh` 在双卡完成 10-step 基准与 2-step 断点续跑校验（日志：`logs/p3_rlvr_dryrun.log`、`logs/p3_rlvr_dryrun_resume.log`）：

| 验收项 | 实测结果 | 结论 |
|---|---|---|
| **单步吞吐（`use_vllm=false`）** | `65.9–71.0 s/step`（每步 2 prompts × `G=4` = 8 completions，均值 `675–825 tokens`，截断率 `0.0%`）；约 `77–95 tokens/s`（有效生成吞吐） | 低于 `120 s/step` 线，200 步约 `3.7 h`，无需在 `swift` 环境重装 `vllm` |
| **峰值显存** | `31.85–35.68 GiB / 95 GiB`（占单卡 37%，LoRA rank 8/16 + Liger Kernel + gradient checkpointing） | 显存充裕，无 OOM 风险 |
| **ORM 回调与依赖** | 补装预编译 wheel `msgspec` 后（已写入 `requirements.txt` 与 `scripts/setup/install_swift_env.sh`），`rlvr_ans` / `rlvr_fmt` / `rlvr_faith` 三项回调与加权日志正常 | 通过 |
| **Thinking 模板对齐** | 首次运行发现 `ms-swift` 默认 `add_non_thinking_prefix=True` 会强插空 `<think>\n\n</think>` 导致缺失 `[Verify]`（`r_fmt=0.9`）；在脚本补齐 `--enable_thinking true --no_add_non_thinking_prefix` 后恢复 `<think>\n[Select]...[Verify]...\n</think>`，`RLVRFormatORM` 达 `1.0` | 已修复并复验通过 |
| **断点续跑** | `--resume_from_checkpoint checkpoint-5` 续跑至 `checkpoint-7`（耗时 `2m12s`），权重与日志连续 | 通过 |
| **组内方差诊断** | 未经 `pass@4` 过滤的极端边界样本 `frac_reward_zero_std = 0.5–1.0` | 实证确认 P3.1 必须先对 673 条非守卫样本跑 `k=4` 采样筛出 `pass@4 ∈ (0, 1)` 子集，再开正式 GRPO |

---

## 5. P3 执行顺序与验收门槛

| 步骤 | 内容 | 预估成本 | 产出与止损条件 |
|---|---|---|---|
| **P3.0b Dry-Run 基准（已完成）** | `library/rlvr_reward.py`、`library/rlvr_data.py`、`scripts/lora/Qwen3.5-9B-swift-grpo.sh` + 32-prompt 10-step 基准与 2-step 断点续跑 | 实测 `14.5 min` GPU | **全部通过**：`65.9–71.0 s/step`、`35.68 GiB`、`RLVRFormatORM=1.0`、断点续跑正常 |
| **P3.1 采样与 `λ_fp` 标定（下一步）** | 用 `mindlog` vLLM 对 673 条 `D_tr` 非守卫窗口跑 `k=4`（`T=1.0`）采样构造 `results/lib/p3_rlvr/grpo_train.jsonl`（约 `2,692` 生成）；在 `D_probe` 校验 `λ_fp ∈ {0.5, 1.0, 2.0}` | ~15 min（vLLM 采样） | 产出 `rlvr_rollouts_train.jsonl`、`grpo_train.jsonl` 与 `pass@4 ∈ (0, 1)` 分布统计 |
| **P3.2 GRPO 正式训练与 `D_val` 选模** | `G=4, β=0.02, LoRA rank=8/16`，200 步约 `3.7 h`；按 §1 四元组接受谓词（对比 `p2_hybrid + guard`，两 F1 各 `≥ +0.005`、两 acc 降 `≤ 0.005`、bootstrap `P(Δ>0)` 按候选数校正）在 `D_val` 选模 | 3.5–4.0 h GPU | 若无 checkpoint 过 §1 Gate 则回滚保留 `p2_hybrid + guard` |
| **P3.3 终测（仅 1 次）** | 对 `D_val` 胜出 checkpoint 执行 `FINAL_TEST=1` 一次 `D_test` 评测（配套 `p2_hybrid` 多维守卫） | ~15 min GPU | 检验 `D_test` `ad_f1` 能否突破 Gate B `≥ 72.40pp` 且维持 `ati_macro_f1 ≥ 80pp` |
