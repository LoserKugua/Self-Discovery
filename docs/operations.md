# 运维、排错与收尾

本文覆盖实验过程中的故障处理、资产保留、AutoDL 数据盘缩容、恢复流程，以及库版流水线排错。安装问题见 [setup.md](setup.md)，运行参数见 [run.md](run.md)。

---

## 1. 排错速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `/bin/bash^M: bad interpreter` | CRLF（Windows 上传） | `bash scripts/setup/autodl_setup.sh`（自动转 LF） |
| `No space left on device` 且 `/` 满 | 缓存写到系统盘 | 确认 `source scripts/env.sh` 生效 |
| 装依赖时 `ModuleNotFoundError: No module named 'torch'` | `requirements.txt` 里的源码包在隔离构建环境中 `import torch` | 用 `scripts/setup/install_deps.sh`，别手敲 |
| `use_liger_kernel requires liger_kernels` | swift 环境缺包 | `pip install liger-kernel`，或 `LIGER=false` |
| `No module named 'torchvision'` | VL 架构的 processor 依赖 | `pip install --only-binary=:all: torch torchvision` |
| `FlashAttention2 ... not installed` | 缺 flash_attn | 脚本已自动回落 `sdpa` |
| `Cannot re-initialize CUDA in forked subprocess` | 父进程初始化 CUDA 后又 fork | 已修：`LLMClient` 强制 `spawn` |
| `EADDRINUSE: port 29504` | 上次中断留下僵尸进程 | `pkill -f "swift/cli/sft.py"`；脚本已自动取空闲端口 |
| `Cuda error custom_all_reduce.cuh:166`（SFT 后评测） | sm_120 + PCIe 下 vLLM 自带 all-reduce 崩 | 已默认 `disable_custom_all_reduce: true` |
| `ValueError: The "packing" feature requires a flash attention implementation` | packing 需要 flash-attn | 用 `PER_DEVICE_BS=1`（零 padding，效果接近） |
| SFT 能跑但只有 ~110 s/it | GDN 走纯 PyTorch 慢路径 | 装 `fla-core` / `causal-conv1d`，用 `scripts/checks/check_fast_path.py` 验证 |
| `Discovery generation failed ... after 10 retries` | 失败样本占比 > 2%，模板/解析器可能整体失配 | `python scripts/analysis/inspect_discovery_failures.py` 看原始输出；确认是个别样本后用 `DISCOVERY_ON_FAIL=partial` |
| `each CoT Path step must contain at most 8 words` 反复重试 | 实体名长，一句话超 8 词 | `DISCOVERY_COT_MAX_WORDS=12` |
| 第 ③ 阶段个别样本输出 25k 字符、结尾断在半句 | thinking 被 `max_tokens` 截断，`</think>` 没出现 | 默认已 16384；仍不够就 `DISCOVERY_MAX_NEW_TOKENS=24576` |
| 同一条样本无限重采，原因指向 anomaly type | 类型名写法与规范不一致（`Pod Failure` vs `POD_FAILURE`） | 已修：`canonicalize_anomaly_type()` 自动归一 |
| vLLM 启动即退出，日志有 `max seq len is larger than the KV cache` | `max_model_len` 太大 | 改 `config/llm_context_limits.yaml` |
| `prompts exceed the N-token input limit` | 评测 prompt + max_tokens > max_model_len | 抬 `defaults.max_model_len` 或降 `--max-tokens` |
| NCCL 初始化挂死 | PCIe P2P 不可用 | `export NCCL_P2P_DISABLE=1` |
| 首次启动卡在 `No available shared memory broadcast block found in 60 seconds` | FlashInfer 在 JIT 编译 kernel | 等 2–4 分钟；或 `vllm download-kernels` |

出现 discovery 格式问题时，先看落盘失败样本：

```bash
python scripts/analysis/inspect_discovery_failures.py                 # 最新文件
python scripts/analysis/inspect_discovery_failures.py --dataset aiops2022
```

评测指标异常时做分层诊断（格式 / 预测 / 证据）：

```bash
python scripts/analysis/diagnose_self_disc_eval.py --run results/zero-shot/<exp>
```

---

## 2. 产物保留

| 优先级 | 内容 | 体积 | 说明 |
|---|---|---|---|
| **必留** | `results/` | KB–MB | 论文指标 + 原始回答 |
| **必留** | `checkpoint-375/adapter_model.safetensors` + `args.json` | 几十 MB | 重建 merged、换评测集都靠它 |
| **必留** | `dataset/data/context_evidence/*_sampled/` | 几十 MB | 122B 校验缓存，重算 4–8 h GPU |
| **必留** | `dataset/data/aiops_align/` | 几十 MB | 最终数据集 |
| **必留** | `handoff/results/lib_r0/` | ~8 MB | T1/T2 逐样本 preds、metrics、校准/消融 JSON；tracked，不随 `results/` 清理 |
| **必留** | `/root/autodl-tmp/keep/lib_p0_lite_r0_*.tar.gz` + `lib_p0_lite_r0_adapter/` | ~70 MB | 结果包、D_val 原始回答、LoRA adapter；数据盘清理前先确认已归档 |
| 建议留 | `checkpoint-375-merged/` | 18 GB | `swift export` 可重建（几分钟） |
| 可删 | `checkpoint-125` / `-250` | 各数 GB | 中间快照 |
| 可删 | `checkpoint-*/optimizer.states.pt` | 几百 MB–数 GB | 只推理时不需要；删后不能续训 |

一句话原则：**几百 MB 的东西是几小时 GPU，几十 GB 的东西是几小时 CPU 或一小时下载。删后者的性价比是前者的 100 倍。**

---

## 3. AutoDL 数据盘计费

| 规则 | 说明 |
|---|---|
| 免费额度 | 数据盘默认 50 GB 免费 |
| 单价 | 超出部分约 **0.0066 元/GB/日**（以控制台为准） |
| 按当天最高容量结算 | 每天 24 点扣费；关机也照收，直到缩容到付费容量为 0 |
| 缩容不可逆 | 先删数据再缩容；同一天“扩了又缩”仍按当天峰值收费 |
| 长期关机 | 容器实例连续关机 15 天会被释放，数据全部清空 |

| 数据盘 | 付费部分 | 元/日 | 元/月 |
|---|---|---|---|
| 50 GB | 0 | 0 | 0 |
| 100 GB | 50 | ~0.33 | ~10 |
| 200 GB | 150 | ~1.00 | ~30 |
| 300 GB | 250 | ~1.65 | ~50 |
| 500 GB | 450 | ~2.97 | ~89 |
| 700 GB | 650 | ~4.29 | ~129 |
| 1000 GB | 950 | ~6.27 | ~188 |

长期不用：缩容 + 把 keep 包下载到本地，或者“保存镜像”（只存系统盘，不含数据盘）后释放。

---

## 4. 资产分类与缩容结论

| 资产 | 路径 | 体积 | 重建代价 | 缩容时 |
|---|---|---|---|---|
| 122B 一致性校验缓存 + 采样结果 | `dataset/data/context_evidence/<tag>_sampled/` | 几十 MB | **4–8 h GPU（最贵）** | 永不删 |
| discovery 候选 + 续跑 tmp + 最终 train/test | `dataset/data/aiops_align/` | 几十–几百 MB | 3–6 h GPU | 永不删 |
| LoRA adapter | `checkpoints/**/checkpoint-*/` | 几十–几百 MB | 1–2 h GPU | 永不删 |
| 评测结果 / 日志 / 配置 | `results/ logs/ config/` | < 10 MB | 1.5–3 h GPU | 永不删 |
| merged 权重 | `checkpoints/**/*-merged/` | ~18 GB / 个 | `swift export` 几分钟 | 可删 |
| 全量 context evidence | `dataset/data/context_evidence/<tag>/` | 20–50 GB | 2–8 h 纯 CPU | 可删 |
| 原始数据集 | `dataset/AIOps_Challenge_2021/` 等 | 30–60 GB / 个 | 重新上传或网盘拉 | 可删（先确认有源） |
| 基础模型 | `LLMs/` | ~156 GB（9B + 122B + Emb） | ModelScope 重下，无卡约 1 h | 看闲置时长 |
| conda 环境 | `/root/autodl-tmp/conda/` | ~25 GB | 重装 + 编译 40–90 min | 一般不删 |

| 闲置时长 | 建议 | 数据盘 | 日成本 | 恢复成本 |
|---|---|---|---|---|
| ≤ 3 天 | 不动 | 700 GB | ~4.3 元 | 0 |
| 1 周–1 月 | 档位 B：删 merged + 全量 evidence | ~200 GB | ~1.0 元 | 重跑 CPU 抽取（可无卡）+ export |
| > 1 月 / 不确定 | 档位 C：连模型一起删 | 50 GB | **0 元** | 重下 156 GB（无卡，约 1 h） |

下载速度只有几 MB/s，或者每天在不同数据集之间切换时，停在档位 B。

---

## 5. 收尾操作

### 5.1 体检（不删任何东西）

```bash
cd /root/autodl-tmp/proj/Self-Discovery
source scripts/env.sh
bash scripts/maintenance/archive_and_shrink.sh
```

输出会给出各目录体积、哪些可删、清理后建议容量。

### 5.2 执行清理

```bash
# 档位 B（推荐）
bash scripts/maintenance/archive_and_shrink.sh --apply --purge-merged --purge-full-evidence

# 档位 C（长期闲置）
bash scripts/maintenance/archive_and_shrink.sh --apply \
    --purge-merged --purge-full-evidence --purge-models
```

脚本会：

1. 把“小而贵”的资产打包到 `/root/autodl-tmp/keep/selfdiscovery_keep_<时间戳>.tar.gz`（通常 < 1 GB，不含 `*-merged`，包含 `.tmp` 续跑文件）
2. 按开关删除大件（`LLMs` 若不是软链会跳过，防误删）
3. 算出清理后占用和建议的数据盘容量

### 5.3 控制台缩容

1. **关机**
2. 实例“更多操作” → **数据盘缩容** → 填脚本建议容量
3. 开机 → `df -h /root/autodl-tmp` 确认

### 5.4 把 keep 包下载到本地

十几 MB 到 1 GB。下载后即使实例被释放也能恢复所有 GPU 产物。也可以放 `/root/autodl-fs`（免费 20 GB 网络盘，同地区实例共享）。

---

## 6. 重开后的恢复顺序

```bash
cd /root/autodl-tmp/proj/Self-Discovery
bash scripts/setup/autodl_setup.sh          # 目录、软链、env.sh、conda 环境
source scripts/env.sh

# 1) keep 包（如果保留过）
tar -xzf /root/autodl-tmp/keep/selfdiscovery_keep_*.tar.gz -C .
#    -> sampled 缓存、discovery 候选、最终数据集、LoRA、results

# 2) 模型（无卡模式即可）
conda activate "$MINDLOG_ENV"
modelscope download --model Qwen/Qwen3.5-9B         --local_dir "$DATA_ROOT/LLMs/Qwen3.5-9B"
modelscope download --model Qwen/Qwen3-Embedding-8B --local_dir "$DATA_ROOT/LLMs/Qwen3-Embedding-8B"

# 3) 全量 evidence（只有 --purge-full-evidence 删过时才需要；纯 CPU）
python -m preprocessing.aiops2021_extract_context_evidence --mode full

# 4) 冒烟 → 继续跑
bash scripts/checks/smoke_test.sh
CUDA_VISIBLE_DEVICES=0,1 python -m models.build_ad_llm_self_discovery_dataset --dataset aiops2021
```

只要 `<tag>_sampled/` 和 `aiops_align/` 还在，第 ② 阶段（122B 校验）不会重算，这是省下的最大一笔 GPU 时间。

---

## 7. 无卡模式

AutoDL 关机后可选“无卡模式开机”：GPU 不可用，CPU / 内存 / 数据盘照旧，费率远低于带卡。

| 可以在无卡模式做 | 不能在无卡模式做 |
|---|---|
| `modelscope download` 下模型 | vLLM 推理（②③⑦） |
| `--mode full` 全量证据抽取（纯 CPU） | LoRA SFT（⑥） |
| `models.rationalization_assemble` | 评测（⑦） |
| `archive_and_shrink.sh`、备份、打包 | |
| 数据集解压、校验、统计 | |

推荐节奏：关机 → 无卡开机 → 下模型 + 跑 CPU 阶段 → 关机 → 开真卡 → 只跑 GPU 阶段。

| 动作 | 花的时间 | 花的钱 |
|---|---|---|
| 保留 700 GB 闲置一个月 | 0 | ~129 元 |
| 缩到 200 GB 闲置一个月 | 重跑 CPU 抽取 2–8 h（无卡） | ~30 元 |
| 缩到 50 GB 闲置一个月 | 重下 156 GB 1 h + CPU 抽取 2–8 h（都无卡） | **0 元** |

省下的钱约 100–130 元/月，重下成本约 0.1–1 元。回本门槛：闲置超过 1 天。

---

## 8. 不要做的 5 件事

1. 别指望“今天扩、今天缩”能退钱，按当天峰值结算。
2. 别删 `dataset/data/context_evidence/<tag>_sampled/`，那是几小时 122B 的成果。
3. 别删 `dataset/data/aiops_align/` 里的 `*.tmp`，那是断点续跑文件。
4. 别把代码/模型/数据放系统盘（30 GB 一装 torch 就满）。
5. 别在没删数据的情况下直接缩容，会失败且不可逆。

---

## 9. 库版流水线排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `stage 'cover' needs a GPU but the 'cpu' profile is active` | `LIB_PROFILE=cpu` 或 `CUDA_VISIBLE_DEVICES` 为空 | `CUDA_VISIBLE_DEVICES=0,1 LIB_PROFILE=2gpu` |
| `cannot import name 'build_sampling_params' from 'utils.llm_utils'` | 该函数定义在挖掘模块里，不在 `utils` | 从 `library.gvm` 导入；这是重构后的唯一出处 |
| 挖掘反复报 `invalid optimized-pattern section structure` | 模型把答案草稿写在思考块里，解析读到的是草稿 | 已改为预填闭合 think 块（`closed_think_template`）；不要重新打开思考 |
| `AttributeError: 'ForkAwareLocal' object has no attribute 'connection'` / `BrokenPipe` | 同一进程里拆掉一个 `LLMClient` 再建第二个，multiprocessing manager 无法重建 | 探索与挖掘分两个进程：`--stage explore` 与 `--stage add` |
| `AssertionError: ... rows are split=val; D_val is read-only` | 拟合入口读到了验证集 | 正确行为。判定读 val 请用 `for_fitting=False` 或 `library.gate_a` |
| `ablation groups differ outside the controlled blocks` | 某一组多了或少了一个受控块（含强制预填） | 用 `library.prompts.assert_controlled` 定位；预填与策略块同生共死 |
| `digest-ab` 两次结果完全相同 | `digest_version` 未进缓存键或提示未变 | 版本已进键；确认 `--variant` 与 `eg.digest_version` 不同 |
| 五组消融的数字与报告不一致 | `ablation.json` 是在另一个 digest 版本下产出的 | 看 `run_meta.json: ablation_used_digest_version`，需要一致就重跑消融 |
| `check_split_manifest.py` 报某条硬门失败 | 划分与 rollouts 不对应 | 直接停，先修划分；不要绕过 |
| 122B 缺失导致某阶段失败 | 只有阶段 ②（证据一致性校验）需要 122B | 该阶段产物已有缓存；库版流水线不重跑数据准备，不需要 122B |
| `[evolve] Gate A has not passed` | 外循环被 Gate A 挡住 | 这是硬约束；先修 H2/H3 或停在 lite，不要用 `--allow-failed-gate` 跑真实轮次 |
| `parallel bootstrap` 报两组样本集不同 | 候选与基线的 D_val 行不是同一批 | 用同一份 `split_manifest.json` 与同一 `--limit`；不要拼接不同轮次的 preds |
| `[sft] STOP: a production line failed` | `|sft_train| < 0.6·|D_tr|` 或 `gt_fallback_rate > 0.6` | 先把 `sft_data.top_k_blind` 加到 4 重跑 blind；仍不过就停在 P0，不要开 S5 |
| `[sft] missing blind_rollouts.jsonl` | 阶段 4 的 blind 没有先跑 | `python -m library.build_sft_targets --stage blind ...`，再跑 `--stage targets` |
| `[sft] --offline-cache was given but the target stage needs generation` | `gt_rollouts.jsonl` / `blind_repairs.jsonl` 没覆盖全部样本 | 去掉 `--offline-cache` 用 `--model-path <reference-model>` 重跑 `--stage targets` |
| V4 报 `input_nonempty` / `input_has_evidence` / `input_form_matches_deploy` | `sft_train.jsonl` 是未重建的旧产物（空输入或 forced 形态） | `python -m library.build_sft_targets --stage targets --run-dir <run-dir> --offline-cache` 重生成后再跑 V4 |
| `library.eval_final` 报 Gate A 未通过 | 阶段 9 只允许在 Gate A 之后 | 正确行为；测试集不参与 Gate A 前的任何决策 |
| `test-set evaluation requires FINAL_TEST=1` | 阶段 9 需要显式开关 | `FINAL_TEST=1 python -m library.eval_final --split test --mode self ...` |
| `test_eval_calls would become 3` | 测试集已经跑过两次 | 停；报告说明第二次的原因，不要绕过计数器 |
| `merge produced no *-merged` | `swift export` 没生成合并目录 | 看 swift 日志；确认 adapter 目录有 `adapter_config.json`，再手动 `swift export --merge_lora true` |
| 轮次接受后下一次 propose 又用旧库 | `rounds/state.json` 的 `current_library` 没有更新 | 只有 `select` 接受才会更新；检查 `rounds/r{r}/decision.json` 与 `evolve_log.jsonl` |
| `MODE=lib` 找不到训练集 | `LIB_RUN_DIR` 下没有 `sft_train.jsonl`，数据目录也没有 `aiops2022_lib_llm_*_no_train.jsonl` | 先跑阶段 4，或显式 `TRAIN_DATA=... TEXT_DATA=...`；`SFT_DRY_RUN=1` 只打印解析结果 |
| `--prompt-mode lib` 报 `invalid library sections` | 目标格式不是 1 Explanation / 2 Detection / 3 Type，或 `<think>` 未闭合 | 用阶段 4 的 `sft_train.jsonl`；解析器要求三段齐全且各一个标签 |
| `collect_preds` 找不到 `generated_answer.json` | 评测目录不对或评测未跑完 | 传 `--generated` 或 `--exp`；路径默认 `results/zero-shot/<exp>/` |
| `gate_cascade` 报 `E and D cover different sample sets` | 两组 preds 的 D_val 行不一致 | 用同一次消融的 `preds_group_E.jsonl` 与 `preds_group_D.jsonl`；不要拼接不同 `--limit` |
| Gate A 仍 FAIL 但 Gate A-cascade PASS | 这是预期：级联是新 gate，不覆盖旧判决 | 训练要显式 `CASCADE_GATE=1`；报告同时写两个 verdict |
| `knowledge_rules` 的 `necessary` 全是 metric 家族 | 该窗口所有 metric 家族都 present；necessary 只保证证据族存在 | 不要用它当类型分类器；看 `DIS_*` 的 precision/support，实体归因仍属 P1 未解 |
| `knowledge_rules --stage check-library` 有策略缺某类型 | 该策略的 applicability 没覆盖该类型 necessary 家族 | 这是静态检查结果；不要跳过，先补 applicability 或换策略 |
| `evolve_p2 --selftest` 报 `split_at out of range` | SPLIT 的切点不在 1..步数-1 | 切点必须在内部边界，不能把整条路径全给一个孩子 |
| `baseline_1440` 报 `filtered train=... expected 1440/360` | 1800 自发现 prompt 与 `split_manifest.json` 不是同一批 | 用当前 split manifest 重建 baseline 数据；不要复用旧 manifest 的过滤结果 |
| S4 盲解每个 prompt 很慢、GPU 满载 | `blind_max_tokens` 太大，模型写满思考过程 | 用 `sft_data.blind_max_tokens` / `--max-tokens 2048`；8192 在 2 卡上约 40s/prompt |
| 盲解 `valid=0`、全部走 GT 兜底 | 模型把步骤序列写两遍，或 2048 截断缺三段 | 解析已按 `(strategy, step)` 去重；`targets` 会重校验已保存 rollouts。缺段仍应拒绝，不要放宽 A 类检查 |
| 测试集评测在几百行后被 SIGKILL | vLLM batch 64 的 KV cache 峰值；不是格式错误 | 用 `--batch-size 8` 重跑；失败的尝试记 `test_eval_failed_attempts`，不计 `test_eval_calls` |
| `baseline_1440` 报 `Cannot determine anomaly types from dataset path` | 数据文件名不含 `aiops2022`，评测器无法推断数据集 | 用 `aiops2022_baseline_{val,test}_*.jsonl`；不要改名回 `val_360.jsonl` |
| `paired_bootstrap needs identical sample sets` | baseline 的 test/val 行缺 `sample_id`，或用不同 split | baseline 数据必须写 `sample_id`；测试集两边用同一份 972 行 |
| 外循环单轮超过预算 | 每个候选都跑完整 S4/S5，`max_candidates_per_round` 默认 4 | 设 `EVOLVE_MAX_CANDIDATES=1`；接受谓词的 `n_cand` 校正会按实际 1 个候选算 |
| `[lib] --init-mode` 报缺 `typed_rollouts.jsonl` | 只有 `mined` 模式需要类型化轨迹；`hypothesis` 是固定文本 | 用默认 `--init-mode hypothesis`，或先跑 `library.typing_lite` |
| 阶段 2 之后 `library_stats.json` 没有 `init_mode` | 产物是旧代码写的 | 重跑 `python -m library.build_initial_library --init-mode hypothesis`（会覆盖 `library_it0.json`，随后阶段 3 起必须重跑） |
| `gate_a` 的 `H1_vs_null` 是 `not_run` | `coverage_{split}_null.jsonl` 没测 | `python -m library.coverage_runner --stage null-cover --split val --run-dir <run-dir>`；不加 `--require-null-control` 时它不阻断判决 |
| `[cover-null] missing r0_choice.json` | 零模型要冻结的 `R0`，而路由还没拟合 | 先跑 `library.router_fit`，再跑 `--stage null-cover` |
| `[cover-null] ... fewer than two steps` | `R0` 只有一步，没有非恒等重排 | 换一条至少两步的 `R0`，或把 `--null-variants` 视为不可用并记 `no_candidate` |
| 阶段 2 在 `build_initial_library` OOM / `BrokenPipe` | 9B vLLM 与 8B embedding 同进程抢卡；vLLM 的 0.92 上限不包含另一进程 | 已改为 embedder 在 CPU（`RationaleEmbedder(..., device="cpu")`），mining client KV 上限 0.75。改回 GPU 时给 embedder 单独一张卡，或把 vLLM 降到 0.55 以下 |
| `class_prob` 全是 `null` | 评测没带 `--class-prob`，或输出里找不到最终 `<class>` | 重跑评测时加 `--class-prob`；`library.calibrate` 在这种情况会直接报错而不是把行当 NORMAL |
| `library.calibrate` 报 `no threshold reached the precision floor` | D_probe 上没有任何阈值满足 0.60 | 报告 `feasible=false` 和最高精度点；不要改用 D_val 重选阈值 |
| V4 报 `select_matches_frozen_route`，`select=CPU` 这类类型名 | 模型把类型写进了 `[Select] primary`，A 类检查原先只比对步骤 id | 已改为在 `validate_target` 中拒绝与 strategy id 不符的 `select_primary`；重跑 `--stage targets` 会复用 GT 缓存，不需要重生成 |
| T1 校准的 `tau` 很低（如 0.06） | 模型 class 概率饱和：B ≤0.06、A=1.0 | 不是选阈值代码的问题；`library.calibrate` 的 sweep 会显示只有少数不同取值。换 score（stage-1 或自一致性）再判 |
| V1 报 `signal_report_no_val_leak`，或 `signal_report.json` 的 `sample_count` 是 1800 | 报告是修复前的产物：`eg.jsonl` 每行都写 `split: train`，360 行 `D_val` 混进了统计 | `python -m knowledge.signal_report 1 --eg <run-dir>/eg.jsonl --manifest <run-dir>/split_manifest.json --out <run-dir>/signal_report.json`；V1 会复核 `sample_count == 1440` 且与 `D_val` 交集为 0 |
| `eval.temperature` 设成 0 但评测仍是随机采样 | 旧代码用 `profile.get(...) or 1.0`，0 被当成缺省值 | 已修：所有温度与 `top_p` 走 `library.profile.read_float`。回归检查 `python -m library.eval_final --selftest` |
| 想确认 gate 的增益不是解码噪声 | T>0 下单次采样时种子间差没有测过 | `EVAL_SEEDS=20261207,20261208 bash scripts/pipeline/aiops2022_library_pipeline.sh`；读 `metrics_*.json:seed_deltas` 或 `report.md` 的 `Decoding variance (D_val)` 表，增益必须大于其中最大的 `max_abs_delta_vs_first`。测试集不多种子 |
| `eg.norm_stats` 指的文件不存在 | 配置了显式路径但阶段 1 没产出 | `python -m knowledge.eg_lite --fit-norm-stats --manifest <run-dir>/split_manifest.json --out <run-dir>/metric_norm_stats.json`；空字符串表示从 run dir 自动找，找不到就不加水平门 |
| `--crossfit` 报缺 `router_fold{0,1}.json` | 阶段 3 没带 `--crossfit`，或 `route_target` 仍是 `coverage_ad` | 先 `python -m library.router_fit --run-dir <run-dir> --crossfit`；`coverage_ad` 没有 D_tr 覆盖矩阵，不能交叉拟合 |
| 覆盖矩阵复用了旧格子但 prompt 已经变了 | 缓存键只有 `digest_version`，同一版本名下改了渲染 | 已加 `digest_hash`（样本级 digest 文本哈希）；旧产物需要 `FORCE_COVER=1` 重跑一次 |
| 路由或 `tau` 变了之后，GT 缓存里的输出仍被拒收 | 缓存行是在旧 primary 下生成的（`[Select] primary G`、`[G.1..]` 步骤） | 已修：`generate_gt_target` 对「缓存里的 `select_primary` 与当前条目不符」按 cache miss 重新生成，其他 A 类失败仍直接拒收 |
| 状态里的 `H_NORM.3 has modality T but cites ['M..']` | 假设计划把跨模态步骤声明成单一模态 | 已修：`H_NORM.3`/`H_CPU.3`/`H_NET.1`/`H_MEM.3`/`H_DISK.3` 为 `TM`，`H_MEM.2` 为 `LM`；改库后阶段 2–4 都要重跑 |
| V4 报 `select_reason_nonconstant` | `sft_train.jsonl` 是常量理由的旧产物 | `python -m library.build_sft_targets --stage targets --run-dir <run-dir> --offline-cache`；缓存里 `chosen by the frozen route` 会被识别并重写 |
| 报告里 `illegal_type` 显示 `n/a` | `metrics_*.json` 早于 IMP-018，没有该字段 | 新评测会自动写；只查旧 preds 用 `python -c 'from library.metrics import load_preds,evaluate; print(evaluate(load_preds("<preds>.jsonl")).illegal_types)'` |
| 模型输出 `SERVICE` / `LOAD` 这类类型 | 越界输出，不是允许的 4 类 | 已修：`result.json:illegal_type_count`、`metrics_*.json:illegal_types`、报告独立列；四标签分母不变，仍按真实类的 FN 计 |
| 两组 preds 各有多个种子，要一个含解码方差的 CI | 单种子 bootstrap 只对窗口重采样 | `python -m library.bootstrap --old-seed-files "s1=a.jsonl,s2=b.jsonl" --new-seed-files ...`；结果里的 `seed_spread` 是每个四元项的种子间差 |
