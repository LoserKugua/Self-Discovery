# 运维、排错与收尾

本文覆盖实验过程中的故障处理、资产保留、AutoDL 数据盘缩容、恢复流程，以及 2022 四分类案例。安装问题见 [setup.md](setup.md)，运行参数见 [run.md](run.md)。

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

## 9. 案例：2022 四分类

`scripts/pipeline/aiops2022_4class_pipeline.sh` 把 aiops2022 的 `POD_FAILURE` 去掉，变成 4 分类。原因不是主观选择，而是实测证据不足：

- 200 个训练窗口里，167 个是 service 级标签，且展示的 metric 没有任何一行属于该 service；最多显示 15 个 sibling replica，失败的 pod 无法归因
- 33 个自身 pod 有直接序列的窗口里，只有 16 个在窗口分钟有变化，而且 **16 个全是上升**，与“进程终止”应有的活动塌陷矛盾
- 这 16 个可用窗口来自同一次注入，全部在 `2022-05-01`
- 200 个窗口里没有任何 log 行携带生命周期信号
- 原始候选池有 3648 个 POD_FAILURE 窗口，但只来自 10 次独立注入

结论：只做过滤会留下约 33 个可用训练窗口（< 100），仍然不够训练；要么删类（5 → 4），要么改证据抽取，为 POD_FAILURE 拉 pod 级序列 / k8s 生命周期事件。

完整实验记录（2026-12-04，基座 vs merged）见 [analysis/aiops2022_4class_results.md](analysis/aiops2022_4class_results.md)。完整数据报告：

- [analysis/dryrun_4class_pos1_neg6.md](analysis/dryrun_4class_pos1_neg6.md)
- [analysis/drop_pod_failure_pos1_neg6.md](analysis/drop_pod_failure_pos1_neg6.md)
- [analysis/distribution_4class_pos1_neg6.md](analysis/distribution_4class_pos1_neg6.md)
- [analysis/dryrun_pod_failure_evidence.md](analysis/dryrun_pod_failure_evidence.md)（原始全量报告）

复现：

```bash
# 只看统计，不改文件
python scripts/data/dryrun_pod_failure_evidence.py \
    --glob "dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_*.jsonl"

# 实际删除（会先备份 .bak）
python scripts/data/drop_pod_failure.py \
    --train dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_2000_train.jsonl \
    --test  dataset/data/context_evidence/aiops2022_sampled/pos1_neg6/aiops2022_trace_evidence_sample_1000_test.jsonl

# 跑完整四分类流水线
bash scripts/pipeline/aiops2022_4class_pipeline.sh
```


---

## 11. 库版流水线排错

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
