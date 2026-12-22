# Self-Discovery

用 LLM 从 metrics / logs / traces 中识别异常与异常类型。核心做法是让同一个模型先自由采样多条推理链，筛选、去重、聚类后挖出一条全局推理路径，再用这条路径重写 LoRA SFT 的训练目标。库版进一步把路径存成 strategy 库，加覆盖矩阵、路由与演化。支持 Nezha 与 AIOps Challenge 2021、2022、2022-03、2025。

当前主数据集是 aiops2022 4 分类（CPU / MEMORY / NETWORK / DISK + NORMAL），`train_pool` 1800、`D_test` 972。

## 文档

完整文档在 [`docs/`](docs/)：

- [系统设计](docs/design.md)
- [快速开始与索引](docs/README.md)
- [环境与资源准备](docs/setup.md)
- [运行流程](docs/run.md)
- [方法核验清单](docs/verification_checklist.md)
- [库版 P0 lite](docs/library.md)
- [数据层与文件格式](docs/data.md)
- [运维、排错与收尾](docs/operations.md)

## 最短路径

```bash
cd /root/autodl-tmp/proj/Self-Discovery
bash scripts/setup/autodl_setup.sh
source scripts/env.sh

conda activate "$MINDLOG_ENV" && bash scripts/setup/install_deps.sh
conda activate "$SWIFT_ENV"   && bash scripts/setup/install_swift_env.sh

python scripts/checks/check_env.py
python scripts/checks/check_prepared.py --dataset aiops2022
bash scripts/checks/smoke_test.sh

# 库版主实验
bash scripts/pipeline/aiops2022_library_pipeline.sh

# self_disc 七阶段
bash scripts/pipeline/aiops2022_pipeline.sh
```

所有命令都在仓库根目录执行。数据、模型、checkpoint、结果通过软链放在 `/root/autodl-tmp`，系统盘只保留代码；这些路径已被 `.gitignore` 忽略。
