#!/bin/bash
# Pack the files that stay out of the public repo and upload them to Drive.
#   bash bq_workspace/drive_upload.sh train     training data of the source runs
#   bash bq_workspace/drive_upload.sh results   evaluation outputs, adapters, raw logs (after all jobs)
# /etc/profile has commands that fail; load it before strict mode.
source /etc/profile
module load rclone/1.65.1
# No -u: the site's logout script reads unset variables and would turn success into status 1.
set -eo pipefail

SCRATCH=/scratch3/<user>/self_discovery
STAGE=$SCRATCH/drive_export
REMOTE=gdrive:self_discovery_xfer_lofo_data
SOURCES="xfer_src_aiops2025 xfer_src_nezha xfer_src_aiops2022 lofo_a_25_port_code lofo_b_25_jvm_disk lofo_c_21_jvm"
ZIP=$(command -v pigz >/dev/null && echo "pigz -p 8" || echo gzip)
mkdir -p "$STAGE"

pack() {  # name, file list (paths relative to $SCRATCH) on stdin
    local list=$STAGE/$1.files
    sort > "$list"
    [ -s "$list" ] || { echo "[drive] nothing to pack for $1" >&2; exit 1; }
    tar -C "$SCRATCH" -T "$list" -cf - | $ZIP > "$STAGE/$1.tar.gz"
    tar -tzf "$STAGE/$1.tar.gz" | wc -l | xargs -I{} echo "[drive] $1: {} files, listed $(wc -l < "$list")"
}

case "${1:?train|results}" in
train)
    cd "$SCRATCH"
    {
        for run in $SOURCES; do
            find results/lib/$run -maxdepth 1 -type f
            find results/lib/$run/single -type f 2>/dev/null || true
        done
        find results/lib/xfer_targets results/lib/nezha_p2_hybrid -type f
    } | pack train_data
    parts="train_data"
    ;;
results)
    cd "$SCRATCH"
    [ -f "$STAGE/train_data.files" ] || { echo "[drive] run the train part first" >&2; exit 1; }
    comm -23 <(find results/lib results/zero-shot -type f -not -path '*/_smoke*' | sort) \
        "$STAGE/train_data.files" | pack eval_outputs
    find checkpoints -type f \( -name adapter_model.safetensors -o -name adapter_config.json \
        -o -name logging.jsonl -o -name args.json \) -not -path '*smoke*' -not -path '*-merged/*' \
        | pack adapters
    # Job logs keep their full text; the account names in them are removed.
    rm -rf "$STAGE/raw_logs"
    for code in code_xfer code; do
        mkdir -p "$STAGE/raw_logs/$code"
        for log in "$code"/bq_workspace/logs/*; do
            [ -f "$log" ] || continue
            sed -E 's/<user>/<user>/g; s/OD-[0-9]{6}/OD-XXXXXX/g' "$log" > "$STAGE/raw_logs/$code/${log##*/}"
        done
    done
    tar -C "$STAGE" -cf - raw_logs | $ZIP > "$STAGE/raw_logs.tar.gz"
    echo "[drive] raw_logs: $(find "$STAGE/raw_logs" -type f | wc -l) files"
    parts="train_data eval_outputs adapters raw_logs"
    ;;
*)
    echo "usage: $0 train|results" >&2; exit 2 ;;
esac

cd "$STAGE"
# rclone's shared client id is often rate limited (403) on Drive; keep retrying.
export RCLONE_LOW_LEVEL_RETRIES=1000
cat > README.md <<'EOF'
# Self-Discovery 跨数据集迁移与 LOFO 实验数据

未进入公开仓库的部分，含作者提供的采样数据原文。拿到链接的人可以查看和下载。
采样来自公开基准：AIOps 2021 数据为 CC BY-NC 4.0，仅限非商业使用；Nezha 仓库为 MIT；
AIOps 2025 与 2022 的来源没有声明许可。请只用于研究。

每个压缩包切成 100 MB 的分片上传。下载整个文件夹后先合并、再校验、再解压：

```bash
for n in train_data eval_outputs adapters raw_logs; do cat $n.tar.gz.part-* > $n.tar.gz; done
sha256sum -c SHA256SUMS
for f in *.tar.gz; do tar -xzf "$f"; done
```

| 文件 | 内容 |
|---|---|
| train_data.tar.gz | 各源域运行目录：证据图、rollouts、SFT 训练文本、策略库、划分清单；目标域清单；nezha 全流程 |
| eval_outputs.tar.gz | 各组评测的预测、指标、评测中间集、模型生成原文 |
| adapters.tar.gz | LoRA adapter、训练参数和 loss 记录 |
| raw_logs.tar.gz | 未过滤的作业日志 |
| SHA256SUMS | 上述压缩包的校验值 |

包内路径以 results/、checkpoints/、raw_logs/ 开头，解到任意空目录即可。
指标和汇总报告见 GitHub 仓库 LoserKugua/Self-Discovery 的 handoff/ 与 docs/analysis/。
EOF
sha256sum *.tar.gz > SHA256SUMS
# One request per 100 MB part: with the shared client id the closing request of a
# chunked upload is rejected over and over, a single-request upload gets through.
rm -rf parts && mkdir parts
for name in $parts; do split -b 100M -d "$name.tar.gz" "parts/$name.tar.gz.part-"; done
cp SHA256SUMS README.md parts/
rm -f rclone.log
rclone copy parts "$REMOTE" --drive-upload-cutoff 200M --transfers 4 \
    --log-level DEBUG --log-file "$STAGE/rclone.log"
# Drive reports md5 per file, so this compares content, not only size.
rclone check parts "$REMOTE" --one-way
rclone lsl "$REMOTE"
echo "[drive] uploaded: $parts"
