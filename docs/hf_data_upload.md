# 把非公开数据传到私有 Hugging Face 库

给持有数据那台机器上的 Agent 执行。目标：把公开渠道拿不到的数据传到一个**私有** Hugging Face 数据集库，让用户 `bingqingzhang` 能下载。

## 1. 规则

- 库必须是 private。上传前用第 4 步的命令确认，结果不是 `True` 就停止。
- 源数据只读：打包时复制到暂存目录，不移动、不删除、不改名原文件，不重跑任何阶段去补数据。
- 不上传 `LLMs/`、`*-merged/`、optimizer 状态、`.env`、任何 token 或密钥。`keep` 归档里带有配置、脚本和日志，打包前检查其中没有 token。
- token 由本机使用者自己用 `hf auth login` 登录，不写进文件、命令行参数和回复。
- 缺哪项就记到 `MANIFEST.md`，继续传其余的。
- 不改仓库代码，不向 git 提交。

## 2. 需要本机使用者在网页上做的事

Hugging Face 的个人私有库不能添加协作者，私有库只能通过组织共享。以下两步没有命令行方式，请使用者完成：

1. 在 <https://huggingface.co/organizations/new> 建一个免费组织（或指定一个已有的、可以放这批数据的组织），把组织名告诉 Agent。
2. 在该组织的 Settings → Members 里邀请 `bingqingzhang`，角色选 `read`。注意：`read` 成员能看到该组织内的全部仓库，已有组织里有别的私有内容时改用新组织。

然后在本机执行 `hf auth login`，登录对该组织有写权限的账号。免费组织的私有存储上限是 100 GB。

## 3. 清单

路径相对仓库根。优先级 1 最重要。

| 优先级 | 打包名 | 内容 | 说明 |
|---|---|---|---|
| 1 | `evidence_sampled` | `dataset/data/context_evidence/{aiops2021,aiops2022,aiops2025,nezha}_sampled/` | 实际使用的训练、测试样本和校验缓存 |
| 1 | `aiops_align` | `dataset/data/aiops_align/{aiops2021,aiops2022,aiops2025,nezha}/` | 合成数据和 rollouts。包含以 `.` 开头的 `*_discovery_work.jsonl.tmp`，库版流水线读它 |
| 1 | `aiops2022_raw` | `dataset/AIOps_Challenge_2022/` | 原始数据，公开渠道只有一个无法确认的网盘链接 |
| 2 | `results` | `results/` | 划分清单、路由、策略库、逐样本预测和指标 |
| 3 | `adapters` | `checkpoints/` 下所有 `checkpoint-*`，不含 merged | 免重训复评 |
| 3 | `keep` | `/root/autodl-tmp/keep/` | 历史归档包，没有就跳过 |
| 4 | `aiops202203_raw` | `dataset/AIOps_Challenge_2022train/` | 可选，容量不够时不传 |

`aiops2021`、`aiops2025`、`nezha` 的原始数据可以公开下载，不传。只传它们的标注文件和文件清单，供接收方核对目录是否一致。

## 4. 执行

在仓库根运行。暂存盘需要的空闲空间不小于待打包数据的体积。

```bash
export REPO_ID=<组织名>/self-discovery-data
export STAGE=/root/autodl-tmp/hf_stage
mkdir -p "$STAGE/groundtruth"

source /etc/network_turbo   # AutoDL 学术加速，覆盖 GitHub 和 Hugging Face
hf auth whoami
```

先量体积。压缩后超过 90 GB 时，按优先级从低到高舍弃并记录。

```bash
du -shLc dataset/data/context_evidence/*_sampled dataset/data/aiops_align dataset/AIOps_Challenge_2022 results 2>/dev/null
find -L checkpoints -type d -name 'checkpoint-*' -not -path '*-merged*' > "$STAGE/adapter_dirs.txt"; wc -l "$STAGE/adapter_dirs.txt"
```

建库并确认是私有的。旧版 CLI 的建库子命令是 `hf repo create`。

```bash
hf repos create "$REPO_ID" --repo-type dataset --private
python -c "import os; from huggingface_hub import HfApi; print(HfApi().repo_info(os.environ['REPO_ID'], repo_type='dataset').private)"
```

打包。`-h` 让 tar 跟随 `dataset/`、`results/`、`checkpoints/` 这些软链。

```bash
pack() {  # pack <name> <path>...
  local name="$1"; shift
  local found=() p
  for p in "$@"; do
    if [ -e "$p" ]; then found+=("$p"); else echo "- $name: 缺 $p" >> "$STAGE/missing.txt"; fi
  done
  [ ${#found[@]} -gt 0 ] || return 0
  tar -h --exclude='optimizer*' --exclude='global_step*' --exclude='*-merged' \
    -czf - "${found[@]}" | split -b "${PART:-20G}" - "$STAGE/$name.tar.gz.part-"
}

DS="aiops2021 aiops2022 aiops2025 nezha"
pack evidence_sampled $(for d in $DS; do echo dataset/data/context_evidence/${d}_sampled; done)
pack aiops_align $(for d in $DS; do echo dataset/data/aiops_align/$d; done)
pack aiops2022_raw dataset/AIOps_Challenge_2022
pack results results
[ -s "$STAGE/adapter_dirs.txt" ] && pack adapters $(cat "$STAGE/adapter_dirs.txt")
pack keep /root/autodl-tmp/keep
```

扫描归档和日志里的 token，有命中就把对应打包名从暂存目录移除并告诉使用者：

```bash
for f in "$STAGE"/{keep,results}.tar.gz.part-*; do
  [ -e "$f" ] || continue
  cat "${f%-*}"-* | tar -xzOf - | grep -aqE '(hf_|ghp_)[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{30,}' && echo "命中: ${f%.part-*}"
done
```

标注文件和公开数据的文件清单：

```bash
cp dataset/AIOps_Challenge_2021/groundtruth.csv "$STAGE/groundtruth/aiops2021.csv"
cp dataset/AIOps_Challenge_2025/groundtruth.jsonl "$STAGE/groundtruth/aiops2025.jsonl"
(cd dataset/nezha && tar -czf "$STAGE/groundtruth/nezha_fault_lists.tar.gz" */*-fault_list.json)
for d in AIOps_Challenge_2021 AIOps_Challenge_2025 nezha; do
  [ -d "dataset/$d" ] && find -L "dataset/$d" -type f -printf '%P\t%s\n' | sort > "$STAGE/groundtruth/$d.files.tsv"
done
```

写 `$STAGE/MANIFEST.md`，内容：`git rev-parse HEAD`；每个打包名的实际路径、压缩后大小；`missing.txt` 里的缺项和原因；与第 3 节清单不一致的地方。

校验和与上传：

```bash
(cd "$STAGE" && find . -type f ! -name SHA256SUMS ! -path './.cache/*' -print0 | xargs -0 sha256sum > SHA256SUMS)
hf upload "$REPO_ID" "$STAGE" . --repo-type dataset
```

上传中断后重跑同一条命令即可续传。

核对远端文件和大小与暂存目录一致：

```bash
python - <<'PY'
import os, pathlib
from huggingface_hub import HfApi
stage = pathlib.Path(os.environ["STAGE"])
info = HfApi().repo_info(os.environ["REPO_ID"], repo_type="dataset", files_metadata=True)
remote = {f.rfilename: f.size for f in info.siblings}
local = {p.relative_to(stage).as_posix(): p.stat().st_size for p in stage.rglob("*")
         if p.is_file() and ".cache" not in p.relative_to(stage).parts}
bad = [k for k, v in local.items() if remote.get(k) != v]
print("private:", info.private, "files:", len(local), "mismatch:", bad)
PY
```

## 5. 完成后向使用者报告

- 库地址、`private: True`、文件数与总大小、`mismatch` 列表。
- `MANIFEST.md` 里的缺项。
- `bingqingzhang` 的邀请是否已发出（使用者确认）。

暂存目录保留到接收方确认下载无误。

## 6. 接收方

接受组织邀请后下载、校验、解包到数据盘根目录：

```bash
hf download <组织名>/self-discovery-data --repo-type dataset --local-dir <下载目录>
cd <下载目录> && sha256sum -c SHA256SUMS
cat <下载目录>/evidence_sampled.tar.gz.part-* | tar -xzf - -C <数据盘根目录>
```

其余打包名同样解包。包内路径以 `dataset/`、`results/`、`checkpoints/` 开头，`keep` 是绝对路径去掉开头 `/` 后的 `root/autodl-tmp/keep/`。

## 7. Hugging Face 传不上去时

按下面的顺序换方式。第 1 节的规则照样适用：目标只对接收方开放。AutoDL 学术加速不覆盖 Google Drive。

### 7.1 私有 GitHub 仓库

传 `evidence_sampled`、`aiops_align`、`results`、`adapters`，总量控制在 5 GB 以内，原始数据不走这里。使用者在网页上建私有仓库 `self-discovery-data`，在 Settings → Collaborators 邀请接收方的 GitHub 账号，并在本机完成 GitHub 登录。

单个文件上限 100 MB，打包时换暂存目录和分片大小：

```bash
export PART=90M STAGE=/root/autodl-tmp/gh_stage
mkdir -p "$STAGE/groundtruth"
```

回仓库根重跑第 4 节的 `pack` 定义、上述四项打包、标注文件、`MANIFEST.md`、token 扫描和 `SHA256SUMS`，然后逐个文件推送：

```bash
cd "$STAGE"
git init -q -b main
git remote add origin https://github.com/<账号>/self-discovery-data.git
find . -type f -not -path './.git/*' | sort | while read -r f; do
  git add "$f"
  git diff --cached --quiet || git commit -qm "add ${f#./}"
  git push -q -u origin main || break
done
```

接收方 `git clone` 后按第 6 节校验、解包。

### 7.2 接收方用 SSH 直接拉取

适合原始数据这类大文件。接收方生成一把专用密钥，把公钥发给使用者：

```bash
ssh-keygen -t ed25519 -f ~/.ssh/autodl_transfer
```

使用者确认后把公钥追加到实例的 `~/.ssh/authorized_keys`，提供 AutoDL 控制台里的 SSH 主机和端口。公钥等于该实例的 root 权限，传完删掉这一行。传输期间实例保持开机。

```bash
rsync -avP -e 'ssh -i ~/.ssh/autodl_transfer -p <端口>' root@<主机>:/root/autodl-tmp/hf_stage/ <下载目录>/
```

### 7.3 Google Drive

需要一台能访问 Google 的机器。把暂存目录下载到该机器，网页上传到一个文件夹，只分享给接收方指定的 Google 账号，权限选查看者，不开"知道链接的任何人"。免费账号容量 15 GB。

接收方在 HPC 上下载，`rclone config` 建一个名为 `gdrive` 的远端：

```bash
module load rclone
rclone config
rclone copy --drive-shared-with-me gdrive:<文件夹> <下载目录> -P
```
