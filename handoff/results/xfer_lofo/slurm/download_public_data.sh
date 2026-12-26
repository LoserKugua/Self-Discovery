#!/usr/bin/env bash
# Download the public raw datasets (nezha, aiops2021, aiops2025) on the Virga login node
# and arrange them in the layout the preprocessing code expects. Safe to rerun.
set -euo pipefail

ROOT="${ROOT:-/scratch3/$USER/dataset/self_discovery}"
DL="$ROOT/_downloads"
GL=https://www.aiops.cn/gitlab
UA=generic-research-client
mkdir -p "$DL"

fetch() {  # url dest
  [[ -f "$2" ]] && return 0
  curl -fsSL -A "$UA" --retry 5 --retry-delay 10 -C - -o "$2.part" "$1" ||
    { rm -f "$2.part"; curl -fsSL -A "$UA" --retry 5 --retry-delay 10 -o "$2.part" "$1"; }
  mv "$2.part" "$2"
}

nezha() {
  [[ -d "$ROOT/nezha" ]] && return 0
  rm -rf "$DL/nezha_repo"
  git clone -q --depth 1 https://github.com/IntelligentDDS/Nezha.git "$DL/nezha_repo"
  git -C "$DL/nezha_repo" rev-parse HEAD > "$DL/nezha_commit.txt"
  mv "$DL/nezha_repo/rca_data" "$ROOT/nezha"
  rm -rf "$DL/nezha_repo"
  echo "nezha done"
}

aiops2025() {
  local base="$GL/aiops-live-benchmark/aiopschallenge2025/-/raw/main" d="$DL/aiops2025" f
  local out="$ROOT/AIOps_Challenge_2025"
  mkdir -p "$d" "$out"
  for f in checksums.md5 groundtruth.jsonl input.json README.md; do fetch "$base/$f" "$d/$f"; done
  # checksums.md5 has no trailing newline, so keep the last record
  while read -r _ f || [[ -n "$f" ]]; do
    f="${f#\*}"; f="${f#./}"
    [[ "$f" =~ ^2025-06-[0-9]{2}\.tar\.gz$ ]] || { echo "unexpected name: $f" >&2; return 1; }
    fetch "$base/$f" "$d/$f"
  done < "$d/checksums.md5"
  (cd "$d" && md5sum -c checksums.md5)
  for f in "$d"/2025-06-*.tar.gz; do
    local day; day="$(basename "$f" .tar.gz)"
    [[ -f "$out/.$day.done" ]] && continue
    tar -xzf "$f" -C "$out" --no-same-owner
    touch "$out/.$day.done"
  done
  cp "$d/groundtruth.jsonl" "$out/groundtruth.jsonl"
  echo "aiops2025 done"
}

aiops2021() {
  local out="$ROOT/AIOps_Challenge_2021" zip="$DL/AIOps2021.zip"
  [[ -f "$out/groundtruth.csv" ]] && return 0
  fetch "$GL/aiops-nankai/data/trace/aiops2021/-/raw/main/AIOps2021.zip" "$zip"
  python3 -I - "$zip" "$out" <<'PY'
import pathlib, re, shutil, sys, zipfile

src, out = sys.argv[1], pathlib.Path(sys.argv[2])
day_re = re.compile(r"^AIOps2021/aiops2021-2/(\d{2})(\d{2})/(logs|metric|trace)/([\w.\-]+\.csv)$")
with zipfile.ZipFile(src) as zf:
    gt = None
    for info in zf.infolist():
        if info.is_dir():
            continue
        m = day_re.match(info.filename)
        if m:
            target = out / "data" / f"2021-{m[1]}-{m[2]}" / m[3] / m[4]
        elif info.filename == "AIOps2021/aiops21_groundtruth.csv":
            gt = info
            continue
        else:
            raise SystemExit(f"unexpected entry: {info.filename}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as r, open(target, "wb") as w:
            shutil.copyfileobj(r, w, 1 << 20)
    # written last: its presence marks a complete extraction
    with zf.open(gt) as r, open(out / "groundtruth.csv", "wb") as w:
        shutil.copyfileobj(r, w)
PY
  echo "aiops2021 done"
}

for job in "${@:-nezha aiops2021 aiops2025}"; do
  for j in $job; do "$j"; done
done
du -sh "$ROOT"/* 2>/dev/null
echo ALL_DONE
