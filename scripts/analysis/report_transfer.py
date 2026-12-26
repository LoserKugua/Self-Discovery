#!/usr/bin/env python3
"""Rewrite the generated part of docs/analysis/cross_domain_and_lofo.md.

Reads results/lib/xfer_report.json (from ``xfer_plan.py report``), the per-run
metrics and sft_stats files and, when Slurm is reachable, sacct. Only the text
between the two markers is replaced. Standard library only, python 3.6.

    python3 scripts/analysis/report_transfer.py
"""
import collections
import datetime
import io
import json
import os
import re
import subprocess
import sys

REPORT = "docs/analysis/cross_domain_and_lofo.md"
RESULTS = "results/lib"
BEGIN = "<!-- generated:begin -->"
END = "<!-- generated:end -->"

TARGETS = {"aiops2021": "21", "aiops2022": "22", "aiops2025": "25", "nezha": "nezha"}
SOURCE_DIRS = collections.OrderedDict([
    ("src25", "xfer_src_aiops2025"), ("srcnz", "xfer_src_nezha"),
    ("src22", "xfer_src_aiops2022"), ("lofoa", "lofo_a_25_port_code"),
    ("lofob", "lofo_b_25_jvm_disk"), ("lofoc", "lofo_c_21_jvm"),
])
SOURCE_NAMES = {
    "src25": "aiops2025", "srcnz": "nezha", "src22": "aiops2022",
    "lofoa": "LOFO-A", "lofob": "LOFO-B", "lofoc": "LOFO-C",
}
# In-domain D_test of the existing pipeline (README, authors' runs), in pp.
IN_DOMAIN = {
    "aiops2021": (90.78, 70.63), "aiops2022": (76.42, 73.91),
    "aiops2025": (89.18, 76.00), "nezha": (88.64, 81.82),
}
SYSTEM_ORDER = ["b0", "b1", "b2", "b3", "ours_ep1", "ours_ep2",
                "nocard_ep1", "withcard_ep1", "nocard_ep2", "withcard_ep2"]
SYSTEM_NAMES = {
    "b0": "B0 路由器", "b1": "B1 基座单路径", "b2": "B2 基座+策略库", "b3": "B3 微调单路径",
    "ours_ep1": "Ours 1ep", "ours_ep2": "Ours 2ep",
    "nocard_ep1": "Ours 1ep 不插卡", "withcard_ep1": "Ours 1ep 插卡",
    "nocard_ep2": "Ours 2ep 不插卡", "withcard_ep2": "Ours 2ep 插卡",
}


def load_json(path):
    if not os.path.exists(path):
        return None
    with io.open(path, encoding="utf-8") as handle:
        return json.load(handle)


def metrics_path(source, target, system):
    lofo = source.startswith("lofo")
    if system in ("b1", "b2"):
        root = ("lofo_base_%s" % target) if lofo else ("xfer_base_to_%s" % TARGETS[target])
    elif lofo:
        root = SOURCE_DIRS[source]
    else:
        short = {"src25": "25", "srcnz": "nezha", "src22": "22"}[source]
        root = "xfer_%s_to_%s" % (short, TARGETS[target])
    return os.path.join(RESULTS, root, system, "metrics_test_self.json")


def pp(value):
    return "-" if value is None else "%.1f" % (100.0 * value)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def expected_systems(source):
    if source.startswith("lofo"):
        return ["b0", "b1", "b2", "b3", "nocard_ep1", "withcard_ep1", "nocard_ep2",
                "withcard_ep2"]
    return ["b0", "b1", "b2", "b3", "ours_ep1", "ours_ep2"]


def main():
    rows = load_json(os.path.join(RESULTS, "xfer_report.json"))
    if not rows:
        print("[report] no results/lib/xfer_report.json; run xfer_plan.py report first")
        return 1
    by_pair = collections.OrderedDict()
    for row in rows:
        by_pair.setdefault((row["source"], row["target"]), {})[row["system"]] = row
    pairs = list(by_pair)
    cross = [p for p in pairs if not p[0].startswith("lofo")]
    lofo = [p for p in pairs if p[0].startswith("lofo")]
    missing = [
        "%s->%s %s" % (s, t, name)
        for s, t in pairs for name in expected_systems(s) if name not in by_pair[(s, t)]
    ]

    out = ["## 结果", ""]
    out.append("生成时间 %s（服务器时钟）。单位 pp，`D_test` 原始分布。" %
               datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    if missing:
        out.append("")
        out.append("注意：以下 %d 组没有结果，表中缺行：%s。" % (len(missing), "，".join(missing)))

    out += ["", "### 各方案均值", ""]
    keys = ("ad_f1", "ati_acc", "unseen_ad_recall", "unseen_ati_acc")
    head = ["方案", "组合数", "AD F1", "类型准确率", "未见类检出", "未见类型正确"]
    for title, group, names in (
        ("跨系统（9 组）", cross, ["b0", "b1", "b2", "b3", "ours_ep1", "ours_ep2"]),
        ("同域未见故障 LOFO（3 组）", lofo, expected_systems("lofoa")),
    ):
        body = []
        for name in names:
            found = [by_pair[p][name] for p in group if name in by_pair[p]]
            cells = []
            for key in keys:
                values = [r[key] for r in found if r[key] is not None]
                cells.append(pp(sum(values) / len(values)) if values else "-")
            body.append([SYSTEM_NAMES[name], "%d/%d" % (len(found), len(group))] + cells)
        out += [title, "", table(head, body)]
    out.append("“组合数”不满的行不能和其它行直接比均值。")

    columns = [("ad_f1", "AD F1"), ("ad_acc", "AD 准确率"), ("ati_acc", "类型准确率"),
               ("ati_macro_f1", "类型 macro-F1"), ("seen_ati_acc", "已见类型正确"),
               ("unseen_ad_recall", "未见类检出"), ("unseen_ati_acc", "未见类型正确"),
               ("unseen_to_seen_confusion_rate", "未见→已见"),
               ("unseen_to_normal_fn_rate", "未见→正常")]
    for title, group in (("跨系统逐组结果", cross), ("LOFO 逐组结果", lofo)):
        out += ["", "### %s" % title]
        for source, target in group:
            body = []
            for name in SYSTEM_ORDER:
                row = by_pair[(source, target)].get(name)
                if row is None:
                    continue
                extra = load_json(metrics_path(source, target, name)) or {}
                body.append([SYSTEM_NAMES[name]] + [pp(row[k]) for k, _ in columns]
                            + [row["illegal"], extra.get("unparseable", "-")])
            out += ["", "#### %s → %s" % (SOURCE_NAMES[source], target), "",
                    table(["方案"] + [c for _, c in columns] + ["非法类型", "无法解析"], body)]

    out += ["", "### 与域内结果的差距", "",
            "域内数字是现有流水线在同一数据集上训练和评测的 `D_test`（README，作者实测），"
            "带路由、P1 卡和 guard，口径不同，只用来看量级。", ""]
    body = []
    for source, target in pairs:
        final = by_pair[(source, target)].get(
            "withcard_ep2" if source.startswith("lofo") else "ours_ep2")
        ad, ati = IN_DOMAIN[target]
        body.append([
            "%s → %s" % (SOURCE_NAMES[source], target), "%.1f" % ad,
            pp(final["ad_f1"]) if final else "-", "%.1f" % ati,
            pp(final["ati_acc"]) if final else "-",
        ])
    out.append(table(["组合", "域内 AD F1", "Ours 2ep AD F1", "域内类型准确率",
                      "Ours 2ep 类型准确率"], body))

    out += ["", "### 策略选择分布", "", "每组取次数最多的 4 个 `[Select]`。", ""]
    body = []
    for source, target in pairs:
        for name in ("b2", "ours_ep2", "withcard_ep2", "nocard_ep2"):
            data = load_json(metrics_path(source, target, name))
            if name not in by_pair[(source, target)] or not data:
                continue
            chosen = list((data.get("select_distribution") or {}).items())
            chosen.sort(key=lambda item: -item[1])
            body.append(["%s → %s" % (SOURCE_NAMES[source], target), SYSTEM_NAMES[name],
                         "，".join("%s %s" % item for item in chosen[:4]) or "-"])
    out.append(table(["组合", "方案", "选择次数"], body))

    out += ["", "### 训练数据", ""]
    body = []
    for source, folder in SOURCE_DIRS.items():
        for variant, sub in (("ours", ""), ("b3", "single")):
            stats = load_json(os.path.join(RESULTS, folder, sub, "sft_stats.json"))
            if not stats:
                continue
            counts = collections.Counter()
            with io.open(os.path.join(RESULTS, folder, sub, "sft_decisions.jsonl"),
                         encoding="utf-8") as handle:
                for line in handle:
                    counts[json.loads(line)["source"]] += 1
            kept = sum(v for k, v in counts.items() if k != "rejected")
            body.append([
                SOURCE_NAMES[source], "策略库" if variant == "ours" else "单路径", kept,
                counts["blind_success"], counts["gt_rationalization"], counts["rejected"],
            ])
    out.append(table(["源", "变体", "训练条数", "盲解正确", "按标签补写", "丢弃"], body))
    out += ["", gpu_section()]

    with io.open(REPORT, encoding="utf-8") as handle:
        text = handle.read()
    if BEGIN not in text or END not in text:
        print("[report] markers not found in " + REPORT)
        return 1
    block = BEGIN + "\n\n" + "\n".join(out).rstrip() + "\n\n" + END
    text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: block, text,
                  flags=re.S)
    with io.open(REPORT, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("[report] wrote %s: %d result rows, %d missing" % (REPORT, len(rows), len(missing)))
    return 0


def gpu_section():
    """GPU usage from sacct; an empty note where Slurm is not available."""
    try:
        raw = subprocess.check_output(
            ["sacct", "-X", "-n", "-P", "-S", "2026-12-22", "-u", os.environ.get("USER", ""),
             "-o", "JobName,ElapsedRaw,AllocTRES,State,Start,WorkDir"],
            universal_newlines=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    stages = collections.OrderedDict()
    events, jobs = [], 0
    for line in raw.splitlines():
        name, seconds, tres, state, start, workdir = line.split("|")[:6]
        found = re.search(r"gres/gpu=(\d+)", tres)
        if not found or start in ("None", "Unknown") or "self_discovery" not in workdir.lower() \
                and "Self-Discovery" not in workdir:
            continue
        gpus, seconds = int(found.group(1)), int(seconds)
        stage = "nezha 全流程"
        for key, label in (("sd-s4", "生成训练数据"), ("sd-train", "训练"), ("sd-eval", "评测"),
                           ("smoke", "冒烟测试")):
            if key in name:
                stage = label
        stages.setdefault(stage, 0.0)
        stages[stage] += seconds * gpus / 3600.0
        begin = datetime.datetime.strptime(start, "%Y-%m-%dT%H:%M:%S")
        events += [(begin, gpus), (begin + datetime.timedelta(seconds=seconds), -gpus)]
        jobs += 1
    current = peak = 0
    for _, delta in sorted(events):
        current += delta
        peak = max(peak, current)
    body = [[name, "%.1f" % hours] for name, hours in stages.items()]
    body.append(["合计", "%.1f" % sum(stages.values())])
    return ("### GPU 用量\n\nH100，%d 个 GPU 作业，同时占用峰值 %d 张。包含取消、失败和超时后重跑的作业。\n\n"
            % (jobs, peak)) + table(["阶段", "GPU 时"], body)


if __name__ == "__main__":
    sys.exit(main())
