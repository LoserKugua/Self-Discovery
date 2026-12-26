"""Copy the shareable part of the transfer/LOFO runs into handoff/ (the repo is public).

Kept: metrics, per-sample predictions (ids and labels only), split manifests,
strategy libraries, router files, training loss curves, filtered job logs, Slurm
scripts. Left on scratch: anything carrying telemetry evidence or model text.

Run from the repository root with python3 (3.6 compatible):
    python3 bq_workspace/export_results.py
"""
import glob
import io
import os
import re
import shutil

SCRATCH = "/scratch3/<user>/self_discovery"
OUT = "handoff/results/xfer_lofo"
LOG_OUT = "handoff/logs/xfer_lofo"

REDACT = [
    (re.compile(r"/scratch3/<user>"), "/scratch3/<user>"),
    (re.compile(r"/home/<user>"), "/home/<user>"),
    (re.compile(r"<user>"), "<user>"),
    (re.compile(r"OD-\d{6}"), "OD-XXXXXX"),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "<email>"),
]
# Lines of a job log that report progress, results or failures.
KEEP = re.compile(
    r"^\[(xfer|sft|check_xfer|b0|eval|router|lib|check|smoke)[^\]]*\]"
    r"|^\s+(ok|FAIL)\s"
    r"|global_step/max_steps"
    r"|^Batch \d+:"
    r"|Traceback|\b\w*(Error|Exception)\b:|\bERROR\b|CANCELLED|TIME LIMIT|Killed|out of memory"
)
# Telemetry evidence, prompt text or model text.
TELEMETRY = re.compile(
    r"\[[MLT]\d{2}\]|(^|\s)[MLT]\d{2}\s|service_name=|pod_name=|span_id=|node_name="
    r"|observed_services|\[Select\]|\[Verify\]|<reasoning>|\"content\""
)

RUN_FILES = (
    "metrics_*.json", "preds_*.jsonl", "split_manifest.json", "library*.json",
    "library*_rendered.txt", "router*.json", "sft_stats.json", "run_meta.json",
    "test_metrics.json",
)


def redact(text):
    for pattern, replacement in REDACT:
        text = pattern.sub(replacement, text)
    return text


def write(path, text):
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        os.makedirs(folder)
    with io.open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def copy_text(source, target):
    with io.open(source, encoding="utf-8", errors="replace") as handle:
        write(target, redact(handle.read()))


def export_runs():
    root = os.path.join(SCRATCH, "results", "lib")
    count = 0
    for folder, dirs, _ in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ("_smoke", "eval_data", "checks")]
        for pattern in RUN_FILES:
            for path in glob.glob(os.path.join(folder, pattern)):
                copy_text(path, os.path.join(OUT, os.path.relpath(path, root)))
                count += 1
    for path in glob.glob(os.path.join(root, "xfer_report*.json")):
        copy_text(path, os.path.join(OUT, os.path.basename(path)))
        count += 1
    return count


def export_training_curves():
    root = os.path.join(SCRATCH, "checkpoints")
    count = 0
    for folder, _, files in os.walk(root):
        if "logging.jsonl" not in files or "smoke" in folder:
            continue
        name = os.path.relpath(folder, root).replace(os.sep, "__")
        with io.open(os.path.join(folder, "logging.jsonl"), encoding="utf-8") as handle:
            lines = [line for line in handle if '"response"' not in line]
        write(os.path.join(OUT, "training_curves", name + ".jsonl"), redact("".join(lines)))
        count += 1
    return count


def export_logs():
    shutil.rmtree(LOG_OUT, ignore_errors=True)
    count = 0
    for code in ("code_xfer", "code"):
        folder = os.path.join(SCRATCH, code, "bq_workspace", "logs")
        for path in sorted(glob.glob(os.path.join(folder, "*"))):
            name = os.path.basename(path)
            if name.endswith(".tsv"):
                copy_text(path, os.path.join(LOG_OUT, name))
                count += 1
                continue
            if not name.endswith((".out", ".err", ".log")) or "smoke" in name:
                continue
            kept = []
            with io.open(path, encoding="utf-8", errors="replace") as handle:
                for raw in handle:
                    line = raw.rstrip("\n").split("\r")[-1]
                    if KEEP.search(line) and not TELEMETRY.search(line):
                        kept.append(redact(line[:600]))
            if kept:
                stem, suffix = os.path.splitext(name)
                # "*.log" is git-ignored below handoff/logs/<dir>/, so use ".txt".
                write(os.path.join(LOG_OUT, "%s.%s.txt" % (stem, suffix[1:])),
                      "\n".join(kept) + "\n")
                count += 1
    return count


def export_scripts():
    patterns = (
        "bq_workspace/xfer/*", "bq_workspace/nezha_*.slurm", "bq_workspace/sync_code.sh",
        "bq_workspace/watch_jobs.sh", "bq_workspace/env_virga.sh", "bq_workspace/lib_env.sh",
        "bq_workspace/download_public_data.sh", "bq_workspace/run_sampled_parallel.py",
        "bq_workspace/smoke_validator.py", "bq_workspace/export_results.py",
        "bq_workspace/drive_upload.sh", "bq_workspace/finalize.sh",
    )
    count = 0
    for pattern in patterns:
        for path in glob.glob(pattern):
            if os.path.isfile(path):
                target = os.path.join(OUT, "slurm", os.path.relpath(path, "bq_workspace"))
                copy_text(path, target)
                count += 1
    copy_text("bq_workspace/RESULTS_nezha.md", os.path.join(OUT, "RESULTS_nezha.md"))
    return count + 1


if __name__ == "__main__":
    print("run files: %d" % export_runs())
    print("training curves: %d" % export_training_curves())
    print("log files: %d" % export_logs())
    print("scripts and notes: %d" % export_scripts())
