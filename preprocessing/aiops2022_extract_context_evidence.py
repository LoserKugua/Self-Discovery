import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml
from tqdm import tqdm

from helper import aiops2022_sampling
from helper.aiops2022_evidence import process_date_dir
from helper.aiops2022_io import (
    GROUNDTRUTH_TIMEZONE,
    load_aiops_2022_groundtruth,
)
from helper.aiops2022_sampling import (
    AIOPS2022_ANOMALY_TYPES,
    select_sampled_context_records,
    write_sampled_context_records,
)

DATAGEN_CONFIG = yaml.safe_load(open("config/datagen_config.yaml", "rt")) or {}
DATASET_TAG = "aiops2022"
TRACE_SAMPLING_MODE = "full"
REUSE_CONSISTENCY_RESULTS = True  # False: overwrite and rerun validation.
REVALIDATE_CONSISTENCY_ANOMALY_TYPES: tuple[str, ...] = ()
SHOW_DIAGNOSTIC_DETAILS = False

# Input/output settings.
OUTPUT_BASE_DIR = Path(DATAGEN_CONFIG["data_output_dir"])
DATASET_ROOT = Path(DATAGEN_CONFIG.get("aiops2022_dataset_dir", "dataset/AIOps_Challenge_2022"))
GROUNDTRUTH_PATH = DATASET_ROOT / "groundtruth.csv"
ENCODING_METHOD = str(DATAGEN_CONFIG["encoding_method"])
VALIDATION_LLM_PATH = os.environ.get("VALIDATION_LLM_PATH") or str(DATAGEN_CONFIG["validation_llm_path"])
FULL_CONTEXT_EVIDENCE_DIR = OUTPUT_BASE_DIR / "data" / "context_evidence" / DATASET_TAG
SAMPLED_CONTEXT_EVIDENCE_ROOT = OUTPUT_BASE_DIR / "data" / "context_evidence" / f"{DATASET_TAG}_sampled"

# Full extraction settings.
CONTEXT_EVIDENCE_WORKERS = 5
CONTEXT_EVIDENCE_SHARD_HOURS = 2
CONTEXT_EVIDENCE_FLUSH_EVERY = 200
FILTER_METRIC_CONTEXT_CONTAMINATED_NEGATIVES = True
LOG_AGGREGATION_BUCKET_MS = int(DATAGEN_CONFIG.get("aiops2022_log_aggregation_bucket_ms", 60_000))

# Sampled extraction settings.
SAMPLE_TRAIN_SIZE = 2000
SAMPLE_TEST_SIZE = 1000
SAMPLE_TRAIN_POSITIVE_WEIGHT = 1
SAMPLE_TRAIN_NEGATIVE_WEIGHT = 1
SAMPLE_TEST_POSITIVE_WEIGHT = 1
SAMPLE_TEST_NEGATIVE_WEIGHT = 6
SAMPLE_TEST_VARIANT = f"pos{SAMPLE_TEST_POSITIVE_WEIGHT}_neg{SAMPLE_TEST_NEGATIVE_WEIGHT}"
SAMPLED_CONTEXT_EVIDENCE_DIR = SAMPLED_CONTEXT_EVIDENCE_ROOT / SAMPLE_TEST_VARIANT
SAMPLE_RANDOM_SEED = 42
FILTER_BY_CONSISTENCY = True
SAMPLE_CONSISTENCY_OVERSAMPLE_FACTOR = 6
# POD_FAILURE used to be over-sampled 16x here, which turned 10 real injections into
# 3648 candidate windows and made the class look 16x bigger than it is. The class is
# now dropped entirely (helper/aiops2022_io.py:DROPPED_ANOMALY_TYPES), so the override
# is empty. Keep the mechanism for types that genuinely need over-sampling.
SAMPLE_CONSISTENCY_OVERSAMPLE_FACTORS = {}
SAMPLE_FAULT_PHASE_BOUNDARIES_MS = (0, 15_000, 30_000, 60_000, 120_000, 180_000, 240_000, 300_000)
SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TRAIN_SIZE}_train.jsonl"
SAMPLED_TEST_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TEST_SIZE}_test.jsonl"
CONSISTENCY_FILTER_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / f"{DATASET_TAG}_trace_evidence_consistency_candidates.jsonl"


def configure_runtime(
    mode: str,
    test_positive: int,
    test_negative: int,
    revalidate_anomaly_types: Sequence[str] = (),
) -> None:
    global TRACE_SAMPLING_MODE
    global SAMPLE_TEST_POSITIVE_WEIGHT, SAMPLE_TEST_NEGATIVE_WEIGHT
    global SAMPLE_TEST_VARIANT
    global SAMPLED_CONTEXT_EVIDENCE_DIR
    global SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH
    global SAMPLED_TEST_CONTEXT_EVIDENCE_PATH
    global CONSISTENCY_FILTER_PATH
    global REVALIDATE_CONSISTENCY_ANOMALY_TYPES

    TRACE_SAMPLING_MODE = mode
    SAMPLE_TEST_POSITIVE_WEIGHT = test_positive
    SAMPLE_TEST_NEGATIVE_WEIGHT = test_negative
    SAMPLE_TEST_VARIANT = f"pos{test_positive}_neg{test_negative}"
    SAMPLED_CONTEXT_EVIDENCE_DIR = (
        SAMPLED_CONTEXT_EVIDENCE_ROOT / SAMPLE_TEST_VARIANT
    )
    SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
        f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TRAIN_SIZE}_train.jsonl"
    )
    SAMPLED_TEST_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
        f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TEST_SIZE}_test.jsonl"
    )
    CONSISTENCY_FILTER_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
        f"{DATASET_TAG}_trace_evidence_consistency_candidates.jsonl"
    )
    REVALIDATE_CONSISTENCY_ANOMALY_TYPES = tuple(revalidate_anomaly_types)


class TerminalStyle:
    """Small ANSI styling helper with automatic plain-text fallback."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"


def terminal_supports_color(stream=sys.stdout) -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    return bool(os.environ.get("FORCE_COLOR")) or (
        hasattr(stream, "isatty") and stream.isatty()
    )


def styled(text: Any, *styles: str, stream=sys.stdout) -> str:
    text = str(text)
    if not terminal_supports_color(stream):
        return text
    return f"{''.join(styles)}{text}{TerminalStyle.RESET}"


def print_section(title: str) -> None:
    print()
    print(styled(f"=== {title} ===", TerminalStyle.BOLD, TerminalStyle.BLUE), flush=True)


def print_field(label: str, value: Any, *, color: str = "") -> None:
    label_text = styled(f"{label:<22}", TerminalStyle.CYAN)
    value_text = styled(value, color) if color else str(value)
    print(f"  {label_text} {value_text}", flush=True)


def print_success(message: str) -> None:
    print(styled(f"  OK  {message}", TerminalStyle.BOLD, TerminalStyle.GREEN), flush=True)


def configure_warning_output() -> None:
    """Make warnings visually distinct while retaining their source location."""

    def format_warning(message, category, filename, lineno, line=None):
        prefix = styled(
            "WARNING",
            TerminalStyle.BOLD,
            TerminalStyle.YELLOW,
            stream=sys.stderr,
        )
        return f"\n{prefix} {message}\n        source: {filename}:{lineno}\n"

    warnings.formatwarning = format_warning


def format_counts(counts: Mapping[str, Any], order: Sequence[str]) -> str:
    return ", ".join(f"{name}={counts.get(name, 0)}" for name in order)


def load_cached_consistency_results(candidate_refs, consistency_filter_path, _validation_llm_path):
    """Use an existing complete cache without launching the validation model."""
    results = {}
    with Path(consistency_filter_path).open("rt", encoding="utf-8") as file_handle:
        for line_no, line in enumerate(file_handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            try:
                results[(item["source_path"], int(item["line_no"]))] = item
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid consistency cache record at line {line_no}.") from exc
    candidate_keys = {aiops2022_sampling.record_ref_key(ref) for ref in candidate_refs}
    missing_count = len(candidate_keys - set(results))
    if missing_count:
        raise ValueError(f"Consistency results are incomplete: missing {missing_count} candidates.")
    accepted_keys = {
        key for key, item in results.items()
        if item.get("llm_response_valid") is True
        and item.get("evidence_consistent_with_label") is True
    } & candidate_keys
    return accepted_keys, {
        "consistency_output_path": str(consistency_filter_path),
        "consistency_cached_count": len(results),
        "consistency_candidate_count": len(candidate_refs),
        "consistency_newly_validated_count": 0,
        "consistent_candidate_count": len(accepted_keys),
    }


def print_sampled_report(stats: Mapping[str, Any]) -> None:
    print_section("[2/4] KEY SAMPLING RESULT")
    print_field("Input shards", stats["full_context_file_count"])
    print_field("Total selected", "{} records".format(stats["target_total"]), color=TerminalStyle.GREEN)
    print_field("Positive records", "{} selected / {} available (target {})".format(stats["positive_selected"], stats["positive_available"], stats["positive_target"]))
    print_field("Negative records", "{} selected / {} available (target {})".format(stats["negative_selected"], stats["negative_available"], stats["negative_target"]))
    if stats.get("consistency_candidate_count"):
        print_field("Consistency validation", "{}/{} consistent; newly validated={}".format(stats["consistent_candidate_count"], stats["consistency_candidate_count"], stats["consistency_newly_validated_count"]))
    print_section("[3/4] TRAIN / TEST SPLITS")
    for split_name, targets in stats["final_split_targets"].items():
        selected = stats["selected_by_split_stratum"][split_name]
        print(styled(f"  {split_name.upper()}", TerminalStyle.BOLD, TerminalStyle.CYAN))
        print_field("  Target", format_counts(targets, list(targets)))
        print_field("  Selected", format_counts(selected, list(targets)))
    if not SHOW_DIAGNOSTIC_DETAILS:
        print_field("Diagnostics", "hidden (set SHOW_DIAGNOSTIC_DETAILS=True)")
        return
    for split_name in ("train", "test"):
        for anomaly_type in AIOPS2022_ANOMALY_TYPES:
            item = stats["case_distribution_by_split_type"][split_name][anomaly_type]
            print_field(f"{split_name}/{anomaly_type}", "cases={}, effective={:.2f}, max_share={:.3f}, dates={}".format(item["case_count"], item["effective_case_count"], item["max_case_share"], item["date_counts"]))


def run_full_pipeline() -> int:
    """Extract all traces and write full context-evidence shards."""
    groundtruth_by_date = load_aiops_2022_groundtruth(GROUNDTRUTH_PATH)
    data_dir = DATASET_ROOT / "data"
    date_dirs = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    worker_count = min(CONTEXT_EVIDENCE_WORKERS, len(date_dirs)) or 1

    print_section("[1/2] FULL EXTRACTION")
    print_field("Output directory", FULL_CONTEXT_EVIDENCE_DIR)
    print_field("Date partitions", len(date_dirs))
    print_field("Workers", worker_count)

    total_count = 0
    if worker_count == 1:
        for date_dir in tqdm(date_dirs, desc="Extracting aiops2022 trace evidence"):
            date_name, count = process_date_dir(
                date_dir,
                groundtruth_by_date.get(date_dir.name, []),
                FULL_CONTEXT_EVIDENCE_DIR,
                DATASET_TAG,
                CONTEXT_EVIDENCE_SHARD_HOURS,
                CONTEXT_EVIDENCE_FLUSH_EVERY,
                ENCODING_METHOD,
                FILTER_METRIC_CONTEXT_CONTAMINATED_NEGATIVES,
                LOG_AGGREGATION_BUCKET_MS,
            )
            total_count += count
            print_field(date_name, f"{count} records")
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    process_date_dir,
                    date_dir,
                    groundtruth_by_date.get(date_dir.name, []),
                    FULL_CONTEXT_EVIDENCE_DIR,
                    DATASET_TAG,
                    CONTEXT_EVIDENCE_SHARD_HOURS,
                    CONTEXT_EVIDENCE_FLUSH_EVERY,
                    ENCODING_METHOD,
                    FILTER_METRIC_CONTEXT_CONTAMINATED_NEGATIVES,
                    LOG_AGGREGATION_BUCKET_MS,
                )
                for date_dir in date_dirs
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Extracting aiops2022 trace evidence",
            ):
                date_name, count = future.result()
                total_count += count
                print_field(date_name, f"{count} records")

    print_section("[2/2] OUTPUT")
    print_success(f"Wrote {total_count} new records")
    print_field("Evidence directory", FULL_CONTEXT_EVIDENCE_DIR)
    return total_count


def run_sampled_pipeline() -> int:
    """Validate, sample, and write train/test context evidence."""
    print_section("[1/4] SELECT & VALIDATE")
    print_field("Source", FULL_CONTEXT_EVIDENCE_DIR)
    print_field("Train target", f"{SAMPLE_TRAIN_SIZE} records / positive:negative={SAMPLE_TRAIN_POSITIVE_WEIGHT}:{SAMPLE_TRAIN_NEGATIVE_WEIGHT}; positive split evenly across {len(AIOPS2022_ANOMALY_TYPES)} anomaly types")
    print_field("Test target", f"{SAMPLE_TEST_SIZE} records / positive:negative={SAMPLE_TEST_POSITIVE_WEIGHT}:{SAMPLE_TEST_NEGATIVE_WEIGHT}")
    if REVALIDATE_CONSISTENCY_ANOMALY_TYPES:
        consistency_mode = "selectively revalidate " + ", ".join(
            REVALIDATE_CONSISTENCY_ANOMALY_TYPES
        )
    else:
        consistency_mode = (
            "reuse complete cache"
            if REUSE_CONSISTENCY_RESULTS
            else "overwrite and validate"
        )
    print_field("Consistency mode", consistency_mode)
    if FILTER_BY_CONSISTENCY:
        if REVALIDATE_CONSISTENCY_ANOMALY_TYPES:
            if not Path(CONSISTENCY_FILTER_PATH).exists():
                raise FileNotFoundError(
                    "Selective consistency revalidation requires an existing cache: "
                    f"{CONSISTENCY_FILTER_PATH}"
                )
        elif REUSE_CONSISTENCY_RESULTS:
            aiops2022_sampling.validate_candidate_consistency_refs = load_cached_consistency_results
        else:
            Path(CONSISTENCY_FILTER_PATH).unlink(missing_ok=True)
    records, stats = select_sampled_context_records(
        full_context_dir=FULL_CONTEXT_EVIDENCE_DIR,
        train_size=SAMPLE_TRAIN_SIZE,
        test_size=SAMPLE_TEST_SIZE,
        test_positive_weight=SAMPLE_TEST_POSITIVE_WEIGHT,
        test_negative_weight=SAMPLE_TEST_NEGATIVE_WEIGHT,
        seed=SAMPLE_RANDOM_SEED,
        filter_by_consistency=FILTER_BY_CONSISTENCY,
        consistency_oversample_factor=SAMPLE_CONSISTENCY_OVERSAMPLE_FACTOR,
        consistency_oversample_factors=SAMPLE_CONSISTENCY_OVERSAMPLE_FACTORS,
        consistency_revalidate_anomaly_types=REVALIDATE_CONSISTENCY_ANOMALY_TYPES,
        consistency_promote_case_types=(),
        consistency_filter_path=CONSISTENCY_FILTER_PATH,
        validation_llm_path=VALIDATION_LLM_PATH,
        display_timezone=GROUNDTRUTH_TIMEZONE,
        fault_phase_boundaries_ms=SAMPLE_FAULT_PHASE_BOUNDARIES_MS,
        train_positive_weight=SAMPLE_TRAIN_POSITIVE_WEIGHT,
        train_negative_weight=SAMPLE_TRAIN_NEGATIVE_WEIGHT,
    )
    print_sampled_report(stats)
    write_sampled_context_records(
        records, SAMPLED_CONTEXT_EVIDENCE_DIR,
        SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH, SAMPLED_TEST_CONTEXT_EVIDENCE_PATH,
        print_stats=False,
    )
    counts = {name: sum(record.get("split") == name for record in records) for name in ("train", "test")}
    print_section("[4/4] OUTPUT")
    print_success("Wrote train={}, test={} records".format(counts["train"], counts["test"]))
    print_field("Train evidence", SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH)
    print_field("Test evidence", SAMPLED_TEST_CONTEXT_EVIDENCE_PATH)
    if stats.get("consistency_candidate_count"):
        print_field("Consistency cache", stats["consistency_output_path"])
    return sum(counts.values())


def run_pipeline() -> None:
    """Run the configured AIOps2022 extraction pipeline."""
    configure_warning_output()
    start_time = time.perf_counter()
    print_section("AIOPS2022 CONTEXT EVIDENCE")
    print_field("Mode", TRACE_SAMPLING_MODE)
    print_field("Color output", "enabled" if terminal_supports_color() else "disabled")

    if TRACE_SAMPLING_MODE == "full":
        run_full_pipeline()
    elif TRACE_SAMPLING_MODE == "sampled":
        run_sampled_pipeline()
    else:
        raise ValueError("TRACE_SAMPLING_MODE must be 'full' or 'sampled'.")

    print_section("DONE")
    print_success(f"Total time: {time.perf_counter() - start_time:.2f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract or sample aiops2022 context evidence."
    )
    parser.add_argument(
        "--mode",
        choices=("full", "sampled"),
        default="full",
    )
    parser.add_argument("--test-positive", type=int, default=1)
    parser.add_argument("--test-negative", type=int, default=6)
    parser.add_argument(
        "--revalidate-anomaly-type",
        action="append",
        choices=AIOPS2022_ANOMALY_TYPES,
        default=[],
        help=(
            "Reuse the existing consistency cache while revalidating only the "
            "specified anomaly type. Repeat this option to select multiple types."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(
        args.mode,
        args.test_positive,
        args.test_negative,
        args.revalidate_anomaly_type,
    )
    run_pipeline()


if __name__ == "__main__":
    main()
