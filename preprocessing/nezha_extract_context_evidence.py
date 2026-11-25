import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import yaml
from tqdm import tqdm

from helper import nezha_sampling
from helper.nezha_evidence import process_date_dir
from helper.nezha_io import (
    build_nezha_node_aliases,
    load_nezha_groundtruth,
    parse_timezone_offset,
)
from helper.nezha_sampling import (
    NEZHA_ANOMALY_TYPES,
    select_sampled_context_records,
    write_sampled_context_records,
)


DATAGEN_CONFIG = yaml.safe_load(open("config/datagen_config.yaml", "rt"))
DATASET_TAG = "nezha"
TRACE_SAMPLING_MODE = "sampled"

# Input/output settings.
OUTPUT_BASE_DIR = Path(DATAGEN_CONFIG["data_output_dir"])
DATASET_ROOT = Path(DATAGEN_CONFIG.get("nezha_dataset_dir", "dataset/nezha"))
DISPLAY_TIMEZONE_OFFSET = DATAGEN_CONFIG.get("nezha_timezone_offset", "+00:00")
DISPLAY_TIMEZONE = parse_timezone_offset(DISPLAY_TIMEZONE_OFFSET)
ENCODING_METHOD = DATAGEN_CONFIG["encoding_method"]
VALIDATION_LLM_PATH = os.environ.get("VALIDATION_LLM_PATH") or DATAGEN_CONFIG["validation_llm_path"]
FULL_CONTEXT_EVIDENCE_DIR = OUTPUT_BASE_DIR / "data" / "context_evidence" / DATASET_TAG
SAMPLED_CONTEXT_EVIDENCE_ROOT = OUTPUT_BASE_DIR / "data" / "context_evidence" / f"{DATASET_TAG}_sampled"

# Full extraction settings.
NEZHA_FAULT_DURATION_MINUTES = 3
SPAN_METRIC_LOOKBACK_MINUTES = 3
SPAN_METRIC_LOOKAHEAD_MINUTES = 1
CONTEXT_EVIDENCE_SHARD_HOURS = 2
CONTEXT_EVIDENCE_WORKERS = 4
CONTEXT_EVIDENCE_FLUSH_EVERY = 200

# Sampled extraction settings.
SAMPLE_TRAIN_SIZE = 2000
SAMPLE_TEST_SIZE = 1000
SAMPLE_TRAIN_POSITIVE_WEIGHT = 1
SAMPLE_TRAIN_NEGATIVE_WEIGHT = 1
SAMPLE_TEST_POSITIVE_WEIGHT = 1
SAMPLE_TEST_NEGATIVE_WEIGHT = 6
SAMPLE_TEST_VARIANT = (
    f"pos{SAMPLE_TEST_POSITIVE_WEIGHT}"
    f"_neg{SAMPLE_TEST_NEGATIVE_WEIGHT}"
)
SAMPLED_CONTEXT_EVIDENCE_DIR = SAMPLED_CONTEXT_EVIDENCE_ROOT / SAMPLE_TEST_VARIANT
SAMPLE_RANDOM_SEED = 42
FILTER_BY_CONSISTENCY = True
REUSE_CONSISTENCY_RESULTS = False  # False: overwrite and rerun validation.
SAMPLE_CONSISTENCY_OVERSAMPLE_FACTOR = 5
SHOW_DIAGNOSTIC_DETAILS = False
SAMPLE_FAULT_PHASE_BOUNDARIES_MS = (0, 15_000, 30_000, 60_000, 120_000, 180_000)
SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
    f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TRAIN_SIZE}"
    f"_train.jsonl"
)
SAMPLED_TEST_CONTEXT_EVIDENCE_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
    f"{DATASET_TAG}_trace_evidence_sample_{SAMPLE_TEST_SIZE}"
    f"_test.jsonl"
)
CONSISTENCY_FILTER_PATH = SAMPLED_CONTEXT_EVIDENCE_DIR / (
    f"{DATASET_TAG}_trace_evidence_consistency_candidates.jsonl"
)


def configure_runtime(
    mode: str,
    test_positive: int,
    test_negative: int,
) -> None:
    global TRACE_SAMPLING_MODE
    global SAMPLE_TEST_POSITIVE_WEIGHT, SAMPLE_TEST_NEGATIVE_WEIGHT
    global SAMPLE_TEST_VARIANT
    global SAMPLED_CONTEXT_EVIDENCE_DIR
    global SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH
    global SAMPLED_TEST_CONTEXT_EVIDENCE_PATH
    global CONSISTENCY_FILTER_PATH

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


def load_cached_consistency_results(
    candidate_refs, consistency_filter_path, _validation_llm_path
):
    """Load a complete consistency cache instead of invoking the validator."""
    with Path(consistency_filter_path).open("rt", encoding="utf-8") as file_handle:
        results = {}
        for line in file_handle:
            if not line.strip():
                continue
            item = json.loads(line)
            results[(item["source_path"], int(item["line_no"]))] = item

    candidate_keys = {
        nezha_sampling.record_ref_key(record_ref) for record_ref in candidate_refs
    }
    missing_count = len(candidate_keys - set(results))
    if missing_count:
        raise ValueError(
            f"Consistency results are incomplete: missing {missing_count} candidates."
        )

    accepted = {
        key
        for key, item in results.items()
        if item.get("llm_response_valid") is True
        and item.get("evidence_consistent_with_label") is True
    }
    accepted_candidate_keys = accepted & candidate_keys
    return accepted_candidate_keys, {
        "consistency_output_path": str(consistency_filter_path),
        "consistency_candidate_count": len(candidate_refs),
        "consistency_newly_validated_count": 0,
        "consistent_candidate_count": len(accepted_candidate_keys),
    }


def format_counts(counts: Mapping[str, Any], order: Sequence[str]) -> str:
    return ", ".join(f"{name}={counts.get(name, 0)}" for name in order)


def print_sampled_report(stats: Mapping[str, Any]) -> None:
    print_section("[2/4] KEY SAMPLING RESULT")
    print_field("Input shards", stats["full_context_file_count"])
    print_field(
        "Total selected",
        f"{stats['target_total']} records",
        color=TerminalStyle.GREEN,
    )
    print_field(
        "Positive records",
        f"{stats['positive_selected']} selected / {stats['positive_available']} available "
        f"(target {stats['positive_target']})",
    )
    print_field(
        "Negative records",
        f"{stats['negative_selected']} selected / {stats['negative_available']} available "
        f"(target {stats['negative_target']})",
    )
    print_field(
        "Consistency filtered",
        f"positive={stats['consistency_filtered_positive_count']}, "
        f"negative={stats['consistency_filtered_negative_count']}",
    )
    if stats.get("consistency_candidate_count"):
        print_field(
            "Consistency validation",
            f"{stats['consistent_candidate_count']}/{stats['consistency_candidate_count']} "
            f"consistent; newly validated={stats['consistency_newly_validated_count']}",
        )

    print_section("[3/4] TRAIN / TEST SPLITS")
    for split_name, split_targets in stats.get("final_split_targets", {}).items():
        selected_counts = stats.get("selected_by_split_stratum", {}).get(split_name, {})
        selected_dates = stats.get("selected_dates_by_split_stratum", {}).get(
            split_name, {}
        )
        order = list(split_targets)
        print(
            styled(
                f"  {split_name.upper()}",
                TerminalStyle.BOLD,
                TerminalStyle.CYAN,
            ),
            flush=True,
        )
        print_field("  Target", format_counts(split_targets, order))
        print_field("  Selected", format_counts(selected_counts, order))

        overall_dates: Dict[str, int] = {}
        for date_counts in selected_dates.values():
            for date_name, count in date_counts.items():
                overall_dates[date_name] = overall_dates.get(date_name, 0) + count
        print_field("  All dates", format_counts(overall_dates, sorted(overall_dates)))
        print(
            styled("  Dates by class", TerminalStyle.BOLD, TerminalStyle.CYAN),
            flush=True,
        )
        for stratum in order:
            date_counts = selected_dates.get(stratum, {})
            print_field(
                f"    {stratum}",
                format_counts(date_counts, sorted(date_counts)),
            )

    if not SHOW_DIAGNOSTIC_DETAILS:
        print_field(
            "Diagnostics",
            "hidden (set SHOW_DIAGNOSTIC_DETAILS=True to show coverage details)",
        )
        return

    print_section("[DETAILS] COVERAGE DIAGNOSTICS")
    print(
        styled("  Topology groups by date", TerminalStyle.BOLD, TerminalStyle.CYAN),
        flush=True,
    )
    for item in stats["date_topology_stats"]:
        print(
            f"    {item['date']}: topologies={item['topology_count']} "
            f"(positive={item['positive_topology_count']}, "
            f"negative={item['negative_topology_count']}), "
            f"traces={item['positive_trace_count']} positive/"
            f"{item['negative_trace_count']} negative"
        )

    print(
        styled(
            "  Positive injection-case distribution",
            TerminalStyle.BOLD,
            TerminalStyle.CYAN,
        ),
        flush=True,
    )
    for split_name in ("train", "test"):
        for anomaly_type in NEZHA_ANOMALY_TYPES:
            item = (
                stats.get("case_distribution_by_split_type", {})
                .get(split_name, {})
                .get(anomaly_type, {})
            )
            print(
                f"    {split_name}/{anomaly_type}: "
                f"cases={int(item.get('case_count', 0))}, "
                f"effective={item.get('effective_case_count', 0.0):.2f}, "
                f"max_share={item.get('max_case_share', 0.0):.3f}, "
                f"dates={item.get('date_counts', {})}"
            )


def run_full_pipeline() -> int:
    """Extract all traces and write full context-evidence shards."""
    fault_duration_ms = NEZHA_FAULT_DURATION_MINUTES * 60 * 1000
    groundtruth_by_date = load_nezha_groundtruth(DATASET_ROOT, fault_duration_ms)
    date_dirs = sorted(
        path
        for path in DATASET_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    worker_count = min(CONTEXT_EVIDENCE_WORKERS, len(date_dirs)) or 1

    print_section("[1/2] FULL EXTRACTION")
    node_aliases = build_nezha_node_aliases(date_dirs)
    print_field("Output directory", FULL_CONTEXT_EVIDENCE_DIR)
    print_field("Date partitions", len(date_dirs))
    print_field("Workers", worker_count)
    print_field("Shard duration", f"{CONTEXT_EVIDENCE_SHARD_HOURS} hours")
    if FULL_CONTEXT_EVIDENCE_DIR.exists():
        for stale_path in FULL_CONTEXT_EVIDENCE_DIR.rglob("*.jsonl*"):
            stale_path.unlink()

    process_args = (
        FULL_CONTEXT_EVIDENCE_DIR,
        DATASET_TAG,
        CONTEXT_EVIDENCE_SHARD_HOURS,
        CONTEXT_EVIDENCE_FLUSH_EVERY,
        ENCODING_METHOD,
        DISPLAY_TIMEZONE,
        SPAN_METRIC_LOOKBACK_MINUTES,
        SPAN_METRIC_LOOKAHEAD_MINUTES,
        node_aliases,
    )
    total_count = 0
    if worker_count == 1:
        for date_dir in tqdm(date_dirs, desc="Extracting nezha trace evidence"):
            date_name, count = process_date_dir(
                date_dir,
                groundtruth_by_date.get(date_dir.name, []),
                *process_args,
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
                    *process_args,
                )
                for date_dir in date_dirs
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Extracting nezha trace evidence",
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
    print_field(
        "Train target",
        f"{SAMPLE_TRAIN_SIZE} records / positive:negative="
        f"{SAMPLE_TRAIN_POSITIVE_WEIGHT}:{SAMPLE_TRAIN_NEGATIVE_WEIGHT}; "
        f"positive split evenly across {len(NEZHA_ANOMALY_TYPES)} anomaly types",
    )
    print_field(
        "Test target",
        f"{SAMPLE_TEST_SIZE} records / positive:negative="
        f"{SAMPLE_TEST_POSITIVE_WEIGHT}:{SAMPLE_TEST_NEGATIVE_WEIGHT}",
    )
    print_field(
        "Consistency mode",
        "reuse complete cache" if REUSE_CONSISTENCY_RESULTS else "overwrite and validate",
    )
    if FILTER_BY_CONSISTENCY:
        if REUSE_CONSISTENCY_RESULTS:
            nezha_sampling.validate_candidate_consistency_refs = (
                load_cached_consistency_results
            )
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
        consistency_filter_path=CONSISTENCY_FILTER_PATH,
        validation_llm_path=VALIDATION_LLM_PATH,
        display_timezone=DISPLAY_TIMEZONE,
        fault_phase_boundaries_ms=SAMPLE_FAULT_PHASE_BOUNDARIES_MS,
        train_positive_weight=SAMPLE_TRAIN_POSITIVE_WEIGHT,
        train_negative_weight=SAMPLE_TRAIN_NEGATIVE_WEIGHT,
    )
    print_sampled_report(stats)

    write_sampled_context_records(
        records,
        SAMPLED_CONTEXT_EVIDENCE_DIR,
        SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH,
        SAMPLED_TEST_CONTEXT_EVIDENCE_PATH,
        print_stats=False,
    )
    print_section("[4/4] OUTPUT")
    print_success(f"Wrote {len(records)} sampled records")
    print_field("Train evidence", SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH)
    print_field("Test evidence", SAMPLED_TEST_CONTEXT_EVIDENCE_PATH)
    if stats.get("consistency_candidate_count"):
        print_field("Consistency cache", stats["consistency_output_path"])
    return len(records)


def run_pipeline() -> None:
    """Run the configured full or sampled Nezha extraction pipeline."""
    configure_warning_output()
    start_time = time.perf_counter()
    print_section("NEZHA CONTEXT EVIDENCE")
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
        description="Extract or sample nezha context evidence."
    )
    parser.add_argument(
        "--mode",
        choices=("full", "sampled"),
        default="sampled",
    )
    parser.add_argument("--test-positive", type=int, default=1)
    parser.add_argument("--test-negative", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(
        args.mode,
        args.test_positive,
        args.test_negative,
    )
    run_pipeline()


if __name__ == "__main__":
    main()


