import argparse
import hashlib
import importlib
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple


SUPPORTED_DATASETS = (
    "aiops2021",
    "aiops2022",
    "aiops202203",
    "aiops2025",
    "nezha",
)


@dataclass(frozen=True)
class DatasetRuntime:
    dataset_tag: str
    anomaly_types: Tuple[str, ...]
    sampled_root: Path
    full_context_dir: Path
    display_timezone: Any
    fault_phase_boundaries_ms: Tuple[int, ...]
    sampling_api: Any


def load_dataset_runtime(dataset_tag: str) -> DatasetRuntime:
    extractor = importlib.import_module(
        f"preprocessing.{dataset_tag}_extract_context_evidence"
    )
    if dataset_tag == "aiops202203":
        sampling_api = extractor._SAMPLING_API
        anomaly_types = tuple(extractor.AIOPS202203_ANOMALY_TYPES)
    else:
        sampling_module = importlib.import_module(f"helper.{dataset_tag}_sampling")
        sampling_api = sampling_module._API
        anomaly_constant = f"{dataset_tag.upper()}_ANOMALY_TYPES"
        anomaly_types = tuple(getattr(sampling_module, anomaly_constant))

    display_timezone = getattr(
        extractor,
        "DISPLAY_TIMEZONE",
        getattr(extractor, "GROUNDTRUTH_TIMEZONE", None),
    )
    boundaries = getattr(
        extractor,
        "SAMPLE_FAULT_PHASE_BOUNDARIES_MS",
        getattr(extractor, "AIOPS2021_FAULT_PHASE_BOUNDARIES_MS", ()),
    )
    if display_timezone is None or not boundaries:
        raise ValueError(
            f"Missing timezone or fault-phase boundaries for {dataset_tag}."
        )

    return DatasetRuntime(
        dataset_tag=dataset_tag,
        anomaly_types=anomaly_types,
        sampled_root=Path(extractor.SAMPLED_CONTEXT_EVIDENCE_ROOT),
        full_context_dir=Path(extractor.FULL_CONTEXT_EVIDENCE_DIR),
        display_timezone=display_timezone,
        fault_phase_boundaries_ms=tuple(boundaries),
        sampling_api=sampling_api,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep a sampled training split fixed and resample only the test "
            "context evidence from an existing consistency cache."
        )
    )
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument(
        "--base-variant",
        default="pos1_neg6",
        help="Variant containing the fixed train split and consistency cache.",
    )
    parser.add_argument("--test-positive", type=int, required=True)
    parser.add_argument("--test-negative", type=int, required=True)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing target train/test pair.",
    )
    return parser.parse_args()


def require_single_path(paths: Iterable[Path], description: str) -> Path:
    matches = sorted(paths)
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {description}, found {len(matches)}: "
            f"{[str(path) for path in matches]}"
        )
    return matches[0]


def load_jsonl(path: Path) -> list[Dict[str, Any]]:
    records: list[Dict[str, Any]] = []
    with path.open("rt", encoding="utf-8") as file_handle:
        for line_no, line in enumerate(file_handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected object record in {path}:{line_no}")
            records.append(record)
    return records


def load_accepted_keys(path: Path) -> set[Tuple[str, int]]:
    accepted_keys: set[Tuple[str, int]] = set()
    with path.open("rt", encoding="utf-8") as file_handle:
        for line_no, line in enumerate(file_handle, start=1):
            if not line.strip():
                continue
            try:
                result = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if (
                result.get("llm_response_valid") is True
                and result.get("evidence_consistent_with_label") is True
            ):
                accepted_keys.add(
                    (str(result["source_path"]), int(result["line_no"]))
                )
    if not accepted_keys:
        raise ValueError(f"No accepted consistency candidates found in {path}")
    return accepted_keys


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file_atomically(source: Path, destination: Path) -> None:
    temp_path = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temp_path)
    os.replace(temp_path, destination)


def record_identity(record: Mapping[str, Any]) -> Tuple[str, str]:
    window_start = str(record.get("window_start") or "")
    trace_id = str(record.get("trace_id") or "")
    return (window_start[:10], trace_id)


def collect_train_and_candidate_refs(
    runtime: DatasetRuntime,
    train_records: Sequence[Mapping[str, Any]],
    accepted_keys: set[Tuple[str, int]],
) -> Tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    api = runtime.sampling_api
    train_identities = {record_identity(record) for record in train_records}
    if any(not trace_id for _date_name, trace_id in train_identities):
        raise ValueError("The fixed training split contains an empty trace_id.")

    train_refs: list[Dict[str, Any]] = []
    candidate_refs: list[Dict[str, Any]] = []
    context_paths = api.iter_full_context_paths(runtime.full_context_dir)
    for record_ref in api.iter_full_context_record_refs(context_paths):
        if record_identity(record_ref) in train_identities:
            train_ref = dict(record_ref)
            train_ref["split"] = "train"
            train_refs.append(train_ref)
        if api.record_ref_key(record_ref) in accepted_keys:
            candidate_refs.append(dict(record_ref))

    found_train_identities = {record_identity(record_ref) for record_ref in train_refs}
    missing_train_identities = train_identities - found_train_identities
    if missing_train_identities:
        raise ValueError(
            f"Could not map {len(missing_train_identities)} fixed training records "
            "back to full context evidence."
        )
    if len(train_refs) != len(train_records):
        raise ValueError(
            f"Expected {len(train_records)} unique fixed training references, "
            f"found {len(train_refs)}."
        )
    if not candidate_refs:
        raise ValueError(
            "None of the accepted consistency references matched the current full "
            "context evidence."
        )
    return train_refs, candidate_refs


def exclude_frozen_train(
    runtime: DatasetRuntime,
    train_refs: Sequence[Mapping[str, Any]],
    candidate_refs: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    api = runtime.sampling_api
    train_trace_ids = {str(record_ref.get("trace_id") or "") for record_ref in train_refs}
    train_case_keys = {
        api.record_case_key(record_ref)
        for record_ref in train_refs
        if api.record_has_anomaly(record_ref)
    }

    eligible_refs: list[Dict[str, Any]] = []
    seen_trace_ids: set[str] = set()
    for record_ref in candidate_refs:
        trace_id = str(record_ref.get("trace_id") or "")
        if not trace_id or trace_id in train_trace_ids or trace_id in seen_trace_ids:
            continue
        if (
            api.record_has_anomaly(record_ref)
            and api.record_case_key(record_ref) in train_case_keys
        ):
            continue
        seen_trace_ids.add(trace_id)
        eligible_refs.append(dict(record_ref))
    return eligible_refs


def select_test_refs(
    runtime: DatasetRuntime,
    eligible_refs: Sequence[Mapping[str, Any]],
    test_size: int,
    positive_weight: int,
    negative_weight: int,
    seed: int,
) -> Tuple[list[Dict[str, Any]], Dict[str, int]]:
    api = runtime.sampling_api
    positive_target = round(
        test_size * positive_weight / (positive_weight + negative_weight)
    )
    negative_target = test_size - positive_target
    type_targets = api.allocate_even_counts(positive_target, runtime.anomaly_types)
    positive_groups = api.group_positive_refs_by_case(eligible_refs)

    selected_refs: list[Dict[str, Any]] = []
    for type_index, anomaly_type in enumerate(runtime.anomaly_types):
        target_count = type_targets[anomaly_type]
        picked_refs = api.sample_case_groups_round_robin(
            positive_groups.get(anomaly_type, {}),
            target_count,
            seed + type_index * 1009,
            runtime.display_timezone,
            runtime.fault_phase_boundaries_ms,
        )
        if len(picked_refs) != target_count:
            raise ValueError(
                f"Not enough eligible {anomaly_type} candidates: "
                f"selected {len(picked_refs)} of {target_count}."
            )
        selected_refs.extend(picked_refs)

    negative_refs = [
        record_ref
        for record_ref in eligible_refs
        if not api.record_has_anomaly(record_ref)
    ]
    picked_negatives = api.sample_record_refs_round_robin(
        negative_refs,
        negative_target,
        seed + 500_009,
    )
    if len(picked_negatives) != negative_target:
        raise ValueError(
            f"Not enough eligible negative candidates: selected "
            f"{len(picked_negatives)} of {negative_target}."
        )
    selected_refs.extend(picked_negatives)
    selected_refs = api.add_split_to_refs(selected_refs, "test")
    selected_refs.sort(
        key=lambda record_ref: (
            str(record_ref.get("window_start") or ""),
            str(record_ref.get("trace_id") or ""),
        )
    )
    return selected_refs, {
        "positive": positive_target,
        "negative": negative_target,
        **type_targets,
    }


def validate_selection(
    runtime: DatasetRuntime,
    train_refs: Sequence[Mapping[str, Any]],
    test_refs: Sequence[Mapping[str, Any]],
    targets: Mapping[str, int],
) -> None:
    api = runtime.sampling_api
    api.validate_selected_trace_separation([*train_refs, *test_refs])

    test_counts: Counter[str] = Counter()
    for record_ref in test_refs:
        if api.record_has_anomaly(record_ref):
            test_counts[api.record_anomaly_type(record_ref)] += 1
        else:
            test_counts[api.NO_ANOMALY_STRATUM] += 1

    if test_counts[api.NO_ANOMALY_STRATUM] != targets["negative"]:
        raise ValueError("Selected test negative count does not match its target.")
    for anomaly_type in runtime.anomaly_types:
        if test_counts[anomaly_type] != targets[anomaly_type]:
            raise ValueError(
                f"Selected {anomaly_type} count does not match its target."
            )


def run(args: argparse.Namespace) -> None:
    if args.test_positive <= 0 or args.test_negative <= 0:
        raise ValueError("--test-positive and --test-negative must be positive.")
    if args.test_size <= 0:
        raise ValueError("--test-size must be positive.")

    runtime = load_dataset_runtime(args.dataset)
    base_dir = runtime.sampled_root / args.base_variant
    target_variant = f"pos{args.test_positive}_neg{args.test_negative}"
    target_dir = runtime.sampled_root / target_variant
    if target_dir.resolve() == base_dir.resolve():
        raise ValueError("The target ratio must differ from --base-variant.")

    train_path = require_single_path(
        base_dir.glob(f"{args.dataset}_trace_evidence_sample_*_train.jsonl"),
        "fixed training JSONL",
    )
    consistency_path = require_single_path(
        base_dir.glob(
            f"{args.dataset}_trace_evidence_consistency_candidates.jsonl"
        ),
        "consistency cache",
    )
    target_train_path = target_dir / train_path.name
    target_test_path = target_dir / (
        f"{args.dataset}_trace_evidence_sample_{args.test_size}_test.jsonl"
    )
    existing_outputs = [
        path for path in (target_train_path, target_test_path) if path.exists()
    ]
    if existing_outputs and not args.overwrite:
        raise FileExistsError(
            "Target output already exists; pass --overwrite to replace it: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    train_records = load_jsonl(train_path)
    accepted_keys = load_accepted_keys(consistency_path)
    train_refs, candidate_refs = collect_train_and_candidate_refs(
        runtime, train_records, accepted_keys
    )
    eligible_refs = exclude_frozen_train(runtime, train_refs, candidate_refs)
    test_refs, targets = select_test_refs(
        runtime,
        eligible_refs,
        args.test_size,
        args.test_positive,
        args.test_negative,
        args.seed,
    )
    validate_selection(runtime, train_refs, test_refs, targets)

    test_records = runtime.sampling_api.load_selected_full_context_records(test_refs)
    test_records = [
        runtime.sampling_api.drop_internal_split_fields(record)
        for record in test_records
    ]
    target_dir.mkdir(parents=True, exist_ok=True)
    copy_file_atomically(train_path, target_train_path)
    runtime.sampling_api.write_jsonl_records(target_test_path, test_records)

    source_train_hash = file_sha256(train_path)
    target_train_hash = file_sha256(target_train_path)
    if source_train_hash != target_train_hash:
        raise RuntimeError("Copied training file does not match the fixed source file.")

    print(f"Dataset: {args.dataset}")
    print(f"Fixed train: {train_path} ({len(train_records)} records)")
    print(f"Consistency cache: {consistency_path}")
    print(f"Accepted cache entries: {len(accepted_keys)}")
    print(f"Eligible after frozen-train exclusion: {len(eligible_refs)}")
    print(
        f"Test targets: positive={targets['positive']}, "
        f"negative={targets['negative']}"
    )
    print(
        "Anomaly types: "
        + ", ".join(
            f"{anomaly_type}={targets[anomaly_type]}"
            for anomaly_type in runtime.anomaly_types
        )
    )
    print(f"Train output: {target_train_path}")
    print(f"Test output: {target_test_path}")
    print(f"Train SHA256: {target_train_hash}")


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
