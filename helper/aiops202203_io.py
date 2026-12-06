"""AIOps2022 March-subset groundtruth adapter.

Telemetry parsing and evidence construction are shared with helper.aiops2022_io
and helper.aiops2022_evidence because the March and May subsets use the same
CSV schemas. This module only handles the March partition layout and Chinese
fault labels.
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from helper.aiops2022_io import (
    AIOPS2022_ANOMALY_TYPES,
    AIOPS2022_FAULT_DURATION_MS,
    clean_text,
    timestamp_date_text,
    timestamp_to_ms,
)

with open("config/io_dataset_definitions.json", "rt", encoding="utf-8") as file_handle:
    _IO_CONFIG = json.load(file_handle)
_IO_DEFINITIONS = {
    **_IO_CONFIG["COMMON"], **_IO_CONFIG["AIOPS202203"],
}


# aiops202203 keeps POD_FAILURE. Do NOT alias AIOPS2022_ANOMALY_TYPES here:
# that tuple is now 4-class because aiops2022 drops POD_FAILURE, while the March subset
# still labels "k8s容器进程终止" (see FAILURE_TYPE_ALIASES). Spell it out explicitly so the
# two datasets can diverge.
AIOPS202203_ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK", "POD_FAILURE")

GROUNDTRUTH_FILE_PATTERN = re.compile(
    r"groundtruth-k8s-(?P<cloudbed>\d+)-(?P<date>\d{4}-\d{2}-\d{2})\.csv",
    re.I,
)

FAILURE_TYPE_ALIASES = {
    label: tuple(metadata)
    for label, metadata in _IO_DEFINITIONS["FAILURE_TYPE_ALIASES"].items()
}


def normalize_202203_failure_type(failure_type: Any) -> Tuple[str, str]:
    """Map one Chinese March fault label to its coarse and canonical labels."""
    raw_failure_type = clean_text(failure_type)
    lookup_key = re.sub(r"\s+", "", raw_failure_type).lower()
    try:
        return FAILURE_TYPE_ALIASES[lookup_key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported AIOps202203 failure type: {raw_failure_type!r}"
        ) from exc


def load_aiops_202203_groundtruth(
    groundtruth_dir: Union[str, Path],
) -> Dict[str, List[Dict[str, Any]]]:
    """Load March groundtruth records keyed by date-cloudbedN partition."""
    groundtruth_dir = Path(groundtruth_dir)
    groundtruth_paths = sorted(groundtruth_dir.glob("groundtruth-k8s-*.csv"))
    if not groundtruth_paths:
        raise FileNotFoundError(
            f"No AIOps202203 groundtruth CSVs found under {groundtruth_dir}."
        )

    groundtruth_by_partition: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for groundtruth_path in groundtruth_paths:
        match = GROUNDTRUTH_FILE_PATTERN.fullmatch(groundtruth_path.name)
        if match is None:
            raise ValueError(
                f"Unexpected AIOps202203 groundtruth filename: {groundtruth_path.name}"
            )
        expected_date = match.group("date")
        partition_key = f"{expected_date}-cloudbed{int(match.group('cloudbed'))}"

        with groundtruth_path.open("rt", encoding="utf-8-sig", newline="") as file_handle:
            reader = csv.DictReader(file_handle)
            required_fields = {"timestamp", "level", "cmdb_id", "failure_type"}
            missing_fields = required_fields - set(reader.fieldnames or ())
            if missing_fields:
                raise ValueError(
                    f"{groundtruth_path} is missing fields: {sorted(missing_fields)}"
                )

            for row_index, row in enumerate(reader):
                start_ms = timestamp_to_ms(row["timestamp"])
                record_date = timestamp_date_text(start_ms)
                if record_date != expected_date:
                    raise ValueError(
                        f"{groundtruth_path}:{row_index + 2} has timestamp date "
                        f"{record_date}, expected {expected_date}."
                    )
                anomaly_type, canonical_failure_type = (
                    normalize_202203_failure_type(row["failure_type"])
                )
                record = {
                    "id": f"{partition_key}:{row_index}",
                    "partition_key": partition_key,
                    "date": record_date,
                    "entity_level": clean_text(row["level"]).lower(),
                    "entity_id": clean_text(row["cmdb_id"]),
                    "anomaly_type": anomaly_type,
                    "failure_type": canonical_failure_type,
                    "raw_failure_type": clean_text(row["failure_type"]),
                    "st_ms": start_ms,
                    "ed_ms": start_ms + AIOPS2022_FAULT_DURATION_MS - 1,
                }
                groundtruth_by_partition[partition_key].append(record)

    for records in groundtruth_by_partition.values():
        records.sort(
            key=lambda record: (
                int(record["st_ms"]),
                clean_text(record["entity_level"]),
                clean_text(record["entity_id"]),
            )
        )
    return dict(sorted(groundtruth_by_partition.items()))
