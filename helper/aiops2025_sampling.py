from typing import Any, Dict, Mapping

from helper.aiops2025_io import clean_text
from helper.sampling import SamplingSpec, create_sampling_api

# AIOPS2025_ANOMALY_TYPES = (
#     "CPU", "MEMORY", "NETWORK", "DISK", "POD_FAILURE", "PORT_MISCONFIG",
#     "CODE_ERROR", "JVM;CPU", "JVM;GC", "JVM;EXCEPTION", "JVM;LATENCY",
# )
AIOPS2025_ANOMALY_TYPES = (
    "CPU",
    "MEMORY",
    "NETWORK",
    "DISK",
    "POD_FAILURE",
    "PORT_MISCONFIG",
    "CODE_ERROR",
    "JVM",
)
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SAMPLE_TRAIN_BALANCED_STRATA = (NO_ANOMALY_STRATUM, *AIOPS2025_ANOMALY_TYPES)


def adapt_sampling_label(label: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "has_anomaly": bool(label.get("has_anomaly")),
        "anomaly_type": clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN",
        "failure_type": clean_text(label.get("failure_type") or "UNKNOWN") or "UNKNOWN",
        "affected_balance_key": clean_text(label.get("affected_entity") or "UNKNOWN") or "UNKNOWN",
        "case_id": clean_text(label.get("groundtruth_id") or ""),
    }


def load_consistency_validate_batch():
    from helper.prompt import (
        AIOPS2025_ANOMALY_TYPE_SPECS,
        AIOPS2025_LABEL_BLOCK,
        AIOPS2025_WINDOW_BLOCK,
    )
    from helper.validate_context_evidence import create_validate_batch

    return create_validate_batch(
        AIOPS2025_ANOMALY_TYPE_SPECS,
        AIOPS2025_LABEL_BLOCK,
        AIOPS2025_WINDOW_BLOCK,
    )


_API = create_sampling_api(
    SamplingSpec(
        dataset_name="AIOps2025",
        anomaly_types=AIOPS2025_ANOMALY_TYPES,
        clean_text_fn=clean_text,
        label_adapter=adapt_sampling_label,
        consistency_validator_loader=load_consistency_validate_batch,
        require_case_id_prefix=True,
    )
)

record_ref_key = _API.record_ref_key
validate_candidate_consistency_refs = _API.validate_candidate_consistency_refs
write_sampled_context_records = _API.write_sampled_context_records


def select_sampled_context_records(*args, **kwargs):
    _API._namespace["validate_candidate_consistency_refs"] = validate_candidate_consistency_refs
    return _API.select_sampled_context_records(*args, **kwargs)
