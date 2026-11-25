from typing import Any, Dict, Mapping

from helper.aiops2022_io import clean_text
from helper.sampling import SamplingSpec, create_sampling_api

AIOPS2022_ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK", "POD_FAILURE")
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SAMPLE_TRAIN_BALANCED_STRATA = (NO_ANOMALY_STRATUM, *AIOPS2022_ANOMALY_TYPES)


def adapt_sampling_label(label: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "has_anomaly": bool(label.get("has_anomaly")),
        "anomaly_type": clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN",
        "failure_type": clean_text(label.get("failure_type") or "UNKNOWN") or "UNKNOWN",
        "affected_balance_key": clean_text(label.get("affected_entity") or "UNKNOWN") or "UNKNOWN",
        "case_id": "",
    }


def load_consistency_validate_batch():
    from helper.prompt import (
        AIOPS2022_ANOMALY_TYPE_SPECS,
        AIOPS2022_LABEL_BLOCK,
        AIOPS2022_WINDOW_BLOCK,
    )
    from helper.validate_context_evidence import create_validate_batch

    return create_validate_batch(
        AIOPS2022_ANOMALY_TYPE_SPECS,
        AIOPS2022_LABEL_BLOCK,
        AIOPS2022_WINDOW_BLOCK,
    )


def create_aiops2022_sampling_api(
    dataset_name: str,
    validator_loader=load_consistency_validate_batch,
):
    """Create the shared AIOps2022-family sampler for one dataset tag."""
    return create_sampling_api(
        SamplingSpec(
            dataset_name=dataset_name,
            anomaly_types=AIOPS2022_ANOMALY_TYPES,
            clean_text_fn=clean_text,
            label_adapter=adapt_sampling_label,
            consistency_validator_loader=validator_loader,
        )
    )


_API = create_aiops2022_sampling_api("AIOps2022")

record_ref_key = _API.record_ref_key
validate_candidate_consistency_refs = _API.validate_candidate_consistency_refs
write_sampled_context_records = _API.write_sampled_context_records


def select_sampled_context_records(*args, **kwargs):
    _API._namespace["validate_candidate_consistency_refs"] = validate_candidate_consistency_refs
    return _API.select_sampled_context_records(*args, **kwargs)
