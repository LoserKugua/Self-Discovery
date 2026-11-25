from typing import Any, Dict, Mapping

from helper.nezha_io import clean_text
from helper.sampling import SamplingSpec, create_sampling_api

NEZHA_ANOMALY_TYPES = ("CPU", "NETWORK", "CODE_ERROR")
NO_ANOMALY_STRATUM = "NO_ANOMALY"
SAMPLE_TRAIN_BALANCED_STRATA = (NO_ANOMALY_STRATUM, *NEZHA_ANOMALY_TYPES)


def adapt_sampling_label(label: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "has_anomaly": bool(label.get("has_anomaly")),
        "anomaly_type": clean_text(label.get("anomaly_type") or "UNKNOWN") or "UNKNOWN",
        "failure_type": clean_text(label.get("failure_type") or "UNKNOWN") or "UNKNOWN",
        "affected_balance_key": clean_text(label.get("affected_pod") or "UNKNOWN") or "UNKNOWN",
        "case_id": "",
    }


def load_consistency_validate_batch():
    from helper.prompt import (
        NEZHA_ANOMALY_TYPE_SPECS,
        NEZHA_LABEL_BLOCK,
        NEZHA_WINDOW_BLOCK,
    )
    from helper.validate_context_evidence import create_validate_batch

    return create_validate_batch(
        NEZHA_ANOMALY_TYPE_SPECS,
        NEZHA_LABEL_BLOCK,
        NEZHA_WINDOW_BLOCK,
    )


_API = create_sampling_api(
    SamplingSpec(
        dataset_name="Nezha",
        anomaly_types=NEZHA_ANOMALY_TYPES,
        clean_text_fn=clean_text,
        label_adapter=adapt_sampling_label,
        consistency_validator_loader=load_consistency_validate_batch,
        case_key_min_parts=5,
        missing_date_is_error=True,
    )
)

record_ref_key = _API.record_ref_key
validate_candidate_consistency_refs = _API.validate_candidate_consistency_refs
write_sampled_context_records = _API.write_sampled_context_records


def select_sampled_context_records(*args, **kwargs):
    _API._namespace["validate_candidate_consistency_refs"] = validate_candidate_consistency_refs
    return _API.select_sampled_context_records(*args, **kwargs)
