"""Build anomaly-detection LLM datasets for all supported datasets."""

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import yaml

from utils.timeseries_prompt import (
    TIMESERIES_PLACEHOLDER,
    fill_timeseries_placeholders,
    format_timeseries,
    format_timeseries_value,
)

from helper.trace_rendering import format_prompt_with_traces
from helper.prompt import (
    AIOPS2021_ANOMALY_TYPE_SPECS,
    AIOPS2021_LABEL_BLOCK,
    AIOPS2021_WINDOW_BLOCK,
    AIOPS2022_ANOMALY_TYPE_SPECS,
    AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS,
    AIOPS202203_LABEL_BLOCK,
    AIOPS202203_WINDOW_BLOCK,
    AIOPS2022_LABEL_BLOCK,
    AIOPS2022_WINDOW_BLOCK,
    AIOPS2025_ANOMALY_TYPE_SPECS,
    AIOPS2025_LABEL_BLOCK,
    AIOPS2025_WINDOW_BLOCK,
    NEZHA_ANOMALY_TYPE_SPECS,
    NEZHA_LABEL_BLOCK,
    NEZHA_WINDOW_BLOCK,
    INPUT_PROMPT_TEMPLATE,
    INPUT_PROMPT_TEMPLATE_FREE,
    INPUT_PROMPT_TEMPLATE_FULL,
    RATIONALE_PROMPT_TEMPLATE,
    RATIONALE_PROMPT_TEMPLATE_FREE,
    RATIONALE_PROMPT_TEMPLATE_FULL,
)


@dataclass(frozen=True)
class DatasetBuildSpec:
    dataset_tag: str
    anomaly_type_specs: Sequence[Dict[str, Any]]
    label_block: str
    window_block: str
    label_fields: tuple[str, ...]
    observed_source_key: str
    observed_prompt_key: str


@dataclass(frozen=True)
class ParsedRationale:
    analysis_steps: tuple[tuple[int, str], ...]
    explanation: str
    predicted_class: str
    predicted_class_text: str
    predicted_type: str | None


BUILD_SPECS = {
    "aiops2021": DatasetBuildSpec(
        dataset_tag="aiops2021",
        anomaly_type_specs=AIOPS2021_ANOMALY_TYPE_SPECS,
        label_block=AIOPS2021_LABEL_BLOCK,
        window_block=AIOPS2021_WINDOW_BLOCK,
        label_fields=("affected_service",),
        observed_source_key="services",
        observed_prompt_key="observed_services",
    ),
    "aiops202203": DatasetBuildSpec(
        dataset_tag="aiops202203",
        anomaly_type_specs=AIOPS2022_ANOMALY_TYPE_SPECS,
        label_block=AIOPS202203_LABEL_BLOCK,
        window_block=AIOPS202203_WINDOW_BLOCK,
        label_fields=("affected_entity_level", "affected_entity"),
        observed_source_key="services",
        observed_prompt_key="observed_services",
    ),
    "aiops2022": DatasetBuildSpec(
        dataset_tag="aiops2022",
        # POD_FAILURE dropped for aiops2022 only; aiops202203 keeps the 5-class specs.
        anomaly_type_specs=AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS,
        label_block=AIOPS2022_LABEL_BLOCK,
        window_block=AIOPS2022_WINDOW_BLOCK,
        label_fields=("affected_entity_level", "affected_entity"),
        observed_source_key="services",
        observed_prompt_key="observed_services",
    ),
    "aiops2025": DatasetBuildSpec(
        dataset_tag="aiops2025",
        anomaly_type_specs=AIOPS2025_ANOMALY_TYPE_SPECS,
        label_block=AIOPS2025_LABEL_BLOCK,
        window_block=AIOPS2025_WINDOW_BLOCK,
        label_fields=("affected_entity_level", "affected_entity"),
        observed_source_key="services",
        observed_prompt_key="observed_services",
    ),
    "nezha": DatasetBuildSpec(
        dataset_tag="nezha",
        anomaly_type_specs=NEZHA_ANOMALY_TYPE_SPECS,
        label_block=NEZHA_LABEL_BLOCK,
        window_block=NEZHA_WINDOW_BLOCK,
        label_fields=("affected_pod",),
        observed_source_key="pods",
        observed_prompt_key="observed_pods",
    ),
}


DATAGEN_CONFIG = yaml.safe_load(open("config/datagen_config.yaml", "rt"))
ENCODING_METHOD = DATAGEN_CONFIG["encoding_method"]
OUTPUT_BASE_DIR = DATAGEN_CONFIG["data_output_dir"]
OUTPUT_SUBDIR = DATAGEN_CONFIG["output_subdir"]
DATASET_LLM_PATH = os.environ.get("DATASET_LLM_PATH") or DATAGEN_CONFIG["dataset_llm_path"]

TRAIN_SIZE = 2000
TEST_SIZE = 1000
RATIONALE_MAX_RETRIES = 5
RATIONALE_RETRY_TEMPERATURES = (0.7, 0.8, 0.9, 1.0, 1.0)


def build_model_name_slug(model_path: str) -> str:
    model_name = Path(str(model_path).rstrip("/")).name or str(model_path)
    model_name = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-._")
    return model_name or "unknown-model"


DISTILL_MODEL_NAME = build_model_name_slug(DATASET_LLM_PATH)


def configure_generation_model(model_path: str) -> None:
    """Override the configured generation model and output-name slug."""
    global DATASET_LLM_PATH, DISTILL_MODEL_NAME

    normalized_path = str(model_path).strip()
    if not normalized_path:
        raise ValueError("--model must not be empty")
    DATASET_LLM_PATH = normalized_path
    DISTILL_MODEL_NAME = build_model_name_slug(normalized_path)

METRIC_ID_PATTERN = re.compile(
    r"\[(M\d+(?:\s*,\s*M\d+)*)\]"
)
LOG_ID_PATTERN = re.compile(
    r"\[(L\d+(?:\s*,\s*L\d+)*)\]"
)
ANSWER_START_PATTERN = re.compile(
    r"(?is)(?:^|\n)\s*"
    r"(?:#{1,6}\s*)?"
    r"(?:\*\*)?\s*"
    r"1\.\s*"
    r"(?:\*\*)?\s*"
    r"Step-by-step\s+Analysis"
    r"\s*:?\s*"
    r"(?:\*\*)?"
)
RATIONALE_SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:\*\*)?\s*"
    r"([1-4])\.\s*"
    r"(Step-by-step\s+Analysis|Explanation|Anomaly\s+Detection|Anomaly\s+Type\s+Identification)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
RATIONALE_STEP_PATTERN = re.compile(r"(?im)^\s*Step\s+(\d+)\s*:\s*")
RATIONALE_CLASS_PATTERN = re.compile(
    r"(?is)<class>\s*([AB])\.\s*"
    r"(The window contains a supported anomaly|The window does not contain a supported anomaly)\.\s*"
    r"</class>"
)
RATIONALE_TYPE_PATTERN = re.compile(
    r"(?is)<type>\s*([^<>\n]+?)\s*</type>"
)

ACTIVE_SPEC: DatasetBuildSpec
DATASET_TAG: str
PROMPT_MODE: str
ACTIVE_INPUT_PROMPT_TEMPLATE: str
ACTIVE_RATIONALE_PROMPT_TEMPLATE: str
CONTEXT_EVIDENCE_DIR: Path
SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH: Path
SAMPLED_TEST_CONTEXT_EVIDENCE_PATH: Path
AD_OUTPUT_DIR: Path
ALLOWED_ANOMALY_TYPES_TEXT: str
ANOMALY_TYPE_GUIDANCE: str


def build_anomaly_type_guidance(specs: Sequence[Dict[str, Any]]) -> str:
    sections = []
    for spec in specs:
        lines = [f"- {spec['name']}: {spec['definition']}"]
        strong_examples = spec.get("strong_examples") or ()
        if strong_examples:
            lines.append("  Strong examples:")
            lines.extend(f"  - {example}" for example in strong_examples)
        weak_examples = spec.get("weak_examples") or ()
        if weak_examples:
            lines.append("  Weak examples:")
            lines.extend(f"  - {example}" for example in weak_examples)
        examples = spec.get("examples") or ()
        if examples:
            lines.append("  Examples:")
            lines.extend(f"  - {example}" for example in examples)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def configure_dataset(
    dataset_tag: str,
    prompt_mode: str = "ad",
    test_positive: int = 1,
    test_negative: int = 6,
) -> None:
    global ACTIVE_SPEC
    global DATASET_TAG, PROMPT_MODE
    global ACTIVE_INPUT_PROMPT_TEMPLATE, ACTIVE_RATIONALE_PROMPT_TEMPLATE
    global CONTEXT_EVIDENCE_DIR
    global SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH
    global SAMPLED_TEST_CONTEXT_EVIDENCE_PATH
    global AD_OUTPUT_DIR
    global ALLOWED_ANOMALY_TYPES_TEXT
    global ANOMALY_TYPE_GUIDANCE

    try:
        spec = BUILD_SPECS[dataset_tag]
    except KeyError as exc:
        allowed = ", ".join(BUILD_SPECS)
        raise ValueError(f"Unknown dataset {dataset_tag!r}; expected one of: {allowed}.") from exc

    selected_prompt_mode = prompt_mode.strip().lower()
    prompt_templates = {
        "ad": (
            INPUT_PROMPT_TEMPLATE.replace("{window_block}", spec.window_block),
            RATIONALE_PROMPT_TEMPLATE.replace(
                "{label_block}", spec.label_block
            ).replace("{window_block}", spec.window_block),
        ),
        "full": (
            INPUT_PROMPT_TEMPLATE_FULL.replace(
                "{window_block}", spec.window_block
            ),
            RATIONALE_PROMPT_TEMPLATE_FULL.replace(
                "{label_block}", spec.label_block
            ).replace("{window_block}", spec.window_block),
        ),
        "free": (
            INPUT_PROMPT_TEMPLATE_FREE.replace(
                "{window_block}", spec.window_block
            ),
            RATIONALE_PROMPT_TEMPLATE_FREE.replace(
                "{label_block}", spec.label_block
            ).replace("{window_block}", spec.window_block),
        ),
    }
    try:
        input_prompt_template, rationale_prompt_template = prompt_templates[
            selected_prompt_mode
        ]
    except KeyError as exc:
        raise ValueError(
            "--prompt-mode must be \"ad\", \"full\", or \"free\"."
        ) from exc

    sample_test_variant = f"pos{test_positive}_neg{test_negative}"
    context_evidence_dir = (
        Path(OUTPUT_BASE_DIR)
        / "data"
        / "context_evidence"
        / f"{spec.dataset_tag}_sampled"
        / sample_test_variant
    )

    ACTIVE_SPEC = spec
    DATASET_TAG = spec.dataset_tag
    PROMPT_MODE = selected_prompt_mode
    ACTIVE_INPUT_PROMPT_TEMPLATE = input_prompt_template
    ACTIVE_RATIONALE_PROMPT_TEMPLATE = rationale_prompt_template
    CONTEXT_EVIDENCE_DIR = context_evidence_dir
    SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH = context_evidence_dir / (
        f"{spec.dataset_tag}_trace_evidence_sample_{TRAIN_SIZE}_train.jsonl"
    )
    SAMPLED_TEST_CONTEXT_EVIDENCE_PATH = context_evidence_dir / (
        f"{spec.dataset_tag}_trace_evidence_sample_{TEST_SIZE}_test.jsonl"
    )
    AD_OUTPUT_DIR = (
        Path(OUTPUT_BASE_DIR)
        / OUTPUT_SUBDIR
        / spec.dataset_tag
        / sample_test_variant
    )
    ALLOWED_ANOMALY_TYPES_TEXT = ", ".join(
        item["name"] for item in spec.anomaly_type_specs
    )
    ANOMALY_TYPE_GUIDANCE = build_anomaly_type_guidance(
        spec.anomaly_type_specs
    )


def dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    result: List[str] = []
    seen = set()
    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


def extract_metric_ids_from_text(text: str) -> List[str]:
    ids: List[str] = []
    for match in METRIC_ID_PATTERN.finditer(text or ""):
        ids.extend(
            metric_id.strip()
            for metric_id in re.split(r"\s*,\s*", match.group(1))
        )
    return dedupe_preserve_order(ids)


def extract_log_ids_from_text(text: str) -> List[str]:
    ids: List[str] = []
    for match in LOG_ID_PATTERN.finditer(text or ""):
        ids.extend(
            log_id.strip()
            for log_id in re.split(r"\s*,\s*", match.group(1))
        )
    return dedupe_preserve_order(ids)


def format_observed_entities(entities: Any) -> str:
    if not entities:
        return "None"
    if isinstance(entities, str):
        return entities
    if isinstance(entities, Sequence):
        return ", ".join(str(entity) for entity in entities)
    return str(entities)


def normalize_label(label: Dict[str, Any]) -> Dict[str, Any]:
    has_anomaly = bool(label.get("has_anomaly"))
    normalized = {"has_anomaly": has_anomaly}
    for field_name in ACTIVE_SPEC.label_fields:
        normalized[field_name] = label.get(field_name) if has_anomaly else None
    normalized.update(
        {
            "anomaly_type": label.get("anomaly_type") if has_anomaly else None,
            "failure_type": label.get("failure_type") if has_anomaly else None,
            "anomaly_start": label.get("anomaly_start") if has_anomaly else None,
            "anomaly_end": label.get("anomaly_end") if has_anomaly else None,
        }
    )
    return normalized


def build_label_payload(context_record: Dict[str, Any]) -> Dict[str, Any]:
    return normalize_label(context_record.get("label") or {})


def _observed_entities(context_record: Dict[str, Any]) -> str:
    return format_observed_entities(
        context_record.get(ACTIVE_SPEC.observed_source_key)
    )


def build_input_prompt(context_record: Dict[str, Any], situation: str) -> str:
    metrics = context_record.get("metrics") or "None"
    logs = context_record.get("logs") or "None"
    prompt_values = {
        "situation": situation,
        "allowed_anomaly_types": ALLOWED_ANOMALY_TYPES_TEXT,
        "anomaly_type_guidance": ANOMALY_TYPE_GUIDANCE,
        "window_start": context_record.get("window_start") or "unknown",
        "window_end": context_record.get("window_end") or "unknown",
        "metric_count": len(extract_metric_ids_from_text(metrics)),
        "log_count": len(extract_log_ids_from_text(logs)),
        "metric_text": metrics,
        "log_text": logs,
    }
    prompt_values[ACTIVE_SPEC.observed_prompt_key] = _observed_entities(
        context_record
    )
    return format_prompt_with_traces(
        ACTIVE_INPUT_PROMPT_TEMPLATE,
        context_record.get("traces"),
        **prompt_values,
    )


def build_rationale_prompt(
    label_payload: Dict[str, Any],
    context_record: Dict[str, Any],
    situation: str,
) -> str:
    metrics = context_record.get("metrics") or "None"
    logs = context_record.get("logs") or "None"
    prompt_values = {
        "situation": situation,
        "has_anomaly": label_payload.get("has_anomaly"),
        "anomaly_type": label_payload.get("anomaly_type"),
        "failure_type": label_payload.get("failure_type"),
        "anomaly_start": label_payload.get("anomaly_start"),
        "anomaly_end": label_payload.get("anomaly_end"),
        "anomaly_type_guidance": ANOMALY_TYPE_GUIDANCE,
        "allowed_anomaly_types": ALLOWED_ANOMALY_TYPES_TEXT,
        "window_start": context_record.get("window_start") or "unknown",
        "window_end": context_record.get("window_end") or "unknown",
        "metric_count": len(extract_metric_ids_from_text(metrics)),
        "log_count": len(extract_log_ids_from_text(logs)),
        "metric_text": metrics,
        "log_text": logs,
    }
    for field_name in ACTIVE_SPEC.label_fields:
        prompt_values[field_name] = label_payload.get(field_name)
    prompt_values[ACTIVE_SPEC.observed_prompt_key] = _observed_entities(
        context_record
    )
    return format_prompt_with_traces(
        ACTIVE_RATIONALE_PROMPT_TEMPLATE,
        context_record.get("traces"),
        **prompt_values,
    )


def build_ad_sample(context_record: Dict[str, Any], situation: str, include_rationale: bool = True) -> Dict[str, Any]:
    label_payload = build_label_payload(context_record)
    sample = {
        "input": build_input_prompt(context_record, situation),
        "output": "",
        "label": label_payload,
        "timeseries": context_record.get("timeseries") or [],
    }
    if include_rationale:
        rationale_prompt = build_rationale_prompt(label_payload, context_record, situation)
        if rationale_prompt:
            sample["_rationale_prompt"] = rationale_prompt
    return sample


def strip_qwen_think_prefix(text: Any) -> str:
    normalized = "" if text is None else str(text)
    if re.search(r"</think>", normalized, flags=re.IGNORECASE):
        normalized = re.split(r"(?i)</think>", normalized)[-1]
    return normalized.strip()


def normalize_rationale_text(text: Any) -> str:
    normalized = strip_qwen_think_prefix(text)
    match = ANSWER_START_PATTERN.search(normalized)
    if match:
        normalized = normalized[match.start():].strip()
    return normalized


def parse_rationale_text(text: str, prompt_mode: str) -> ParsedRationale:
    section_matches = list(RATIONALE_SECTION_PATTERN.finditer(text))
    expected_sections = [
        ("1", "step-by-step analysis"),
        ("2", "explanation"),
        ("3", "anomaly detection"),
    ]
    if prompt_mode in {"full", "free"}:
        expected_sections.append(("4", "anomaly type identification"))
    actual_sections = [
        (match.group(1), re.sub(r"\s+", " ", match.group(2)).lower())
        for match in section_matches
    ]
    if actual_sections != expected_sections:
        raise ValueError(f"invalid section structure: {actual_sections}")

    section_contents: Dict[str, str] = {}
    for index, match in enumerate(section_matches):
        section_end = section_matches[index + 1].start() if index + 1 < len(section_matches) else len(text)
        section_contents[match.group(1)] = text[match.end():section_end].strip()

    step_matches = list(RATIONALE_STEP_PATTERN.finditer(section_contents["1"]))
    analysis_steps = []
    for index, match in enumerate(step_matches):
        step_end = step_matches[index + 1].start() if index + 1 < len(step_matches) else len(section_contents["1"])
        analysis_steps.append(
            (int(match.group(1)), section_contents["1"][match.end():step_end].strip())
        )

    detection_text = section_contents["3"]
    class_matches = list(RATIONALE_CLASS_PATTERN.finditer(detection_text))
    if len(class_matches) != 1:
        raise ValueError(f"expected exactly one valid class, found {len(class_matches)}")
    if detection_text.strip() != class_matches[0].group(0).strip():
        raise ValueError("Anomaly Detection must contain only the class output")

    predicted_class = class_matches[0].group(1).upper()
    predicted_class_text = class_matches[0].group(2).strip()
    predicted_type = None
    if prompt_mode in {"full", "free"}:
        type_text = section_contents["4"]
        type_matches = list(RATIONALE_TYPE_PATTERN.finditer(type_text))
        if len(type_matches) != 1 or type_text.strip() != type_matches[0].group(0).strip():
            raise ValueError("Anomaly Type Identification must contain exactly one type output")
        predicted_type = type_matches[0].group(1)

    return ParsedRationale(
        analysis_steps=tuple(analysis_steps),
        explanation=section_contents["2"],
        predicted_class=predicted_class,
        predicted_class_text=predicted_class_text,
        predicted_type=predicted_type,
    )


def validate_rationale(
    rationale: ParsedRationale,
    label_payload: Dict[str, Any],
    prompt_mode: str,
) -> tuple[bool, str]:
    step_numbers = [number for number, _body in rationale.analysis_steps]
    if prompt_mode == "free":
        if not step_numbers:
            return False, "free-form reasoning must contain at least one step"
        expected_steps = list(range(1, len(step_numbers) + 1))
        if step_numbers != expected_steps:
            return False, f"free-form reasoning steps must be sequential: {step_numbers}"
    elif step_numbers != [1, 2, 3, 4, 5]:
        return False, f"invalid reasoning steps: {step_numbers}"

    for step_number, step_body in rationale.analysis_steps:
        if not step_body:
            return False, f"empty Step {step_number}"

    if not rationale.explanation:
        return False, "empty Explanation"

    predicted = (rationale.predicted_class, rationale.predicted_class_text)
    expected = (
        ("A", "The window contains a supported anomaly")
        if bool(label_payload.get("has_anomaly"))
        else ("B", "The window does not contain a supported anomaly")
    )
    if predicted != expected:
        return False, f"class output {predicted} does not match label {expected}"

    if prompt_mode in {"full", "free"}:
        expected_type = (
            str(label_payload.get("anomaly_type"))
            if label_payload.get("has_anomaly")
            else "None"
        )
        if rationale.predicted_type != expected_type:
            return (
                False,
                f"anomaly type {rationale.predicted_type!r} does not match label {expected_type!r}",
            )
    return True, ""


def build_rationale_sampling_params(temperature: float) -> Any:
    from vllm import SamplingParams
    from utils.llm_utils import MAX_GENERATION_TOKENS

    return SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=MAX_GENERATION_TOKENS,
        stop_token_ids=[151643, 151645],
        stop=["<|endoftext|>", "<|im_end|>"],
        n=1,
    )


def attach_rationales_to_batch(samples: Sequence[Dict[str, Any]], llm_client: Any) -> List[Dict[str, Any]]:
    finalized_samples = list(samples)

    pending = {
        idx: fill_timeseries_placeholders(sample["_rationale_prompt"], sample.get("timeseries") or [])
        for idx, sample in enumerate(finalized_samples)
        if sample.get("_rationale_prompt")
    }
    if pending and llm_client is None:
        raise ValueError("LLM client is required for rationale generation when dryrun is disabled.")

    failure_reasons: Dict[int, str] = {}
    for attempt in range(RATIONALE_MAX_RETRIES + 1):
        if not pending:
            break
        pending_items = list(pending.items())
        sampling_params = (
            None
            if attempt == 0
            else build_rationale_sampling_params(RATIONALE_RETRY_TEMPERATURES[attempt - 1])
        )
        rationale_responses = llm_client.llm_batch_generate(
            [prompt for _idx, prompt in pending_items],
            use_chat_template=True,
            sampling_params=sampling_params,
        )

        next_pending: Dict[int, str] = {}
        for (idx, prompt), generated_text in zip(pending_items, rationale_responses):
            normalized_rationale = normalize_rationale_text(generated_text)
            try:
                parsed_rationale = parse_rationale_text(
                    normalized_rationale,
                    PROMPT_MODE,
                )
            except ValueError as exc:
                valid, reason = False, f"parse error: {exc}"
            else:
                valid, reason = validate_rationale(
                    parsed_rationale,
                    finalized_samples[idx].get("label") or {},
                    PROMPT_MODE,
                )
            if valid:
                finalized_samples[idx]["output"] = normalized_rationale
                failure_reasons.pop(idx, None)
            else:
                next_pending[idx] = prompt
                failure_reasons[idx] = reason

        pending = next_pending
        if pending and attempt < RATIONALE_MAX_RETRIES:
            print(
                f"Rationale validation failed for {len(pending)} sample(s); "
                f"resampling at a higher temperature ({attempt + 1}/{RATIONALE_MAX_RETRIES})."
            )

    if pending:
        details = "; ".join(
            f"sample {idx}: {failure_reasons.get(idx, 'unknown validation failure')}"
            for idx in sorted(pending)
        )
        raise ValueError(
            f"Rationale validation failed after {RATIONALE_MAX_RETRIES} retries: {details}"
        )

    for sample in finalized_samples:
        sample.pop("_rationale_prompt", None)
    return finalized_samples


def load_context_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Context evidence file does not exist: {path}")
    records = []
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



def build_output_path(output_dir: Path, split_name: str, sample_count: int, encoding_method: str) -> Path:
    file_name = f"{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_{sample_count}_{encoding_method}_{split_name}.jsonl"
    return output_dir / file_name


def build_temp_output_path(output_dir: Path, split_name: str, encoding_method: str) -> Path:
    file_name = f"{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_{split_name}_streaming_{encoding_method}.jsonl.tmp"
    return output_dir / file_name


def write_jsonl_sample(file_handle: Any, sample: Dict[str, Any]) -> None:
    file_handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    file_handle.flush()


def count_existing_jsonl_samples(path: Path) -> int:
    if not path.exists():
        return 0

    valid_count = 0
    valid_offset = 0
    with path.open("rb") as file_handle:
        while True:
            line = file_handle.readline()
            if not line:
                break
            if not line.strip():
                valid_offset = file_handle.tell()
                continue
            try:
                json.loads(line.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                break
            valid_count += 1
            valid_offset = file_handle.tell()

    current_size = path.stat().st_size
    if valid_offset < current_size:
        print(f"Truncating incomplete trailing JSONL data in {path} at byte offset {valid_offset}.")
        with path.open("ab") as file_handle:
            file_handle.truncate(valid_offset)

    return valid_count


def write_dataset(
    records: Sequence[Dict[str, Any]],
    file_handle: Any,
    situation: str,
    include_rationale: bool,
    llm_client: Any = None,
    batch_size: int = 1,
    skip_existing: int = 0,
) -> int:
    sample_count = 0
    batch: List[Dict[str, Any]] = []
    for record_idx, record in enumerate(records):
        if record_idx < skip_existing:
            continue
        batch.append(build_ad_sample(record, situation, include_rationale=include_rationale))
        if len(batch) < batch_size:
            continue
        for sample in attach_rationales_to_batch(batch, llm_client):
            write_jsonl_sample(file_handle, sample)
            sample_count += 1
        batch = []
    if batch:
        for sample in attach_rationales_to_batch(batch, llm_client):
            write_jsonl_sample(file_handle, sample)
            sample_count += 1
    return sample_count


def write_split_dataset(
    split_name: str,
    records: Sequence[Dict[str, Any]],
    situation: str,
    include_rationale: bool,
    llm_client: Any = None,
    batch_size: int = 1,
) -> Path:
    output_path = build_output_path(AD_OUTPUT_DIR, split_name, len(records), ENCODING_METHOD)
    temp_output_path = build_temp_output_path(AD_OUTPUT_DIR, split_name, ENCODING_METHOD)
    temp_output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_count = count_existing_jsonl_samples(temp_output_path)
    if existing_count > len(records):
        raise RuntimeError(
            f"Existing temp file has {existing_count} samples, but only {len(records)} {split_name} records are available: "
            f"{temp_output_path}"
        )

    if existing_count:
        print(f"Resuming {split_name} from {temp_output_path}: skipping {existing_count} completed samples.")
    file_mode = "at" if existing_count else "wt"
    with temp_output_path.open(file_mode, encoding="utf-8") as file_handle:
        written_count = write_dataset(
            records,
            file_handle,
            situation,
            include_rationale=include_rationale,
            llm_client=llm_client,
            batch_size=batch_size,
            skip_existing=existing_count,
        )
    total_count = existing_count + written_count
    if total_count != len(records):
        raise RuntimeError(f"Expected to write {len(records)} {split_name} samples, wrote {total_count}.")
    temp_output_path.replace(output_path)
    print(f"Finished. Wrote {total_count} {split_name} samples to {output_path}.")
    return output_path


def run_pipeline() -> Dict[str, Path]:
    start_time = time.perf_counter()
    train_records = load_context_records(SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH)
    test_records = load_context_records(SAMPLED_TEST_CONTEXT_EVIDENCE_PATH)

    batch_size = 1
    llm_client = None
    if train_records:
        from utils.llm_utils import BATCH_SIZE, LLMClient

        batch_size = BATCH_SIZE
        llm_client = LLMClient(model_path=DATASET_LLM_PATH, engine="vllm")

    print(f"Building {DATASET_TAG} {PROMPT_MODE.upper()} LLM dataset from {CONTEXT_EVIDENCE_DIR}...")
    print(f"Distillation model: {DISTILL_MODEL_NAME} ({DATASET_LLM_PATH})")
    print(f"Input evidence: train={SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH}, test={SAMPLED_TEST_CONTEXT_EVIDENCE_PATH}")
    print(f"Split records: train={len(train_records)}, test={len(test_records)}")
    try:
        situation = "microservice"
        train_output_path = write_split_dataset(
            "train",
            train_records,
            situation,
            include_rationale=True,
            llm_client=llm_client,
            batch_size=batch_size,
        )
        test_output_path = write_split_dataset(
            "test",
            test_records,
            situation,
            include_rationale=False,
            llm_client=None,
            batch_size=batch_size,
        )
        print(f"Total build time: {time.perf_counter() - start_time:.2f}s")
        return {"train": train_output_path, "test": test_output_path}
    finally:
        if llm_client is not None:
            llm_client.kill()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an anomaly-detection LLM dataset."
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(BUILD_SPECS),
        required=True,
    )
    parser.add_argument(
        "--prompt-mode",
        choices=("ad", "full", "free"),
        default="ad",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Generation model path. Defaults to dataset_llm_path in "
            "config/datagen_config.yaml."
        ),
    )
    parser.add_argument("--test-positive", type=int, default=1)
    parser.add_argument("--test-negative", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model is not None:
        configure_generation_model(args.model)
    configure_dataset(
        args.dataset,
        args.prompt_mode,
        args.test_positive,
        args.test_negative,
    )
    run_pipeline()


if __name__ == "__main__":
    main()
