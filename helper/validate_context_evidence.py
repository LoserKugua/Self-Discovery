import ast
import json
import re
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from helper.trace_rendering import format_prompt_with_traces


VALIDATION_PROMPT_TEMPLATE = """You are an AIOps evidence consistency judge. The input contains a fixed label and evidence from one time window.

First, independently assess what the Window, Traces, Metrics, and Logs support. Although the fixed label is provided, you must not treat it as evidence or allow it to influence the initial evidence-based judgment in any way. Based only on the supplied telemetry and the anomaly-type guidance, determine whether an anomaly is directly supported and, if so, identify the best-supported allowed anomaly type. After finalizing this judgment, compare it with the fixed label and estimate the confidence that the label is consistent with the observed evidence.

Fixed label:
{label_block}

Allowed anomaly categories: {allowed_anomaly_types}.

### Anomaly Type Guidance
{anomaly_type_guidance}

{window_block}

Traces:
{trace_text}

Metrics:
{metric_text}

Logs:
{log_text}

Return JSON only with exactly these fields:
{{
  "idx": {idx},
  "evidence_has_anomaly": true or false,
  "evidence_anomaly_type": {anomaly_type_json_options} | null,
  "evidence_consistent_with_label": true or false,
  "confidence": "high" | "medium" | "low",
  "reason": "2-4 concise sentences citing key span IDs, metric IDs, and log IDs when available and explaining the consistency decision"
}}"""


METRIC_ID_PATTERN = re.compile(r"\[(M\d+(?:\s*,\s*M\d+)*)\]")
LOG_ID_PATTERN = re.compile(r"\[(L\d+(?:\s*,\s*L\d+)*)\]")
JSON_OBJECT_PATTERN = re.compile(r"\{")
TIMESERIES_PLACEHOLDER = "<ts><ts/>"
REQUIRED_RESPONSE_FIELDS = {
    "idx",
    "evidence_has_anomaly",
    "evidence_anomaly_type",
    "evidence_consistent_with_label",
}


def build_anomaly_type_guidance(
    specs: Sequence[Mapping[str, Any]],
) -> str:
    sections = []
    for spec in specs:
        lines = [f"- {spec['name']}: {spec['definition']}"]
        for field, heading in (
            ("strong_examples", "Strong examples"),
            ("weak_examples", "Weak examples"),
            ("examples", "Examples"),
        ):
            examples = spec.get(field) or ()
            if examples:
                lines.append(f"  {heading}:")
                lines.extend(f"  - {example}" for example in examples)
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def template_fields(template: str) -> Tuple[str, ...]:
    return tuple(
        field_name
        for _literal, field_name, _format_spec, _conversion
        in string.Formatter().parse(template)
        if field_name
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


def format_timeseries_value(value: Any) -> str:
    try:
        text = f"{float(value):.4f}".rstrip("0").rstrip(".")
        return text if text else "0"
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=False)


def format_timeseries(series: Sequence[Any]) -> str:
    return "[" + ",".join(
        format_timeseries_value(value) for value in series
    ) + "]"


def fill_timeseries_placeholders(
    prompt: str,
    timeseries: Sequence[Sequence[Any]],
) -> str:
    prompt_parts = prompt.split(TIMESERIES_PLACEHOLDER)
    if len(prompt_parts) == len(timeseries) + 1:
        merged_prompt = prompt_parts[0]
        for series, suffix in zip(timeseries, prompt_parts[1:]):
            merged_prompt += format_timeseries(series) + suffix
        return merged_prompt

    metrics_marker = "\nMetrics:\n"
    logs_marker = "\n\nLogs:\n"
    metrics_start = prompt.find(metrics_marker)
    if metrics_start == -1:
        raise ValueError(
            "Prompt placeholder count mismatch and no Metrics block was found."
        )

    metrics_body_start = metrics_start + len(metrics_marker)
    logs_start = prompt.find(logs_marker, metrics_body_start)
    if logs_start == -1:
        metrics_text = prompt[metrics_body_start:]
        suffix = ""
    else:
        metrics_text = prompt[metrics_body_start:logs_start]
        suffix = prompt[logs_start:]

    metric_placeholder_count = metrics_text.count(TIMESERIES_PLACEHOLDER)
    if metric_placeholder_count != len(timeseries):
        raise ValueError(
            f"Prompt placeholder count mismatch: found "
            f"{len(prompt_parts) - 1} total placeholders and "
            f"{metric_placeholder_count} metric-section placeholders, "
            f"but {len(timeseries)} time series are provided."
        )

    filled_metrics = metrics_text
    for series in timeseries:
        filled_metrics = filled_metrics.replace(
            TIMESERIES_PLACEHOLDER,
            format_timeseries(series),
            1,
        )
    return prompt[:metrics_body_start] + filled_metrics + suffix


def normalize_label(
    label: Mapping[str, Any],
    label_fields: Sequence[str],
) -> Dict[str, Any]:
    has_anomaly = bool(label.get("has_anomaly"))
    normalized: Dict[str, Any] = {}
    for field in label_fields:
        if field == "has_anomaly":
            normalized[field] = has_anomaly
        else:
            normalized[field] = label.get(field) if has_anomaly else None
    return normalized


def strip_qwen_think_prefix(text: Any) -> str:
    normalized = "" if text is None else str(text)
    if re.search(r"</think>", normalized, flags=re.IGNORECASE):
        normalized = re.split(r"(?i)</think>", normalized)[-1]
    return normalized.strip()


def strip_markdown_code_fences(text: str) -> str:
    return re.sub(
        r"```(?:json|text)?|```",
        " ",
        text,
        flags=re.IGNORECASE,
    ).strip()


def extract_balanced_json_object(text: str, start: int) -> Optional[str]:
    depth = 0
    quote: Optional[str] = None
    escape = False
    for position in range(start, len(text)):
        char = text[position]
        if quote is not None:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == quote:
                quote = None
            continue

        if char in {'"', "'"}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    return None


def parse_json_object_candidate(candidate: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    try:
        parsed = ast.literal_eval(candidate)
        if isinstance(parsed, dict):
            return parsed
    except (SyntaxError, ValueError, TypeError):
        pass

    return None


def parse_llm_json_object(text: Any) -> Dict[str, Any]:
    normalized = strip_markdown_code_fences(strip_qwen_think_prefix(text))

    parsed = parse_json_object_candidate(normalized)
    if parsed is not None:
        return parsed

    for match in JSON_OBJECT_PATTERN.finditer(normalized):
        candidate = extract_balanced_json_object(normalized, match.start())
        if candidate is None:
            continue
        parsed = parse_json_object_candidate(candidate)
        if parsed is not None:
            return parsed

    raise ValueError(
        "LLM response does not contain a valid JSON object: "
        f"{normalized[:500]}"
    )


def normalize_evidence_anomaly_type(
    value: Any,
    allowed_anomaly_types: frozenset[str],
) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip().upper()
    if normalized not in allowed_anomaly_types:
        raise ValueError(f"Unsupported evidence_anomaly_type: {value!r}")
    return normalized


def normalize_confidence(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"high", "medium", "low"}:
        return normalized
    return "low"


def normalize_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"{field_name} must be a JSON boolean, got {value!r}"
    )


def normalize_validation_payload(
    raw_payload: Dict[str, Any],
    idx: int,
    context_record: Dict[str, Any],
    source_path: Path,
    line_no: int,
    label: Dict[str, Any],
    allowed_anomaly_types: frozenset[str],
) -> Dict[str, Any]:
    missing_fields = REQUIRED_RESPONSE_FIELDS - set(raw_payload)
    if missing_fields:
        raise ValueError(
            f"Missing response fields: {sorted(missing_fields)}"
        )
    response_idx = raw_payload.get("idx")
    if type(response_idx) is not int or response_idx != idx:
        raise ValueError(
            f"Response idx {response_idx!r} does not match request idx {idx}"
        )

    evidence_has_anomaly = normalize_bool(
        raw_payload.get("evidence_has_anomaly"),
        "evidence_has_anomaly",
    )
    model_reported_consistent = normalize_bool(
        raw_payload.get("evidence_consistent_with_label"),
        "evidence_consistent_with_label",
    )
    evidence_anomaly_type = normalize_evidence_anomaly_type(
        raw_payload.get("evidence_anomaly_type"),
        allowed_anomaly_types,
    )

    if label.get("has_anomaly"):
        expected_anomaly_type = normalize_evidence_anomaly_type(
            label.get("anomaly_type"),
            allowed_anomaly_types,
        )
        field_consistent_with_label = (
            evidence_has_anomaly is True
            and evidence_anomaly_type == expected_anomaly_type
        )
    else:
        field_consistent_with_label = (
            evidence_has_anomaly is False
            and evidence_anomaly_type is None
        )
    evidence_consistent_with_label = (
        model_reported_consistent is True
        and field_consistent_with_label is True
    )

    return {
        "idx": idx,
        "source_path": str(source_path),
        "line_no": line_no,
        "trace_id": context_record.get("trace_id"),
        "label": label,
        "llm_response_valid": True,
        "evidence_has_anomaly": evidence_has_anomaly,
        "evidence_anomaly_type": evidence_anomaly_type,
        "model_reported_consistent": model_reported_consistent,
        "field_consistent_with_label": field_consistent_with_label,
        "evidence_consistent_with_label": evidence_consistent_with_label,
        "confidence": normalize_confidence(raw_payload.get("confidence")),
        "reason": str(raw_payload.get("reason") or "").strip(),
    }


def build_invalid_validation_payload(
    response: Any,
    idx: int,
    context_record: Dict[str, Any],
    source_path: Path,
    line_no: int,
    error: Exception,
    label: Dict[str, Any],
) -> Dict[str, Any]:
    preview = strip_markdown_code_fences(
        strip_qwen_think_prefix(response)
    )[:500]
    return {
        "idx": idx,
        "source_path": str(source_path),
        "line_no": line_no,
        "trace_id": context_record.get("trace_id"),
        "label": label,
        "llm_response_valid": False,
        "evidence_has_anomaly": False,
        "evidence_anomaly_type": None,
        "model_reported_consistent": False,
        "field_consistent_with_label": False,
        "evidence_consistent_with_label": False,
        "confidence": "low",
        "reason": f"Invalid LLM response: {error}",
        "raw_response_preview": preview,
    }


def create_validate_batch(
    anomaly_type_specs: Sequence[Mapping[str, Any]],
    label_block: str,
    window_block: str,
):
    allowed_anomaly_type_names = tuple(
        str(spec["name"]) for spec in anomaly_type_specs
    )
    allowed_anomaly_types = frozenset(allowed_anomaly_type_names)
    allowed_anomaly_types_text = ", ".join(allowed_anomaly_type_names)
    anomaly_type_json_options = " | ".join(
        f'"{name}"' for name in allowed_anomaly_type_names
    )
    anomaly_type_guidance = build_anomaly_type_guidance(
        anomaly_type_specs
    )
    label_fields = template_fields(label_block)
    window_fields = frozenset(template_fields(window_block))

    if "observed_pods" in window_fields:
        observed_field = "observed_pods"
        observed_source = "pods"
    elif "observed_services" in window_fields:
        observed_field = "observed_services"
        observed_source = "services"
    else:
        raise ValueError(
            "Window block must contain observed_pods or observed_services."
        )

    prompt_template = (
        VALIDATION_PROMPT_TEMPLATE
        .replace("{label_block}", label_block)
        .replace("{window_block}", window_block)
    )

    def build_validation_prompt(
        context_record: Dict[str, Any],
        idx: int,
    ) -> str:
        label = normalize_label(
            context_record.get("label") or {},
            label_fields,
        )
        metrics = context_record.get("metrics") or "None"
        logs = context_record.get("logs") or "None"
        format_values: Dict[str, Any] = {
            **label,
            "idx": idx,
            "allowed_anomaly_types": allowed_anomaly_types_text,
            "anomaly_type_guidance": anomaly_type_guidance,
            "anomaly_type_json_options": anomaly_type_json_options,
            "window_start": (
                context_record.get("window_start") or "unknown"
            ),
            "window_end": context_record.get("window_end") or "unknown",
            observed_field: format_observed_entities(
                context_record.get(observed_source)
            ),
            "metric_count": len(extract_metric_ids_from_text(metrics)),
            "log_count": len(extract_log_ids_from_text(logs)),
            "metric_text": metrics,
            "log_text": logs,
        }
        return format_prompt_with_traces(
            prompt_template,
            context_record.get("traces"),
            **format_values,
        )

    def validate_batch(
        batch_items: Sequence[
            Tuple[int, Path, int, Dict[str, Any]]
        ],
        llm_client: Any,
    ) -> List[Dict[str, Any]]:
        prompts = [
            fill_timeseries_placeholders(
                build_validation_prompt(record, idx),
                record.get("timeseries") or [],
            )
            for idx, _path, _line_no, record in batch_items
        ]
        responses = llm_client.llm_batch_generate(
            prompts,
            use_chat_template=True,
        )
        if (
            not isinstance(responses, Sequence)
            or isinstance(responses, (str, bytes))
        ):
            raise ValueError(
                "llm_batch_generate must return one response sequence "
                "per prompt"
            )
        if len(responses) != len(batch_items):
            raise ValueError(
                "LLM response count mismatch: expected "
                f"{len(batch_items)}, got {len(responses)}"
            )

        results: List[Dict[str, Any]] = []
        for (
            idx,
            source_path,
            line_no,
            record,
        ), response in zip(batch_items, responses):
            label = normalize_label(
                record.get("label") or {},
                label_fields,
            )
            try:
                raw_payload = parse_llm_json_object(response)
                result = normalize_validation_payload(
                    raw_payload,
                    idx,
                    record,
                    source_path,
                    line_no,
                    label,
                    allowed_anomaly_types,
                )
            except (TypeError, ValueError) as exc:
                result = build_invalid_validation_payload(
                    response,
                    idx,
                    record,
                    source_path,
                    line_no,
                    exc,
                    label,
                )
            results.append(result)
        return results

    return validate_batch
