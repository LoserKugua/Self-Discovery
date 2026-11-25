"""Compact, dataset-aware trace rendering for context-evidence prompts."""

from __future__ import annotations

import hashlib
import random
import re
import string
from typing import Any, Dict, Iterable, Mapping, Sequence


ROOT_PARENT_VALUES = {"", "root", "none", "null", "0"}
LOWER_ALNUM = string.ascii_lowercase + string.digits
K8S_POD_PATTERN = re.compile(
    r"^(?P<base>.+)-(?P<replica>[a-z0-9]{9,10})-(?P<instance>[a-z0-9]{5})$",
    re.IGNORECASE,
)


def _text(value: Any) -> str:
    return " ".join(str(value or "").split()).replace('"', "'")


def _is_root_parent(value: Any) -> bool:
    text = _text(value).lower()
    return text in ROOT_PARENT_VALUES or (bool(text) and set(text) == {"0"})


def _md5_code(value: Any, length: int = 5) -> str:
    return hashlib.md5(_text(value).encode("utf-8")).hexdigest()[:length]


def _random_code_map(
    values: Iterable[Any], length: int, seed_material: str
) -> Dict[str, str]:
    raw_values = sorted({_text(value) for value in values if _text(value)})
    rng = random.Random(hashlib.sha256(seed_material.encode("utf-8")).digest())
    result: Dict[str, str] = {}
    used = set()
    for raw_value in raw_values:
        while True:
            code = "".join(rng.choice(LOWER_ALNUM) for _ in range(length))
            if code not in used:
                used.add(code)
                result[raw_value] = code
                break
    return result


def build_nezha_pod_aliases(pod_names: Iterable[Any]) -> Dict[str, str]:
    """Replace Kubernetes deployment suffixes with stable deterministic aliases."""
    matches = {}
    for value in pod_names:
        pod_name = _text(value)
        match = K8S_POD_PATTERN.fullmatch(pod_name)
        if match:
            matches[pod_name] = match.group("base")
    return {pod: f"{base}-{_md5_code(pod)}" for pod, base in matches.items()}


def alias_nezha_name(value: Any, aliases: Mapping[str, str]) -> str:
    text = _text(value)
    return aliases.get(text, text)


def _span_code_map(
    spans: Sequence[Mapping[str, Any]], dataset: str, trace_id: Any
) -> Dict[str, str]:
    values = []
    for span in spans:
        values.extend((span.get("span_id", ""), span.get("parent_id", "")))
    values = [value for value in values if not _is_root_parent(value)]
    if dataset in {"aiops2022", "aiops202203", "aiops2025"}:
        return {_text(value): _md5_code(value, 5) for value in values}
    length = 4 if dataset == "nezha" else 5
    return _random_code_map(values, length, f"{dataset}-spans:{_text(trace_id)}")


def _duration_text(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "0"
    if number.is_integer():
        return str(int(number))
    return f"{number:.3f}".rstrip("0").rstrip(".")



def render_trace_spans(
    spans: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
    trace_id: Any,
    format_timestamp,
    pod_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render spans as compact field records while retaining the raw topology."""
    if not spans:
        return "None"
    aliases = pod_aliases or {}
    id_map = _span_code_map(spans, dataset, trace_id)
    lines = []
    for index, span in enumerate(spans):
        raw_span_id = _text(span.get("span_id", ""))
        raw_parent_id = _text(span.get("parent_id", ""))
        fields = [
            f"start_time={format_timestamp(int(span.get('timestamp_ms', 0)))}",
            f"span_id={id_map.get(raw_span_id, _md5_code(raw_span_id, 5))}",
            "parent_id="
            + (
                "ROOT"
                if _is_root_parent(raw_parent_id)
                else id_map.get(raw_parent_id, _md5_code(raw_parent_id, 5))
            ),
        ]

        if dataset == "nezha":
            pod_name = alias_nezha_name(
                span.get("entity_id", "") or span.get("entity_name", ""), aliases
            )
            if pod_name:
                fields.append(f"pod_name={pod_name}")
        elif dataset == "aiops2021":
            service_name = _text(span.get("cmdb_id", ""))
            if service_name:
                fields.append(f"service_name={service_name}")
        elif dataset in {"aiops2022", "aiops202203"}:
            entity_name = _text(span.get("cmdb_id", ""))
            if entity_name:
                fields.append(f"pod_name={entity_name}")
        else:
            for field_name in ("service_name", "pod_name", "node_name"):
                value = _text(span.get(field_name, ""))
                if value:
                    fields.append(f"{field_name}={value}")

        optional_fields = (
            ("operation", "operation_name"),
            ("type", "span_type"),
            ("status_code", "status_code"),
        )
        for output_name, source_name in optional_fields:
            value = _text(span.get(source_name, ""))
            if value:
                fields.append(f"{output_name}={value}")
        fields.append(f"duration_ms={_duration_text(span.get('duration_ms', 0))}")
        lines.append(f"[T{index:02d}] " + ", ".join(fields))
    return "\n".join(lines)



def alias_nezha_records(
    records: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, str],
    node_aliases: Mapping[str, str] | None = None,
) -> list[Dict[str, Any]]:
    """Return display copies with one shared Nezha pod mapping across modalities."""
    node_aliases = node_aliases or {}
    result = []
    for record in records:
        copied = dict(record)
        for field in ("entity_name", "entity_id", "pod_name"):
            if field in copied:
                copied[field] = alias_nezha_name(copied[field], aliases)
        if "entity_members" in copied:
            copied["entity_members"] = [
                alias_nezha_name(value, aliases) for value in copied["entity_members"]
            ]
        if "node_name" in copied:
            copied["node_name"] = alias_nezha_name(copied["node_name"], node_aliases)
        result.append(copied)
    return result


def format_prompt_with_traces(
    template: str, traces: Any, /, **format_values: Any
) -> str:
    """Format a prompt with its rendered trace evidence and span count."""
    format_values.setdefault("trace_text", str(traces or "None").strip())
    format_values.setdefault(
        "span_count", len(re.findall(r"(?m)^\[T\d+\]\s", str(traces or "")))
    )
    return template.format(**format_values)


def metric_entity_fields(
    entry: Mapping[str, Any],
    *,
    dataset: str,
    display_entity_name: Any = "",
    pod_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render semantic entity fields from one existing normalized metric entry."""
    entity_name = _text(display_entity_name or entry.get("entity_name", ""))
    scope = _text(entry.get("_metric_scope", "") or entry.get("entity_level", ""))
    service_name = entry.get("service_name", "")
    pod_name = entry.get("pod_name", "")
    node_name = entry.get("node_name", "")
    if entry.get("entity_members"):
        if scope == "service":
            service_name = entity_name
        else:
            pod_name = entity_name
    if dataset in {"aiops2022", "aiops202203"} and scope == "traffic":
        pod_name = entry.get("_entity_match", "") or entity_name
    return semantic_entity_fields(
        dataset=dataset,
        entity_name=entity_name,
        scope=scope,
        service_name=service_name,
        pod_name=pod_name,
        node_name=node_name,
        pod_aliases=pod_aliases,
    )


def semantic_entity_fields(
    *,
    dataset: str,
    entity_name: Any = "",
    scope: Any = "",
    service_name: Any = "",
    pod_name: Any = "",
    node_name: Any = "",
    pod_aliases: Mapping[str, str] | None = None,
) -> str:
    """Render only meaningful entity field names; never emit generic ``entity``."""
    aliases = pod_aliases or {}
    service = _text(service_name)
    pod = alias_nezha_name(pod_name, aliases)
    node = _text(node_name)
    entity = alias_nezha_name(entity_name, aliases)
    parts = []
    if dataset == "aiops2021":
        parts.append(f"service_name={service or entity or 'unknown'}")
    elif dataset == "nezha":
        if _text(scope).lower() == "service":
            parts.append(f"service_name={service or entity or 'unknown'}")
        else:
            parts.append(f"pod_name={pod or entity or 'unknown'}")
        if node:
            parts.append(f"node_name={node}")
    elif dataset in {"aiops2022", "aiops202203"}:
        normalized_scope = _text(scope).lower()
        if normalized_scope == "node" or re.fullmatch(r"node-\d+", entity, re.I):
            parts.append(f"node_name={node or entity or 'unknown'}")
        elif normalized_scope == "service":
            parts.append(f"service_name={service or entity or 'unknown'}")
        else:
            combined = re.fullmatch(r"(?P<node>node-\d+)\.(?P<pod>.+)", entity, re.I)
            if combined:
                parts.extend(
                    (
                        f"node_name={combined.group('node')}",
                        f"pod_name={combined.group('pod')}",
                    )
                )
            else:
                parts.append(f"pod_name={pod or entity or 'unknown'}")
    else:
        if service:
            parts.append(f"service_name={service}")
        if pod:
            parts.append(f"pod_name={pod}")
        if node:
            parts.append(f"node_name={node}")
        if not parts:
            fallback_name = {"node": "node_name", "service": "service_name"}.get(
                _text(scope).lower(), "pod_name"
            )
            parts.append(f"{fallback_name}={entity or 'unknown'}")
    return ", ".join(parts)
