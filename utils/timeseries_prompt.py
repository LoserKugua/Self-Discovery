"""Shared time-series formatting and prompt materialization (four decimals)."""

import json
from copy import deepcopy
from typing import Any, Mapping, Sequence

TIMESERIES_PLACEHOLDER = "<ts><ts/>"


def format_timeseries_value(value: Any) -> str:
    try:
        text = f"{float(value):.4f}".rstrip("0").rstrip(".")
        return text if text else "0"
    except (TypeError, ValueError):
        return json.dumps(value, ensure_ascii=False)


def format_timeseries(series: Sequence[Any]) -> str:
    return "[" + ",".join(format_timeseries_value(value) for value in series) + "]"


def fill_timeseries_placeholders(prompt: str, timeseries: Sequence[Sequence[Any]]) -> str:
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
        raise ValueError("Prompt placeholder count mismatch and no Metrics block was found.")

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
            f"Prompt placeholder count mismatch: found {len(prompt_parts) - 1} total placeholders "
            f"and {metric_placeholder_count} metric-section placeholders, "
            f"but {len(timeseries)} time series are provided."
        )

    filled_metrics = metrics_text
    for series in timeseries:
        filled_metrics = filled_metrics.replace(TIMESERIES_PLACEHOLDER, format_timeseries(series), 1)
    return prompt[:metrics_body_start] + filled_metrics + suffix


def fill_timeseries_placeholders_strict(
    prompt: str,
    timeseries: Sequence[Any],
    error_prefix: str = "Prompt",
) -> str:
    """Validate one-to-one alignment, then use the shared replacement logic."""
    count = prompt.count(TIMESERIES_PLACEHOLDER)
    if count != len(timeseries):
        raise ValueError(
            f"{error_prefix}: found {count} placeholders but "
            f"{len(timeseries)} time series values."
        )
    return fill_timeseries_placeholders(prompt, timeseries)


def materialize_telemetry_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Fill only metric slots, in order, without mutating the source record.

    The returned record is ready for any skill prompt. Remove the detached
    values after filling so reuse is idempotent and the LLM sees each series
    alongside its metric rather than as a second, unassociated array.
    """
    materialized = deepcopy(dict(record))
    metrics = materialized.get("metrics")
    if metrics is None:
        metrics = ""
    if not isinstance(metrics, str):
        raise ValueError("Telemetry metrics must be text")
    series = materialized.pop("timeseries", None)
    if series is None:
        series = []
    if not isinstance(series, (list, tuple)):
        raise ValueError("Telemetry timeseries must be a list or tuple")
    filled = fill_timeseries_placeholders(metrics, series)
    if "<ts><ts/>" in filled:
        raise ValueError("Telemetry metrics contains an unresolved time-series placeholder")
    if "metrics" in materialized or filled:
        materialized["metrics"] = filled
    return materialized


def render_telemetry_for_prompt(telemetry: Mapping[str, Any] | str) -> str:
    """Use the same metric preprocessing for induction and update prompts."""
    if isinstance(telemetry, str):
        try:
            record = json.loads(telemetry)
        except json.JSONDecodeError:
            record = None
        if isinstance(record, dict):
            telemetry = record
        else:
            if "<ts><ts/>" in telemetry:
                raise ValueError("Telemetry text has placeholders without structured time series")
            return telemetry
    return json.dumps(materialize_telemetry_record(telemetry), ensure_ascii=False, indent=2)
