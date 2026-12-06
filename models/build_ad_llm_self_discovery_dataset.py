"""Build self-discovery anomaly-detection SFT datasets."""

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import random
import re
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml
import numpy as np
from tqdm import tqdm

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
    COT_PATTERN_MINING_PROMPT_SELF_DISC,
    COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC,
    INPUT_PROMPT_CANDIDATE_SELF_DISC,
    INPUT_PROMPT_OPTIMIZED_SELF_DISC,
    RATIONALE_PROMPT_OPTIMIZED_SELF_DISC,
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
class ParsedSelfDiscoveryRationale:
    cot_steps: tuple[str, ...]
    analysis_steps: tuple[tuple[int, str], ...]
    predicted_class: str
    predicted_type: str


@dataclass(frozen=True)
class ParsedOptimizedPattern:
    optimized_path: str
    optimized_steps: tuple[str, ...]


@dataclass(frozen=True)
class ParsedFinalSftRationale:
    analysis_steps: tuple[tuple[int, str], ...]
    explanation: str
    predicted_class: str
    predicted_class_text: str
    predicted_type: str


@dataclass(frozen=True)
class ClusterStat:
    """Per-cluster posterior/selection metadata for the multi-cluster selector."""

    cluster_id: int
    size: int
    eligible: int
    counts: tuple[float, float, float]
    raw_mean: float
    posterior_mean: float
    lcb: float
    weight: float
    quota: int
    selected_indices: tuple[int, ...] = ()
    selected_paths: tuple[str, ...] = ()
    selected_scores: tuple[float, ...] = ()
    selected_centrality: tuple[float, ...] = ()
    selected_mmr_relevance: tuple[float, ...] = ()
    selected_max_similarity: tuple[float, ...] = ()


@dataclass(frozen=True)
class CotClusterSelection:
    selected_k: int
    silhouette_score: float | None
    best_cluster_id: int
    best_cluster_mean_score: float
    top_reasoning_paths: tuple[str, ...]
    top_cosine_similarities: tuple[float, ...]
    clusters: tuple[ClusterStat, ...] = ()
    global_score_distribution: tuple[float, float, float] | None = None
    prior_strength: float = 0.0
    posterior_samples: int = 0
    selection_mode: str = "legacy"
    total_paths: int = 0
    quota_beta: float = 0.0
    lcb_margin: float = 0.0
    min_posterior: float = 0.0
    min_lcb: float = 0.0
    mmr_lambda: float = 0.0
    mmr_min_score: float = 0.0
    mmr_relevance_score_weight: float = 0.0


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
SAMPLE_TEST_POSITIVE_WEIGHT = 1
SAMPLE_TEST_NEGATIVE_WEIGHT = 6
SAMPLE_TEST_VARIANT = (
    f"pos{SAMPLE_TEST_POSITIVE_WEIGHT}_neg{SAMPLE_TEST_NEGATIVE_WEIGHT}"
)
FINAL_RATIONALE_RETRY_TEMPERATURES = (0.7, 0.8, 0.9, 1.0, 1.0, 1.0)
RATIONALE_GENERATION_TEMPERATURE = 0.7
RATIONALE_GENERATION_TOP_P = 0.9
RATIONALE_CANDIDATE_COUNT = 4

# Prompt staging. ``DISCOVERY_GENERATION_BATCH_SIZE`` prompts are queued per vLLM call;
# with n=4 candidates that is 4x as many sequences competing for the KV cache, so the
# default is deliberately below the old 128.
DISCOVERY_GENERATION_BATCH_SIZE = int(os.environ.get("DISCOVERY_GENERATION_BATCH_SIZE", "48"))

# Per-stage output budgets. The global MAX_GENERATION_TOKENS (from
# config/llm_context_limits.yaml) is a hard ceiling, not a target: letting a 4-way
# discovery call run to 16k tokens each turns a 3 hour stage into a 20 hour stage.
# In thinking mode a complex sample spends 8k+ tokens on reasoning alone; truncation
# then lands before </think>, so the whole reasoning block is treated as the answer
# (surfacing as "invalid section structure: []"). 8192 measured too small.
DISCOVERY_MAX_NEW_TOKENS = int(os.environ.get("DISCOVERY_MAX_NEW_TOKENS", "16384"))
FINAL_RATIONALE_MAX_NEW_TOKENS = int(os.environ.get("FINAL_RATIONALE_MAX_NEW_TOKENS", "8192"))
PATTERN_MINING_MAX_NEW_TOKENS = int(os.environ.get("PATTERN_MINING_MAX_NEW_TOKENS", "4096"))

# Every generation loop used to retry forever, which silently burned GPUs whenever the
# output format stopped matching the parser. Now they fail loudly instead.
MAX_GENERATION_ATTEMPTS = int(os.environ.get("MAX_GENERATION_ATTEMPTS", "10"))
# CoT Path word cap for the discovery stage. The prompt asks for <= 8 words, but the
# model often writes 10-14 (aiops2022 entity names are long), so a strict 8-word check
# rejects candidates and burns GPU on resampling. Only discovery is relaxed; the global
# path mined in stage 5 is still validated at 8 words (it is the training skeleton).
DISCOVERY_COT_MAX_WORDS = int(os.environ.get("DISCOVERY_COT_MAX_WORDS", "8"))
# Behaviour when retries are exhausted:
#   auto    - continue while failed_ratio <= DISCOVERY_MAX_FAILED_RATIO (default)
#   partial - always continue (keep collected candidates)
#   abort   - always stop
DISCOVERY_ON_FAIL = os.environ.get("DISCOVERY_ON_FAIL", "auto").strip().lower()
if DISCOVERY_ON_FAIL not in {"auto", "abort", "partial"}:
    raise ValueError(
        f"DISCOVERY_ON_FAIL must be auto|abort|partial, got {DISCOVERY_ON_FAIL!r}"
    )
# 2% of 2000 = 40 samples may fall short; above that the template/parser is likely broken
DISCOVERY_MAX_FAILED_RATIO = float(os.environ.get("DISCOVERY_MAX_FAILED_RATIO", "0.02"))
RATIONALE_EMBEDDING_MODEL_PATH = "LLMs/Qwen3-Embedding-8B"
RATIONALE_SIMILARITY_THRESHOLD = 0.85
RATIONALE_EMBEDDING_BATCH_SIZE = 512
RATIONALE_EMBEDDING_MAX_LENGTH = 8192
COT_CLUSTER_MIN_K = 2
COT_CLUSTER_MAX_K = 20
COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE = 2000
COT_CLUSTER_RANDOM_STATE = 42
COT_CLUSTER_TOP_N = 10

# IMP-001: multi-cluster posterior/LCB filtering, quota allocation, and per-cluster MMR.
COT_CLUSTER_SELECTION_MODE = os.environ.get("CLUSTER_SELECTION_MODE", "multi").strip().lower()
COT_CLUSTER_TOTAL_PATHS = int(os.environ.get("CLUSTER_TOTAL_PATHS", "20"))
COT_CLUSTER_QUOTA_BETA = float(os.environ.get("CLUSTER_QUOTA_BETA", "2.0"))
COT_CLUSTER_PRIOR_STRENGTH = float(os.environ.get("CLUSTER_PRIOR_STRENGTH", "20.0"))
COT_CLUSTER_POSTERIOR_SAMPLES = int(os.environ.get("CLUSTER_POSTERIOR_SAMPLES", "4000"))
COT_CLUSTER_MIN_POSTERIOR = float(os.environ.get("CLUSTER_MIN_POSTERIOR", "0.55"))
COT_CLUSTER_MIN_LCB = float(os.environ.get("CLUSTER_MIN_LCB", "0.55"))
COT_CLUSTER_LCB_MARGIN = float(os.environ.get("CLUSTER_LCB_MARGIN", "0.15"))
COT_CLUSTER_MAX_SELECTED = int(os.environ.get("CLUSTER_MAX_SELECTED", "8"))
COT_MMR_LAMBDA = float(os.environ.get("MMR_LAMBDA", "0.7"))
COT_MMR_MIN_SCORE = float(os.environ.get("MMR_MIN_SCORE", "0.5"))
COT_MMR_RELEVANCE_SCORE_WEIGHT = float(
    os.environ.get("MMR_RELEVANCE_SCORE_WEIGHT", "0.7")
)
COT_CLUSTER_SELECTION_SEED = int(os.environ.get("CLUSTER_SELECTION_SEED", "42"))


def default_cluster_selection_config() -> "ClusterSelectionConfig":
    """Build the pipeline default from the env-overridable module constants."""
    return ClusterSelectionConfig(
        mode=COT_CLUSTER_SELECTION_MODE,
        total_paths=COT_CLUSTER_TOTAL_PATHS,
        quota_beta=COT_CLUSTER_QUOTA_BETA,
        prior_strength=COT_CLUSTER_PRIOR_STRENGTH,
        posterior_samples=COT_CLUSTER_POSTERIOR_SAMPLES,
        min_posterior=COT_CLUSTER_MIN_POSTERIOR,
        min_lcb=COT_CLUSTER_MIN_LCB,
        lcb_margin=COT_CLUSTER_LCB_MARGIN,
        max_selected_clusters=COT_CLUSTER_MAX_SELECTED,
        mmr_lambda=COT_MMR_LAMBDA,
        mmr_min_score=COT_MMR_MIN_SCORE,
        mmr_relevance_score_weight=COT_MMR_RELEVANCE_SCORE_WEIGHT,
        selection_seed=COT_CLUSTER_SELECTION_SEED,
    )


@dataclass(frozen=True)
class ClusterSelectionConfig:
    """Configuration for IMP-001 multi-cluster path selection."""

    mode: str = "multi"
    total_paths: int = 20
    quota_beta: float = 2.0
    prior_strength: float = 20.0
    posterior_samples: int = 4000
    min_posterior: float = 0.55
    min_lcb: float = 0.55
    lcb_margin: float = 0.15
    max_selected_clusters: int = 8
    mmr_lambda: float = 0.7
    mmr_min_score: float = 0.5
    mmr_relevance_score_weight: float = 0.7
    selection_seed: int = 42

    def __post_init__(self) -> None:
        if self.mode not in {"multi", "legacy"}:
            raise ValueError(f"cluster selection mode must be multi|legacy, got {self.mode!r}")
        if self.total_paths < 1:
            raise ValueError("total_paths must be >= 1")
        if self.quota_beta < 0.0:
            raise ValueError("quota_beta must be >= 0")
        if self.prior_strength <= 0.0:
            raise ValueError("prior_strength must be > 0")
        if self.posterior_samples < 1:
            raise ValueError("posterior_samples must be >= 1")
        for name, value in (
            ("min_posterior", self.min_posterior),
            ("min_lcb", self.min_lcb),
            ("mmr_lambda", self.mmr_lambda),
            ("mmr_relevance_score_weight", self.mmr_relevance_score_weight),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.lcb_margin < 0.0:
            raise ValueError("lcb_margin must be >= 0")
        if self.max_selected_clusters < -1:
            raise ValueError("max_selected_clusters must be -1 or >= 0")
        if self.mmr_min_score not in {0.0, 0.5, 1.0}:
            raise ValueError("mmr_min_score must be one of 0.0, 0.5, 1.0")
        if self.selection_seed < 0:
            raise ValueError("selection_seed must be >= 0")


def build_model_name_slug(model_path: str) -> str:
    model_name = Path(str(model_path).rstrip("/")).name or str(model_path)
    model_name = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-._")
    return model_name or "unknown-model"


DISTILL_MODEL_NAME = build_model_name_slug(DATASET_LLM_PATH)


def configure_generation_model(model_path: str) -> None:
    """Configure the LLM used by every generation stage and output naming."""
    global DATASET_LLM_PATH, DISTILL_MODEL_NAME

    normalized_path = str(model_path).strip()
    if not normalized_path:
        raise ValueError("Generation model path must not be empty.")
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
    r"CoT\s+Path"
    r"\s*:?\s*"
    r"(?:\*\*)?"
)
RATIONALE_SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:\*\*)?\s*"
    r"([1-4])\.\s*"
    r"(CoT\s+Path|Step-by-step\s+Analysis|Anomaly\s+Detection|Anomaly\s+Type\s+Identification)"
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
FINAL_ANSWER_START_PATTERN = re.compile(
    r"(?is)(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?\s*"
    r"1\.\s*(?:\*\*)?\s*Step-by-step\s+Analysis\s*:?\s*(?:\*\*)?"
)
FINAL_SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:\*\*)?\s*([1-4])\.\s*"
    r"(Step-by-step\s+Analysis|Explanation|Anomaly\s+Detection|Anomaly\s+Type\s+Identification)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
PATTERN_SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*([1-3])\.\s*"
    r"(Pattern\s+Summary|Performance\s+Assessment|Optimized\s+Path)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
BEST_PATH_PATTERN = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*Best\s+Path"
    r"(?:\s*\([^\n]*\))?\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?\s*$"
)
IMPROVEMENT_LOGIC_PATTERN = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*Improvement\s+Logic"
    r"\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?\s*$"
)
TIMESERIES_PLACEHOLDER = "<ts><ts/>"

ACTIVE_SPEC: DatasetBuildSpec
DATASET_TAG: str
PROMPT_MODE: str
ACTIVE_DISCOVERY_PROMPT_TEMPLATE: str
ACTIVE_FINAL_INPUT_PROMPT_TEMPLATE: str
ACTIVE_FINAL_RATIONALE_PROMPT_TEMPLATE: str
CONTEXT_EVIDENCE_DIR: Path
SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH: Path
SAMPLED_TEST_CONTEXT_EVIDENCE_PATH: Path
AD_OUTPUT_DIR: Path
ALLOWED_ANOMALY_TYPES: tuple[str, ...]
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
    test_positive: int = 1,
    test_negative: int = 6,
) -> DatasetBuildSpec:
    global ACTIVE_SPEC
    global DATASET_TAG, PROMPT_MODE
    global SAMPLE_TEST_POSITIVE_WEIGHT, SAMPLE_TEST_NEGATIVE_WEIGHT
    global SAMPLE_TEST_VARIANT
    global ACTIVE_DISCOVERY_PROMPT_TEMPLATE
    global ACTIVE_FINAL_INPUT_PROMPT_TEMPLATE
    global ACTIVE_FINAL_RATIONALE_PROMPT_TEMPLATE
    global CONTEXT_EVIDENCE_DIR
    global SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH
    global SAMPLED_TEST_CONTEXT_EVIDENCE_PATH
    global AD_OUTPUT_DIR
    global ALLOWED_ANOMALY_TYPES
    global ALLOWED_ANOMALY_TYPES_TEXT
    global ANOMALY_TYPE_GUIDANCE

    try:
        spec = BUILD_SPECS[dataset_tag]
    except KeyError as exc:
        allowed = ", ".join(BUILD_SPECS)
        raise ValueError(f"Unknown dataset {dataset_tag!r}; expected one of: {allowed}.") from exc

    discovery_prompt_template = INPUT_PROMPT_CANDIDATE_SELF_DISC.replace(
        "{window_block}", spec.window_block
    )
    final_input_prompt_template = INPUT_PROMPT_OPTIMIZED_SELF_DISC.replace(
        "{window_block}", spec.window_block
    )
    final_rationale_prompt_template = RATIONALE_PROMPT_OPTIMIZED_SELF_DISC.replace(
        "{label_block}", spec.label_block
    ).replace("{window_block}", spec.window_block)

    sample_test_variant = f"pos{test_positive}_neg{test_negative}"
    context_evidence_dir = (
        Path(OUTPUT_BASE_DIR)
        / "data"
        / "context_evidence"
        / f"{spec.dataset_tag}_sampled"
        / sample_test_variant
    )

    ACTIVE_SPEC = spec
    SAMPLE_TEST_POSITIVE_WEIGHT = test_positive
    SAMPLE_TEST_NEGATIVE_WEIGHT = test_negative
    SAMPLE_TEST_VARIANT = sample_test_variant
    DATASET_TAG = spec.dataset_tag
    PROMPT_MODE = "self_disc"
    ACTIVE_DISCOVERY_PROMPT_TEMPLATE = discovery_prompt_template
    ACTIVE_FINAL_INPUT_PROMPT_TEMPLATE = final_input_prompt_template
    ACTIVE_FINAL_RATIONALE_PROMPT_TEMPLATE = final_rationale_prompt_template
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
    ALLOWED_ANOMALY_TYPES = tuple(
        item["name"] for item in spec.anomaly_type_specs
    )
    ALLOWED_ANOMALY_TYPES_TEXT = ", ".join(ALLOWED_ANOMALY_TYPES)
    ANOMALY_TYPE_GUIDANCE = build_anomaly_type_guidance(
        spec.anomaly_type_specs
    )
    return spec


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


def materialize_generation_prompt(sample: Dict[str, Any]) -> str:
    prompt = fill_timeseries_placeholders(
        sample["_rationale_prompt"], sample.get("timeseries") or []
    )
    if TIMESERIES_PLACEHOLDER in prompt:
        raise ValueError("Generation prompt contains an unresolved time-series placeholder.")
    return prompt


def _observed_entities(context_record: Dict[str, Any]) -> str:
    return format_observed_entities(
        context_record.get(ACTIVE_SPEC.observed_source_key)
    )


def _build_prompt_values(
    context_record: Dict[str, Any],
    situation: str,
) -> Dict[str, Any]:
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
    return prompt_values


def _format_evidence_prompt(
    template: str,
    context_record: Dict[str, Any],
    **extra_values: Any,
) -> str:
    prompt_values = _build_prompt_values(
        context_record,
        str(extra_values.pop("situation")),
    )
    prompt_values.update(extra_values)
    return format_prompt_with_traces(
        template,
        context_record.get("traces"),
        **prompt_values,
    )


def build_discovery_prompt(
    context_record: Dict[str, Any],
    situation: str,
) -> str:
    return _format_evidence_prompt(
        ACTIVE_DISCOVERY_PROMPT_TEMPLATE,
        context_record,
        situation=situation,
    )


def build_optimized_analysis_steps(optimized_path: str) -> str:
    steps = parse_cot_path(optimized_path, "Optimized Path")
    return "\n".join(
        f"Step {index}: {step}: ..."
        for index, step in enumerate(steps, start=1)
    )


def build_final_input_prompt(
    context_record: Dict[str, Any],
    situation: str,
    optimized_path: str,
) -> str:
    return _format_evidence_prompt(
        ACTIVE_FINAL_INPUT_PROMPT_TEMPLATE,
        context_record,
        situation=situation,
        optimized_cot_path=optimized_path,
        optimized_analysis_steps=build_optimized_analysis_steps(
            optimized_path
        ),
    )


def build_final_rationale_prompt(
    label_payload: Dict[str, Any],
    context_record: Dict[str, Any],
    situation: str,
    optimized_path: str,
) -> str:
    label_values = {
        "has_anomaly": label_payload.get("has_anomaly"),
        "anomaly_type": label_payload.get("anomaly_type"),
        "failure_type": label_payload.get("failure_type"),
        "anomaly_start": label_payload.get("anomaly_start"),
        "anomaly_end": label_payload.get("anomaly_end"),
    }
    for field_name in ACTIVE_SPEC.label_fields:
        label_values[field_name] = label_payload.get(field_name)
    return _format_evidence_prompt(
        ACTIVE_FINAL_RATIONALE_PROMPT_TEMPLATE,
        context_record,
        situation=situation,
        optimized_cot_path=optimized_path,
        optimized_analysis_steps=build_optimized_analysis_steps(
            optimized_path
        ),
        **label_values,
    )


def build_discovery_sample(
    context_record: Dict[str, Any],
    situation: str,
) -> Dict[str, Any]:
    prompt = build_discovery_prompt(context_record, situation)
    return {
        "input": prompt,
        "output": "",
        "label": build_label_payload(context_record),
        "timeseries": context_record.get("timeseries") or [],
        "_rationale_prompt": prompt,
    }


def build_final_sft_sample(
    context_record: Dict[str, Any],
    situation: str,
    optimized_path: str,
    include_rationale: bool,
) -> Dict[str, Any]:
    label_payload = build_label_payload(context_record)
    sample = {
        "input": build_final_input_prompt(
            context_record,
            situation,
            optimized_path,
        ),
        "output": "",
        "label": label_payload,
        "timeseries": context_record.get("timeseries") or [],
    }
    if include_rationale:
        sample["_rationale_prompt"] = build_final_rationale_prompt(
            label_payload,
            context_record,
            situation,
            optimized_path,
        )
    return sample


def strip_qwen_think_prefix(text: Any) -> str:
    normalized = "" if text is None else str(text)
    if re.search(r"</think>", normalized, flags=re.IGNORECASE):
        normalized = re.split(r"(?i)</think>", normalized)[-1]
    return normalized.strip()


def parse_cot_path(
    path_text: str,
    field_name: str = "CoT Path",
    max_words: int = 8,
) -> tuple[str, ...]:
    normalized_path = str(path_text).strip()
    if normalized_path.startswith("[") and normalized_path.endswith("]"):
        normalized_path = normalized_path[1:-1].strip()

    raw_steps = re.split(r"\s*->\s*", normalized_path)
    if len(raw_steps) < 2:
        raise ValueError(
            f"{field_name} must contain at least two steps separated by ->"
        )
    if any(not step.strip() for step in raw_steps):
        raise ValueError(f"{field_name} contains an empty step")

    steps = tuple(step.strip().rstrip(".").rstrip() for step in raw_steps)
    if any(not step for step in steps):
        raise ValueError(f"{field_name} contains an empty step")
    if any("[" in step or "]" in step or "..." in step for step in steps):
        raise ValueError(f"{field_name} contains an unresolved template placeholder")
    if max_words > 0 and any(len(step.split()) > max_words for step in steps):
        raise ValueError(
            f"each {field_name} step must contain at most {max_words} words"
        )
    return steps


def parse_class_output(section_text: str) -> tuple[str, str]:
    normalized = section_text.strip()
    matches = list(RATIONALE_CLASS_PATTERN.finditer(normalized))
    if len(matches) != 1 or normalized != matches[0].group(0).strip():
        raise ValueError(
            "Anomaly Detection must contain exactly one valid class output"
        )

    class_value = matches[0].group(1).upper()
    class_text = matches[0].group(2).strip()
    expected_class_text = {
        "A": "The window contains a supported anomaly",
        "B": "The window does not contain a supported anomaly",
    }[class_value]
    if class_text != expected_class_text:
        raise ValueError("class letter and class description do not match")
    return class_value, class_text


def parse_type_output(section_text: str) -> str:
    normalized = section_text.strip()
    matches = list(RATIONALE_TYPE_PATTERN.finditer(normalized))
    if len(matches) != 1 or normalized != matches[0].group(0).strip():
        raise ValueError(
            "Anomaly Type Identification must contain exactly one type output"
        )
    return matches[0].group(1)


_TYPE_KEY_STRIP = re.compile(r"[^a-z0-9]+")


def canonicalize_anomaly_type(value: Any) -> str:
    """Normalize the anomaly type written by the model to the canonical form.

    The model often writes ``Pod Failure`` / ``pod_failure`` / ``POD FAILURE``, while
    validation compares strings exactly, so the same sample is retried forever.
    (``POD_FAILURE`` in aiops2022 is the typical victim.)

    Only case/space/hyphen/underscore folding is applied; wrong classes still fail.
    """
    text = str(value or "").strip()
    allowed = (*ALLOWED_ANOMALY_TYPES, "None")
    if text in allowed:
        return text
    target = _TYPE_KEY_STRIP.sub("_", text.lower()).strip("_")
    for candidate in allowed:
        if _TYPE_KEY_STRIP.sub("_", candidate.lower()).strip("_") == target:
            return candidate
    return text


def extract_numbered_sections(
    text: str,
    section_pattern: re.Pattern[str],
    expected_sections: Sequence[tuple[str, str]],
    error_label: str,
) -> Dict[str, str]:
    section_matches = list(section_pattern.finditer(text))
    actual_sections = [
        (match.group(1), re.sub(r"\s+", " ", match.group(2)).lower())
        for match in section_matches
    ]
    if actual_sections != list(expected_sections):
        raise ValueError(f"{error_label}: {actual_sections}")

    contents: Dict[str, str] = {}
    for index, match in enumerate(section_matches):
        section_end = (
            section_matches[index + 1].start()
            if index + 1 < len(section_matches)
            else len(text)
        )
        contents[match.group(1)] = text[match.end():section_end].strip()
    return contents


def parse_analysis_steps(section_text: str) -> tuple[tuple[int, str], ...]:
    step_matches = list(RATIONALE_STEP_PATTERN.finditer(section_text))
    return tuple(
        (
            int(match.group(1)),
            section_text[
                match.end():step_matches[index + 1].start()
                if index + 1 < len(step_matches)
                else len(section_text)
            ].strip(),
        )
        for index, match in enumerate(step_matches)
    )


def normalize_rationale_text(text: Any) -> str:
    normalized = strip_qwen_think_prefix(text)
    match = ANSWER_START_PATTERN.search(normalized)
    if match:
        normalized = normalized[match.start():].strip()
    return normalized


def parse_rationale_text(text: str) -> ParsedSelfDiscoveryRationale:
    section_contents = extract_numbered_sections(
        text,
        RATIONALE_SECTION_PATTERN,
        (
            ("1", "cot path"),
            ("2", "step-by-step analysis"),
            ("3", "anomaly detection"),
            ("4", "anomaly type identification"),
        ),
        "invalid section structure",
    )

    cot_steps = parse_cot_path(
        section_contents["1"], max_words=DISCOVERY_COT_MAX_WORDS
    )

    analysis_steps = parse_analysis_steps(section_contents["2"])

    class_value, _class_text = parse_class_output(section_contents["3"])
    predicted_type = canonicalize_anomaly_type(parse_type_output(section_contents["4"]))

    return ParsedSelfDiscoveryRationale(
        cot_steps=cot_steps,
        analysis_steps=analysis_steps,
        predicted_class=class_value,
        predicted_type=predicted_type,
    )


def validate_rationale(
    parsed: ParsedSelfDiscoveryRationale,
) -> tuple[bool, str]:
    analysis_step_numbers = tuple(number for number, _content in parsed.analysis_steps)
    expected_step_numbers = tuple(range(1, len(parsed.analysis_steps) + 1))
    if analysis_step_numbers != expected_step_numbers:
        return False, f"reasoning steps must be sequential: {list(analysis_step_numbers)}"
    if len(parsed.analysis_steps) < 2:
        return False, "Step-by-step Analysis must contain at least two steps"
    if any(not content for _number, content in parsed.analysis_steps):
        return False, "Step-by-step Analysis contains an empty step"
    if len(parsed.analysis_steps) != len(parsed.cot_steps):
        return False, "CoT Path and Step-by-step Analysis must have the same number of steps"

    allowed_types = (*ALLOWED_ANOMALY_TYPES, "None")
    if parsed.predicted_type not in allowed_types:
        return False, f"anomaly type must be one of: {', '.join(allowed_types)}"
    if parsed.predicted_class == "A" and parsed.predicted_type == "None":
        return False, "class A must identify an allowed anomaly type"
    if parsed.predicted_class == "B" and parsed.predicted_type != "None":
        return False, "class B must use anomaly type None"
    return True, ""


def parse_optimized_pattern(text: Any) -> ParsedOptimizedPattern:
    normalized = strip_qwen_think_prefix(text)
    contents = extract_numbered_sections(
        normalized,
        PATTERN_SECTION_PATTERN,
        (
            ("1", "pattern summary"),
            ("2", "performance assessment"),
            ("3", "optimized path"),
        ),
        "invalid optimized-pattern section structure",
    )

    path_matches = list(BEST_PATH_PATTERN.finditer(contents["3"]))
    if len(path_matches) != 1:
        raise ValueError(f"expected exactly one Best Path, found {len(path_matches)}")
    optimized_steps = parse_cot_path(
        path_matches[0].group(1),
        "Best Path",
    )

    improvement_matches = list(
        IMPROVEMENT_LOGIC_PATTERN.finditer(contents["3"])
    )
    if len(improvement_matches) != 1:
        raise ValueError(
            f"expected exactly one Improvement Logic, found {len(improvement_matches)}"
        )
    if not contents["1"] or not contents["2"]:
        raise ValueError("Pattern Summary and Performance Assessment must be non-empty")

    return ParsedOptimizedPattern(
        optimized_path=" -> ".join(optimized_steps),
        optimized_steps=optimized_steps,
    )


def normalize_final_sft_rationale_text(text: Any) -> str:
    normalized = strip_qwen_think_prefix(text)
    match = FINAL_ANSWER_START_PATTERN.search(normalized)
    if match:
        normalized = normalized[match.start():].strip()
    return normalized


def parse_final_sft_rationale(text: str) -> ParsedFinalSftRationale:
    contents = extract_numbered_sections(
        text,
        FINAL_SECTION_PATTERN,
        (
            ("1", "step-by-step analysis"),
            ("2", "explanation"),
            ("3", "anomaly detection"),
            ("4", "anomaly type identification"),
        ),
        "invalid final SFT section structure",
    )
    analysis_steps = parse_analysis_steps(contents["1"])

    class_value, class_text = parse_class_output(contents["3"])
    predicted_type = canonicalize_anomaly_type(parse_type_output(contents["4"]))

    return ParsedFinalSftRationale(
        analysis_steps=analysis_steps,
        explanation=contents["2"],
        predicted_class=class_value,
        predicted_class_text=class_text,
        predicted_type=predicted_type,
    )


def validate_final_sft_rationale(
    parsed: ParsedFinalSftRationale,
    label_payload: Dict[str, Any],
    optimized_steps: Sequence[str],
) -> tuple[bool, str]:
    step_numbers = tuple(number for number, _content in parsed.analysis_steps)
    expected_numbers = tuple(range(1, len(optimized_steps) + 1))
    if step_numbers != expected_numbers:
        return False, (
            "final reasoning steps must map one-to-one to the Optimized Path: "
            f"expected {list(expected_numbers)}, got {list(step_numbers)}"
        )
    if any(not content for _number, content in parsed.analysis_steps):
        return False, "final rationale contains an empty analysis step"
    for (number, content), optimized_step in zip(parsed.analysis_steps, optimized_steps):
        expected_prefix = optimized_step.rstrip(".").rstrip() + ":"
        if content.startswith("[") or content.endswith("]"):
            return False, f"final rationale Step {number} must not use square brackets"
        if not content.startswith(expected_prefix):
            return False, f"final rationale Step {number} must start with {expected_prefix!r}"
    if not parsed.explanation:
        return False, "final rationale contains an empty Explanation"

    expected_class = "A" if bool(label_payload.get("has_anomaly")) else "B"
    expected_class_text = {
        "A": "The window contains a supported anomaly",
        "B": "The window does not contain a supported anomaly",
    }[expected_class]
    if (
        parsed.predicted_class != expected_class
        or parsed.predicted_class_text != expected_class_text
    ):
        return False, "final anomaly class does not match the ground-truth label"

    expected_type = (
        str(label_payload.get("anomaly_type"))
        if label_payload.get("has_anomaly")
        else "None"
    )
    if parsed.predicted_type != expected_type:
        return False, (
            f"final anomaly type {parsed.predicted_type!r} does not match "
            f"ground truth {expected_type!r}"
        )
    return True, ""


def build_rationale_embedding_text(
    parsed: ParsedSelfDiscoveryRationale,
) -> str:
    """Combine aligned CoT and analysis steps without section headings."""
    return "\n".join(
        f"Step {number}. {cot_step}: {analysis}"
        for cot_step, (number, analysis) in zip(
            parsed.cot_steps,
            parsed.analysis_steps,
        )
    )


def build_cot_path_embedding_text(
    parsed: ParsedSelfDiscoveryRationale,
) -> str:
    """Return one complete CoT path without headings or analysis text."""
    return " -> ".join(parsed.cot_steps)


def score_rationale_candidate(
    parsed: ParsedSelfDiscoveryRationale,
    label_payload: Dict[str, Any],
) -> float:
    """Score a parsed candidate against its ground-truth label."""
    has_anomaly = bool(label_payload.get("has_anomaly"))
    expected_class = "A" if has_anomaly else "B"
    expected_type = (
        str(label_payload.get("anomaly_type"))
        if has_anomaly
        else "None"
    )
    if parsed.predicted_class != expected_class:
        return 0.0
    if parsed.predicted_type != expected_type:
        return 0.5
    return 1.0


def _last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    """Pool the final non-padding token, as required by Qwen3-Embedding."""
    import torch

    if bool((attention_mask[:, -1] == 1).all()):
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_indices = torch.arange(
        last_hidden_states.shape[0],
        device=last_hidden_states.device,
    )
    return last_hidden_states[batch_indices, sequence_lengths]


class RationaleEmbedder:
    """Local Qwen3 embedding runtime, loaded only after rationale generation."""

    def __init__(self, model_path: str, max_length: int) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side="left",
        )
        model_kwargs: Dict[str, Any] = {
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        }
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        self.model = AutoModel.from_pretrained(model_path, **model_kwargs)
        self.model.eval()

    def encode(self, texts: Sequence[str], batch_size: int) -> Any:
        import torch.nn.functional as functional

        embedding_batches = []
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start:start + batch_size])
            tokenized = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            tokenized = {
                key: value.to(self.model.device)
                for key, value in tokenized.items()
            }
            with self._torch.inference_mode():
                outputs = self.model(**tokenized)
                embeddings = _last_token_pool(
                    outputs.last_hidden_state,
                    tokenized["attention_mask"],
                )
                embeddings = functional.normalize(
                    embeddings.float(),
                    p=2,
                    dim=1,
                )
            embedding_batches.append(embeddings.cpu())
        return self._torch.cat(embedding_batches, dim=0)

    def close(self) -> None:
        del self.model
        del self.tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def deduplicate_rationale_candidates(
    candidates: Sequence[ParsedSelfDiscoveryRationale],
    scores: Sequence[float],
    embedder: RationaleEmbedder,
    threshold: float,
    batch_size: int,
    rng: random.Random,
) -> List[ParsedSelfDiscoveryRationale]:
    """Prefer higher scores while randomly breaking ties during deduplication."""
    if len(candidates) != len(scores):
        raise ValueError("candidates and scores must have equal lengths")
    if len(candidates) < 2:
        return list(candidates)

    embedding_texts = [
        build_rationale_embedding_text(candidate)
        for candidate in candidates
    ]
    embeddings = embedder.encode(embedding_texts, batch_size=batch_size)
    similarities = embeddings @ embeddings.T

    candidate_indices = list(range(len(candidates)))
    rng.shuffle(candidate_indices)
    candidate_indices.sort(
        key=lambda candidate_index: float(scores[candidate_index]),
        reverse=True,
    )

    kept_indices: List[int] = []
    for candidate_index in candidate_indices:
        if all(
            float(similarities[candidate_index, kept_index]) <= threshold
            for kept_index in kept_indices
        ):
            kept_indices.append(candidate_index)
    return [candidates[index] for index in sorted(kept_indices)]


def cluster_cot_path_embeddings(
    embeddings: Any,
    distinct_path_count: int,
    min_k: int,
    max_k: int,
    silhouette_sample_size: int,
    random_state: int,
    fixed_k: int | None = None,
) -> tuple[List[int], int, float | None]:
    """Select K by cosine Silhouette (or use ``fixed_k``) and return K-Means labels."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    vectors = embeddings.numpy()
    candidate_count = len(vectors)
    effective_max_k = min(max_k, candidate_count - 1, distinct_path_count)
    if candidate_count < 3 or distinct_path_count < 2 or min_k > effective_max_k:
        return [0] * candidate_count, 1, None

    score_sample_size = min(silhouette_sample_size, candidate_count)
    if fixed_k is not None:
        if fixed_k < 2 or fixed_k > effective_max_k:
            raise ValueError(
                f"fixed_k must be in [2, {effective_max_k}], got {fixed_k}"
            )
        model = KMeans(
            n_clusters=fixed_k,
            n_init=10,
            random_state=random_state,
        )
        labels = model.fit_predict(vectors)
        try:
            score = silhouette_score(
                vectors,
                labels,
                metric="cosine",
                sample_size=(
                    score_sample_size
                    if score_sample_size < candidate_count
                    else None
                ),
                random_state=random_state,
            )
        except ValueError:
            score = None
        shown = "undefined" if score is None else f"{score:.6f}"
        print(f"CoT clustering: fixed K={fixed_k}, silhouette={shown}")
        return [int(label) for label in labels], fixed_k, score

    best_labels = None
    best_k = 0
    best_score = float("-inf")
    for cluster_count in range(min_k, effective_max_k + 1):
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=random_state,
        )
        labels = model.fit_predict(vectors)
        try:
            score = silhouette_score(
                vectors,
                labels,
                metric="cosine",
                sample_size=(
                    score_sample_size
                    if score_sample_size < candidate_count
                    else None
                ),
                random_state=random_state,
            )
        except ValueError:
            continue
        print(f"CoT clustering: K={cluster_count}, silhouette={score:.6f}")
        if score > best_score:
            best_labels = labels.copy()
            best_k = cluster_count
            best_score = float(score)

    if best_labels is None:
        return [0] * candidate_count, 1, None
    return [int(label) for label in best_labels], best_k, best_score


def select_best_cluster_paths(
    embeddings: Any,
    cluster_ids: Sequence[int],
    rationale_scores: Sequence[float],
    cot_path_texts: Sequence[str],
    selected_k: int,
    silhouette_score_value: float | None,
    top_n: int,
) -> CotClusterSelection:
    """Select centroid-nearest paths from the highest-mean-score cluster."""
    item_count = len(cluster_ids)
    if not (
        item_count == len(rationale_scores) == len(cot_path_texts)
    ):
        raise ValueError(
            "cluster IDs, rationale scores, and CoT paths must have equal lengths"
        )
    if item_count == 0:
        return CotClusterSelection(
            selected_k=selected_k,
            silhouette_score=silhouette_score_value,
            best_cluster_id=-1,
            best_cluster_mean_score=0.0,
            top_reasoning_paths=(),
            top_cosine_similarities=(),
        )

    score_totals: Dict[int, float] = {}
    cluster_sizes: Dict[int, int] = {}
    for cluster_id, score in zip(cluster_ids, rationale_scores):
        score_totals[cluster_id] = score_totals.get(cluster_id, 0.0) + float(score)
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1
    cluster_mean_scores = {
        cluster_id: score_totals[cluster_id] / cluster_sizes[cluster_id]
        for cluster_id in score_totals
    }
    best_cluster_id = max(
        cluster_mean_scores,
        key=lambda cluster_id: (
            cluster_mean_scores[cluster_id],
            cluster_sizes[cluster_id],
            -cluster_id,
        ),
    )
    best_member_indices = [
        index
        for index, cluster_id in enumerate(cluster_ids)
        if cluster_id == best_cluster_id
    ]

    centroid = embeddings[best_member_indices].mean(dim=0)
    centroid_norm = centroid.norm(p=2)
    if float(centroid_norm) > 0.0:
        centroid = centroid / centroid_norm
        similarities = [
            float(value) for value in (embeddings @ centroid).tolist()
        ]
    else:
        similarities = [0.0] * item_count

    top_candidate_indices = tuple(
        sorted(
            best_member_indices,
            key=lambda index: (-similarities[index], index),
        )[:top_n]
    )
    return CotClusterSelection(
        selected_k=selected_k,
        silhouette_score=silhouette_score_value,
        best_cluster_id=best_cluster_id,
        best_cluster_mean_score=cluster_mean_scores[best_cluster_id],
        top_reasoning_paths=tuple(
            cot_path_texts[index] for index in top_candidate_indices
        ),
        top_cosine_similarities=tuple(
            similarities[index] for index in top_candidate_indices
        ),
    )


# --------------------------------------------------------------------------- #
# IMP-001: multi-cluster posterior / LCB filtering, quota allocation, and MMR
# --------------------------------------------------------------------------- #
_SCORE_VALUES = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
_SCORE_INDEX = {0.0: 0, 0.5: 1, 1.0: 2}


@dataclass(frozen=True)
class _ClusterPosterior:
    cluster_id: int
    size: int
    eligible: int
    counts: tuple[float, float, float]
    raw_mean: float
    posterior_mean: float
    lcb: float


def _score_index(value: float) -> int:
    key = float(value)
    try:
        return _SCORE_INDEX[key]
    except KeyError as exc:
        raise ValueError(
            f"rationale score must be one of 0.0/0.5/1.0, got {value!r}"
        ) from exc


def compute_cluster_posteriors(
    cluster_ids: Sequence[int],
    rationale_scores: Sequence[float],
    config: ClusterSelectionConfig,
) -> tuple[dict[int, _ClusterPosterior], tuple[float, float, float]]:
    """Dirichlet posterior mean and one-sided 95% LCB per cluster.

    The prior is the global score distribution of the same (deduplicated)
    candidate population. ``PRIOR_FLOOR=0.5`` keeps every Dirichlet parameter
    positive even if a category is absent globally.
    """
    if len(cluster_ids) != len(rationale_scores):
        raise ValueError("cluster IDs and rationale scores must have equal lengths")
    if not cluster_ids:
        return {}, (0.0, 0.0, 0.0)

    score_indices = np.asarray([_score_index(s) for s in rationale_scores], dtype=np.int64)
    cluster_array = np.asarray(cluster_ids, dtype=np.int64)
    global_counts = np.bincount(score_indices, minlength=3).astype(np.float64)
    global_distribution = global_counts / global_counts.sum()
    alpha_prior = config.prior_strength * global_distribution + 0.5

    rng = np.random.default_rng(config.selection_seed)
    stats: dict[int, _ClusterPosterior] = {}
    for cluster_id in sorted(int(c) for c in set(cluster_ids)):
        member_indices = np.flatnonzero(cluster_array == cluster_id)
        counts = np.bincount(
            score_indices[member_indices], minlength=3
        ).astype(np.float64)
        alpha = alpha_prior + counts
        posterior_mean = float((alpha @ _SCORE_VALUES) / alpha.sum())
        draws = rng.dirichlet(alpha, size=config.posterior_samples)
        draw_scores = draws @ _SCORE_VALUES
        lcb = float(np.quantile(draw_scores, 0.05, method="linear"))
        size = int(counts.sum())
        stats[cluster_id] = _ClusterPosterior(
            cluster_id=cluster_id,
            size=size,
            eligible=int(counts[1] + counts[2]),
            counts=tuple(float(v) for v in counts),
            raw_mean=float((counts @ _SCORE_VALUES) / size) if size else 0.0,
            posterior_mean=posterior_mean,
            lcb=lcb,
        )
    return stats, tuple(float(v) for v in global_distribution)


def filter_cluster_stats(
    stats: Mapping[int, _ClusterPosterior],
    config: ClusterSelectionConfig,
) -> list[int]:
    """Apply the absolute and relative LCB filters, with a top-1 fallback."""
    candidates = [cid for cid, stat in stats.items() if stat.eligible > 0]
    if not candidates:
        return []
    max_lcb = max(stats[cid].lcb for cid in candidates)
    threshold = max(config.min_lcb, max_lcb - config.lcb_margin)
    kept = [
        cid
        for cid in candidates
        if stats[cid].posterior_mean >= config.min_posterior
        and stats[cid].lcb >= threshold
    ]
    if not kept:
        kept = [max(candidates, key=lambda cid: (stats[cid].lcb, stats[cid].posterior_mean, -cid))]
        print(
            "[cluster] no cluster passed the posterior/LCB filters; "
            f"falling back to cluster {kept[0]} (LCB={stats[kept[0]].lcb:.4f})"
        )
    kept.sort(key=lambda cid: (-stats[cid].lcb, -stats[cid].posterior_mean, cid))
    if config.max_selected_clusters > 0:
        kept = kept[: config.max_selected_clusters]
    return kept


def allocate_cluster_quotas(
    stats: Mapping[int, _ClusterPosterior],
    kept_ids: Sequence[int],
    config: ClusterSelectionConfig,
) -> dict[int, int]:
    """Allocate integer path quotas: sqrt(eligible) * exp(beta * posterior_mean)."""
    if not kept_ids:
        return {}
    total = config.total_paths
    if total < len(kept_ids):
        selected = list(kept_ids)[:total]
        return {cid: 1 for cid in selected}

    weights = {
        cid: float(np.sqrt(stats[cid].eligible))
        * float(np.exp(config.quota_beta * stats[cid].posterior_mean))
        for cid in kept_ids
    }
    weight_sum = sum(weights.values())
    if weight_sum <= 0.0:
        weights = {cid: 1.0 for cid in kept_ids}
        weight_sum = float(len(kept_ids))
    raw = {cid: total * weights[cid] / weight_sum for cid in kept_ids}

    quotas = {cid: max(1, int(np.floor(raw[cid]))) for cid in kept_ids}
    quotas = {cid: min(quotas[cid], stats[cid].eligible) for cid in kept_ids}
    assigned = sum(quotas.values())

    # Enforce the budget. Reduce from the largest quota when the min-1 rule
    # over-allocated; otherwise add by largest fractional remainder.
    while assigned > total:
        reducible = [cid for cid in kept_ids if quotas[cid] > 1]
        if not reducible:
            break
        cid = max(reducible, key=lambda c: (quotas[c], raw[c], -c))
        quotas[cid] -= 1
        assigned -= 1
    while assigned < total:
        growable = [
            cid for cid in kept_ids if quotas[cid] < stats[cid].eligible
        ]
        if not growable:
            break
        cid = max(
            growable,
            key=lambda c: (raw[c] - quotas[c], weights[c], -c),
        )
        quotas[cid] += 1
        assigned += 1
    if assigned < total:
        print(
            f"[cluster] quota unfilled: assigned {assigned}/{total} "
            "(eligible candidates exhausted)"
        )
    return quotas


def _mmr_select(
    embeddings: np.ndarray,
    member_indices: Sequence[int],
    scores: np.ndarray,
    quota: int,
    config: ClusterSelectionConfig,
    all_scores: Sequence[float],
) -> tuple[list[int], list[float], list[float], list[float], list[float]]:
    """Per-cluster MMR. Returns global indices and per-selection diagnostics."""
    if quota <= 0 or not member_indices:
        return [], [], [], [], []
    member = np.asarray(member_indices, dtype=np.int64)
    eligible = np.asarray(
        [s >= config.mmr_min_score for s in all_scores],
        dtype=bool,
    )[member]
    member = member[eligible]
    if member.size == 0:
        return [], [], [], [], []
    local_scores = np.asarray([all_scores[i] for i in member], dtype=np.float64)
    vectors = embeddings[member]
    centroid = vectors.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 0.0:
        centroid = centroid / norm
        centrality = np.clip(vectors @ centroid, 0.0, 1.0)
    else:
        centrality = np.zeros(member.size, dtype=np.float64)
    relevance = (
        config.mmr_relevance_score_weight * local_scores
        + (1.0 - config.mmr_relevance_score_weight) * centrality
    )
    similarity = np.clip(vectors @ vectors.T, 0.0, 1.0)
    np.fill_diagonal(similarity, 0.0)

    quota = min(int(quota), int(member.size))
    selected: list[int] = []
    selected_scores: list[float] = []
    selected_centrality: list[float] = []
    selected_relevance: list[float] = []
    selected_maxsim: list[float] = []
    available = set(range(member.size))
    while len(selected) < quota and available:
        if not selected:
            pick = max(
                available,
                key=lambda i: (relevance[i], local_scores[i], centrality[i], -i),
            )
            maxsim = 0.0
        else:
            maxsim_all = similarity[:, selected].max(axis=1)
            mmr = config.mmr_lambda * relevance - (1.0 - config.mmr_lambda) * maxsim_all
            pick = max(
                available,
                key=lambda i: (mmr[i], relevance[i], -i),
            )
            maxsim = float(maxsim_all[pick])
        available.remove(pick)
        selected.append(pick)
        selected_scores.append(float(local_scores[pick]))
        selected_centrality.append(float(centrality[pick]))
        selected_relevance.append(float(relevance[pick]))
        selected_maxsim.append(maxsim)
    return (
        [int(member[i]) for i in selected],
        selected_scores,
        selected_centrality,
        selected_relevance,
        selected_maxsim,
    )


def select_cluster_paths(
    embeddings: Any,
    cluster_ids: Sequence[int],
    rationale_scores: Sequence[float],
    cot_path_texts: Sequence[str],
    selected_k: int,
    silhouette_score_value: float | None,
    config: ClusterSelectionConfig,
) -> CotClusterSelection:
    """IMP-001: multi-cluster posterior/LCB selection, quota, and per-cluster MMR."""
    item_count = len(cluster_ids)
    if not (item_count == len(rationale_scores) == len(cot_path_texts)):
        raise ValueError(
            "cluster IDs, rationale scores, and CoT paths must have equal lengths"
        )
    if item_count == 0:
        return CotClusterSelection(
            selected_k=0,
            silhouette_score=silhouette_score_value,
            best_cluster_id=-1,
            best_cluster_mean_score=0.0,
            top_reasoning_paths=(),
            top_cosine_similarities=(),
            selection_mode=config.mode,
            total_paths=config.total_paths,
            quota_beta=config.quota_beta,
            lcb_margin=config.lcb_margin,
            min_posterior=config.min_posterior,
            min_lcb=config.min_lcb,
            mmr_lambda=config.mmr_lambda,
            mmr_min_score=config.mmr_min_score,
            mmr_relevance_score_weight=config.mmr_relevance_score_weight,
            prior_strength=config.prior_strength,
            posterior_samples=config.posterior_samples,
        )

    matrix = np.asarray(embeddings, dtype=np.float32)
    stats, global_distribution = compute_cluster_posteriors(
        cluster_ids, rationale_scores, config
    )
    kept = filter_cluster_stats(stats, config)
    quotas = allocate_cluster_quotas(stats, kept, config)
    cluster_members: dict[int, list[int]] = {cid: [] for cid in kept}
    for index, cluster_id in enumerate(cluster_ids):
        if int(cluster_id) in cluster_members:
            cluster_members[int(cluster_id)].append(index)

    selected_clusters: list[ClusterStat] = []
    top_paths: list[str] = []
    top_centrality: list[float] = []
    for cid in kept:
        indices, selected_scores, centrality, relevance, maxsim = _mmr_select(
            matrix,
            cluster_members[cid],
            np.asarray(rationale_scores, dtype=np.float64),
            quotas.get(cid, 0),
            config,
            rationale_scores,
        )
        selected_paths = tuple(cot_path_texts[i] for i in indices)
        stat = stats[cid]
        selected_clusters.append(
            ClusterStat(
                cluster_id=cid,
                size=stat.size,
                eligible=stat.eligible,
                counts=stat.counts,
                raw_mean=stat.raw_mean,
                posterior_mean=stat.posterior_mean,
                lcb=stat.lcb,
                weight=(
                    float(np.sqrt(stat.eligible))
                    * float(np.exp(config.quota_beta * stat.posterior_mean))
                ),
                quota=int(quotas.get(cid, 0)),
                selected_indices=tuple(indices),
                selected_paths=selected_paths,
                selected_scores=tuple(selected_scores),
                selected_centrality=tuple(centrality),
                selected_mmr_relevance=tuple(relevance),
                selected_max_similarity=tuple(maxsim),
            )
        )
        top_paths.extend(selected_paths)
        top_centrality.extend(centrality)

    best_cid = kept[0] if kept else -1
    selection = CotClusterSelection(
        selected_k=selected_k,
        silhouette_score=silhouette_score_value,
        best_cluster_id=best_cid,
        best_cluster_mean_score=(stats[best_cid].raw_mean if best_cid >= 0 else 0.0),
        top_reasoning_paths=tuple(top_paths),
        top_cosine_similarities=tuple(top_centrality),
        clusters=tuple(selected_clusters),
        global_score_distribution=global_distribution,
        prior_strength=config.prior_strength,
        posterior_samples=config.posterior_samples,
        selection_mode=config.mode,
        total_paths=config.total_paths,
        quota_beta=config.quota_beta,
        lcb_margin=config.lcb_margin,
        min_posterior=config.min_posterior,
        min_lcb=config.min_lcb,
        mmr_lambda=config.mmr_lambda,
        mmr_min_score=config.mmr_min_score,
        mmr_relevance_score_weight=config.mmr_relevance_score_weight,
    )
    print(
        "[cluster] IMP-001 selection: "
        f"K={selected_k}, kept={len(selected_clusters)}, "
        f"paths={len(top_paths)}/{config.total_paths}, beta={config.quota_beta}"
    )
    for stat in selected_clusters:
        print(
            f"  C{stat.cluster_id}: n={stat.size} eligible={stat.eligible} "
            f"raw={stat.raw_mean:.4f} q={stat.posterior_mean:.4f} "
            f"LCB={stat.lcb:.4f} quota={stat.quota} selected={len(stat.selected_paths)}"
        )
    return selection


def analyze_discovery_rationales(
    path: Path,
    model_path: str = RATIONALE_EMBEDDING_MODEL_PATH,
    threshold: float = RATIONALE_SIMILARITY_THRESHOLD,
    batch_size: int = RATIONALE_EMBEDDING_BATCH_SIZE,
    cluster_min_k: int = COT_CLUSTER_MIN_K,
    cluster_max_k: int = COT_CLUSTER_MAX_K,
    silhouette_sample_size: int = COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE,
    cluster_random_state: int = COT_CLUSTER_RANDOM_STATE,
    cluster_top_n: int = COT_CLUSTER_TOP_N,
    cluster_k: int | None = None,
    config: ClusterSelectionConfig | None = None,
) -> CotClusterSelection:
    """Deduplicate, score, cluster, and select representative CoT paths.

    ``config=None`` preserves the legacy single-cluster selection so existing
    scripts keep their behavior. The pipeline passes a multi-cluster config.
    """
    if config is None:
        config = ClusterSelectionConfig(mode="legacy", total_paths=cluster_top_n)
    embedder = RationaleEmbedder(
        model_path=model_path,
        max_length=RATIONALE_EMBEDDING_MAX_LENGTH,
    )
    all_rationale_scores: List[float] = []
    cot_path_texts: List[str] = []
    sample_count = 0
    original_count = 0
    retained_count = 0
    dedup_rng = random.Random(cluster_random_state)
    selection: CotClusterSelection
    try:
        with path.open("rt", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}:{line_number}: {exc}"
                    ) from exc

                candidates = sample.get("rationale_candidates")
                if not isinstance(candidates, list) or not all(
                    isinstance(candidate, str) for candidate in candidates
                ):
                    raise ValueError(
                        f"Expected string-list rationale_candidates in "
                        f"{path}:{line_number}"
                    )
                parsed_candidates = [
                    parse_rationale_text(candidate)
                    for candidate in candidates
                ]
                label_payload = sample.get("label")
                if not isinstance(label_payload, dict):
                    raise ValueError(
                        f"Expected object label in {path}:{line_number}"
                    )
                candidate_scores = [
                    score_rationale_candidate(candidate, label_payload)
                    for candidate in parsed_candidates
                ]
                deduplicated = deduplicate_rationale_candidates(
                    parsed_candidates,
                    candidate_scores,
                    embedder=embedder,
                    threshold=threshold,
                    batch_size=batch_size,
                    rng=dedup_rng,
                )
                all_rationale_scores.extend(
                    score_rationale_candidate(candidate, label_payload)
                    for candidate in deduplicated
                )
                cot_path_texts.extend(
                    build_cot_path_embedding_text(candidate)
                    for candidate in deduplicated
                )

                sample_count += 1
                original_count += len(candidates)
                retained_count += len(deduplicated)
                if sample_count % 100 == 0:
                    print(
                        f"Analyzed {sample_count} discovery samples: "
                        f"retained {retained_count}/{original_count} "
                        "rationale candidates."
                    )

        if cot_path_texts:
            print(
                f"Embedding {len(cot_path_texts)} complete CoT paths "
                "for global clustering."
            )
            cot_path_embeddings = embedder.encode(
                cot_path_texts,
                batch_size=batch_size,
            )
            cluster_ids, selected_k, silhouette = cluster_cot_path_embeddings(
                cot_path_embeddings,
                distinct_path_count=len(set(cot_path_texts)),
                min_k=cluster_min_k,
                max_k=cluster_max_k,
                silhouette_sample_size=silhouette_sample_size,
                random_state=cluster_random_state,
                fixed_k=cluster_k,
            )
            if config.mode == "legacy":
                selection = select_best_cluster_paths(
                    cot_path_embeddings,
                    cluster_ids,
                    all_rationale_scores,
                    cot_path_texts,
                    selected_k=selected_k,
                    silhouette_score_value=silhouette,
                    top_n=config.total_paths,
                )
            else:
                selection = select_cluster_paths(
                    cot_path_embeddings,
                    cluster_ids,
                    all_rationale_scores,
                    cot_path_texts,
                    selected_k=selected_k,
                    silhouette_score_value=silhouette,
                    config=config,
                )
        else:
            if config.mode == "legacy":
                selection = select_best_cluster_paths(
                    embeddings=None,
                    cluster_ids=[],
                    rationale_scores=[],
                    cot_path_texts=[],
                    selected_k=0,
                    silhouette_score_value=None,
                    top_n=config.total_paths,
                )
            else:
                selection = select_cluster_paths(
                    embeddings=np.zeros((0, 0), dtype=np.float32),
                    cluster_ids=[],
                    rationale_scores=[],
                    cot_path_texts=[],
                    selected_k=0,
                    silhouette_score_value=None,
                    config=config,
                )
    finally:
        embedder.close()

    silhouette_text = (
        "undefined"
        if selection.silhouette_score is None
        else f"{selection.silhouette_score:.6f}"
    )
    print(
        f"Discovery rationale analysis finished for {path}: retained "
        f"{retained_count}/{original_count} candidates at cosine threshold "
        f"{threshold}; CoT clusters={selection.selected_k}, "
        f"silhouette={silhouette_text}; best cluster={selection.best_cluster_id}, "
        f"mean score={selection.best_cluster_mean_score:.6f}."
    )
    for rank, (reasoning_path, similarity) in enumerate(
        zip(selection.top_reasoning_paths, selection.top_cosine_similarities),
        start=1,
    ):
        print(f"Top CoT {rank}: cosine={similarity:.6f}; path={reasoning_path}")
    return selection

def build_sampling_params(
    candidate_count: int,
    temperature: float,
    top_p: float = RATIONALE_GENERATION_TOP_P,
    max_tokens: Optional[int] = None,
) -> Any:
    from vllm import SamplingParams
    from utils.llm_utils import MAX_GENERATION_TOKENS

    requested = int(max_tokens or MAX_GENERATION_TOKENS)
    return SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=min(requested, int(MAX_GENERATION_TOKENS)),
        stop_token_ids=[151643, 151645],
        stop=["<|endoftext|>", "<|im_end|>"],
        n=candidate_count,
    )


def _generated_texts(response: Any) -> List[str]:
    if isinstance(response, str):
        return [response]
    if isinstance(response, Sequence):
        return [item for item in response if isinstance(item, str)]
    return []


def parse_and_validate_rationale_candidate(
    generated_text: Any,
) -> tuple[str | None, str]:
    # An empty output and a well-formed-but-unstructured output are different failures:
    #   empty output -> special token in the prompt / stop word hit / immediate EOS
    #   prose        -> the model ignored the required output format
    # Both used to surface as "invalid section structure: []", which is undiagnosable.
    if not isinstance(generated_text, str) or not generated_text.strip():
        return None, "empty generation (stop token hit or immediate EOS)"
    # <think> without </think> means the reasoning was cut off by max_tokens.
    # strip_qwen_think_prefix cannot strip it, so the reasoning becomes the body and
    # the parser reports a confusing "invalid section structure: []".
    if re.search(r"<think>", generated_text, re.IGNORECASE) and not re.search(
        r"</think>", generated_text, re.IGNORECASE
    ):
        return None, (
            "truncated thinking (hit DISCOVERY_MAX_NEW_TOKENS before </think>)"
        )
    normalized_rationale = normalize_rationale_text(generated_text)
    if not normalized_rationale.strip():
        return None, "empty generation after think-prefix stripping"
    try:
        parsed_rationale = parse_rationale_text(normalized_rationale)
    except ValueError as exc:
        return None, f"parse error: {exc}"
    valid, reason = validate_rationale(parsed_rationale)
    if not valid:
        return None, reason
    return normalized_rationale, ""


_DISCOVERY_FAILURE_DUMP: Optional[Path] = None


def discovery_failure_dump_path() -> Path:
    """Path of the failure dump (reused within one process)."""
    global _DISCOVERY_FAILURE_DUMP
    if _DISCOVERY_FAILURE_DUMP is None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        _DISCOVERY_FAILURE_DUMP = Path(AD_OUTPUT_DIR) / (
            f"discovery_failures_{DATASET_TAG}_{DISTILL_MODEL_NAME}_{stamp}.jsonl"
        )
    return _DISCOVERY_FAILURE_DUMP


def describe_failure_dump_path() -> str:
    return str(discovery_failure_dump_path())


def dump_discovery_failures(
    samples: Sequence[Dict[str, Any]],
    pending: Mapping[int, str],
    valid_candidates: Mapping[int, List[str]],
    failure_reasons: Mapping[int, Counter],
    last_reason: Mapping[int, str],
    last_raw: Mapping[int, str],
) -> Path:
    """Write exhausted samples (prompt head + raw output + reason) to jsonl for offline triage.

    The log only prints aggregates; the raw output here is what you need to fix a parser.
    """
    path = discovery_failure_dump_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("at", encoding="utf-8") as handle:
        for idx in sorted(pending):
            sample = samples[idx]
            handle.write(
                json.dumps(
                    {
                        "sample_idx": idx,
                        "valid_candidates": len(valid_candidates.get(idx) or []),
                        "reasons": dict(failure_reasons.get(idx) or {}),
                        "last_failure_reason": last_reason.get(idx, ""),
                        "label": sample.get("label"),
                        "prompt_head": str(sample.get("_rationale_prompt") or "")[:1500],
                        "raw_output_chars": len(last_raw.get(idx) or ""),
                        "last_raw_output": (last_raw.get(idx) or "")[:4000],
                    },
                    ensure_ascii=False,
                )
                + chr(10)
            )
    print(f"[DiscoveryFailures] {len(pending)} failing sample(s) -> {path}")
    return path


def attach_discovery_rationales_to_batch(
    samples: Sequence[Dict[str, Any]],
    llm_client: Any,
    progress_bar: Any = None,
    candidate_progress_bar: Any = None,
    total_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    finalized_samples = list(samples)
    prompts = {
        idx: materialize_generation_prompt(sample)
        for idx, sample in enumerate(finalized_samples)
        if sample.get("_rationale_prompt")
    }
    if prompts and llm_client is None:
        raise ValueError("LLM client is required for discovery generation.")

    valid_candidates: Dict[int, List[str]] = {idx: [] for idx in prompts}
    pending = dict(prompts)
    # Diagnostics: last failure reason and raw output per sample (reason was discarded before)
    failure_reasons: Dict[int, Counter] = {}
    last_failure_reason: Dict[int, str] = {}
    last_raw_output: Dict[int, str] = {}

    retry_count = 0
    while pending:
        groups: Dict[int, List[tuple[int, str]]] = {}
        for idx, prompt in pending.items():
            missing_count = RATIONALE_CANDIDATE_COUNT - len(valid_candidates[idx])
            groups.setdefault(missing_count, []).append((idx, prompt))

        for missing_count, pending_items in sorted(groups.items()):
            sampling_params = build_sampling_params(
                missing_count,
                RATIONALE_GENERATION_TEMPERATURE,
                max_tokens=DISCOVERY_MAX_NEW_TOKENS,
            )
            responses = llm_client.llm_batch_generate(
                [prompt for _idx, prompt in pending_items],
                use_chat_template=True,
                sampling_params=sampling_params,
                show_progress=False,
            )
            for (idx, _prompt), response in zip(pending_items, responses):
                candidate_texts = _generated_texts(response)
                for generated_text in candidate_texts[:missing_count]:
                    candidate, reason = parse_and_validate_rationale_candidate(
                        generated_text
                    )
                    if candidate is not None:
                        valid_candidates[idx].append(candidate)
                        if candidate_progress_bar is not None:
                            candidate_progress_bar.update(1)
                    else:
                        # Aggregate bucket: drop the "parse error:" prefix and keep the concrete reason,
                        # otherwise every parse failure collapses into one "parse error" bucket
                        if ":" in reason:
                            bucket = reason.split(":", 1)[1].strip()
                        else:
                            bucket = reason.strip()
                        bucket = (bucket or "unknown")[:44]
                        failure_reasons.setdefault(idx, Counter())[bucket] += 1
                        last_failure_reason[idx] = reason
                        last_raw_output[idx] = str(generated_text)

        next_pending = {
            idx: prompts[idx]
            for idx in prompts
            if len(valid_candidates[idx]) < RATIONALE_CANDIDATE_COUNT
        }
        completed_count = len(pending) - len(next_pending)
        if progress_bar is not None and completed_count:
            progress_bar.update(completed_count)
        pending = next_pending
        if pending:
            retry_count += 1
            missing_total = sum(
                RATIONALE_CANDIDATE_COUNT - len(valid_candidates[idx])
                for idx in pending
            )
            tqdm.write(
                f"Regenerating {missing_total} invalid or missing discovery "
                f"candidate(s) for {len(pending)} sample(s) "
                f"(retry {retry_count}/{MAX_GENERATION_ATTEMPTS})."
            )
            agg: Counter = Counter()
            for sample_idx in pending:
                agg.update(failure_reasons.get(sample_idx) or {})
            if agg:
                tqdm.write(
                    "  failure reasons: "
                    + ", ".join(f"{name}×{count}" for name, count in agg.most_common(4))
                )
            if retry_count > MAX_GENERATION_ATTEMPTS:
                dump_discovery_failures(
                    finalized_samples, pending, valid_candidates,
                    failure_reasons, last_failure_reason, last_raw_output,
                )
                # The denominator must be the whole dataset (2000), not the current batch (48):
                # otherwise 3 bad samples look like 6.25% instead of 0.15% and abort the run.
                denominator = int(total_samples or len(finalized_samples))
                failed_ratio = len(pending) / max(1, denominator)
                decision = DISCOVERY_ON_FAIL
                if decision == "auto":
                    decision = (
                        "abort"
                        if failed_ratio > DISCOVERY_MAX_FAILED_RATIO
                        else "partial"
                    )
                tqdm.write(
                    f"  failing samples {len(pending)}/{denominator} "
                    f"({failed_ratio:.2%}), policy on_fail={DISCOVERY_ON_FAIL} -> {decision}"
                )
                if decision == "partial":
                    for sample_idx in list(pending):
                        tqdm.write(
                            f"  [partial] giving up on remaining candidates for sample idx={sample_idx}, "
                            f"keeping {len(valid_candidates[sample_idx])}/"
                            f"{RATIONALE_CANDIDATE_COUNT}; "
                            f"reason: {last_failure_reason.get(sample_idx, 'unknown')}"
                        )
                    pending = {}
                    break
                raise RuntimeError(
                    "Discovery generation failed to produce "
                    f"{RATIONALE_CANDIDATE_COUNT} valid candidates after "
                    f"{MAX_GENERATION_ATTEMPTS} retries for {len(pending)}/"
                    f"{denominator} sample(s) ({failed_ratio:.2%} > "
                    f"threshold {DISCOVERY_MAX_FAILED_RATIO:.2%})."
                    + chr(10)
                    + "last reason: "
                    + str([last_failure_reason.get(i, "unknown") for i in list(pending)[:3]])
                    + chr(10)
                    + f"details written to {describe_failure_dump_path()}"
                    + chr(10)
                    + "what to do:"
                    + chr(10)
                    + "  * skip these samples and continue: DISCOVERY_ON_FAIL=partial"
                    + chr(10)
                    + "  * candidates truncated (no </type>): DISCOVERY_MAX_NEW_TOKENS=12288"
                    + chr(10)
                    + "  * allow more retries: MAX_GENERATION_ATTEMPTS=30"
                )

    for idx, candidates in valid_candidates.items():
        finalized_samples[idx]["rationale_candidates"] = candidates
    for sample in finalized_samples:
        sample.pop("_rationale_prompt", None)
    return finalized_samples


def build_pattern_mining_prompt(
    selection: CotClusterSelection,
) -> str:
    if selection.selection_mode != "multi" or not selection.clusters:
        representative_paths = "\n".join(
            f"({index}) {path}"
            for index, path in enumerate(selection.top_reasoning_paths, start=1)
        )
        return COT_PATTERN_MINING_PROMPT_SELF_DISC.format(
            cluster_id=selection.best_cluster_id,
            cluster_rank=1,
            num_clusters=selection.selected_k,
            cluster_mean_score=f"{selection.best_cluster_mean_score:.6f}",
            top_n=len(selection.top_reasoning_paths),
            representative_cot_paths=representative_paths,
        )

    distribution = selection.global_score_distribution or (0.0, 0.0, 0.0)
    global_prior = " / ".join(f"{value:.3f}" for value in distribution)
    cluster_summary = "\n".join(
        f"- C{stat.cluster_id}: n={stat.size}, eligible={stat.eligible}, "
        f"counts(0/0.5/1)={stat.counts[0]:.0f}/{stat.counts[1]:.0f}/{stat.counts[2]:.0f}, "
        f"raw_mean={stat.raw_mean:.4f}, posterior_mean={stat.posterior_mean:.4f}, "
        f"LCB={stat.lcb:.4f}, quota={stat.quota}"
        for stat in selection.clusters
    )
    lines: list[str] = []
    rank = 1
    for stat in selection.clusters:
        for mmr_rank, (path, score, centrality) in enumerate(
            zip(stat.selected_paths, stat.selected_scores, stat.selected_centrality),
            start=1,
        ):
            lines.append(
                f"({rank}) [C{stat.cluster_id} score={score:.1f} "
                f"centrality={centrality:.3f} mmr_rank={mmr_rank}] {path}"
            )
            rank += 1
    return COT_PATTERN_MINING_PROMPT_MULTI_CLUSTER_SELF_DISC.format(
        selected_k=selection.selected_k,
        num_clusters=len(selection.clusters),
        global_prior=global_prior,
        quota_beta=f"{selection.quota_beta:.2f}",
        top_n=len(selection.top_reasoning_paths),
        lcb_margin=f"{selection.lcb_margin:.2f}",
        min_posterior=f"{selection.min_posterior:.2f}",
        min_lcb=f"{selection.min_lcb:.2f}",
        mmr_lambda=f"{selection.mmr_lambda:.2f}",
        mmr_score_weight=f"{selection.mmr_relevance_score_weight:.2f}",
        cluster_summary=cluster_summary,
        representative_cot_paths="\n".join(lines),
    )


def mine_optimized_pattern(
    selection: CotClusterSelection,
    llm_client: Any,
) -> ParsedOptimizedPattern:
    if not selection.top_reasoning_paths:
        raise ValueError("Cannot mine an Optimized Path without representative paths.")
    prompt = build_pattern_mining_prompt(selection)
    failure_reason = "unknown validation failure"
    retry_count = 0
    while True:
        responses = llm_client.llm_batch_generate(
            [prompt],
            use_chat_template=True,
            sampling_params=build_sampling_params(
                1,
                RATIONALE_GENERATION_TEMPERATURE,
                max_tokens=PATTERN_MINING_MAX_NEW_TOKENS,
            ),
            show_progress=False,
        )
        generated = _generated_texts(responses[0] if responses else None)
        if generated:
            try:
                pattern = parse_optimized_pattern(generated[0])
            except ValueError as exc:
                failure_reason = str(exc)
            else:
                print(f"Optimized CoT Path: {pattern.optimized_path}")
                return pattern
        else:
            failure_reason = "LLM returned no pattern-mining output"
        retry_count += 1
        print(
            "Optimized Path validation failed; regenerating "
            f"(retry {retry_count}/{MAX_GENERATION_ATTEMPTS}): {failure_reason}"
        )
        if retry_count > MAX_GENERATION_ATTEMPTS:
            raise RuntimeError(
                "Could not mine a valid optimized CoT path after "
                f"{MAX_GENERATION_ATTEMPTS} attempts: {failure_reason}"
            )


def attach_final_sft_rationales_to_batch(
    samples: Sequence[Dict[str, Any]],
    llm_client: Any,
    optimized_pattern: ParsedOptimizedPattern,
    progress_bar: Any = None,
) -> List[Dict[str, Any]]:
    finalized_samples = list(samples)
    pending = {
        idx: materialize_generation_prompt(sample)
        for idx, sample in enumerate(finalized_samples)
        if sample.get("_rationale_prompt")
    }
    if pending and llm_client is None:
        raise ValueError("LLM client is required for final SFT generation.")

    attempt = 0
    while pending:
        temperature = FINAL_RATIONALE_RETRY_TEMPERATURES[
            min(attempt, len(FINAL_RATIONALE_RETRY_TEMPERATURES) - 1)
        ]
        pending_items = list(pending.items())
        responses = llm_client.llm_batch_generate(
            [prompt for _idx, prompt in pending_items],
            use_chat_template=True,
            sampling_params=build_sampling_params(
                1, temperature, max_tokens=FINAL_RATIONALE_MAX_NEW_TOKENS
            ),
            show_progress=False,
        )
        next_pending: Dict[int, str] = {}
        for (idx, prompt), response in zip(pending_items, responses):
            generated = _generated_texts(response)
            if not generated:
                valid = False
            else:
                normalized = normalize_final_sft_rationale_text(generated[0])
                try:
                    parsed = parse_final_sft_rationale(normalized)
                except ValueError:
                    valid = False
                else:
                    valid, _reason = validate_final_sft_rationale(
                        parsed,
                        finalized_samples[idx].get("label") or {},
                        optimized_pattern.optimized_steps,
                    )
            if valid:
                finalized_samples[idx]["output"] = normalized
            else:
                next_pending[idx] = prompt
        completed_count = len(pending) - len(next_pending)
        if progress_bar is not None and completed_count:
            progress_bar.update(completed_count)
        pending = next_pending
        if pending:
            tqdm.write(
                f"Final SFT rationale validation failed for {len(pending)} "
                f"sample(s); retrying (retry {attempt + 1}/{MAX_GENERATION_ATTEMPTS})."
            )
        attempt += 1
        if pending and attempt > MAX_GENERATION_ATTEMPTS:
            raise RuntimeError(
                f"Could not produce a valid final SFT rationale for "
                f"{len(pending)} sample(s) after {MAX_GENERATION_ATTEMPTS} attempts. "
                f"First failing indices: {sorted(pending)[:10]}."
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



def build_output_path(
    output_dir: Path,
    split_name: str,
    sample_count: int,
    encoding_method: str,
) -> Path:
    file_name = (
        f"{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_"
        f"{sample_count}_{encoding_method}_{split_name}.jsonl"
    )
    return output_dir / file_name


def build_discovery_work_path(sample_count: int) -> Path:
    return AD_OUTPUT_DIR / (
        f".{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_"
        f"{sample_count}_{ENCODING_METHOD}_discovery_work.jsonl.tmp"
    )


def build_discovery_result_path(sample_count: int, result_name: str) -> Path:
    return AD_OUTPUT_DIR / (
        f"{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_"
        f"{sample_count}_{ENCODING_METHOD}_{result_name}.json"
    )


def save_cluster_selection(
    selection: CotClusterSelection,
    sample_count: int,
) -> Path:
    path = build_discovery_result_path(sample_count, "cluster_selection")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "selection_mode": selection.selection_mode,
        "selected_k": selection.selected_k,
        "silhouette_score": selection.silhouette_score,
        "best_cluster_id": selection.best_cluster_id,
        "best_cluster_mean_score": selection.best_cluster_mean_score,
        "top_reasoning_paths": list(selection.top_reasoning_paths),
        "top_cosine_similarities": list(selection.top_cosine_similarities),
        "global_score_distribution": (
            list(selection.global_score_distribution)
            if selection.global_score_distribution is not None
            else None
        ),
        "prior_strength": selection.prior_strength,
        "posterior_samples": selection.posterior_samples,
        "filters": {
            "min_posterior": selection.min_posterior,
            "min_lcb": selection.min_lcb,
            "lcb_margin": selection.lcb_margin,
        },
        "quota": {
            "beta": selection.quota_beta,
            "total_paths": selection.total_paths,
        },
        "mmr": {
            "lambda": selection.mmr_lambda,
            "min_score": selection.mmr_min_score,
            "relevance_score_weight": selection.mmr_relevance_score_weight,
        },
        "clusters": [
            {
                "cluster_id": stat.cluster_id,
                "size": stat.size,
                "eligible": stat.eligible,
                "counts": list(stat.counts),
                "raw_mean": stat.raw_mean,
                "posterior_mean": stat.posterior_mean,
                "lcb": stat.lcb,
                "weight": stat.weight,
                "quota": stat.quota,
                "selected_indices": list(stat.selected_indices),
                "selected_paths": list(stat.selected_paths),
                "selected_scores": list(stat.selected_scores),
                "selected_centrality": list(stat.selected_centrality),
                "selected_mmr_relevance": list(stat.selected_mmr_relevance),
                "selected_max_similarity": list(stat.selected_max_similarity),
            }
            for stat in selection.clusters
        ],
    }
    with path.open("wt", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)
        file_handle.write("\n")
    print(f"Wrote cluster selection to {path}.")
    return path


def save_optimized_pattern(
    pattern: ParsedOptimizedPattern,
    sample_count: int,
) -> Path:
    path = build_discovery_result_path(sample_count, "optimized_pattern")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "optimized_path": pattern.optimized_path,
        "optimized_steps": list(pattern.optimized_steps),
    }
    with path.open("wt", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, ensure_ascii=False, indent=2)
        file_handle.write("\n")
    print(f"Wrote optimized pattern to {path}.")
    return path


def build_temp_output_path(
    output_dir: Path,
    split_name: str,
    encoding_method: str,
    variant: str,
) -> Path:
    file_name = (
        f"{DATASET_TAG}_{PROMPT_MODE}_llm_{DISTILL_MODEL_NAME}_"
        f"{split_name}_{variant}_streaming_{encoding_method}.jsonl.tmp"
    )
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
        print(
            f"Truncating incomplete trailing JSONL data in {path} "
            f"at byte offset {valid_offset}."
        )
        with path.open("ab") as file_handle:
            file_handle.truncate(valid_offset)
    return valid_count


def find_reusable_discovery_dataset(sample_count: int) -> Path | None:
    """Return the completed discovery file when its JSONL content is valid."""
    work_path = build_discovery_work_path(sample_count)
    if not work_path.exists():
        return None

    try:
        samples = load_context_records(work_path)
    except (OSError, ValueError) as exc:
        print(
            f"Discovery working file is not reusable ({exc}); "
            f"regenerating or resuming from the streaming file: {work_path}"
        )
        return None

    candidates_are_valid = all(
        isinstance(sample.get("rationale_candidates"), list)
        and len(sample["rationale_candidates"]) == RATIONALE_CANDIDATE_COUNT
        and all(
            isinstance(candidate, str)
            for candidate in sample["rationale_candidates"]
        )
        for sample in samples
    )
    if len(samples) != sample_count or not candidates_are_valid:
        print(
            f"Discovery working file is incomplete or invalid; expected "
            f"{sample_count} samples with valid rationale candidates. "
            f"Regenerating or resuming from the streaming file: {work_path}"
        )
        return None

    print(
        f"Reusing completed discovery working file {work_path} "
        f"({len(samples)} samples)."
    )
    return work_path


def write_discovery_dataset(
    records: Sequence[Dict[str, Any]],
    situation: str,
    llm_client: Any,
    batch_size: int,
) -> Path:
    work_path = build_discovery_work_path(len(records))
    temp_path = build_temp_output_path(
        AD_OUTPUT_DIR,
        "train",
        ENCODING_METHOD,
        "discovery",
    )
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    existing_count = count_existing_jsonl_samples(temp_path)
    if existing_count > len(records):
        raise RuntimeError(
            f"Discovery temp file has {existing_count} samples, but only "
            f"{len(records)} train records are available: {temp_path}"
        )
    if existing_count:
        print(
            f"Resuming discovery from {temp_path}: skipping "
            f"{existing_count} completed samples."
        )

    written_count = 0
    batch: List[Dict[str, Any]] = []
    mode = "at" if existing_count else "wt"
    with temp_path.open(mode, encoding="utf-8") as file_handle, tqdm(
        total=len(records),
        initial=existing_count,
        desc="Discovery samples",
        unit="sample",
        dynamic_ncols=True,
        position=0,
    ) as progress_bar:
        for record_index, record in enumerate(records):
            if record_index < existing_count:
                continue
            batch.append(build_discovery_sample(record, situation))
            if len(batch) < batch_size:
                continue
            with tqdm(
                total=len(batch) * RATIONALE_CANDIDATE_COUNT,
                desc="Current batch valid candidates",
                unit="candidate",
                dynamic_ncols=True,
                position=1,
                leave=False,
            ) as candidate_progress_bar:
                finalized_batch = attach_discovery_rationales_to_batch(
                    batch,
                    llm_client,
                    progress_bar=progress_bar,
                    candidate_progress_bar=candidate_progress_bar,
                    total_samples=len(records),
                )
            for sample in finalized_batch:
                write_jsonl_sample(file_handle, sample)
                written_count += 1
            batch = []
        if batch:
            with tqdm(
                total=len(batch) * RATIONALE_CANDIDATE_COUNT,
                desc="Current batch valid candidates",
                unit="candidate",
                dynamic_ncols=True,
                position=1,
                leave=False,
            ) as candidate_progress_bar:
                finalized_batch = attach_discovery_rationales_to_batch(
                    batch,
                    llm_client,
                    progress_bar=progress_bar,
                    candidate_progress_bar=candidate_progress_bar,
                    total_samples=len(records),
                )
            for sample in finalized_batch:
                write_jsonl_sample(file_handle, sample)
                written_count += 1

    total_count = existing_count + written_count
    if total_count != len(records):
        raise RuntimeError(
            f"Expected {len(records)} discovery samples, wrote {total_count}."
        )
    temp_path.replace(work_path)
    print(f"Wrote {total_count} discovery samples to working file {work_path}.")
    return work_path


def write_final_split_dataset(
    split_name: str,
    records: Sequence[Dict[str, Any]],
    situation: str,
    optimized_pattern: ParsedOptimizedPattern,
    include_rationale: bool,
    llm_client: Any = None,
    batch_size: int = 1,
) -> Path:
    output_path = build_output_path(
        AD_OUTPUT_DIR,
        split_name,
        len(records),
        ENCODING_METHOD,
    )
    pattern_digest = hashlib.sha256(
        optimized_pattern.optimized_path.encode("utf-8")
    ).hexdigest()[:12]
    temp_path = build_temp_output_path(
        AD_OUTPUT_DIR,
        split_name,
        ENCODING_METHOD,
        f"final_{pattern_digest}",
    )
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    existing_count = count_existing_jsonl_samples(temp_path)
    if existing_count > len(records):
        raise RuntimeError(
            f"Final temp file has {existing_count} samples, but only "
            f"{len(records)} {split_name} records are available: {temp_path}"
        )
    if existing_count:
        print(
            f"Resuming final {split_name} from {temp_path}: skipping "
            f"{existing_count} completed samples."
        )

    written_count = 0
    batch: List[Dict[str, Any]] = []
    mode = "at" if existing_count else "wt"
    progress_context = (
        tqdm(
            total=len(records),
            initial=existing_count,
            desc="Rationalization train samples",
            unit="sample",
            dynamic_ncols=True,
            position=0,
        )
        if include_rationale
        else nullcontext()
    )
    with temp_path.open(mode, encoding="utf-8") as file_handle, (
        progress_context
    ) as progress_bar:
        for record_index, record in enumerate(records):
            if record_index < existing_count:
                continue
            batch.append(
                build_final_sft_sample(
                    record,
                    situation,
                    optimized_pattern.optimized_path,
                    include_rationale,
                )
            )
            if len(batch) < batch_size:
                continue
            finalized = (
                attach_final_sft_rationales_to_batch(
                    batch,
                    llm_client,
                    optimized_pattern,
                    progress_bar=progress_bar,
                )
                if include_rationale
                else list(batch)
            )
            for sample in finalized:
                write_jsonl_sample(file_handle, sample)
                written_count += 1
            batch = []
        if batch:
            finalized = (
                attach_final_sft_rationales_to_batch(
                    batch,
                    llm_client,
                    optimized_pattern,
                    progress_bar=progress_bar,
                )
                if include_rationale
                else list(batch)
            )
            for sample in finalized:
                write_jsonl_sample(file_handle, sample)
                written_count += 1

    total_count = existing_count + written_count
    if total_count != len(records):
        raise RuntimeError(
            f"Expected {len(records)} final {split_name} samples, "
            f"wrote {total_count}."
        )
    temp_path.replace(output_path)
    print(f"Wrote {total_count} final {split_name} samples to {output_path}.")
    return output_path


def run_pipeline(
    embedding_model_path: str = RATIONALE_EMBEDDING_MODEL_PATH,
    similarity_threshold: float = RATIONALE_SIMILARITY_THRESHOLD,
    embedding_batch_size: int = RATIONALE_EMBEDDING_BATCH_SIZE,
    cluster_min_k: int = COT_CLUSTER_MIN_K,
    cluster_max_k: int = COT_CLUSTER_MAX_K,
    silhouette_sample_size: int = COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE,
    cluster_random_state: int = COT_CLUSTER_RANDOM_STATE,
    cluster_top_n: int = COT_CLUSTER_TOP_N,
    cluster_k: int | None = None,
    cluster_config: ClusterSelectionConfig | None = None,
) -> Dict[str, Any]:
    start_time = time.perf_counter()
    if cluster_config is None:
        cluster_config = default_cluster_selection_config()
    train_records = load_context_records(SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH)
    if not train_records:
        raise ValueError("Train context evidence is empty; pattern discovery cannot run.")

    from utils.llm_utils import BATCH_SIZE, LLMClient

    discovery_batch_size = DISCOVERY_GENERATION_BATCH_SIZE
    llm_batch_size = BATCH_SIZE
    llm_client = None
    situation = "microservice"
    print(
        f"Building {DATASET_TAG} {PROMPT_MODE.upper()} dataset from "
        f"{CONTEXT_EVIDENCE_DIR}..."
    )
    print(f"Distillation model: {DISTILL_MODEL_NAME} ({DATASET_LLM_PATH})")
    print(f"Discovery evidence: train={SAMPLED_TRAIN_CONTEXT_EVIDENCE_PATH}")
    print(f"Discovery records: train={len(train_records)}")
    print(
        "Runtime knobs: "
        f"candidates/sample={RATIONALE_CANDIDATE_COUNT} "
        f"batch={DISCOVERY_GENERATION_BATCH_SIZE} "
        f"max_new_tokens={DISCOVERY_MAX_NEW_TOKENS} "
        f"cot_max_words={DISCOVERY_COT_MAX_WORDS} "
        f"max_attempts={MAX_GENERATION_ATTEMPTS} "
        f"on_fail={DISCOVERY_ON_FAIL}(max_ratio={DISCOVERY_MAX_FAILED_RATIO})"
    )
    print(
        "Cluster selection: "
        f"mode={cluster_config.mode} total_paths={cluster_config.total_paths} "
        f"beta={cluster_config.quota_beta} prior={cluster_config.prior_strength} "
        f"lcb_margin={cluster_config.lcb_margin} mmr_lambda={cluster_config.mmr_lambda} "
        f"fixed_k={cluster_k}"
    )

    try:
        # Phase 1a: freely generate candidate paths for each train sample.
        discovery_path = find_reusable_discovery_dataset(len(train_records))
        if discovery_path is None:
            llm_client = LLMClient(
                model_path=DATASET_LLM_PATH,
                engine="vllm",
                batch_size=discovery_batch_size,
            )
            discovery_path = write_discovery_dataset(
                train_records,
                situation,
                llm_client,
                discovery_batch_size,
            )
            llm_client.kill()
            llm_client = None
            gc.collect()

        # Phase 1b: deduplicate, score, globally cluster, and select Top-N paths.
        selection = analyze_discovery_rationales(
            discovery_path,
            model_path=embedding_model_path,
            threshold=similarity_threshold,
            batch_size=embedding_batch_size,
            cluster_min_k=cluster_min_k,
            cluster_max_k=cluster_max_k,
            silhouette_sample_size=silhouette_sample_size,
            cluster_random_state=cluster_random_state,
            cluster_top_n=cluster_top_n,
            cluster_k=cluster_k,
            config=cluster_config,
        )
        save_cluster_selection(selection, len(train_records))

        # Phase 1c: synthesize and strictly parse one global Optimized Path.
        llm_client = LLMClient(
            model_path=DATASET_LLM_PATH,
            engine="vllm",
            batch_size=llm_batch_size,
        )
        optimized_pattern = mine_optimized_pattern(selection, llm_client)
        save_optimized_pattern(optimized_pattern, len(train_records))
        # Phase 2: generate exactly one label-consistent SFT rationale per train sample.
        train_output_path = write_final_split_dataset(
            "train",
            train_records,
            situation,
            optimized_pattern,
            include_rationale=True,
            llm_client=llm_client,
            batch_size=llm_batch_size,
        )
        llm_client.kill()
        llm_client = None
        gc.collect()

        # Test is built only after the global path and final train targets exist.
        test_records = load_context_records(SAMPLED_TEST_CONTEXT_EVIDENCE_PATH)
        test_output_path = write_final_split_dataset(
            "test",
            test_records,
            situation,
            optimized_pattern,
            include_rationale=False,
            llm_client=None,
            batch_size=llm_batch_size,
        )
        print(f"Kept completed discovery working file {discovery_path}.")
        print(f"Total build time: {time.perf_counter() - start_time:.2f}s")
        return {
            "train": train_output_path,
            "test": test_output_path,
            "optimized_pattern": optimized_pattern,
            "cot_cluster_selection": selection,
        }
    finally:
        if llm_client is not None:
            llm_client.kill()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a self-discovery anomaly-detection SFT dataset."
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(BUILD_SPECS),
        required=True,
    )
    parser.add_argument("--test-positive", type=int, default=1)
    parser.add_argument("--test-negative", type=int, default=6)
    parser.add_argument(
        "--embedding-model",
        default=RATIONALE_EMBEDDING_MODEL_PATH,
    )
    parser.add_argument(
        "--generation-model",
        default=DATASET_LLM_PATH,
        help=(
            "Path to the LLM used for discovery candidates, pattern mining, "
            "and final SFT rationale generation."
        ),
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=RATIONALE_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=RATIONALE_EMBEDDING_BATCH_SIZE,
    )
    parser.add_argument("--cluster-min-k", type=int, default=COT_CLUSTER_MIN_K)
    parser.add_argument("--cluster-max-k", type=int, default=COT_CLUSTER_MAX_K)
    parser.add_argument(
        "--silhouette-sample-size",
        type=int,
        default=COT_CLUSTER_SILHOUETTE_SAMPLE_SIZE,
    )
    parser.add_argument(
        "--cluster-random-state",
        type=int,
        default=COT_CLUSTER_RANDOM_STATE,
    )
    parser.add_argument("--cluster-top-n", type=int, default=COT_CLUSTER_TOP_N)
    parser.add_argument(
        "--cluster-selection-mode",
        choices=("multi", "legacy"),
        default=COT_CLUSTER_SELECTION_MODE,
        help="multi: posterior/LCB filtering + quota + MMR; legacy: single best cluster.",
    )
    parser.add_argument("--cluster-total-paths", type=int, default=COT_CLUSTER_TOTAL_PATHS)
    parser.add_argument("--cluster-quota-beta", type=float, default=COT_CLUSTER_QUOTA_BETA)
    parser.add_argument(
        "--cluster-prior-strength", type=float, default=COT_CLUSTER_PRIOR_STRENGTH
    )
    parser.add_argument(
        "--cluster-posterior-samples", type=int, default=COT_CLUSTER_POSTERIOR_SAMPLES
    )
    parser.add_argument(
        "--cluster-min-posterior", type=float, default=COT_CLUSTER_MIN_POSTERIOR
    )
    parser.add_argument("--cluster-min-lcb", type=float, default=COT_CLUSTER_MIN_LCB)
    parser.add_argument("--cluster-lcb-margin", type=float, default=COT_CLUSTER_LCB_MARGIN)
    parser.add_argument(
        "--cluster-max-selected", type=int, default=COT_CLUSTER_MAX_SELECTED
    )
    parser.add_argument("--mmr-lambda", type=float, default=COT_MMR_LAMBDA)
    parser.add_argument("--mmr-min-score", type=float, default=COT_MMR_MIN_SCORE)
    parser.add_argument(
        "--mmr-relevance-score-weight",
        type=float,
        default=COT_MMR_RELEVANCE_SCORE_WEIGHT,
    )
    parser.add_argument(
        "--cluster-selection-seed", type=int, default=COT_CLUSTER_SELECTION_SEED
    )
    parser.add_argument(
        "--cluster-k",
        type=int,
        default=None,
        help="Diagnostic: force K instead of scanning with silhouette.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_generation_model(args.generation_model)
    configure_dataset(
        args.dataset,
        args.test_positive,
        args.test_negative,
    )
    if not -1.0 <= args.similarity_threshold <= 1.0:
        raise ValueError("--similarity-threshold must be between -1 and 1.")
    if args.embedding_batch_size < 1:
        raise ValueError("--embedding-batch-size must be at least 1.")
    if args.cluster_min_k < 2:
        raise ValueError("--cluster-min-k must be at least 2.")
    if args.cluster_max_k < args.cluster_min_k:
        raise ValueError("--cluster-max-k must be at least --cluster-min-k.")
    if args.silhouette_sample_size < 2:
        raise ValueError("--silhouette-sample-size must be at least 2.")
    if args.cluster_top_n < 1:
        raise ValueError("--cluster-top-n must be at least 1.")
    if args.cluster_k is not None and args.cluster_k < 2:
        raise ValueError("--cluster-k must be at least 2.")
    cluster_config = ClusterSelectionConfig(
        mode=args.cluster_selection_mode,
        total_paths=args.cluster_total_paths,
        quota_beta=args.cluster_quota_beta,
        prior_strength=args.cluster_prior_strength,
        posterior_samples=args.cluster_posterior_samples,
        min_posterior=args.cluster_min_posterior,
        min_lcb=args.cluster_min_lcb,
        lcb_margin=args.cluster_lcb_margin,
        max_selected_clusters=args.cluster_max_selected,
        mmr_lambda=args.mmr_lambda,
        mmr_min_score=args.mmr_min_score,
        mmr_relevance_score_weight=args.mmr_relevance_score_weight,
        selection_seed=args.cluster_selection_seed,
    )
    run_pipeline(
        embedding_model_path=args.embedding_model,
        similarity_threshold=args.similarity_threshold,
        embedding_batch_size=args.embedding_batch_size,
        cluster_min_k=args.cluster_min_k,
        cluster_max_k=args.cluster_max_k,
        silhouette_sample_size=args.silhouette_sample_size,
        cluster_random_state=args.cluster_random_state,
        cluster_top_n=args.cluster_top_n,
        cluster_k=args.cluster_k,
        cluster_config=cluster_config,
    )


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
