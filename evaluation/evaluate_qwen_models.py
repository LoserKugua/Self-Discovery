"""Evaluate Qwen models on MindLog anomaly-detection JSONL data."""

import argparse
import json
import logging
import math
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

from utils.metrics import (
    compute_binary_classification_metrics,
    compute_label_accuracy,
    compute_per_label_f1,
)
from utils.logging import build_console_handler
from utils.timeseries_prompt import fill_timeseries_placeholders_strict


DATAGEN_CONFIG_PATH = Path("config/datagen_config.yaml")
CONTEXT_LIMITS_PATH = Path("config/llm_context_limits.yaml")
LOCAL_MODELS_DIR = Path("LLMs")
DEFAULT_DATASET = (
    Path("dataset")
    / "data"
    / "aiops_align"
    / "nezha"
    / "nezha_ad_llm_Qwen3.5-9B_1000_no_test.jsonl"
)


FINAL_CLASS_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?\s*2\.\s*"
    r"(?:\*\*)?\s*Anomaly\s+Detection\s*:?\s*(?:\*\*)?"
    r".*?<class>\s*([AB])\.",
    flags=re.IGNORECASE | re.DOTALL,
)

FINAL_TYPE_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*\*)?\s*3\.\s*"
    r"(?:\*\*)?\s*Anomaly\s+Type\s+Identification\s*:?\s*(?:\*\*)?"
    r".*?<type>\s*([^<>\n]+?)\s*</type>",
    flags=re.IGNORECASE | re.DOTALL,
)
FULL_TASK_MARKER = "3. Anomaly Type Identification:"
CLASS_MARKER = "<class>"
CLASS_PROB_TOPK = 5


ANOMALY_TYPES_BY_DATASET = {
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
    "aiops2021": ("CPU", "DISK", "JVM", "MEMORY", "NETWORK"),
    "aiops202203": ("CPU", "MEMORY", "DISK", "NETWORK", "POD_FAILURE"),
    # POD_FAILURE dropped: see helper/aiops2022_io.py:DROPPED_ANOMALY_TYPES
    "aiops2022": ("CPU", "MEMORY", "DISK", "NETWORK"),
    "aiops2025_7class": (
        "CPU",
        "MEMORY",
        "NETWORK",
        "DISK",
        "JVM",
        "CODE_ERROR",
        "PORT_MISCONFIG",
    ),
    "aiops2025": (
        "CPU",
        "MEMORY",
        "NETWORK",
        "DISK",
        "POD_FAILURE",
        "PORT_MISCONFIG",
        "CODE_ERROR",
        # "JVM;CPU",
        # "JVM;GC",
        # "JVM;EXCEPTION",
        # "JVM;LATENCY",
        "JVM",
    ),
}


def resolve_anomaly_types(dataset_path: str) -> Tuple[str, ...]:
    normalized = dataset_path.lower()
    if "nezha" in normalized:
        dataset_tag = "nezha"
    elif "aiops2025" in normalized:
        dataset_tag = (
            "aiops2025_7class"
            if ("_lib_" in normalized or "7class" in normalized)
            else "aiops2025"
        )
    elif "aiops202203" in normalized:
        dataset_tag = "aiops202203"
    elif "aiops2022" in normalized:
        dataset_tag = "aiops2022"
    elif "aiops2021" in normalized:
        dataset_tag = "aiops2021"
    else:
        raise ValueError(
            f"Cannot determine anomaly types from dataset path: {dataset_path}"
        )
    return ANOMALY_TYPES_BY_DATASET[dataset_tag]


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("rt", encoding="utf-8") as reader:
        value = yaml.safe_load(reader) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


DATAGEN_CONFIG = load_yaml(DATAGEN_CONFIG_PATH)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a local Qwen model on MindLog anomaly detection data."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local model path or directory name under LLMs/.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--anomaly-types",
        default=None,
        help="comma-separated label set; overrides the types inferred from the file name",
    )
    parser.add_argument("--exp", default=None)
    parser.add_argument(
        "--thinking-mode",
        choices=["on", "off"],
        default="on",
        help="Qwen thinking mode: on for zero-shot, off for SFT.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--class-prob",
        action="store_true",
        help=(
            "Record P(class A | A or B) at the final <class> decision from the "
            "generated token logprobs. Needed by library.calibrate; off by default "
            "because it adds a top-k logprob buffer to every generation."
        ),
    )
    parser.add_argument(
        "--class-logprobs",
        type=int,
        default=CLASS_PROB_TOPK,
        help="Top-k candidate tokens kept per generated token when --class-prob is on.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=20261207,
        help=(
            "Sampling seed. Recorded in run_config.json and in every generated row, so "
            "a T>0 run can be reproduced and its seed-to-seed spread measured."
        ),
    )
    parser.add_argument(
        "--rerun-temperature-step",
        type=float,
        default=0.05,
        help="Temperature increase after each invalid-format generation.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=6,
        help=(
            "Maximum regeneration rounds per batch before giving up. The loop used to "
            "retry forever, which happens whenever max_tokens is too small for a "
            "thinking model and the <class>/<type> trailer gets truncated."
        ),
    )
    parser.add_argument(
        "--keep-invalid",
        action="store_true",
        help=(
            "After --max-rounds, keep the last answer of a sample that still has no "
            "parseable trailer instead of failing the run. A missing <class> is scored "
            "as no anomaly."
        ),
    )
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=float(DATAGEN_CONFIG.get("gpu_memory_utilization", 0.95)),
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
    )
    return parser.parse_args()


def sanitize_name(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z._-]+", "-", value).strip("-") or "experiment"


def resolve_model_path(requested_model: Optional[str]) -> str:
    candidate = str(
        requested_model or DATAGEN_CONFIG.get("dataset_llm_path") or ""
    ).strip()
    if not candidate:
        raise ValueError("No model was provided and dataset_llm_path is empty.")

    path = Path(candidate).expanduser()
    if not path.is_absolute() and not path.exists():
        local_path = LOCAL_MODELS_DIR / candidate
        if local_path.exists():
            path = local_path

    if path.exists():
        if (path / "config.json").exists():
            return str(path.resolve())
        children = [
            child
            for child in path.iterdir()
            if child.is_dir() and (child / "config.json").exists()
        ]
        if len(children) == 1:
            return str(children[0].resolve())
        if len(children) > 1:
            raise ValueError(
                f"Model directory contains multiple model children: {path}"
            )
    return candidate


def resolve_context_limits(
    model_path: str,
    max_model_len: Optional[int],
    max_tokens: Optional[int],
) -> Tuple[int, int]:
    config = load_yaml(CONTEXT_LIMITS_PATH)
    defaults = config.get("defaults") or {}
    models = config.get("models") or {}
    model_name = Path(model_path).name
    selected = models.get(model_name) or defaults

    resolved_model_len = max_model_len or selected.get("max_model_len")
    resolved_tokens = max_tokens or selected.get("max_generation_tokens")
    if not resolved_model_len or not resolved_tokens:
        raise ValueError(
            f"Missing context limits for model {model_name} in {CONTEXT_LIMITS_PATH}."
        )
    return int(resolved_model_len), int(resolved_tokens)


def configure_visible_gpus() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        configured = DATAGEN_CONFIG.get("gpu_ids")
        if configured:
            visible = ",".join(str(item) for item in configured)
            os.environ["CUDA_VISIBLE_DEVICES"] = visible

    visible_count = len([item for item in visible.split(",") if item.strip()])
    if visible_count == 0:
        visible_count = int(DATAGEN_CONFIG.get("num_gpus", 1))

    # If CUDA_VISIBLE_DEVICES lists 2 devices but only 1 is usable (instance shrunk or
    # a card was taken), counting commas yields TP=2 and vLLM refuses to start:
    #   Value error, World size (2) is larger than the number of available GPUs (1)
    # so trust the device count reported by torch instead.
    try:
        import torch

        available = int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        available = 0
    if available > 0 and visible_count > available:
        print(
            f"[warn] CUDA_VISIBLE_DEVICES lists {visible_count} GPU(s) "
            f"but only {available} usable -> using TP={available}"
        )
        visible_count = available

    requested_tp = int(DATAGEN_CONFIG.get("gpu_per_model", visible_count))
    resolved_tp = max(1, min(requested_tp, visible_count))
    print(f"[info] resolved tensor_parallel_size={resolved_tp} "
          f"(requested={requested_tp}, visible={visible_count})")
    return resolved_tp


def build_output_dir(args: argparse.Namespace) -> Path:
    requested_model_name = Path(args.model or args.model_path).name
    if "-merged-" in requested_model_name:
        base_model, trained_name = requested_model_name.split("-merged-", 1)
        model_name = f"merged-{base_model}-{trained_name}"
    else:
        base_model = requested_model_name
        model_name = requested_model_name

    dataset_path = Path(args.dataset)
    dataset_name = dataset_path.stem
    dataset_name = dataset_name.replace(f"_llm_{base_model}", "", 1)
    sample_variant = dataset_path.parent.name
    if re.fullmatch(r"pos\d+_neg\d+", sample_variant):
        dataset_name = f"{dataset_name}_{sample_variant}"
    model_name = sanitize_name(model_name)
    dataset_name = sanitize_name(dataset_name)
    exp_name = args.exp or f"{model_name}_{dataset_name}"
    output_dir = Path("results") / "zero-shot" / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    args.exp_name = exp_name
    return output_dir


def configure_logging(output_dir: Path) -> Path:
    timestamp = datetime.now().astimezone().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )
    log_path = output_dir / f"run_{timestamp}.log"
    file_handler = logging.FileHandler(
        log_path,
        mode="w",
        encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[build_console_handler(), file_handler],
        force=True,
    )
    return log_path


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("rt", encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(sample, dict):
                raise ValueError(f"{path}:{line_no}: each row must be a JSON object.")
            if "input" not in sample or "timeseries" not in sample or "label" not in sample:
                raise ValueError(
                    f"{path}:{line_no}: required fields are input, timeseries, and label."
                )
            label = sample["label"]
            if not isinstance(label, dict) or not isinstance(
                label.get("has_anomaly"), bool
            ):
                raise ValueError(
                    f"{path}:{line_no}: label.has_anomaly must be a boolean."
                )
            records.append(sample)
    if not records:
        raise ValueError(f"Dataset is empty: {path}")
    return records


def build_prompt(sample: Dict[str, Any], index: int) -> str:
    return fill_timeseries_placeholders_strict(
        str(sample["input"]),
        sample["timeseries"],
        error_prefix=f"Dataset index {index}",
    )


def normalize_token_ids(token_ids: Any) -> List[int]:
    if hasattr(token_ids, "get"):
        token_ids = token_ids["input_ids"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return [int(token_id) for token_id in token_ids]


def build_chat_token_ids(
    tokenizer: Any,
    prompt: str,
    thinking_mode: str,
    system: str = "",
) -> List[int]:
    messages = []
    if str(system or "").strip():
        messages.append({"role": "system", "content": str(system)})
    messages.append({"role": "user", "content": prompt})
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking_mode == "on",
    )
    return normalize_token_ids(token_ids)


def decode_chat_token_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    decoder = getattr(tokenizer, "tokenizer", tokenizer)
    try:
        return str(
            decoder.decode(
                token_ids,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        return str(decoder.decode(token_ids, skip_special_tokens=False))


def build_saved_label(sample: Dict[str, Any]) -> Dict[str, Any]:
    label = sample["label"]
    return {
        "has_anomaly": label.get("has_anomaly"),
        "affected_pod": label.get("affected_pod"),
        "anomaly_type": label.get("anomaly_type"),
        "failure_type": label.get("failure_type"),
    }


def normalize_reasoning_output(text: str) -> str:
    value = str(text or "")
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[-1]
    return value.strip()


def extract_ad_prediction(text: str) -> Optional[bool]:
    match = FINAL_CLASS_PATTERN.search(normalize_reasoning_output(text))
    if not match:
        return None
    return match.group(1).upper() == "A"


def extract_anomaly_type_prediction(text: str) -> Optional[str]:
    match = FINAL_TYPE_PATTERN.search(normalize_reasoning_output(text))
    if not match:
        return None
    value = match.group(1).strip().rstrip(".").strip().upper()
    if not value:
        return None
    return "None" if value == "NONE" else value


def format_log_value(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def save_generated_answers(
    output_dir: Path,
    generated_by_idx: Dict[int, Dict[str, Any]],
) -> None:
    values = [generated_by_idx[idx] for idx in sorted(generated_by_idx)]
    with (output_dir / "generated_answer.json").open(
        "wt", encoding="utf-8"
    ) as writer:
        json.dump(values, writer, ensure_ascii=False, indent=2)


def save_run_log(
    log_path: Path,
    wrong_predictions: Sequence[Dict[str, Any]],
    result: Dict[str, Any],
) -> None:
    logging.shutdown()
    with log_path.open("at", encoding="utf-8") as writer:
        writer.write("\n[WRONG PREDICTIONS]\n\n")
        for generated in wrong_predictions:
            label = generated["label"]
            raw_response = str(generated.get("raw_response") or "")
            predicted_anomaly = extract_ad_prediction(raw_response)
            predicted_type = extract_anomaly_type_prediction(raw_response)
            writer.write(
                f"PREDICTED_HAS_ANOMALY: {format_log_value(predicted_anomaly)}\n"
            )
            if "anomaly_type_accuracy" in result:
                writer.write(
                    f"PREDICTED_ANOMALY_TYPE: {format_log_value(predicted_type)}\n"
                )
            writer.write(
                f"HAS_ANOMALY: {format_log_value(label.get('has_anomaly'))}\n"
                f"AFFECTED_POD: {format_log_value(label.get('affected_pod'))}\n"
                f"ANOMALY_TYPE: {format_log_value(label.get('anomaly_type'))}\n"
                f"FAILURE_TYPE: {format_log_value(label.get('failure_type'))}\n"
                "INPUT:\n"
            )
            input_text = str(generated.get("question_text") or "")
            writer.write(input_text)
            if not input_text.endswith("\n"):
                writer.write("\n")
            writer.write("\nOUTPUT:\n")
            writer.write(raw_response)
            if not raw_response.endswith("\n"):
                writer.write("\n")
            writer.write("-" * 80 + "\n\n")

        writer.write("[RESULT]\n")
        json.dump(result, writer, ensure_ascii=False, indent=2)
        writer.write("\n")


def save_run_config(
    output_dir: Path,
    args: argparse.Namespace,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    values = {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }
    if extra:
        values.update(extra)
    with (output_dir / "run_config.json").open("wt", encoding="utf-8") as writer:
        json.dump(values, writer, ensure_ascii=False, indent=2)


def save_result(output_dir: Path, result: Dict[str, Any]) -> None:
    with (output_dir / "result.json").open("wt", encoding="utf-8") as writer:
        json.dump(result, writer, ensure_ascii=False, indent=2)
    (output_dir / "detailed_result.json").unlink(missing_ok=True)


def add_timing_metadata(
    result: Dict[str, Any],
    *,
    started_at: datetime,
    started_clock: float,
    inference_elapsed_seconds: float,
) -> None:
    result.update(
        {
            "run_started_at": started_at.isoformat(timespec="seconds"),
            "run_finished_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "run_elapsed_seconds": round(time.monotonic() - started_clock, 3),
            "inference_elapsed_seconds": round(inference_elapsed_seconds, 3),
        }
    )


def log_result_summary(result: Dict[str, Any]) -> None:
    logging.info(
        "Result: accuracy=%.4f precision=%.4f recall=%.4f f1=%.4f",
        result["accuracy"],
        result["precision"],
        result["recall"],
        result["f1"],
    )
    logging.info(
        "Format retries: samples=%s attempts=%s",
        result["format_retry_samples"],
        result["format_retry_attempts"],
    )
    if "anomaly_type_accuracy" in result:
        per_type_f1_text = " ".join(
            f"{label}_f1={score:.4f}"
            for label, score in result["anomaly_type_f1"].items()
        )
        logging.info(
            "Anomaly type (label anomalies only): total=%s accuracy=%s "
            "%s macro_f1=%.4f",
            result["anomaly_type_total"],
            result["anomaly_type_accuracy"],
            per_type_f1_text,
            result["anomaly_type_macro_f1"],
        )
        logging.info(
            "Illegal anomaly types: count=%s by_label=%s",
            result.get("illegal_type_count", 0),
            result.get("illegal_type_counts") or {},
        )


def _decoded_piece(entry: Any) -> Optional[str]:
    value = getattr(entry, "decoded_token", None)
    return value if isinstance(value, str) else None


def class_probability(
    raw_text: str,
    token_logprobs: Optional[Sequence[Dict[int, Any]]],
) -> Optional[float]:
    """``P(class A | A or B)`` at the final ``<class>`` decision.

    The class letter is often fused into the marker token (``">A"``), so this
    reconstructs the generated text from the recorded tokens, locates the character
    position after the last ``<class>``, and reads the candidate distribution of the
    token that covers it. Candidate texts are compared at the same absolute character
    offset, which makes the match independent of how BPE split the marker.

    Returns ``None`` when the marker or the candidate distribution cannot be located.
    A missing value is data, not zero: the caller must not silently treat it as NORMAL.
    """
    if not token_logprobs:
        return None
    entries: List[Dict[int, Any]] = []
    pieces: List[str] = []
    for entry in token_logprobs:
        if not entry:
            return None
        chosen = max(entry.values(), key=lambda item: item.logprob)
        piece = _decoded_piece(chosen)
        if piece is None:
            return None
        entries.append(entry)
        pieces.append(piece)
    # The reconstruction is the authority; raw_text is the fallback for a fixture whose
    # decoded pieces are unavailable or empty.
    text = "".join(pieces) or str(raw_text or "")
    marker = text.rfind(CLASS_MARKER)
    if marker < 0:
        return None
    position = marker + len(CLASS_MARKER)
    while position < len(text) and text[position].isspace():
        position += 1
    if position >= len(text) or text[position].upper() not in ("A", "B"):
        return None

    offset = 0
    for entry, piece in zip(entries, pieces):
        if offset <= position < offset + len(piece):
            prefix = text[:offset]
            prob_a = 0.0
            prob_b = 0.0
            for candidate in entry.values():
                candidate_text = _decoded_piece(candidate)
                if candidate_text is None:
                    continue
                absolute = prefix + candidate_text
                if position >= len(absolute):
                    continue
                letter = absolute[position].upper()
                probability = math.exp(float(candidate.logprob))
                if letter == "A":
                    prob_a += probability
                elif letter == "B":
                    prob_b += probability
            total = prob_a + prob_b
            if total <= 0.0:
                return None
            return prob_a / total
        offset += len(piece)
    return None


def generate_texts(
    llm: Any,
    token_batches: Sequence[List[int]],
    params: Any,
    class_prob: bool = False,
) -> List[Tuple[str, int, Optional[float]]]:
    outputs = llm.generate(
        [{"prompt_token_ids": token_ids} for token_ids in token_batches],
        params,
        use_tqdm=False,
    )
    results: List[Tuple[str, int, Optional[float]]] = []
    for request in outputs:
        output = request.outputs[0]
        probability = (
            class_probability(output.text, output.logprobs) if class_prob else None
        )
        results.append((output.text, len(output.token_ids), probability))
    return results


def resolve_engine_flags(config: Dict[str, Any]) -> Dict[str, Any]:
    """vLLM engine flags; keep in sync with utils/llm_utils.py.

    - disable_custom_all_reduce: on sm_120 over PCIe the built-in all-reduce crashes
        during CUDA graph capture (custom_all_reduce.cuh:166 'invalid argument')
    - enforce_eager: last-resort switch that skips CUDA graph capture
    """
    raw = config.get("disable_custom_all_reduce", True)
    if isinstance(raw, str):
        disable_car = raw.strip().lower() not in {"false", "0", "no", "off"}
    else:
        disable_car = bool(raw)
    return {
        "disable_custom_all_reduce": disable_car,
        "enforce_eager": bool(config.get("enforce_eager", False)),
    }


def generate_answers(
    dataset: Sequence[Dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
    evaluate_anomaly_type: bool,
) -> Tuple[Dict[int, Dict[str, Any]], float]:
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=False,
    )
    prompts = [
        build_prompt(sample, idx) for idx, sample in enumerate(dataset)
    ]
    token_ids = [
        build_chat_token_ids(
            tokenizer,
            prompt,
            args.thinking_mode,
            system=str(sample.get("system") or ""),
        )
        for prompt, sample in zip(prompts, dataset)
    ]
    question_texts = [
        decode_chat_token_ids(tokenizer, ids) for ids in token_ids
    ]

    input_limit = args.max_model_len - args.max_tokens
    oversized = [
        (idx, len(ids))
        for idx, ids in enumerate(token_ids)
        if len(ids) > input_limit
    ]
    if oversized:
        raise ValueError(
            f"{len(oversized)} prompts exceed the {input_limit}-token input limit "
            f"(max_model_len={args.max_model_len} - max_tokens={args.max_tokens}); "
            f"first examples: {oversized[:10]}. Refusing to truncate evaluation "
            "evidence: raise max_model_len for this model in "
            "config/llm_context_limits.yaml or lower --max-tokens."
        )

    logging.info(
        "Loading vLLM model=%s tensor_parallel_size=%s max_model_len=%s",
        args.model_path,
        args.tensor_parallel_size,
        args.max_model_len,
    )
    engine_flags = resolve_engine_flags(DATAGEN_CONFIG)
    logging.info("vLLM engine flags: %s", engine_flags)
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_num_seqs=max(1, args.batch_size),
        **engine_flags,
    )

    generated_by_idx: Dict[int, Dict[str, Any]] = {}
    inference_elapsed_seconds = 0.0
    for start in tqdm(
        range(0, len(dataset), max(1, args.batch_size)),
        desc="Generating",
    ):
        batch_indices = list(
            range(start, min(start + max(1, args.batch_size), len(dataset)))
        )
        pending = list(range(len(batch_indices)))
        attempts = [0] * len(batch_indices)
        final_raw = [""] * len(batch_indices)
        final_response = [""] * len(batch_indices)
        final_token_counts = [0] * len(batch_indices)
        final_class_prob: List[Optional[float]] = [None] * len(batch_indices)
        final_temperature = [0.0] * len(batch_indices)
        final_seed = [0] * len(batch_indices)
        last_invalid: Dict[int, Tuple[Any, ...]] = {}
        rerun_round = 0

        while pending:
            temperature = min(
                1.0,
                args.temperature + rerun_round * args.rerun_temperature_step,
            )
            # Greedy decoding has no nucleus to sample from: top_p/top_k must be the
            # no-op values, otherwise T=0 still filters logits.
            greedy = temperature == 0.0
            params = SamplingParams(
                max_tokens=args.max_tokens,
                skip_special_tokens=False,
                top_p=1.0 if greedy else args.top_p,
                temperature=temperature,
                top_k=-1 if greedy else args.top_k,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed + rerun_round,
                logprobs=args.class_logprobs if args.class_prob else None,
                n=1,
            )
            pending_tokens = [
                token_ids[batch_indices[position]] for position in pending
            ]
            inference_started_clock = time.monotonic()
            results = generate_texts(
                llm, pending_tokens, params, class_prob=args.class_prob
            )
            inference_elapsed_seconds += time.monotonic() - inference_started_clock
            next_pending: List[int] = []

            for position, (raw_text, token_count, prob) in zip(pending, results):
                attempts[position] += 1
                response = normalize_reasoning_output(raw_text)
                predicted_has_anomaly = extract_ad_prediction(response)
                predicted_type = (
                    extract_anomaly_type_prediction(response)
                    if evaluate_anomaly_type
                    else None
                )
                if predicted_has_anomaly is None or (
                    evaluate_anomaly_type and predicted_type is None
                ):
                    next_pending.append(position)
                    last_invalid[position] = (
                        raw_text, response, token_count, prob, temperature,
                        args.seed + rerun_round,
                    )
                else:
                    final_raw[position] = raw_text
                    final_response[position] = response
                    final_token_counts[position] = token_count
                    final_class_prob[position] = prob
                    # The sampling conditions of the accepted answer, not the ones the
                    # run started with: a retry raises the temperature by 0.05.
                    final_temperature[position] = temperature
                    final_seed[position] = args.seed + rerun_round

            if next_pending:
                logging.warning(
                    "Batch %s: %s/%s outputs have invalid format; retrying "
                    "round %s at temperature %.3f.",
                    start // max(1, args.batch_size),
                    len(next_pending),
                    len(batch_indices),
                    rerun_round + 1,
                    min(
                        1.0,
                        args.temperature
                        + (rerun_round + 1) * args.rerun_temperature_step,
                    ),
                )
            pending = next_pending
            rerun_round += 1
            if pending and rerun_round >= max(1, args.max_rounds):
                if args.keep_invalid:
                    for position in pending:
                        (
                            final_raw[position], final_response[position],
                            final_token_counts[position], final_class_prob[position],
                            final_temperature[position], final_seed[position],
                        ) = last_invalid[position]
                    logging.warning(
                        "Keeping %s unparseable answer(s) after %s rounds.",
                        len(pending), args.max_rounds,
                    )
                    break
                raise RuntimeError(
                    f"Batch starting at index {start}: {len(pending)} sample(s) still "
                    f"produce an unparseable <class>/<type> trailer after "
                    f"{args.max_rounds} rounds. Raise --max-tokens (currently "
                    f"{args.max_tokens}) so the reasoning trace is not truncated, or "
                    f"align --thinking-mode with the SFT target format."
                )

        for position, idx in enumerate(batch_indices):
            generated_by_idx[idx] = {
                "idx": idx,
                "label": build_saved_label(dataset[idx]),
                "question_text": question_texts[idx],
                "response": final_response[position],
                "raw_response": final_raw[position],
                "attempt_count": attempts[position],
                "num_tokens": final_token_counts[position],
                "class_prob": final_class_prob[position],
                "sampling_temperature": final_temperature[position],
                "sampling_seed": final_seed[position],
            }
        save_generated_answers(output_dir, generated_by_idx)

    del llm
    return generated_by_idx, inference_elapsed_seconds


def compute_detection_metrics(
    dataset: Sequence[Dict[str, Any]],
    generated_by_idx: Dict[int, Dict[str, Any]],
    predictions: Sequence[Tuple[bool, Optional[str]]],
    retry_counts: Sequence[int],
    evaluate_anomaly_type: bool,
    anomaly_types: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if len(predictions) != len(dataset) or len(retry_counts) != len(dataset):
        raise ValueError(
            "Predictions and retry counts must match dataset length."
        )
    missing = [idx for idx in range(len(dataset)) if idx not in generated_by_idx]
    if missing:
        raise ValueError(f"Missing generated answers: {missing[:20]}")

    tp = fp = fn = tn = 0
    type_groundtruth_labels: List[str] = []
    type_predicted_labels: List[Optional[str]] = []
    wrong_predictions: List[Dict[str, Any]] = []
    for idx, sample in enumerate(dataset):
        groundtruth = bool(sample["label"]["has_anomaly"])
        prediction, type_prediction = predictions[idx]
        if groundtruth and prediction:
            tp += 1
        elif not groundtruth and prediction:
            fp += 1
        elif groundtruth and not prediction:
            fn += 1
        else:
            tn += 1

        type_wrong = False
        if evaluate_anomaly_type and groundtruth:
            groundtruth_type = str(
                sample["label"].get("anomaly_type") or ""
            ).upper()
            if groundtruth_type not in anomaly_types:
                raise ValueError(
                    f"Dataset index {idx} has unsupported anomaly_type: "
                    f"{groundtruth_type!r}."
                )
            type_groundtruth_labels.append(groundtruth_type)
            type_predicted_labels.append(type_prediction)
            type_wrong = type_prediction != groundtruth_type

        if prediction != groundtruth or type_wrong:
            wrong_predictions.append(generated_by_idx[idx])

    metrics = compute_binary_classification_metrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total=len(dataset),
    )
    result = {
        "task": (
            "aiops_anomaly_detection_and_type_identification"
            if evaluate_anomaly_type
            else "aiops_anomaly_detection_ad"
        ),
        "total": len(dataset),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        **{key: round(float(value), 4) for key, value in metrics.items()},
        "format_retry_samples": sum(count > 0 for count in retry_counts),
        "format_retry_attempts": sum(retry_counts),
    }
    if evaluate_anomaly_type:
        # Counted over every row, not only the labelled anomalies: a type tag emitted on
        # a NORMAL row is exactly the ``LOAD`` case this counter exists for, and
        # ``library.metrics.collect_illegal_types`` uses the same scope.
        allowed_types = {str(label).upper() for label in anomaly_types}
        illegal_counts: Dict[str, int] = {}
        for _, value in predictions:
            normalized = str(value or "").strip().upper()
            if normalized in ("", "NONE", "NULL", "N/A"):
                continue
            if normalized not in allowed_types:
                illegal_counts[normalized] = illegal_counts.get(normalized, 0) + 1
        per_type = compute_per_label_f1(
            type_groundtruth_labels,
            type_predicted_labels,
            labels=anomaly_types,
        )
        type_accuracy = compute_label_accuracy(
            type_groundtruth_labels,
            type_predicted_labels,
        )
        result.update(
            {
                "anomaly_type_total": len(type_groundtruth_labels),
                "anomaly_type_accuracy": (
                    round(type_accuracy, 4)
                    if type_accuracy is not None
                    else None
                ),
                "anomaly_type_f1": {
                    label: round(per_type[label]["f1"], 4)
                    for label in anomaly_types
                },
                "anomaly_type_macro_f1": round(
                    sum(per_type[label]["f1"] for label in anomaly_types)
                    / len(anomaly_types),
                    4,
                ),
                # Values outside the task's allowed set. ``generated_answer.json`` keeps
                # the raw prediction; this count is what makes the out-of-set output
                # visible instead of being scored only as a miss for the true class.
                "illegal_type_count": sum(illegal_counts.values()),
                "illegal_type_counts": dict(
                    sorted(illegal_counts.items(), key=lambda item: (-item[1], item[0]))
                ),
            }
        )
    elif len(wrong_predictions) != fp + fn:
        raise AssertionError("Wrong-prediction count does not equal fp + fn.")
    return result, wrong_predictions


def evaluate_detection(
    dataset: Sequence[Dict[str, Any]],
    generated_by_idx: Dict[int, Dict[str, Any]],
    evaluate_anomaly_type: bool,
    anomaly_types: Sequence[str],
    keep_invalid: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    missing = [idx for idx in range(len(dataset)) if idx not in generated_by_idx]
    if missing:
        raise ValueError(f"Missing generated answers: {missing[:20]}")

    predictions: List[Tuple[bool, Optional[str]]] = []
    retry_counts: List[int] = []
    for idx in range(len(dataset)):
        generated = generated_by_idx[idx]
        raw_response = str(
            generated.get("raw_response") or generated.get("response") or ""
        )
        prediction = extract_ad_prediction(raw_response)
        if prediction is None and not keep_invalid:
            raise ValueError(
                f"Generated answer {idx} is still invalid after format retries."
            )
        type_prediction = (
            extract_anomaly_type_prediction(raw_response)
            if evaluate_anomaly_type
            else None
        )
        predictions.append((bool(prediction), type_prediction))
        attempt_count = int(generated.get("attempt_count") or 1)
        retry_counts.append(max(0, attempt_count - 1))

    return compute_detection_metrics(
        dataset,
        generated_by_idx,
        predictions,
        retry_counts,
        evaluate_anomaly_type,
        anomaly_types,
    )



def main() -> None:
    args = parse_args()
    args.model_path = resolve_model_path(args.model)
    args.max_model_len, args.max_tokens = resolve_context_limits(
        args.model_path,
        args.max_model_len,
        args.max_tokens,
    )
    args.tensor_parallel_size = configure_visible_gpus()
    output_dir = build_output_dir(args)
    log_path = configure_logging(output_dir)
    save_run_config(output_dir, args)

    logging.info("Experiment: %s", args.exp_name)
    logging.info("Dataset: %s", args.dataset)
    logging.info("Model: %s", args.model_path)
    logging.info("Thinking mode: %s", args.thinking_mode)
    logging.info("Output directory: %s", output_dir)
    logging.info("Log file: %s", log_path)

    started_at = datetime.now().astimezone()
    started_clock = time.monotonic()
    dataset = load_dataset(Path(args.dataset))
    full_task_flags = [
        FULL_TASK_MARKER in str(sample["input"])
        for sample in dataset
    ]
    if any(full_task_flags) and not all(full_task_flags):
        raise ValueError("Dataset mixes AD and FULL prompt formats.")
    evaluate_anomaly_type = all(full_task_flags)
    anomaly_types = ()
    if evaluate_anomaly_type:
        anomaly_types = (
            tuple(t.strip().upper() for t in args.anomaly_types.split(",") if t.strip())
            if args.anomaly_types
            else resolve_anomaly_types(args.dataset)
        )
    logging.info("Evaluation task: %s", "FULL" if evaluate_anomaly_type else "AD")
    if evaluate_anomaly_type:
        logging.info("Anomaly types: %s", ", ".join(anomaly_types))

    save_generated_answers(output_dir, {})
    generated_by_idx, inference_elapsed_seconds = generate_answers(
        dataset, output_dir, args, evaluate_anomaly_type,
    )

    result, wrong_predictions = evaluate_detection(
        dataset, generated_by_idx, evaluate_anomaly_type, anomaly_types,
        keep_invalid=args.keep_invalid,
    )
    add_timing_metadata(
        result,
        started_at=started_at,
        started_clock=started_clock,
        inference_elapsed_seconds=inference_elapsed_seconds,
    )
    save_result(output_dir, result)
    log_result_summary(result)
    logging.info("Wrong predictions logged: %s", len(wrong_predictions))
    save_run_log(log_path, wrong_predictions, result)


if __name__ == "__main__":
    main()

