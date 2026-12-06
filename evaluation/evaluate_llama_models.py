"""Evaluate Llama models on MindLog anomaly-detection JSONL data."""

import argparse
import json
import logging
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


ANOMALY_TYPES_BY_DATASET = {
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
    "aiops2021": ("CPU", "DISK", "JVM", "MEMORY", "NETWORK"),
    "aiops202203": ("CPU", "MEMORY", "DISK", "NETWORK", "POD_FAILURE"),
    # POD_FAILURE dropped for aiops2022: see helper/aiops2022_io.py:DROPPED_ANOMALY_TYPES
    "aiops2022": ("CPU", "MEMORY", "DISK", "NETWORK"),
    "aiops2025": (
        "CPU",
        "MEMORY",
        "NETWORK",
        "DISK",
        "POD_FAILURE",
        "PORT_MISCONFIG",
        "CODE_ERROR",
        "JVM",
        # "JVM;CPU",
        # "JVM;GC",
        # "JVM;EXCEPTION",
        # "JVM;LATENCY",
    ),
}


def resolve_anomaly_types(dataset_path: str) -> Tuple[str, ...]:
    normalized = dataset_path.lower()
    if "nezha" in normalized:
        dataset_tag = "nezha"
    elif "aiops2025" in normalized:
        dataset_tag = "aiops2025"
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
        description="Evaluate a local Llama model on MindLog anomaly detection data."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local model path or directory name under LLMs/.",
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--exp", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument(
        "--rerun-temperature-step",
        type=float,
        default=0.05,
        help="Temperature increase after each invalid-format generation.",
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

    requested_tp = int(DATAGEN_CONFIG.get("gpu_per_model", visible_count))
    return max(1, min(requested_tp, visible_count))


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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[build_console_handler()],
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


def build_chat_token_ids(tokenizer: Any, prompt: str) -> List[int]:
    messages = [{"role": "user", "content": prompt}]
    try:
        token_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        token_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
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
    temp_path = log_path.with_suffix(f"{log_path.suffix}.tmp")
    with temp_path.open("wt", encoding="utf-8") as writer:
        writer.write("Wrong Predictions:\n\n")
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

            raw_response = str(generated.get("raw_response") or "")
            writer.write(raw_response)
            if not raw_response.endswith("\n"):
                writer.write("\n")
            writer.write("-" * 80 + "\n\n")

        writer.write("[RESULT]\n")
        json.dump(result, writer, ensure_ascii=False, indent=2)
        writer.write("\n")
    temp_path.replace(log_path)


def save_run_config(output_dir: Path, args: argparse.Namespace) -> None:
    values = {
        key: value
        for key, value in vars(args).items()
        if isinstance(value, (str, int, float, bool, type(None)))
    }
    with (output_dir / "run_config.json").open("wt", encoding="utf-8") as writer:
        json.dump(values, writer, ensure_ascii=False, indent=2)


def generate_texts(llm: Any, token_batches: Sequence[List[int]], params: Any) -> List[Tuple[str, int]]:
    outputs = llm.generate(
        [{"prompt_token_ids": token_ids} for token_ids in token_batches],
        params,
        use_tqdm=False,
    )
    return [
        (request.outputs[0].text, len(request.outputs[0].token_ids))
        for request in outputs
    ]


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
    prompts = [build_prompt(sample, idx) for idx, sample in enumerate(dataset)]
    token_ids = [build_chat_token_ids(tokenizer, prompt) for prompt in prompts]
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
            f"{len(oversized)} prompts exceed the {input_limit}-token input limit; "
            f"first examples: {oversized[:10]}. Refusing to truncate evaluation evidence."
        )

    logging.info(
        "Loading vLLM model=%s tensor_parallel_size=%s max_model_len=%s",
        args.model_path,
        args.tensor_parallel_size,
        args.max_model_len,
    )
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        max_num_seqs=max(1, args.batch_size),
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
        rerun_round = 0

        while pending:
            temperature = min(
                1.0,
                args.temperature + rerun_round * args.rerun_temperature_step,
            )
            params = SamplingParams(
                max_tokens=args.max_tokens,
                skip_special_tokens=False,
                top_p=args.top_p,
                temperature=temperature,
                top_k=args.top_k,
                repetition_penalty=args.repetition_penalty,
                n=1,
            )
            pending_tokens = [
                token_ids[batch_indices[position]] for position in pending
            ]
            inference_started_clock = time.monotonic()
            results = generate_texts(llm, pending_tokens, params)
            inference_elapsed_seconds += time.monotonic() - inference_started_clock
            next_pending: List[int] = []

            for position, (raw_text, token_count) in zip(pending, results):
                attempts[position] += 1
                response = normalize_reasoning_output(raw_text)
                prediction = extract_ad_prediction(response)
                if prediction is None or (
                    evaluate_anomaly_type
                    and extract_anomaly_type_prediction(response) is None
                ):
                    next_pending.append(position)
                else:
                    final_raw[position] = raw_text
                    final_response[position] = response
                    final_token_counts[position] = token_count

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

        for position, idx in enumerate(batch_indices):
            generated_by_idx[idx] = {
                "idx": idx,
                "label": build_saved_label(dataset[idx]),
                "question_text": question_texts[idx],
                "response": final_response[position],
                "raw_response": final_raw[position],
                "attempt_count": attempts[position],
                "num_tokens": final_token_counts[position],
            }
        save_generated_answers(output_dir, generated_by_idx)

    del llm
    return generated_by_idx, inference_elapsed_seconds


def evaluate_detection(
    dataset: Sequence[Dict[str, Any]],
    generated_by_idx: Dict[int, Dict[str, Any]],
    evaluate_anomaly_type: bool,
    anomaly_types: Sequence[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    missing = [idx for idx in range(len(dataset)) if idx not in generated_by_idx]
    if missing:
        raise ValueError(f"Missing generated answers: {missing[:20]}")

    tp = fp = fn = tn = 0
    format_retry_samples = 0
    format_retry_attempts = 0
    type_groundtruth_labels: List[str] = []
    type_predicted_labels: List[Optional[str]] = []
    wrong_predictions: List[Dict[str, Any]] = []
    for idx, sample in enumerate(dataset):
        groundtruth = bool(sample["label"]["has_anomaly"])
        generated = generated_by_idx[idx]
        raw_response = str(
            generated.get("raw_response") or generated.get("response") or ""
        )
        prediction = extract_ad_prediction(raw_response)
        if prediction is None:
            raise ValueError(
                f"Generated answer {idx} is still invalid after format retries."
            )
        if groundtruth and prediction:
            tp += 1
        elif not groundtruth and prediction:
            fp += 1
        elif groundtruth and not prediction:
            fn += 1
        else:
            tn += 1

        type_prediction = (
            extract_anomaly_type_prediction(raw_response)
            if evaluate_anomaly_type
            else None
        )
        type_wrong = False
        if evaluate_anomaly_type and groundtruth:
            groundtruth_type = str(sample["label"].get("anomaly_type") or "").upper()
            if groundtruth_type not in anomaly_types:
                raise ValueError(
                    f"Dataset index {idx} has unsupported anomaly_type: "
                    f"{groundtruth_type!r}."
                )
            type_groundtruth_labels.append(groundtruth_type)
            type_predicted_labels.append(type_prediction)
            type_wrong = type_prediction != groundtruth_type

        if prediction != groundtruth or type_wrong:
            wrong_predictions.append(generated)

        attempt_count = int(generated.get("attempt_count") or 1)
        format_retry_samples += int(attempt_count > 1)
        format_retry_attempts += max(0, attempt_count - 1)

    metrics = compute_binary_classification_metrics(
        tp=tp, fp=fp, fn=fn, tn=tn, total=len(dataset),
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
        "format_retry_samples": format_retry_samples,
        "format_retry_attempts": format_retry_attempts,
    }
    if evaluate_anomaly_type:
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
                    round(type_accuracy, 4) if type_accuracy is not None else None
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
            }
        )
    elif len(wrong_predictions) != fp + fn:
        raise AssertionError("Wrong-prediction count does not equal fp + fn.")
    return result, wrong_predictions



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
    anomaly_types = (
        resolve_anomaly_types(args.dataset)
        if evaluate_anomaly_type
        else ()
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
    )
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
    with (output_dir / "result.json").open("wt", encoding="utf-8") as writer:
        json.dump(result, writer, ensure_ascii=False, indent=2)
    save_run_log(log_path, wrong_predictions, result)
    (output_dir / "detailed_result.json").unlink(missing_ok=True)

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
    if evaluate_anomaly_type:
        per_type_f1_text = " ".join(
            f"{label}_f1={result['anomaly_type_f1'][label]:.4f}"
            for label in anomaly_types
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
        "Wrong predictions logged: %s",
        len(wrong_predictions),
    )


if __name__ == "__main__":
    main()

