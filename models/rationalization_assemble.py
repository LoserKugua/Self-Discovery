"""Assemble placeholder and text-only rationalization SFT messages."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

from utils.timeseries_prompt import fill_timeseries_placeholders_strict


SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:\*\*)?\s*"
    r"([1-4])\.\s*"
    r"(Step-by-step\s+Analysis|Explanation|Anomaly\s+Detection|"
    r"Anomaly\s+Type\s+Identification)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
STEP_PATTERN = re.compile(r"(?im)^\s*Step\s+(\d+)\s*:\s*")
CLASS_PATTERN = re.compile(
    r"(?is)<class>\s*([AB])\.\s*"
    r"(The window contains a supported anomaly|"
    r"The window does not contain a supported anomaly)\.\s*"
    r"</class>"
)
TYPE_PATTERN = re.compile(r"(?is)<type>\s*([^<>\n]+?)\s*</type>")
EXPECTED_AD_SECTIONS = (
    ("1", "step-by-step analysis"),
    ("2", "explanation"),
    ("3", "anomaly detection"),
)
EXPECTED_FULL_SECTIONS = EXPECTED_AD_SECTIONS + (
    ("4", "anomaly type identification"),
)
# The library S4 target has its own section numbering and carries the [Select]/step
# lines inside a <think> block. It is not the AD/full rationalization shape.
EXPECTED_LIB_SECTIONS = (
    ("1", "explanation"),
    ("2", "anomaly detection"),
    ("3", "anomaly type identification"),
)


def _read_jsonl(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset does not exist: {path}")
    with path.open("rt", encoding="utf-8") as reader:
        for line_no, line in enumerate(reader, start=1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(sample, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object.")
            yield line_no, sample


def _strip_teacher_thinking(output: Any) -> str:
    text = "" if output is None else str(output)
    if re.search(r"</think>", text, flags=re.IGNORECASE):
        text = re.split(r"(?i)</think>", text)[-1]
    return text.strip()


def _split_lib_output(
    text: str, line_no: int
) -> Tuple[str, str, str, Optional[str]]:
    """Split a library-format target: <think> plus sections 1/2/3."""
    think_match = re.search(r"(?is)<think>(.*?)</think>", text)
    reasoning = think_match.group(1).strip() if think_match else ""
    body = text[think_match.end():] if think_match else text

    matches = list(SECTION_PATTERN.finditer(body))
    actual_sections = tuple(
        (match.group(1), re.sub(r"\s+", " ", match.group(2)).lower())
        for match in matches
    )
    if actual_sections != EXPECTED_LIB_SECTIONS:
        raise ValueError(
            f"Line {line_no}: invalid library sections: {actual_sections}; "
            f"expected {EXPECTED_LIB_SECTIONS}."
        )
    contents: Dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        contents[match.group(1)] = body[match.end():end].strip()
    explanation = contents["1"]
    detection = contents["2"]
    anomaly_type = contents["3"]
    if not explanation:
        raise ValueError(f"Line {line_no}: empty Explanation section.")

    class_matches = list(CLASS_PATTERN.finditer(detection))
    if len(class_matches) != 1 or detection != class_matches[0].group(0).strip():
        raise ValueError(
            f"Line {line_no}: Anomaly Detection must contain exactly one valid class tag."
        )
    type_matches = list(TYPE_PATTERN.finditer(anomaly_type))
    if len(type_matches) != 1 or anomaly_type != type_matches[0].group(0).strip():
        raise ValueError(
            f"Line {line_no}: Anomaly Type Identification must contain "
            "exactly one valid type tag."
        )
    return reasoning, explanation, detection, anomaly_type


def _split_rationalization_output_with_type(
    output: Any, line_no: int, prompt_mode: str = "full"
) -> Tuple[str, str, str, Optional[str]]:
    """Validate and split an AD, full, free-form, or library rationalization."""
    if prompt_mode == "lib":
        return _split_lib_output("" if output is None else str(output), line_no)
    text = _strip_teacher_thinking(output)
    matches = list(SECTION_PATTERN.finditer(text))
    actual_sections = tuple(
        (match.group(1), re.sub(r"\s+", " ", match.group(2)).lower())
        for match in matches
    )
    if actual_sections not in (EXPECTED_AD_SECTIONS, EXPECTED_FULL_SECTIONS):
        raise ValueError(
            f"Line {line_no}: invalid rationale sections: {actual_sections}; "
            f"expected {EXPECTED_AD_SECTIONS} (ad) or {EXPECTED_FULL_SECTIONS} "
            "(full/free)."
        )

    contents: Dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        contents[match.group(1)] = text[match.end():end].strip()

    reasoning = contents["1"]
    explanation = contents["2"]
    detection = contents["3"]
    anomaly_type = contents.get("4")
    step_matches = list(STEP_PATTERN.finditer(reasoning))
    step_numbers = [int(match.group(1)) for match in step_matches]
    expected_steps = (
        list(range(1, len(step_numbers) + 1))
        if prompt_mode == "free" and step_numbers
        else [1, 2, 3, 4, 5]
    )
    if step_numbers != expected_steps:
        raise ValueError(
            f"Line {line_no}: invalid reasoning steps: {step_numbers}; "
            f"expected {expected_steps}."
        )
    for index, match in enumerate(step_matches):
        end = (
            step_matches[index + 1].start()
            if index + 1 < len(step_matches)
            else len(reasoning)
        )
        if not reasoning[match.end():end].strip():
            raise ValueError(f"Line {line_no}: empty Step {match.group(1)}.")
    if not explanation:
        raise ValueError(f"Line {line_no}: empty Explanation section.")

    class_matches = list(CLASS_PATTERN.finditer(detection))
    if len(class_matches) != 1 or detection != class_matches[0].group(0).strip():
        raise ValueError(
            f"Line {line_no}: Anomaly Detection must contain exactly one valid class tag."
        )

    if anomaly_type is not None:
        type_matches = list(TYPE_PATTERN.finditer(anomaly_type))
        if (
            len(type_matches) != 1
            or anomaly_type != type_matches[0].group(0).strip()
        ):
            raise ValueError(
                f"Line {line_no}: Anomaly Type Identification must contain "
                "exactly one valid type tag."
            )
    return reasoning, explanation, detection, anomaly_type


def split_rationalization_output(output: Any, line_no: int) -> Tuple[str, str, str]:
    """Validate and split a rationale while preserving the legacy return API."""
    reasoning, explanation, detection, _ = _split_rationalization_output_with_type(
        output, line_no
    )
    return reasoning, explanation, detection


def build_assistant_message(output: Any, line_no: int, prompt_mode: str = "full") -> str:
    reasoning, explanation, detection, anomaly_type = (
        _split_rationalization_output_with_type(output, line_no, prompt_mode)
    )
    message = (
        f"<think>\n{reasoning}\n</think>\n\n"
        f"**1. Explanation:**\n{explanation}\n\n"
        f"**2. Anomaly Detection:**\n{detection}"
    )
    if anomaly_type is not None:
        message += (
            "\n\n**3. Anomaly Type Identification:**\n"
            f"{anomaly_type}"
        )
    return message


def assemble_sample(
    sample: Dict[str, Any], line_no: int, prompt_mode: str = "full"
) -> Dict[str, Any]:
    """Build messages while retaining time-series values for a later text pass."""
    if "input" not in sample:
        raise ValueError(f"Line {line_no}: missing input field.")
    if "output" not in sample:
        raise ValueError(f"Line {line_no}: missing output field.")
    return {
        "messages": [
            {"role": "user", "content": str(sample["input"])},
            {
                "role": "assistant",
                "content": build_assistant_message(
                    sample["output"], line_no, prompt_mode
                ),
            },
        ],
        "timeseries": sample.get("timeseries") or [],
    }


def do_rationalization_assemble(
    input_path: Path, output_path: Path, prompt_mode: str = "full"
) -> int:
    """Write placeholder-preserving messages JSONL from rationalization data."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("wt", encoding="utf-8") as writer:
        for line_no, sample in _read_jsonl(input_path):
            writer.write(
                json.dumps(
                    assemble_sample(sample, line_no, prompt_mode),
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
    return count


def replace_timeseries_in_messages(input_path: Path, output_path: Path) -> int:
    """Expand user-message TS placeholders and write messages-only JSONL."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("wt", encoding="utf-8") as writer:
        for line_no, sample in _read_jsonl(input_path):
            messages = sample.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Line {line_no}: missing messages list.")
            user_messages = [
                message
                for message in messages
                if isinstance(message, dict) and message.get("role") == "user"
            ]
            if len(user_messages) != 1:
                raise ValueError(
                    f"Line {line_no}: expected exactly one user message, "
                    f"found {len(user_messages)}."
                )
            timeseries = sample.get("timeseries") or []
            user_message = user_messages[0]
            user_message["content"] = fill_timeseries_placeholders_strict(
                str(user_message.get("content") or ""),
                timeseries,
                error_prefix=f"Line {line_no}",
            )
            writer.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_rationalization_data(
    input_path: Path,
    messages_path: Path,
    text_path: Path,
    prompt_mode: str,
) -> tuple[int, int]:
    assembled_count = do_rationalization_assemble(
        input_path, messages_path, prompt_mode
    )
    text_count = replace_timeseries_in_messages(messages_path, text_path)
    return assembled_count, text_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assemble rationalization messages, then expand their TS placeholders."
        )
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--messages-output", type=Path)
    parser.add_argument(
        "--text-output",
        "--output",
        dest="text_output",
        type=Path,
    )
    parser.add_argument(
        "--prompt-mode", choices=("ad", "full", "free", "lib"), default="ad"
    )
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return args
    if args.input is None:
        parser.error("--input is required unless --selftest is given")
    if args.messages_output is None:
        args.messages_output = args.input.with_name(
            f"{args.input.stem}_messages.jsonl"
        )
    if args.text_output is None:
        args.text_output = args.input.with_name(
            f"{args.input.stem}_messages_text.jsonl"
        )
    return args


def selftest() -> int:
    sample = (
        "<think>\n[Select] primary S1 (why: resource first); fallback G\n"
        "[S1.1] [M01] cpu rises above baseline\n</think>\n\n"
        "**1. Explanation:**\n[M01] is the decisive deviation.\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>A. The window contains a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    message = build_assistant_message(sample, 1, "lib")
    assert message.startswith("<think>\n[Select] primary S1"), message[:80]
    assert "**2. Anomaly Detection:**" in message
    assert "<type>CPU</type>" in message
    try:
        build_assistant_message(
            sample.replace("**2. Anomaly Detection:**", "**2. Explanation:**"),
            1,
            "lib",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("lib mode accepted a malformed section list")
    print("models.rationalization_assemble lib selftest: ok")
    return 0


def main() -> None:
    args = parse_args()
    if args.selftest:
        selftest()
        return
    assembled_count, text_count = build_rationalization_data(
        args.input,
        args.messages_output,
        args.text_output,
        args.prompt_mode,
    )
    print(f"Wrote {assembled_count} placeholder messages to {args.messages_output}")
    print(f"Wrote {text_count} text-only messages to {args.text_output}")


if __name__ == "__main__":
    main()
