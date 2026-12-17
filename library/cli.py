"""Shared CLI helpers for the library pipeline stages.

Two things every stage needs and only one place should define:

``make_executor``
    the vLLM executor with the model, decoder and thinking policy the profile asks
    for. Centralising it is what keeps the ablation groups on one executor.

``parse_kv``
    ``KEY=VALUE`` CLI overrides so a stage can be re-run with one budget changed without
    editing the profile yaml for an experiment.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any, Dict, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def make_executor(
    profile: Any,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    thinking: bool = False,
) -> Any:
    """One vLLM executor spanning every card the profile assumes.

    ``thinking=False`` is the default for every library stage. The model's template opens a
    reasoning block unless told otherwise, and a format-following task that spends its
    whole budget thinking has no answer left to parse. The SFT-time behaviour is a
    separate concern handled by the training script.
    """
    from library.coverage import Executor, ExecutorConfig
    from library.gvm import closed_think_template
    from library.profile import read_float, read_int

    model_path = str(profile.get("dataset_llm_path") or "LLMs/Qwen3.5-9B")
    config = ExecutorConfig(
        model_path=model_path,
        temperature=float(
            temperature
            if temperature is not None
            else read_float(profile, "coverage.temperature", 0.0)
        ),
        top_p=read_float(profile, "eval.top_p", 1.0),
        max_tokens=int(
            max_tokens
            if max_tokens is not None
            else read_int(profile, "eval.max_tokens", 4096)
        ),
        gpus_per_model=profile.gpu_count or 1,
        batch_size=read_int(profile, "eval.batch_size", 64),
        thinking_mode=thinking,
    )
    executor = Executor(config)
    if not thinking:
        template = closed_think_template(model_path)
        if template:
            executor.chat_template_override = template
    return executor


def parse_kv(items: Optional[list]) -> Dict[str, Any]:
    """``["a.b=1", "c=x"]`` -> ``{"a.b": 1, "c": "x"}`` with light type coercion."""
    from library.profile import _coerce

    result: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        result[key.strip()] = _coerce(raw.strip())
    return result
