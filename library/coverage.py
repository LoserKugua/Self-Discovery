"""Coverage matrix: force every strategy on every sample and keep the raw outcome.

``S[m, x]`` is a *view*: ``mean(composite_score)``. What is stored for each cell is the
full ``CoverageRecord`` -- the parsed prediction, whether detection was right, whether
the type was right, the seed and the executor. A single scalar would throw away the
AD/ATI split that the router and the type-level report both need.

Scores: 1 = detected the right type, 0.5 = detected but named the wrong type,
0 = got detection wrong. GT NORMAL rows leave ``ati_correct`` as ``None``.

The cache key covers every input and execution condition (see
``library.prompts.prompt_cache_key``). Reuse happens only on a full match, because a
cell measured under a different prompt order or template is a different measurement.

    python -m library.coverage --split probe --out results/lib/r0/coverage.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PARSER_VERSION = "lib-parser-1"
COVERAGE_SCHEMA_VERSION = 1

CLASS_PATTERN = re.compile(r"<class>\s*([AB])\.", re.IGNORECASE | re.DOTALL)
TYPE_PATTERN = re.compile(r"<type>\s*([^<>\n]+?)\s*</type>", re.IGNORECASE)
SELECT_PATTERN = re.compile(r"\[Select\]\s*primary\s+([A-Za-z0-9_.-]+)", re.IGNORECASE)
SELECT_FALLBACK_PATTERN = re.compile(
    r"\[Select\]\s*primary\s+([A-Za-z0-9_.-]+).*?fallback\s+([A-Za-z0-9_.-]+)",
    re.IGNORECASE | re.DOTALL,
)

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")


@dataclass
class CoverageRecord:
    """One (sample, strategy, seed) cell."""

    sample_id: str
    strategy_id: str
    split: str                          # probe | val | test
    pred_is_anomaly: Optional[bool]     # None = unparsable output
    pred_type: Optional[str]
    ad_correct: bool
    ati_correct: Optional[bool]         # None when GT is NORMAL
    composite_score: float
    seed: int
    executor_id: str
    # -- bookkeeping -------------------------------------------------------
    gt_is_anomaly: bool = False
    gt_type: Optional[str] = None
    selected_strategy: Optional[str] = None
    prefill_respected: Optional[bool] = None
    parse_ok: bool = True
    block_order: str = "cover"
    select_mode: str = "forced"
    cache_key: str = ""
    schema_version: int = COVERAGE_SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CoverageRecord":
        known = set(cls.__dataclass_fields__)
        payload = {key: value for key, value in raw.items() if key in known}
        return cls(**payload)


def parse_output(text: str) -> Tuple[Optional[bool], Optional[str], Optional[str], bool]:
    """``(pred_is_anomaly, pred_type, selected_strategy, parse_ok)`` from one response."""
    if not text:
        return None, None, None, False
    class_match = CLASS_PATTERN.search(text)
    type_match = TYPE_PATTERN.search(text)
    select_match = SELECT_PATTERN.search(text)
    selected = select_match.group(1) if select_match else None
    parse_ok = bool(class_match or type_match)
    if not class_match:
        return None, (type_match.group(1).strip() if type_match else None), selected, parse_ok
    predicted = class_match.group(1).upper() == "A"
    pred_type = type_match.group(1).strip() if type_match else None
    if not predicted:
        pred_type = None
    return predicted, pred_type, selected, parse_ok


def parse_selection(text: str) -> Tuple[Optional[str], Optional[str]]:
    """``(primary, fallback)`` from one ``[Select]`` line.

    ``primary`` alone is enough for the forced prefill; ``fallback`` is optional
    because older SFT targets omit it. Both ids are returned verbatim and validated
    against the library by the caller.
    """
    if not text:
        return None, None
    match = SELECT_FALLBACK_PATTERN.search(text)
    if match:
        return match.group(1), match.group(2)
    match = SELECT_PATTERN.search(text)
    if match:
        return match.group(1), None
    return None, None


def normalize_type(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper()
    return None if text in ("", "NONE", "NULL") else text


def score_cell(
    pred_is_anomaly: Optional[bool],
    pred_type: Optional[str],
    gt_is_anomaly: bool,
    gt_type: Optional[str],
) -> Tuple[bool, Optional[bool], float]:
    """``(ad_correct, ati_correct, composite_score)`` for one cell."""
    ad_correct = bool(pred_is_anomaly) == bool(gt_is_anomaly)
    if not gt_is_anomaly:
        composite = 1.0 if ad_correct else 0.0
        return ad_correct, None, composite
    ati_correct = normalize_type(pred_type) == normalize_type(gt_type)
    if not ad_correct:
        return ad_correct, ati_correct, 0.0
    return ad_correct, ati_correct, 1.0 if ati_correct else 0.5


# --------------------------------------------------------------------------- #
# matrix view
# --------------------------------------------------------------------------- #


def load_coverage(
    path: pathlib.Path,
    allow_val: bool = True,
    allow_test: bool = False,
) -> List[CoverageRecord]:
    """Read coverage rows, refusing split misuse unless explicitly allowed."""
    records: List[CoverageRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(CoverageRecord.from_dict(json.loads(line)))
    if not allow_val:
        bad = [record for record in records if record.split == "val"]
        if bad:
            raise AssertionError(
                f"{path}: {len(bad)} rows are split=val; fitting may only read D_probe "
                "(D_val is read-only, see Implement.md section 1)"
            )
    if not allow_test:
        bad = [record for record in records if record.split == "test"]
        if bad:
            raise AssertionError(f"{path}: {len(bad)} rows are split=test")
    return records


@dataclass
class CoverageMatrix:
    """``S[m, x]`` plus the per-cell detail it was collapsed from."""

    strategy_ids: List[str]
    sample_ids: List[str]
    cells: Dict[Tuple[str, str], List[CoverageRecord]] = field(default_factory=dict)
    records: List[CoverageRecord] = field(default_factory=list)

    def add(self, record: CoverageRecord) -> None:
        self.cells.setdefault((record.strategy_id, record.sample_id), []).append(record)
        self.records.append(record)
        if record.strategy_id not in self.strategy_ids:
            self.strategy_ids.append(record.strategy_id)
        if record.sample_id not in self.sample_ids:
            self.sample_ids.append(record.sample_id)

    def score(self, strategy_id: str, sample_id: str) -> Optional[float]:
        cells = self.cells.get((strategy_id, sample_id))
        if not cells:
            return None
        return sum(cell.composite_score for cell in cells) / len(cells)

    def ad_success(self, strategy_id: str, sample_id: str) -> Optional[float]:
        """Soft label the router trains on: ``mean(ad_correct)``, not the score."""
        cells = self.cells.get((strategy_id, sample_id))
        if not cells:
            return None
        return sum(1.0 for cell in cells if cell.ad_correct) / len(cells)

    def ati_success(self, strategy_id: str, sample_id: str) -> Optional[float]:
        cells = [
            cell for cell in self.cells.get((strategy_id, sample_id), [])
            if cell.ati_correct is not None
        ]
        if not cells:
            return None
        return sum(1.0 for cell in cells if cell.ati_correct) / len(cells)

    def n_cells(self, strategy_id: str, sample_id: str) -> int:
        return len(self.cells.get((strategy_id, sample_id), []))

    def to_npz(self, path: pathlib.Path) -> pathlib.Path:
        """The matrix view. Cells with no record are NaN, never 0."""
        import numpy as np

        matrix = np.full(
            (len(self.strategy_ids), len(self.sample_ids)), np.nan, dtype=np.float32
        )
        for row, strategy_id in enumerate(self.strategy_ids):
            for column, sample_id in enumerate(self.sample_ids):
                value = self.score(strategy_id, sample_id)
                if value is not None:
                    matrix[row, column] = value
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            matrix=matrix,
            strategy_ids=np.asarray(self.strategy_ids, dtype=object),
            sample_ids=np.asarray(self.sample_ids, dtype=object),
        )
        return path


def build_matrix(records: Sequence[CoverageRecord]) -> CoverageMatrix:
    matrix = CoverageMatrix(strategy_ids=[], sample_ids=[])
    for record in records:
        matrix.add(record)
    return matrix


def exclusive_type_coverage(
    records: Sequence[CoverageRecord],
    strategy_id: str,
) -> Dict[str, int]:
    """Per type, the samples only this strategy solved.

    Used by PRUNE and truncation: an entry that is the only solver of type t must not be
    removed because its average AUC is low.
    """
    by_sample: Dict[str, Dict[str, bool]] = {}
    gt_types: Dict[str, Optional[str]] = {}
    for record in records:
        if record.split == "val":
            continue
        by_sample.setdefault(record.sample_id, {})
        if record.ad_correct and record.ati_correct is not False:
            by_sample[record.sample_id][record.strategy_id] = True
        else:
            by_sample[record.sample_id].setdefault(record.strategy_id, False)
        gt_types[record.sample_id] = record.gt_type
    counts: Dict[str, int] = {anomaly_type: 0 for anomaly_type in ANOMALY_TYPES}
    for sample_id, solved in by_sample.items():
        solvers = [sid for sid, ok in solved.items() if ok]
        if solvers != [strategy_id]:
            continue
        gt_type = normalize_type(gt_types.get(sample_id))
        if gt_type in counts:
            counts[gt_type] += 1
    return counts


# --------------------------------------------------------------------------- #
# executor
# --------------------------------------------------------------------------- #


@dataclass
class ExecutorConfig:
    model_path: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    gpus_per_model: int = 2
    batch_size: int = 64
    thinking_mode: bool = True

    def hash(self) -> str:
        payload = {
            "model_path": self.model_path,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "thinking_mode": self.thinking_mode,
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def model_weight_hash(model_path: str) -> str:
    """Cheap, stable identity for a checkpoint directory.

    Hashes the config plus the safetensors file sizes and names; a re-merged or retrained
    checkpoint changes at least one of them. Full content hashing of a 19 GB model per
    stage would be pure overhead.
    """
    root = pathlib.Path(model_path)
    if not root.exists():
        return "missing"
    parts: List[str] = []
    for name in ("config.json", "generation_config.json"):
        path = root / name
        if path.exists():
            parts.append(f"{name}:{path.stat().st_size}")
    for path in sorted(root.glob("*.safetensors")):
        parts.append(f"{path.name}:{path.stat().st_size}")
    for path in sorted(root.glob("*.safetensors.index.json")):
        parts.append(f"{path.name}:{path.stat().st_size}")
    if not parts:
        return "empty"
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


class Executor:
    """vLLM executor for forced-strategy generation.

    A thin wrapper, not a new runtime: it calls the existing ``LLMClient`` so the
    decoding path stays the one the evaluator uses.
    """

    def __init__(self, config: ExecutorConfig, system_prompt: str = "You are a helpful assistant.") -> None:
        self.config = config
        self.system_prompt = system_prompt
        self._client: Any = None
        # Set by library.cli.make_executor when the stage must run without the model's
        # default reasoning block. Kept as an attribute so the executor itself stays
        # ignorant of which stages want what.
        self.chat_template_override: Optional[str] = None
        self.executor_id = f"{pathlib.Path(config.model_path).name}@{config.hash()}"

    def _ensure_client(self) -> Any:
        if self._client is None:
            from utils.llm_utils import LLMClient

            from library.gvm import closed_think_template

            template = self.chat_template_override or closed_think_template(
                self.config.model_path
            )
            self._client = LLMClient(
                model_path=self.config.model_path,
                engine="vllm",
                gpus_per_model=self.config.gpus_per_model,
                batch_size=self.config.batch_size,
                system_prompt=self.system_prompt,
                chat_template=template or None,
            )
        return self._client

    def generate(self, prompts: Sequence[str], show_progress: bool = True) -> List[str]:
        from library.gvm import build_sampling_params

        client = self._ensure_client()
        params = build_sampling_params(
            1,
            self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
        )
        outputs: List[str] = []
        batch_size = max(1, self.config.batch_size)
        for start in range(0, len(prompts), batch_size):
            chunk = list(prompts[start:start + batch_size])
            responses = client.llm_batch_generate(
                chunk,
                use_chat_template=True,
                sampling_params=params,
                show_progress=show_progress,
            )
            for response in responses:
                outputs.extend(_flatten(response))
        return outputs

    @property
    def client(self) -> Any:
        """The underlying ``LLMClient``, created on first use.

        Mining and exploration share one client: tearing a client down and starting a new
        one inside the same process breaks the multiprocessing manager the workers were
        spawned from.
        """
        return self._ensure_client()

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None


def _flatten(response: Any) -> List[str]:
    if response is None:
        return []
    if isinstance(response, str):
        return [response]
    if isinstance(response, dict):
        for key in ("text", "output", "response", "generated_text"):
            if key in response:
                return _flatten(response[key])
        return []
    if isinstance(response, (list, tuple)):
        texts: List[str] = []
        for item in response:
            texts.extend(_flatten(item))
        return texts
    return [str(response)]


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


@dataclass
class CoverageRun:
    """Everything ``evaluate`` needs, so the driver stays testable without a model."""

    records: List[CoverageRecord] = field(default_factory=list)
    reuse_count: int = 0
    generated_count: int = 0
    prefill_miss: int = 0
    parse_failures: int = 0
    elapsed_seconds: float = 0.0
    seeds: List[int] = field(default_factory=list)


def evaluate(
    samples: Sequence[Mapping[str, Any]],
    library: Any,
    split: str,
    prompt_builder: Any,
    executor: Optional[Executor],
    cfg: Mapping[str, Any],
    seeds: Sequence[int] = (0,),
    cache_path: Optional[pathlib.Path] = None,
    dry_run_rows: int = 0,
) -> CoverageRun:
    """Fill the matrix for ``split``.

    ``prompt_builder(sample, strategy, spec) -> str`` renders one prompt; ``executor``
    may be None when a dry run only needs the cache key and the sampling plan. Rows found
    in ``cache_path`` with an identical key are reused, never regenerated.
    """
    from library.prompts import prompt_cache_key

    run = CoverageRun(seeds=list(seeds))
    started = time.time()
    cache = _load_cache(cache_path) if cache_path else {}
    strategies = list(library.strategies)

    pending: List[Tuple[CoverageRecord, str]] = []
    for sample in samples:
        for strategy in strategies:
            for seed in seeds:
                sample_id = str(sample.get("sample_id") or "")
                try:
                    spec = prompt_builder.spec_for(strategy, seed, sample_id=sample_id)
                except TypeError:
                    # A test double may implement the two-argument form.
                    spec = prompt_builder.spec_for(strategy, seed)
                key = prompt_cache_key(
                    spec=spec,
                    sample_id=sample_id,
                    strategy_hash=strategy.prompt_signature(),
                    model_weight_hash=model_weight_hash(executor.config.model_path)
                    if executor
                    else "unset",
                    system_prompt_hash="default",
                    decoding_config_hash=executor.config.hash() if executor else "unset",
                    seed=seed,
                    dataset_split_hash=cfg.get("dataset_split_hash", ""),
                    parser_version=PARSER_VERSION,
                )
                cached = cache.get(key)
                if cached is not None:
                    run.records.append(cached)
                    run.reuse_count += 1
                    continue
                prompt = prompt_builder.build(sample, strategy, seed)
                record = CoverageRecord(
                    sample_id=str(sample.get("sample_id") or ""),
                    strategy_id=strategy.strategy_id,
                    split=split,
                    pred_is_anomaly=None,
                    pred_type=None,
                    ad_correct=False,
                    ati_correct=None,
                    composite_score=0.0,
                    seed=seed,
                    executor_id=executor.executor_id if executor else "none",
                    gt_is_anomaly=bool(sample.get("gt_is_anomaly")),
                    gt_type=sample.get("gt_type"),
                    block_order=prompt_builder.spec_for(strategy, seed).block_order,
                    select_mode=prompt_builder.spec_for(strategy, seed).select_mode,
                    cache_key=key,
                )
                pending.append((record, prompt))
                if dry_run_rows and len(pending) >= dry_run_rows:
                    break
            if dry_run_rows and len(pending) >= dry_run_rows:
                break
        if dry_run_rows and len(pending) >= dry_run_rows:
            break

    if pending and executor is None:
        raise SystemExit(
            "[coverage] rows need generation but no executor was provided; "
            "pass --dry-run to stop before generation"
        )

    if pending:
        prompts = [prompt for _, prompt in pending]
        outputs = executor.generate(prompts) if executor else []
        for (record, _), output in zip(pending, outputs):
            predicted, pred_type, selected, parse_ok = parse_output(output)
            record.pred_is_anomaly = predicted
            record.pred_type = pred_type
            record.selected_strategy = selected
            record.parse_ok = parse_ok
            record.prefill_respected = (
                selected == record.strategy_id if selected is not None else False
            )
            ad_correct, ati_correct, composite = score_cell(
                predicted, pred_type, record.gt_is_anomaly, record.gt_type
            )
            record.ad_correct = ad_correct
            record.ati_correct = ati_correct
            record.composite_score = composite
            run.records.append(record)
            if not parse_ok:
                run.parse_failures += 1
            if record.prefill_respected is False:
                run.prefill_miss += 1
            run.generated_count += 1

    run.elapsed_seconds = time.time() - started
    return run


def _load_cache(path: Optional[pathlib.Path]) -> Dict[str, CoverageRecord]:
    if path is None or not path.exists():
        return {}
    cache: Dict[str, CoverageRecord] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = CoverageRecord.from_dict(json.loads(line))
            if record.cache_key:
                cache[record.cache_key] = record
    return cache


def write_coverage(path: pathlib.Path, records: Iterable[CoverageRecord]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    return path


def summarize(run: CoverageRun, library: Any) -> Dict[str, Any]:
    """Per-strategy success and the prefill statistics the report has to print."""
    from library.bootstrap import wilson_interval

    matrix = build_matrix(run.records)
    per_strategy: Dict[str, Any] = {}
    for strategy in library.strategies:
        strategy_id = strategy.strategy_id
        scores = [
            matrix.score(strategy_id, sample_id)
            for sample_id in matrix.sample_ids
            if matrix.score(strategy_id, sample_id) is not None
        ]
        ad = [
            matrix.ad_success(strategy_id, sample_id)
            for sample_id in matrix.sample_ids
            if matrix.ad_success(strategy_id, sample_id) is not None
        ]
        if not scores:
            per_strategy[strategy_id] = {"n": 0}
            continue
        successes = sum(1 for value in ad if value >= 0.5)
        low, high = wilson_interval(successes, len(ad))
        per_strategy[strategy_id] = {
            "n": len(scores),
            "mean_composite_score": round(sum(scores) / len(scores), 4),
            "ad_success_rate": round(successes / len(ad), 4),
            "ad_success_rate_ci": [round(low, 4), round(high, 4)],
            "estimates_per_cell": min(
                matrix.n_cells(strategy_id, sample_id) for sample_id in matrix.sample_ids
            ),
        }
    from library.metrics import normalize_type

    rejected = [r for r in run.records if r.split == "val"]
    class_a_type_none = sum(
        1
        for r in run.records
        if r.pred_is_anomaly is True and normalize_type(r.pred_type) is None
    )
    return {
        "split": rejected[0].split if rejected else "",
        "cells": len(run.records),
        "strategies": per_strategy,
        "reused_from_cache": run.reuse_count,
        "generated": run.generated_count,
        "parse_failures": run.parse_failures,
        "prefill_miss": run.prefill_miss,
        "prefill_miss_rate": round(
            run.prefill_miss / max(run.generated_count, 1), 4
        ),
        "class_a_type_none_count": class_a_type_none,
        "class_a_type_none_rate": round(
            class_a_type_none / max(len(run.records), 1), 4
        ),
        "seeds": run.seeds,
        "elapsed_seconds": round(run.elapsed_seconds, 1),
        "coverage_estimation_n": len(run.seeds),
    }


def selftest() -> int:
    """Scoring rules and the matrix view, on constructed cells."""
    # detected + right type
    assert score_cell(True, "CPU", True, "CPU") == (True, True, 1.0)
    # detected + wrong type -> 0.5, not 1 and not 0
    assert score_cell(True, "DISK", True, "CPU") == (True, False, 0.5)
    # missed
    assert score_cell(False, None, True, "CPU") == (False, False, 0.0)
    # NORMAL handled right: type accuracy is not applicable
    assert score_cell(False, None, False, None) == (True, None, 1.0)
    # NORMAL false alarm
    assert score_cell(True, "CPU", False, None) == (False, None, 0.0)
    # unparsable counts as "no anomaly"
    assert score_cell(None, None, True, "CPU")[2] == 0.0
    print("scoring rules ok")

    records = [
        CoverageRecord("s1", "S1", "probe", True, "CPU", True, True, 1.0, 0, "ex"),
        CoverageRecord("s1", "S2", "probe", True, "DISK", True, False, 0.5, 0, "ex"),
        CoverageRecord("s2", "S1", "probe", False, None, False, False, 0.0, 0, "ex"),
        CoverageRecord("s2", "S2", "probe", True, "CPU", True, True, 1.0, 0, "ex"),
    ]
    records[0].gt_is_anomaly = True
    records[0].gt_type = "CPU"
    records[1].gt_is_anomaly = True
    records[1].gt_type = "CPU"
    records[3].gt_is_anomaly = True
    records[3].gt_type = "CPU"
    matrix = build_matrix(records)
    assert matrix.score("S1", "s1") == 1.0
    assert matrix.score("S2", "s1") == 0.5
    assert matrix.ad_success("S2", "s1") == 1.0  # detection right, type wrong
    print("matrix view ok: composite_score and ad_correct stay separate")

    # a cell without records is absent, never 0
    assert matrix.score("S1", "s3") is None
    print("missing cell is None, not zero")

    # three seeds per cell average, and the raw rows survive
    matrix2 = CoverageMatrix(strategy_ids=[], sample_ids=[])
    for score in (1.0, 0.5, 0.0):
        matrix2.add(
            CoverageRecord("s1", "S1", "probe", True, "CPU", True, True, score, 0, "ex")
        )
    assert abs(matrix2.score("S1", "s1") - 0.5) < 1e-12
    assert len(matrix2.cells[("S1", "s1")]) == 3
    print("multi-seed averaging ok")

    # exclusive type coverage
    excl = exclusive_type_coverage(records, "S2")
    assert excl["CPU"] == 1, excl  # s2 solved only by S2
    print(f"exclusive type coverage ok: {excl}")

    # parser
    text = (
        "[Select] primary S1 (forced by the router); fallback G\n"
        "**2. Anomaly Detection:**\n<class>A. The window contains a supported anomaly.</class>\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    predicted, pred_type, selected, ok = parse_output(text)
    assert (predicted, pred_type, selected, ok) == (True, "CPU", "S1", True)
    predicted, pred_type, selected, ok = parse_output("garbage with no sections")
    assert predicted is None and not ok
    print("parser ok")

    print("library.coverage selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--split", default="probe", choices=("probe", "val", "test"))
    parser.add_argument("--library", default="results/lib/r0/library_it0.json")
    parser.add_argument("--eg", default="results/lib/r0/eg.jsonl")
    parser.add_argument("--manifest", default="results/lib/r0/split_manifest.json")
    parser.add_argument("--out", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--dry-run", action="store_true", help="build prompts, do not generate")
    parser.add_argument("--samples-per-cell", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    from knowledge.eg_lite import EvidenceGraph, eg_config_from_profile
    from knowledge.signals import EgConfig
    from library.profile import load_profile
    from library.split import SplitManifest
    from library.strategy import Library

    profile = load_profile(args.profile)
    profile.require_gpu("cover")
    out = pathlib.Path(args.out or f"results/lib/r0/coverage_{args.split}.jsonl")

    library = Library.load(pathlib.Path(args.library))
    manifest = SplitManifest.load(pathlib.Path(args.manifest))
    graphs = {
        graph.sample_id: graph
        for graph in (
            EvidenceGraph.from_dict(json.loads(line))
            for line in pathlib.Path(args.eg).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    samples = _samples_for_split(manifest, args.split, profile, args.limit)
    print(f"[coverage] split={args.split} samples={len(samples)} strategies={library.ids()}")

    seeds = tuple(
        range(args.samples_per_cell or int(profile.get("coverage.samples_per_cell") or 1))
    )
    print(f"[coverage] seeds={list(seeds)} cells={len(samples) * len(library.strategies) * len(seeds)}")
    if args.dry_run:
        print("[coverage] dry run: no generation")
        return 0

    print("[coverage] generation requires the LLM executor; wiring is in "
          "library/coverage_runner.py so the matrix code stays testable without a GPU")
    _ = graphs, seeds, out
    return 0


def _samples_for_split(
    manifest: Any, split: str, profile: Any, limit: int = 0
) -> List[Dict[str, Any]]:
    if split == "probe":
        entries = manifest.probe_entries()
    elif split == "val":
        entries = manifest.by_split("val")
    else:
        entries = manifest.by_split("test")
    wanted = int(profile.get("coverage.probe_size") or 0) if split == "probe" else (
        int(profile.get("coverage.val_size") or 0) if split == "val" else len(entries)
    )
    if wanted and len(entries) > wanted:
        entries = entries[:wanted]
    if limit:
        entries = entries[:limit]
    return [
        {
            "sample_id": entry.sample_id,
            "gt_is_anomaly": entry.label_has_anomaly,
            "gt_type": entry.anomaly_type,
            "split": split,
        }
        for entry in entries
    ]


if __name__ == "__main__":
    sys.exit(main())
