"""Stage 4 / S4: build the SFT targets from blind solves with a GT fallback.

The point of S4 is that the model learns a path it can actually walk. So every eligible
window is solved blind first, and the ground truth is only used to (a) select an already
correct blind trajectory, or (b) rationalize a target when no blind attempt succeeded.

Three outcomes are kept apart, never merged:

``blind_success``      the frozen route's primary strategy solved the window blind
``fallback_success``   the primary failed but another top-k entry solved it; P0 drops
                       the sample because the ``[Select]`` label would be a lie
``gt_rationalization`` no attempt solved it, so the target is generated with the GT
                       label block in the prompt and validated afterwards

The training input is rebuilt without the label block after generation. A target that
was produced under GT conditioning must not carry the GT into the SFT prompt.

Validation here is the A-class check only: format, evidence IDs exist, label matches the
ground truth, step count/order matches the selected strategy, and the cited modality
prefixes match the step metadata. It says nothing about whether the evidence supports the
conclusion; that is the B-class check P0 does not implement.

    python -m library.build_sft_targets --stage blind --run-dir results/lib/r0
    python -m library.build_sft_targets --stage targets --run-dir results/lib/r0
    python -m library.build_sft_targets --stage rollouts --run-dir results/lib/r0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SECTION_PATTERN = re.compile(
    r"(?im)^\s*(?:\*\*)?\s*([1-3])\.\s*"
    r"(Explanation|Anomaly\s+Detection|Anomaly\s+Type\s+Identification)"
    r"\s*:?\s*(?:\*\*)?\s*$"
)
CLASS_PATTERN = re.compile(
    r"(?is)<class>\s*([AB])\.\s*"
    r"(The window contains a supported anomaly|"
    r"The window does not contain a supported anomaly)\.\s*</class>"
)
TYPE_PATTERN = re.compile(r"(?is)<type>\s*([^<>\n]+?)\s*</type>")
SELECT_PATTERN = re.compile(
    r"(?im)^\s*\[Select\]\s+primary\s+([A-Za-z0-9_]+)"
    r"(?:[^\n;]*)?(?:[;\n]\s*fallback\s+([A-Za-z0-9_]+))?"
)
STEP_LINE_PATTERN = re.compile(
    r"(?im)^\s*\[([A-Za-z0-9_]+)\.(\d+)\]\s*(.+?)\s*$"
)
EVIDENCE_TOKEN = re.compile(r"\b([MLT]\d+)\b")
SECTION_NAMES = {
    "1": "explanation",
    "2": "detection",
    "3": "type",
}


@dataclass
class ParsedTarget:
    select_primary: Optional[str] = None
    select_fallback: Optional[str] = None
    steps: List[Tuple[str, int, str]] = field(default_factory=list)
    explanation: str = ""
    detection: str = ""
    type_section: str = ""
    think_source: str = ""
    body_source: str = ""

    @property
    def class_value(self) -> Optional[str]:
        matches = list(CLASS_PATTERN.finditer(self.detection))
        if len(matches) != 1 or self.detection.strip() != matches[0].group(0).strip():
            return None
        return matches[0].group(1).upper()

    @property
    def type_value(self) -> Optional[str]:
        matches = list(TYPE_PATTERN.finditer(self.type_section))
        if len(matches) != 1 or self.type_section.strip() != matches[0].group(0).strip():
            return None
        return matches[0].group(1).strip()

    def assistant_message(self) -> str:
        think_lines: List[str] = []
        if self.select_primary:
            fallback = self.select_fallback or self.select_primary
            think_lines.append(
                f"[Select] primary {self.select_primary} "
                f"(why: chosen by the frozen route); fallback {fallback}"
            )
        for strategy_id, index, text in self.steps:
            think_lines.append(f"[{strategy_id}.{index}] {text}")
        think = "\n".join(think_lines)
        think_block = f"<think>\n{think}\n</think>" if think else "<think>\n</think>"
        return (
            f"{think_block}\n\n"
            f"**1. Explanation:**\n{self.explanation}\n\n"
            f"**2. Anomaly Detection:**\n{self.detection}\n\n"
            f"**3. Anomaly Type Identification:**\n{self.type_section}"
        )


@dataclass
class Attempt:
    sample_id: str
    strategy_id: Optional[str]
    branch: str
    primary: Optional[str]
    fallback: Optional[str]
    prompt: str
    output: str
    parsed: Optional[ParsedTarget]
    pred_is_anomaly: Optional[bool]
    pred_type: Optional[str]
    ad_correct: bool
    ati_correct: Optional[bool]
    composite: float
    parse_ok: bool
    valid: bool = False
    errors: List[str] = field(default_factory=list)
    forced: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "strategy_id": self.strategy_id,
            "branch": self.branch,
            "primary": self.primary,
            "fallback": self.fallback,
            "output": self.output,
            "pred_is_anomaly": self.pred_is_anomaly,
            "pred_type": self.pred_type,
            "ad_correct": self.ad_correct,
            "ati_correct": self.ati_correct,
            "composite": self.composite,
            "parse_ok": self.parse_ok,
            "valid": self.valid,
            "errors": self.errors,
            "forced": self.forced,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Attempt":
        output = str(raw.get("output") or "")
        try:
            parsed = parse_target(output)
        except ValueError:
            parsed = None
        return cls(
            sample_id=str(raw.get("sample_id") or ""),
            strategy_id=raw.get("strategy_id"),
            branch=str(raw.get("branch") or ""),
            primary=raw.get("primary"),
            fallback=raw.get("fallback"),
            prompt=str(raw.get("prompt") or ""),
            output=output,
            parsed=parsed,
            pred_is_anomaly=raw.get("pred_is_anomaly"),
            pred_type=raw.get("pred_type"),
            ad_correct=bool(raw.get("ad_correct")),
            ati_correct=raw.get("ati_correct"),
            composite=float(raw.get("composite") or 0.0),
            parse_ok=bool(raw.get("parse_ok")),
            valid=bool(raw.get("valid")),
            errors=list(raw.get("errors") or []),
            forced=bool(raw.get("forced", True)),
        )


@dataclass
class TargetRow:
    sample_id: str
    input: str
    output: str
    label: Dict[str, Any]
    timeseries: List[Any]
    select_primary: Optional[str]
    select_fallback: Optional[str]
    branch: str
    strategy_id: Optional[str]
    source: str
    evidence_ids: List[str]
    round_index: int = 0
    library_hash: str = ""
    date: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "input": self.input,
            "output": self.output,
            "label": self.label,
            "timeseries": self.timeseries,
            "select_primary": self.select_primary,
            "select_fallback": self.select_fallback,
            "branch": self.branch,
            "strategy_id": self.strategy_id,
            "source": self.source,
            "evidence_ids": self.evidence_ids,
            "round_index": self.round_index,
            "library_hash": self.library_hash,
            "date": self.date,
        }

    def messages(self) -> Dict[str, Any]:
        return {
            "messages": [
                {"role": "user", "content": self.input},
                {"role": "assistant", "content": self.output},
            ],
            "sample_id": self.sample_id,
            "source": self.source,
            "branch": self.branch,
        }


# --------------------------------------------------------------------------- #
# parsing and validation
# --------------------------------------------------------------------------- #


def _split_think(text: str) -> Tuple[str, str]:
    if re.search(r"(?i)</think>", text):
        before, after = re.split(r"(?i)</think>", text, maxsplit=1)
        before = re.sub(r"(?is)^.*?<think>", "", before)
        return before.strip(), after.strip()
    return text.strip(), text.strip()


def parse_target(text: str) -> ParsedTarget:
    """Split one library-format output into its think lines and three sections."""
    think_source, body_source = _split_think(text or "")
    matches = list(SECTION_PATTERN.finditer(body_source))
    actual = [match.group(1) for match in matches]
    if actual != ["1", "2", "3"]:
        raise ValueError(
            f"expected sections 1,2,3 in order, got {actual or 'none'}"
        )
    contents: Dict[str, str] = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body_source)
        contents[match.group(1)] = body_source[match.end():end].strip()

    # The select and step lines live in the thinking block. If the model put them in
    # the body, accept them there only before section 1; never from inside a section.
    head = body_source[: matches[0].start()]
    search_space = "\n".join([think_source, head])
    select_match = SELECT_PATTERN.search(search_space)
    # The model often writes the step sequence twice. Keep the first occurrence of each
    # (strategy, step) pair; repeating a step is a format nuisance, not new content.
    steps: List[Tuple[str, int, str]] = []
    seen_steps = set()
    for match in STEP_LINE_PATTERN.finditer(search_space):
        key = (match.group(1), int(match.group(2)))
        if key in seen_steps:
            continue
        seen_steps.add(key)
        steps.append((match.group(1), int(match.group(2)), match.group(3).strip()))
    return ParsedTarget(
        select_primary=select_match.group(1) if select_match else None,
        select_fallback=select_match.group(2) if select_match else None,
        steps=steps,
        explanation=contents["1"],
        detection=contents["2"],
        type_section=contents["3"],
        think_source=think_source,
        body_source=body_source,
    )


def evidence_ids_for(record: Mapping[str, Any]) -> List[str]:
    from knowledge.eg_lite import collect_evidence_ids

    metric_ids, log_ids, span_ids = collect_evidence_ids(record)
    return sorted(set(metric_ids) | set(log_ids) | set(span_ids))


def step_modality(strategy: Any, index: int) -> Optional[str]:
    if strategy is None:
        return None
    for step in strategy.steps:
        if step.index == index - 1:
            return (step.modality or "X").upper()
    return None


def validate_target(
    parsed: ParsedTarget,
    strategy: Any,
    gt_is_anomaly: bool,
    gt_type: Optional[str],
    evidence_ids: Sequence[str],
) -> List[str]:
    """A-class checks. Returns the list of failures; empty means usable."""
    errors: List[str] = []
    class_value = parsed.class_value
    if class_value is None:
        errors.append("Anomaly Detection must be one <class>A|B> tag and nothing else")
    type_value = parsed.type_value
    if type_value is None:
        errors.append("Anomaly Type Identification must be one <type> tag")
    if class_value is not None:
        predicted = class_value == "A"
        if predicted != bool(gt_is_anomaly):
            errors.append(
                f"label mismatch: output class={class_value} gt_anomaly={gt_is_anomaly}"
            )
        if predicted and type_value is not None:
            if type_value.strip().upper() != str(gt_type or "").strip().upper():
                errors.append(
                    f"type mismatch: output={type_value!r} gt={gt_type!r}"
                )

    if not parsed.explanation.strip():
        errors.append("Explanation is empty")

    known = set(evidence_ids)
    cited = set()
    for _, _, text in parsed.steps:
        cited.update(EVIDENCE_TOKEN.findall(text))
    cited.update(EVIDENCE_TOKEN.findall(parsed.explanation))
    missing = sorted(cited - known)
    if missing:
        errors.append(f"cited evidence ids not in the prompt: {missing[:8]}")

    if strategy is not None:
        if parsed.select_primary and parsed.select_primary != strategy.strategy_id:
            # The model sometimes writes a type name ("CPU") where the strategy id
            # belongs. V4 compares this field to the frozen route, so accepting it would
            # put a target in the SFT set that teaches the wrong selection.
            errors.append(
                f"select_primary {parsed.select_primary!r} != strategy "
                f"{strategy.strategy_id!r}"
            )
        expected = list(range(1, len(strategy.steps) + 1))
        indexes = [index for _, index, _ in parsed.steps]
        if indexes != expected:
            errors.append(f"step indexes {indexes} != strategy schema {expected}")
        strategy_ids = {sid for sid, _, _ in parsed.steps}
        if strategy_ids and strategy_ids != {strategy.strategy_id}:
            errors.append(
                f"step lines refer to {sorted(strategy_ids)}, expected "
                f"{strategy.strategy_id}"
            )
        for sid, index, text in parsed.steps:
            modality = step_modality(strategy, index)
            if modality is None:
                continue
            if modality == "X":
                continue
            allowed = set(modality)
            cited = EVIDENCE_TOKEN.findall(text)
            if cited and not any(token[0] in allowed for token in cited):
                errors.append(
                    f"step {sid}.{index} has modality {modality} but cites "
                    f"{sorted(set(cited))}"
                )
    else:
        if parsed.select_primary:
            errors.append("guard target must not select a strategy")
        if parsed.steps:
            errors.append("guard target must not instantiate strategy steps")
    return errors


def score_attempt(
    parsed: Optional[ParsedTarget],
    gt_is_anomaly: bool,
    gt_type: Optional[str],
) -> Tuple[Optional[bool], Optional[str], bool, Optional[bool], float]:
    from library.coverage import score_cell

    if parsed is None or parsed.class_value is None:
        return None, None, False, None, 0.0
    predicted = parsed.class_value == "A"
    pred_type = parsed.type_value if predicted else None
    ad_correct, ati_correct, composite = score_cell(
        predicted, pred_type, gt_is_anomaly, gt_type
    )
    return predicted, pred_type, ad_correct, ati_correct, composite


# --------------------------------------------------------------------------- #
# prompt construction
# --------------------------------------------------------------------------- #


def label_block_for(record: Mapping[str, Any]) -> str:
    from helper.prompt import AIOPS2022_LABEL_BLOCK

    label = record.get("label") or {}
    return AIOPS2022_LABEL_BLOCK.format(
        has_anomaly=label.get("has_anomaly"),
        affected_entity_level=label.get("affected_entity_level"),
        affected_entity=label.get("affected_entity"),
        anomaly_type=label.get("anomaly_type"),
        failure_type=label.get("failure_type"),
        anomaly_start=label.get("anomaly_start"),
        anomaly_end=label.get("anomaly_end"),
    )


def build_spec(
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    library_hash: str,
    library_version: int,
    digest_version: str,
    select_mode: str,
) -> Any:
    from library.prompts import PromptSpec, template_hash

    return PromptSpec(
        block_order="eval",
        select_mode=select_mode,
        strategy_id=strategy_id or "",
        fallback_id=fallback_id or "",
        template_hash=template_hash(),
        library_hash=library_hash,
        library_version=library_version,
        digest_version=digest_version,
    )


def render_target_prompt(
    record: Mapping[str, Any],
    library: Any,
    digest: str,
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    label_block: str = "",
    guard_branch: bool = False,
) -> str:
    from helper.prompt import LIB_EMPTY_LIBRARY
    from library.prompts import (
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        assemble_guidance,
        build_prompt,
    )

    spec = build_spec(
        strategy_id,
        fallback_id,
        library.hash(),
        library.version,
        library.digest_version,
        "self" if strategy_id is None else "forced",
    )
    library_block, _ = library.render_budgeted()
    if guard_branch:
        library_block = LIB_EMPTY_LIBRARY
    return build_prompt(
        record,
        assemble_guidance(),
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        spec,
        library_block=library_block,
        digest_block=digest,
        label_block=label_block,
        has_strategy_block=not guard_branch,
    )


def rank_strategies(route: Any, top_k: int) -> List[str]:
    """The primary first, then the remaining entries by probability.

    The primary must be attempted even when a head ranks another entry higher: it is
    the only entry the frozen route is allowed to write into ``[Select]``.
    """
    ranked = [
        strategy_id
        for strategy_id, _ in sorted(
            (route.probabilities or {}).items(), key=lambda item: (-item[1], item[0])
        )
    ]
    if route.primary:
        ranked = [route.primary] + [sid for sid in ranked if sid != route.primary]
    elif not ranked:
        ranked = ["G"]
    return ranked[: max(1, top_k)]


# --------------------------------------------------------------------------- #
# run context
# --------------------------------------------------------------------------- #


@dataclass
class RunContext:
    run_dir: pathlib.Path
    profile: Any
    manifest: Any
    library: Any
    router: Any
    graphs: Dict[str, Any]
    index: Dict[str, Mapping[str, Any]]
    digests: Dict[str, str]
    guidance: str

    @classmethod
    def load(
        cls,
        run_dir: pathlib.Path,
        profile: Any,
        library_path: Optional[pathlib.Path] = None,
    ) -> "RunContext":
        from knowledge.eg_lite import eg_config_from_profile, load_eg_split, render_digest
        from library.coverage_runner import build_sample_index
        from library.router import Router
        from library.split import SplitManifest
        from library.strategy import Library
        from library.prompts import assemble_guidance

        manifest = SplitManifest.load(run_dir / "split_manifest.json")
        library = Library.load(library_path or latest_library(run_dir))
        router = Router.load(run_dir / "router.json")
        graphs = {g.sample_id: g for g in load_eg_split(run_dir / "eg.jsonl", manifest)}
        index = build_sample_index(run_dir)
        eg_config = eg_config_from_profile(profile)
        digests = {
            sample_id: render_digest(graph, eg_config) for sample_id, graph in graphs.items()
        }
        return cls(
            run_dir=run_dir,
            profile=profile,
            manifest=manifest,
            library=library,
            router=router,
            graphs=graphs,
            index=index,
            digests=digests,
            guidance=assemble_guidance(),
        )

    def entries(self, include_probe: bool = False) -> List[Any]:
        train = [entry for entry in self.manifest.by_split("train")]
        if include_probe:
            return sorted(train, key=lambda entry: entry.sample_id)
        probe_ids = {entry.sample_id for entry in self.manifest.probe_entries()}
        return sorted(
            [entry for entry in train if entry.sample_id not in probe_ids],
            key=lambda entry: entry.sample_id,
        )

    def signature(self, sample_id: str) -> Sequence[float]:
        graph = self.graphs.get(sample_id)
        if graph is None:
            raise KeyError(f"no EG signature for {sample_id}")
        return graph.signature


def latest_library(run_dir: pathlib.Path) -> pathlib.Path:
    candidates = sorted(
        run_dir.glob("library_it*.json"),
        key=lambda path: int(re.sub(r"\D", "", path.stem) or 0),
    )
    if not candidates:
        candidates = sorted(run_dir.glob("library*.json"))
    if not candidates:
        raise SystemExit(
            f"[sft] no library under {run_dir}\n"
            f"fix: python -m library.build_initial_library --run-dir {run_dir}"
        )
    return candidates[-1]


# --------------------------------------------------------------------------- #
# blind solves and rollouts
# --------------------------------------------------------------------------- #


def generate_attempts(
    context: RunContext,
    top_k: int,
    limit: int = 0,
    n_per_strategy: int = 1,
    temperature: float = 0.0,
    include_probe: bool = False,
    executor: Any = None,
) -> List[Attempt]:
    """One blind prompt per top-k entry, or ``n`` samples for the outer rollouts."""
    from library.coverage import score_cell

    entries = context.entries(include_probe=include_probe)
    entries = limit_entries(entries, limit)
    planned: List[Tuple[Any, Any, str, str, str, Optional[str]]] = []
    for entry in entries:
        record = context.index.get(entry.sample_id)
        if record is None:
            continue
        route = context.router.route(entry.sample_id, context.signature(entry.sample_id))
        if route.branch == "guard":
            plans: List[Tuple[str, Optional[str]]] = [(None, None)]
        else:
            plans = [
                (strategy_id, route.fallback)
                for strategy_id in rank_strategies(route, top_k)
            ]
        for strategy_id, fallback_id in plans:
            prompt = render_target_prompt(
                record,
                context.library,
                context.digests.get(entry.sample_id, ""),
                strategy_id,
                fallback_id,
                guard_branch=route.branch == "guard",
            )
            for _ in range(max(1, n_per_strategy)):
                planned.append((entry, record, route, strategy_id, prompt, fallback_id))

    if executor is None:
        raise SystemExit(
            "[sft] generation needs a GPU executor; pass --dry-run to plan only"
        )
    prompts = [item[4] for item in planned]
    outputs = executor.generate(prompts)
    attempts: List[Attempt] = []
    for (entry, record, route, strategy_id, prompt, fallback_id), output in zip(
        planned, outputs
    ):
        try:
            parsed = parse_target(output)
        except ValueError as exc:
            parsed = None
            parse_error = str(exc)
        else:
            parse_error = ""
        predicted, pred_type, ad_correct, ati_correct, composite = score_attempt(
            parsed, entry.label_has_anomaly, entry.anomaly_type
        )
        valid = False
        errors: List[str] = []
        if parsed is None:
            errors = [f"unparseable output: {parse_error}"]
        else:
            if strategy_id and parsed.select_primary and parsed.select_primary != strategy_id:
                errors.append(
                    f"forced strategy {strategy_id} but output selects "
                    f"{parsed.select_primary}"
                )
            if strategy_id and not parsed.select_primary:
                parsed.select_primary = strategy_id
                parsed.select_fallback = fallback_id
            strategy = context.library.get(strategy_id) if strategy_id else None
            errors = validate_target(
                parsed,
                strategy,
                entry.label_has_anomaly,
                entry.anomaly_type,
                evidence_ids_for(record),
            )
            valid = not errors
        attempts.append(
            Attempt(
                sample_id=entry.sample_id,
                strategy_id=strategy_id,
                branch=route.branch,
                primary=route.primary,
                fallback=route.fallback,
                prompt=prompt,
                output=output,
                parsed=parsed,
                pred_is_anomaly=predicted,
                pred_type=pred_type,
                ad_correct=ad_correct,
                ati_correct=ati_correct,
                composite=composite,
                parse_ok=parsed is not None,
                valid=valid,
                errors=errors,
                forced=strategy_id is not None,
            )
        )
    return attempts


def write_attempts(path: pathlib.Path, attempts: Iterable[Attempt]) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for attempt in attempts:
            handle.write(json.dumps(attempt.to_dict(), ensure_ascii=False) + "\n")
    return path


def read_attempts(path: pathlib.Path) -> List[Attempt]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(Attempt.from_dict(json.loads(line)))
    return rows


def limit_entries(entries: Sequence[Any], limit: int) -> List[Any]:
    return list(entries[:limit]) if limit and limit > 0 else list(entries)


# --------------------------------------------------------------------------- #
# GT fallback
# --------------------------------------------------------------------------- #

REPAIR_PROMPT = """The answer below failed the training-target integrity check.

Problems:
{errors}

Original answer:
{output}

Rewrite the whole answer. Keep the three numbered sections and their tags. In the
thinking block, write the `[Select]` line and one `[<strategy>.<step>]` line per step of
the selected strategy, citing only evidence IDs that appear in the prompt. Do not add
text outside the sections.
"""


def repair_target(
    attempt: Attempt,
    strategy: Any,
    gt_is_anomaly: bool,
    gt_type: Optional[str],
    evidence_ids: Sequence[str],
    executor: Any,
    max_repairs: int,
) -> Tuple[Optional[ParsedTarget], List[str]]:
    errors = list(attempt.errors)
    output = attempt.output
    for _ in range(max(0, max_repairs)):
        prompt = REPAIR_PROMPT.format(errors="\n".join(f"- {e}" for e in errors), output=output)
        output = executor.generate([prompt])[0]
        try:
            parsed = parse_target(output)
        except ValueError as exc:
            errors = [f"unparseable repair: {exc}"]
            continue
        if attempt.strategy_id and not parsed.select_primary:
            parsed.select_primary = attempt.strategy_id
            parsed.select_fallback = attempt.fallback
        errors = validate_target(parsed, strategy, gt_is_anomaly, gt_type, evidence_ids)
        if not errors:
            return parsed, []
    return None, errors


def _load_gt_cache(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("sample_id"):
            cache[str(row["sample_id"])] = row
    return cache


def _append_gt_cache(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _target_row_from_parsed(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    route: Any,
    parsed: ParsedTarget,
    strategy_id: Optional[str],
    source: str,
) -> TargetRow:
    guard_branch = route.branch == "guard"
    fallback_id = None if guard_branch else route.fallback
    input_prompt = render_target_prompt(
        record,
        context.library,
        context.digests.get(entry.sample_id, ""),
        strategy_id,
        fallback_id,
        guard_branch=guard_branch,
    )
    return TargetRow(
        sample_id=entry.sample_id,
        input=input_prompt,
        output=parsed.assistant_message(),
        label=dict(record.get("label") or {}),
        timeseries=list(record.get("timeseries") or []),
        select_primary=parsed.select_primary,
        select_fallback=parsed.select_fallback,
        branch=route.branch,
        strategy_id=strategy_id,
        source=source,
        evidence_ids=evidence_ids_for(record),
        round_index=context.library.round_index,
        library_hash=context.library.hash(),
        date=entry.date,
    )


def generate_gt_target(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    route: Any,
    executor: Any,
    repair_max: int,
    gt_cache: Optional[Mapping[str, Mapping[str, Any]]] = None,
    gt_cache_path: Optional[pathlib.Path] = None,
) -> Tuple[Optional[TargetRow], str, List[str]]:
    """GT-conditioned rationalization, then the input is rebuilt without the label."""
    from library.coverage import score_cell

    guard_branch = route.branch == "guard"
    strategy_id = None if guard_branch else (route.primary or "G")
    fallback_id = None if guard_branch else route.fallback
    evidence = evidence_ids_for(record)
    cached = (gt_cache or {}).get(entry.sample_id)
    if cached is not None:
        errors = list(cached.get("errors") or [])
        if not cached.get("valid"):
            return None, "rejected", errors or ["cached GT rejection"]
        try:
            parsed = parse_target(str(cached.get("output") or ""))
        except ValueError as exc:
            return None, "rejected", [f"cached GT output unparseable: {exc}"]
        strategy = context.library.get(strategy_id) if strategy_id else None
        errors = validate_target(
            parsed, strategy, entry.label_has_anomaly, entry.anomaly_type, evidence
        )
        if errors:
            return None, "rejected", errors
        return (
            _target_row_from_parsed(context, entry, record, route, parsed, strategy_id, "gt_rationalization"),
            "gt_rationalization",
            [],
        )
    prompt = render_target_prompt(
        record,
        context.library,
        context.digests.get(entry.sample_id, ""),
        strategy_id,
        fallback_id,
        label_block=label_block_for(record),
        guard_branch=guard_branch,
    )
    output = executor.generate([prompt])[0]
    try:
        parsed = parse_target(output)
    except ValueError as exc:
        parsed = None
        errors = [f"unparseable GT target: {exc}"]
    else:
        if strategy_id and not parsed.select_primary:
            parsed.select_primary = strategy_id
            parsed.select_fallback = fallback_id
        strategy = context.library.get(strategy_id) if strategy_id else None
        errors = validate_target(
            parsed, strategy, entry.label_has_anomaly, entry.anomaly_type, evidence
        )
    if parsed is None or errors:
        attempt = Attempt(
            sample_id=entry.sample_id,
            strategy_id=strategy_id,
            branch=route.branch,
            primary=route.primary,
            fallback=route.fallback,
            prompt=prompt,
            output=output,
            parsed=parsed,
            pred_is_anomaly=None,
            pred_type=None,
            ad_correct=False,
            ati_correct=None,
            composite=0.0,
            parse_ok=parsed is not None,
            valid=False,
            errors=errors or ["validation failed"],
        )
        strategy = context.library.get(strategy_id) if strategy_id else None
        parsed, errors = repair_target(
            attempt, strategy, entry.label_has_anomaly, entry.anomaly_type,
            evidence, executor, repair_max,
        )
        if parsed is None:
            if gt_cache_path is not None:
                _append_gt_cache(
                    gt_cache_path,
                    {
                        "sample_id": entry.sample_id,
                        "output": output,
                        "valid": False,
                        "errors": errors,
                    },
                )
            return None, "rejected", errors
    # The SFT input never carries the reference label.
    input_prompt = render_target_prompt(
        record,
        context.library,
        context.digests.get(entry.sample_id, ""),
        strategy_id,
        fallback_id,
        guard_branch=guard_branch,
    )
    pred, pred_type, _, _, _ = score_attempt(
        parsed, entry.label_has_anomaly, entry.anomaly_type
    )
    row = _target_row_from_parsed(
        context, entry, record, route, parsed, strategy_id, "gt_rationalization"
    )
    if gt_cache_path is not None:
        _append_gt_cache(
            gt_cache_path,
            {
                "sample_id": entry.sample_id,
                "output": parsed.assistant_message(),
                "valid": True,
                "errors": [],
            },
        )
    return row, "gt_rationalization", []


# --------------------------------------------------------------------------- #
# target selection
# --------------------------------------------------------------------------- #


@dataclass
class TargetDecision:
    sample_id: str
    branch: str
    primary: Optional[str]
    source: str
    reason: str
    attempts: int = 0
    primary_correct: bool = False
    topk_correct: bool = False
    target: Optional[TargetRow] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "branch": self.branch,
            "primary": self.primary,
            "source": self.source,
            "reason": self.reason,
            "attempts": self.attempts,
            "primary_correct": self.primary_correct,
            "topk_correct": self.topk_correct,
            "select_primary": self.target.select_primary if self.target else None,
            "strategy_id": self.target.strategy_id if self.target else None,
        }


def refresh_attempt(
    attempt: Attempt,
    context: RunContext,
    record: Mapping[str, Any],
    gt_is_anomaly: bool,
    gt_type: Optional[str],
) -> None:
    """Re-parse and re-validate one saved rollout with the current checks.

    ``blind_rollouts.jsonl`` is written by one process and consumed by another. Keeping
    the old ``valid`` flag would make a parser fix unreachable without regenerating all
    prompts, so the saved text is re-scored here instead.
    """
    try:
        parsed = parse_target(attempt.output)
    except ValueError as exc:
        attempt.parsed = None
        attempt.valid = False
        attempt.errors = [f"unparseable output: {exc}"]
        attempt.parse_ok = False
        return
    attempt.parsed = parsed
    attempt.parse_ok = True
    if attempt.strategy_id and parsed.select_primary and parsed.select_primary != attempt.strategy_id:
        attempt.errors = [
            f"forced strategy {attempt.strategy_id} but output selects "
            f"{parsed.select_primary}"
        ]
        attempt.valid = False
        return
    if attempt.strategy_id and not parsed.select_primary:
        parsed.select_primary = attempt.strategy_id
        parsed.select_fallback = attempt.fallback
    strategy = context.library.get(attempt.strategy_id) if attempt.strategy_id else None
    attempt.errors = validate_target(
        parsed, strategy, gt_is_anomaly, gt_type, evidence_ids_for(record)
    )
    attempt.valid = not attempt.errors
    predicted, pred_type, ad_correct, ati_correct, composite = score_attempt(
        parsed, gt_is_anomaly, gt_type
    )
    attempt.pred_is_anomaly = predicted
    attempt.pred_type = pred_type
    attempt.ad_correct = ad_correct
    attempt.ati_correct = ati_correct
    attempt.composite = composite


def select_targets(
    context: RunContext,
    attempts: Sequence[Attempt],
    executor: Any,
    repair_max: int = 1,
    limit: int = 0,
    fallback_policy: str = "reject",
) -> Tuple[List[TargetRow], List[TargetDecision], Dict[str, Any]]:
    """Decide the source for every eligible window and build the training rows."""
    if fallback_policy != "reject":
        raise ValueError(
            "P0 only supports fallback_policy='reject': a fallback success must not be "
            "written as a primary [Select] label"
        )
    grouped: Dict[str, List[Attempt]] = {}
    for attempt in attempts:
        grouped.setdefault(attempt.sample_id, []).append(attempt)
    entries = limit_entries(context.entries(include_probe=False), limit)
    gt_cache_path = context.run_dir / "gt_rollouts.jsonl"
    gt_cache = _load_gt_cache(gt_cache_path)
    repair_cache_path = context.run_dir / "blind_repairs.jsonl"
    repair_cache = _load_gt_cache(repair_cache_path)
    rows: List[TargetRow] = []
    decisions: List[TargetDecision] = []
    counters: Dict[str, int] = {
        "eligible": 0,
        "blind_valid": 0,
        "blind_invalid": 0,
        "blind_attempts": len(attempts),
        "blind_invalid_attempts": 0,
        "blind_repaired": 0,
        "gt_attempted": 0,
        "gt_rejected": 0,
        "fallback_success": 0,
        "branch_guard_anomaly_dropped": 0,
        "rejected": 0,
    }
    per_type: Dict[str, Dict[str, int]] = {
        "CPU": {"targets": 0, "rejected": 0, "total": 0},
        "MEMORY": {"targets": 0, "rejected": 0, "total": 0},
        "NETWORK": {"targets": 0, "rejected": 0, "total": 0},
        "DISK": {"targets": 0, "rejected": 0, "total": 0},
        "NORMAL": {"targets": 0, "rejected": 0, "total": 0},
    }
    source_counts = {
        "blind_success": 0,
        "fallback_success": 0,
        "gt_rationalization": 0,
        "rejected": 0,
    }
    branch_counts = {"guard": 0, "abstain": 0, "routed": 0}

    for entry in entries:
        record = context.index.get(entry.sample_id)
        if record is None:
            continue
        counters["eligible"] += 1
        branch_key = (entry.anomaly_type or "NORMAL").upper() if entry.label_has_anomaly else "NORMAL"
        per_type.setdefault(branch_key, {"targets": 0, "rejected": 0, "total": 0})
        per_type[branch_key]["total"] += 1
        route = context.router.route(entry.sample_id, context.signature(entry.sample_id))
        candidates = grouped.get(entry.sample_id, [])
        for attempt in candidates:
            refresh_attempt(
                attempt,
                context,
                record,
                entry.label_has_anomaly,
                entry.anomaly_type,
            )
        counters["blind_invalid_attempts"] += sum(
            1 for attempt in candidates if not attempt.valid
        )
        primary_attempts = [
            attempt
            for attempt in candidates
            if attempt.strategy_id == route.primary
            and attempt.branch == route.branch
        ]
        primary_attempt = primary_attempts[0] if primary_attempts else None
        primary_correct = bool(primary_attempt and primary_attempt.ad_correct)
        topk_correct = any(attempt.ad_correct for attempt in candidates)
        # A correct blind answer can fail only the A-class format check. Repair it once
        # with the same no-GT repair prompt used for the GT fallback; this is still a
        # blind success, not a GT rationalization.
        if (
            primary_attempt is not None
            and primary_attempt.ad_correct
            and not primary_attempt.valid
            and executor is not None
        ):
            strategy = (
                context.library.get(primary_attempt.strategy_id)
                if primary_attempt.strategy_id
                else None
            )
            evidence = evidence_ids_for(record)
            cached_repair = repair_cache.get(entry.sample_id)
            if cached_repair is not None:
                if cached_repair.get("valid"):
                    try:
                        repaired = parse_target(str(cached_repair.get("output") or ""))
                    except ValueError:
                        repaired = None
                    if repaired is not None:
                        errors = validate_target(
                            repaired, strategy, entry.label_has_anomaly,
                            entry.anomaly_type, evidence,
                        )
                        if not errors:
                            primary_attempt.parsed = repaired
                            primary_attempt.valid = True
                            primary_attempt.errors = []
                            counters["blind_repaired"] += 1
                        else:
                            counters["blind_invalid"] += 1
                            primary_attempt.errors = errors
                    else:
                        counters["blind_invalid"] += 1
                else:
                    counters["blind_invalid"] += 1
                    primary_attempt.errors = list(cached_repair.get("errors") or [])
            else:
                repaired, repair_errors = repair_target(
                    primary_attempt,
                    strategy,
                    entry.label_has_anomaly,
                    entry.anomaly_type,
                    evidence,
                    executor,
                    repair_max,
                )
                if repaired is not None:
                    primary_attempt.parsed = repaired
                    primary_attempt.valid = True
                    primary_attempt.errors = []
                    counters["blind_repaired"] += 1
                    _append_gt_cache(
                        repair_cache_path,
                        {
                            "sample_id": entry.sample_id,
                            "output": repaired.assistant_message(),
                            "valid": True,
                            "errors": [],
                        },
                    )
                else:
                    counters["blind_invalid"] += 1
                    primary_attempt.errors = repair_errors or primary_attempt.errors
                    _append_gt_cache(
                        repair_cache_path,
                        {
                            "sample_id": entry.sample_id,
                            "output": primary_attempt.output,
                            "valid": False,
                            "errors": primary_attempt.errors,
                        },
                    )
        if primary_attempt is not None:
            if primary_attempt.valid and primary_attempt.ad_correct and primary_attempt.parsed:
                target = _row_from_attempt(context, entry, record, route, primary_attempt, "blind_success")
                rows.append(target)
                counters["blind_valid"] += 1
                source_counts["blind_success"] += 1
                branch_counts[route.branch] = branch_counts.get(route.branch, 0) + 1
                per_type[branch_key]["targets"] += 1
                decisions.append(
                    TargetDecision(
                        entry.sample_id, route.branch, route.primary, "blind_success",
                        "primary blind solve passed the A-class check", len(candidates),
                        primary_correct, topk_correct, target,
                    )
                )
                continue
            if primary_attempt.ad_correct and not primary_attempt.valid:
                counters["blind_invalid"] += 1

        # The primary did not produce a valid target. A different entry solving the
        # window is recorded, never relabelled as a primary success.
        fallback_hit = any(
            attempt.ad_correct and attempt.valid and attempt.strategy_id != route.primary
            for attempt in candidates
        )
        if fallback_hit:
            counters["fallback_success"] += 1
            source_counts["fallback_success"] += 1
            if fallback_policy != "use":
                counters["rejected"] += 1
                source_counts["rejected"] += 1
                per_type[branch_key]["rejected"] += 1
                decisions.append(
                    TargetDecision(
                        entry.sample_id, route.branch, route.primary, "rejected",
                        "primary failed but a fallback entry solved it; P0 does not "
                        "rewrite the [Select] label", len(candidates),
                        primary_correct, topk_correct, None,
                    )
                )
                continue

        counters["gt_attempted"] += 1
        if route.branch == "guard" and entry.label_has_anomaly:
            # Data branch rule, not a faithfulness check: an anomalous window that the
            # guard calls normal has insufficient evidence for a normal target.
            counters["branch_guard_anomaly_dropped"] += 1
            counters["rejected"] += 1
            source_counts["rejected"] += 1
            per_type[branch_key]["rejected"] += 1
            decisions.append(
                TargetDecision(
                    entry.sample_id, route.branch, route.primary, "rejected",
                    "GT is anomalous but normal_guard fired; branch rule drops the sample",
                    len(candidates), primary_correct, topk_correct, None,
                )
            )
            continue
        if executor is None:
            raise SystemExit(
                "[sft] GT rationalization needs the executor; pass --dry-run to stop "
                "before generation"
            )
        target, source, errors = generate_gt_target(
            context, entry, record, route, executor, repair_max,
            gt_cache=gt_cache, gt_cache_path=gt_cache_path,
        )
        if target is None:
            counters["gt_rejected"] += 1
            counters["rejected"] += 1
            source_counts["rejected"] += 1
            per_type[branch_key]["rejected"] += 1
            decisions.append(
                TargetDecision(
                    entry.sample_id, route.branch, route.primary, "rejected",
                    "GT target failed the A-class check after repair: "
                    + "; ".join(errors[:2]),
                    len(candidates), primary_correct, topk_correct, None,
                )
            )
            continue
        rows.append(target)
        source_counts["gt_rationalization"] += 1
        branch_counts[route.branch] = branch_counts.get(route.branch, 0) + 1
        per_type[branch_key]["targets"] += 1
        decisions.append(
            TargetDecision(
                entry.sample_id, route.branch, route.primary, "gt_rationalization",
                "no valid blind target; GT-conditioned target validated",
                len(candidates), primary_correct, topk_correct, target,
            )
        )

    stats = _build_stats(
        context, entries, rows, decisions, counters, source_counts, branch_counts, per_type
    )
    return rows, decisions, stats


def _row_from_attempt(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    route: Any,
    attempt: Attempt,
    source: str,
) -> TargetRow:
    assert attempt.parsed is not None
    return TargetRow(
        sample_id=entry.sample_id,
        input=attempt.prompt,
        output=attempt.parsed.assistant_message(),
        label=dict(record.get("label") or {}),
        timeseries=list(record.get("timeseries") or []),
        select_primary=attempt.parsed.select_primary,
        select_fallback=attempt.parsed.select_fallback,
        branch=route.branch,
        strategy_id=attempt.strategy_id,
        source=source,
        evidence_ids=evidence_ids_for(record),
        round_index=context.library.round_index,
        library_hash=context.library.hash(),
        date=entry.date,
    )


def _build_stats(
    context: RunContext,
    entries: Sequence[Any],
    rows: Sequence[TargetRow],
    decisions: Sequence[TargetDecision],
    counters: Mapping[str, int],
    source_counts: Mapping[str, int],
    branch_counts: Mapping[str, int],
    per_type: Mapping[str, Mapping[str, int]],
) -> Dict[str, Any]:
    from library.strategy import Library

    # Targets are produced only on D_tr \ D_probe (960). Using |D_tr| as the
    # denominator would require 90% of the eligible set to succeed by construction
    # (864/960), because D_probe is never a target; the line therefore uses the S4
    # eligible count. The D_tr ratio is kept for traceability and for the report.
    eligible = max(counters.get("eligible", 0), 1)
    d_tr_size = len(context.manifest.id_sets()["train"])
    target_ratio = len(rows) / eligible
    target_ratio_d_tr = len(rows) / max(d_tr_size, 1)
    min_ratio = float(context.profile.get("sft_data.min_target_ratio_abs") or 0.6)
    max_fallback = float(context.profile.get("sft_data.max_gt_fallback_rate_abs") or 0.6)
    gt_rate = counters.get("gt_attempted", 0) / eligible
    production = {
        "min_target_ratio_abs": min_ratio,
        "max_gt_fallback_rate_abs": max_fallback,
        "denominator": "D_tr \\ D_probe (S4-eligible)",
        "eligible": eligible,
        "n_d_tr": d_tr_size,
        "target_ratio": round(target_ratio, 4),
        "target_ratio_d_tr": round(target_ratio_d_tr, 4),
        "gt_fallback_rate": round(gt_rate, 4),
        "target_ratio_ok": target_ratio >= min_ratio,
        "gt_fallback_rate_ok": gt_rate <= max_fallback,
        "passed": target_ratio >= min_ratio and gt_rate <= max_fallback,
        "note": (
            "target_ratio uses D_tr \\ D_probe, the only S4-eligible set; "
            "target_ratio_d_tr is the same count over the full D_tr and is not the line"
        ),
    }

    probe_distribution = _route_distribution(context, context.manifest.probe_entries())
    train_distribution = _route_distribution(context, context.entries(include_probe=False))
    drift = {}
    for key in ("guard", "abstain", "routed"):
        drift[key] = round(
            train_distribution["branch_share"].get(key, 0.0)
            - probe_distribution["branch_share"].get(key, 0.0),
            4,
        )
    warning = any(abs(value) > 0.10 for value in drift.values())
    return {
        "eligible": counters.get("eligible", 0),
        "n_targets": len(rows),
        "source_counts": dict(source_counts),
        "branch_counts": dict(branch_counts),
        "blind_pass_rate_at_1": round(
            sum(1 for decision in decisions if decision.primary_correct) / eligible, 4
        ),
        "blind_repaired": counters.get("blind_repaired", 0),
        "topk_pass_rate": round(
            sum(1 for decision in decisions if decision.topk_correct) / eligible, 4
        ),
        "primary_blind_success_rate": round(
            counters.get("blind_valid", 0) / eligible, 4
        ),
        "fallback_success_rate": round(
            counters.get("fallback_success", 0) / eligible, 4
        ),
        "gt_fallback_rate": round(gt_rate, 4),
        "validation_rejection_rate": {
            "blind": round(
                counters.get("blind_invalid_attempts", 0)
                / max(counters.get("blind_attempts", 0), 1),
                4,
            ),
            "gt": round(
                counters.get("gt_rejected", 0)
                / max(counters.get("gt_attempted", 0), 1),
                4,
            ),
        },
        "per_type_target_coverage": {
            key: dict(value) for key, value in per_type.items()
        },
        "select_distribution": {
            "probe": probe_distribution,
            "train_minus_probe": train_distribution,
            "branch_share_delta": drift,
            "warning": warning,
            "rule": "any branch share difference above 10 pp is flagged",
        },
        "production_lines": production,
        "library_hash": context.library.hash(),
        "library_version": context.library.version,
        "round_index": context.library.round_index,
        "n_d_tr": d_tr_size,
        "split_policy": (
            "targets are built on D_tr \\ D_probe; the [Select] label is the frozen "
            "router's out-of-sample decision, never a label read"
        ),
    }


def _route_distribution(context: RunContext, entries: Sequence[Any]) -> Dict[str, Any]:
    branch_counts = {"guard": 0, "abstain": 0, "routed": 0}
    primary_counts: Dict[str, int] = {}
    for entry in entries:
        if entry.sample_id not in context.graphs:
            continue
        route = context.router.route(entry.sample_id, context.signature(entry.sample_id))
        branch_counts[route.branch] = branch_counts.get(route.branch, 0) + 1
        key = route.primary or "__none__"
        primary_counts[key] = primary_counts.get(key, 0) + 1
    total = max(sum(branch_counts.values()), 1)
    return {
        "n": total,
        "branch_counts": branch_counts,
        "branch_share": {
            key: round(value / total, 4) for key, value in branch_counts.items()
        },
        "primary_counts": primary_counts,
    }


# --------------------------------------------------------------------------- #
# writing
# --------------------------------------------------------------------------- #


def _fill_placeholders(text: str, timeseries: Sequence[Any]) -> str:
    # The library prompt already carries filled values. If a placeholder survived,
    # fill it with the strict helper rather than shipping a prompt the model cannot read.
    if "<ts><ts/>" not in text:
        return text
    from utils.timeseries_prompt import fill_timeseries_placeholders_strict

    return fill_timeseries_placeholders_strict(text, timeseries)


def write_targets(
    run_dir: pathlib.Path,
    rows: Sequence[TargetRow],
    decisions: Sequence[TargetDecision],
    stats: Mapping[str, Any],
) -> Dict[str, pathlib.Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    target_path = run_dir / "sft_train.jsonl"
    messages_path = run_dir / "sft_train_messages.jsonl"
    text_path = run_dir / "sft_train_messages_text.jsonl"
    decision_path = run_dir / "sft_decisions.jsonl"
    with target_path.open("w", encoding="utf-8") as target_handle, \
            messages_path.open("w", encoding="utf-8") as message_handle, \
            text_path.open("w", encoding="utf-8") as text_handle:
        for row in rows:
            target_handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
            messages = row.messages()
            message_handle.write(json.dumps(messages, ensure_ascii=False) + "\n")
            filled = dict(messages)
            filled["messages"] = [
                dict(message) for message in messages["messages"]
            ]
            filled["messages"][0]["content"] = _fill_placeholders(
                filled["messages"][0]["content"], row.timeseries
            )
            text_handle.write(json.dumps(filled, ensure_ascii=False) + "\n")
    with decision_path.open("w", encoding="utf-8") as handle:
        for decision in decisions:
            handle.write(json.dumps(decision.to_dict(), ensure_ascii=False) + "\n")
    (run_dir / "sft_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "sft_train": target_path,
        "messages": messages_path,
        "messages_text": text_path,
        "decisions": decision_path,
        "stats": run_dir / "sft_stats.json",
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def _make_executor(profile: Any, temperature: float, max_tokens: int) -> Any:
    from library.cli import make_executor

    return make_executor(profile, temperature=temperature, max_tokens=max_tokens)


def run_blind(args: argparse.Namespace) -> int:
    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
    )
    top_k = int(args.top_k or profile.get("sft_data.top_k_blind") or 2)
    entries = limit_entries(context.entries(include_probe=args.include_probe), args.limit)
    if args.dry_run:
        planned = 0
        for entry in entries:
            if entry.sample_id not in context.graphs:
                continue
            route = context.router.route(entry.sample_id, context.signature(entry.sample_id))
            planned += 1 if route.branch == "guard" else min(top_k, len(route.probabilities))
        print(f"[sft] dry run: {len(entries)} samples -> {planned} blind prompts")
        return 0
    profile.require_gpu("sft-data")
    max_tokens = int(
        args.max_tokens
        or profile.get("sft_data.blind_max_tokens")
        or 2048
    )
    executor = _make_executor(
        profile,
        temperature=float(profile.get("coverage.temperature") or 0.0),
        max_tokens=max_tokens,
    )
    try:
        attempts = generate_attempts(
            context,
            top_k=top_k,
            limit=args.limit,
            n_per_strategy=1,
            temperature=float(profile.get("coverage.temperature") or 0.0),
            include_probe=args.include_probe,
            executor=executor,
        )
    finally:
        executor.close()
    path = run_dir / "blind_rollouts.jsonl"
    write_attempts(path, attempts)
    valid = sum(1 for attempt in attempts if attempt.valid)
    print(f"[sft] wrote {path}: {len(attempts)} attempts, {valid} valid")
    return 0


def run_rollouts(args: argparse.Namespace) -> int:
    """Outer-loop rollouts at T=1.0, used by ADD."""
    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
    )
    top_k = int(args.top_k or profile.get("sft_data.top_k_blind") or 2)
    n = int(profile.get("outer.rollout_n") or 2)
    # ``rollout_n`` is per sample, not per strategy. With top_k entries the draw is
    # spread over them so the round's generation budget stays near the profile value.
    n_per_strategy = max(1, n // max(top_k, 1))
    temperature = float(profile.get("outer.rollout_temperature") or 1.0)
    entries = limit_entries(context.entries(include_probe=False), args.limit)
    if args.dry_run:
        print(
        f"[sft] dry run: {len(entries)} samples x {top_k} strategies x "
        f"{n_per_strategy} rollouts, T={temperature}"
    )
        return 0
    profile.require_gpu("outer")
    max_tokens = int(
        args.max_tokens
        or profile.get("sft_data.blind_max_tokens")
        or 2048
    )
    executor = _make_executor(profile, temperature=temperature, max_tokens=max_tokens)
    try:
        attempts = generate_attempts(
            context,
            top_k=top_k,
            limit=args.limit,
            n_per_strategy=n_per_strategy,
            temperature=temperature,
            include_probe=False,
            executor=executor,
        )
    finally:
        executor.close()
    path = run_dir / "rollouts.jsonl"
    write_attempts(path, attempts)
    print(f"[sft] wrote {path}: {len(attempts)} rollouts at T={temperature}")
    return 0


def run_targets(args: argparse.Namespace) -> int:
    from library.profile import load_profile

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
    )
    blind_path = run_dir / "blind_rollouts.jsonl"
    if not blind_path.exists():
        raise SystemExit(
            f"[sft] missing {blind_path}\n"
            f"fix: python -m library.build_sft_targets --stage blind --run-dir {run_dir}"
        )
    attempts = read_attempts(blind_path)
    repair_max = int(profile.get("sft_data.gt_repair_max") or 1)
    if args.dry_run:
        print(
            f"[sft] dry run: {len(attempts)} blind attempts ready for target selection "
            f"over {len(context.entries())} windows"
        )
        return 0
    profile.require_gpu("sft-data")
    max_tokens = int(
        args.max_tokens
        or profile.get("sft_data.gt_max_tokens")
        or 4096
    )
    executor = _make_executor(
        profile,
        temperature=float(profile.get("coverage.temperature") or 0.0),
        max_tokens=max_tokens,
    )
    try:
        rows, decisions, stats = select_targets(
            context,
            attempts,
            executor=executor,
            repair_max=repair_max,
            limit=args.limit,
        )
    finally:
        executor.close()
    paths = write_targets(run_dir, rows, decisions, stats)
    production = stats["production_lines"]
    print(
        f"[sft] targets={len(rows)}/{stats['eligible']} "
        f"blind={stats['source_counts']['blind_success']} "
        f"fallback={stats['source_counts']['fallback_success']} "
        f"gt={stats['source_counts']['gt_rationalization']} "
        f"rejected={stats['source_counts']['rejected']}"
    )
    print(
        f"[sft] target_ratio={production['target_ratio']} "
        f"gt_fallback_rate={production['gt_fallback_rate']} "
        f"lines={'passed' if production['passed'] else 'FAILED'}"
    )
    for key, path in paths.items():
        print(f"[sft] wrote {path}")
    if not production["passed"] and not args.allow_below_floor:
        print(
            "[sft] STOP: a production line failed. Do not start S5. "
            "Raise top_k_blind to 4 and rerun the blind stage, or move to P1.",
            file=sys.stderr,
        )
        return 2
    return 0


def selftest() -> int:
    """Parser, A-class validation, branch choices and the production lines."""
    sample = (
        "<think>\n[Select] primary S1 (why: resource first); fallback G\n"
        "[S1.1] [M01] cpu rises above baseline\n"
        "[S1.2] [T03] error spans confirm impact\n</think>\n\n"
        "**1. Explanation:**\n[M01] is the decisive deviation.\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>A. The window contains a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    parsed = parse_target(sample)
    assert parsed.select_primary == "S1" and parsed.select_fallback == "G"
    assert [index for _, index, _ in parsed.steps] == [1, 2]
    assert parsed.class_value == "A" and parsed.type_value == "CPU"

    from library.strategy import Step, Strategy

    strategy = Strategy(
        "S1", "resource first", "cpu rises", [
            Step(0, "scan cpu metrics", "M"),
            Step(1, "read error spans", "T"),
        ], signature_d1="M",
    )
    evidence = ["M01", "T03", "L00"]
    assert validate_target(parsed, strategy, True, "CPU", evidence) == []
    wrong = parse_target(sample.replace("CPU", "DISK"))
    assert any("type mismatch" in error for error in validate_target(
        wrong, strategy, True, "CPU", evidence
    ))
    missing = parse_target(sample.replace("[M01]", "[M99]", 1))
    assert any("not in the prompt" in error for error in validate_target(
        missing, strategy, True, "CPU", evidence
    ))
    modality = parse_target(sample.replace("[T03]", "[M03]"))
    assert any("modality" in error for error in validate_target(
        modality, strategy, True, "CPU", evidence
    ))
    guard = parse_target(
        "**1. Explanation:**\nno deviation\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>B. The window does not contain a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>None</type>"
    )
    assert validate_target(guard, None, False, None, evidence) == []
    assert guard.assistant_message().startswith("<think>\n</think>")

    # A target read back from disk must still carry the parsed form: S4 writes the
    # blind rollouts first and selects targets in a second process.
    attempt = Attempt(
        sample_id="s1",
        strategy_id="S1",
        branch="routed",
        primary="S1",
        fallback="G",
        prompt="p",
        output=sample,
        parsed=parsed,
        pred_is_anomaly=True,
        pred_type="CPU",
        ad_correct=True,
        ati_correct=True,
        composite=1.0,
        parse_ok=True,
        valid=True,
    )
    restored = Attempt.from_dict(json.loads(json.dumps(attempt.to_dict())))
    assert restored.parsed is not None and restored.parsed.select_primary == "S1"
    assert restored.parsed.assistant_message() == parsed.assistant_message()

    # the assistant message is exactly the S4 shape
    message = parsed.assistant_message()
    assert "<think>\n[Select] primary S1" in message
    assert message.count("**") == 6

    # route ranking keeps the primary even when it is not the highest probability
    class _Route:
        branch = "routed"
        primary = "S1"
        fallback = "S2"
        probabilities = {"S2": 0.9, "S1": 0.1, "G": 0.05}

    ranked = rank_strategies(_Route(), 2)
    assert ranked[0] == "S1" and "S2" in ranked, ranked
    # --- target selection end to end, with a fake router and a fake GT executor ---
    from library.router import RouteDecision
    from library.strategy import Library, Step, Strategy

    class _Entry:
        def __init__(self, sample_id, anomaly_type=None):
            self.sample_id = sample_id
            self.date = "2022-05-01"
            self.anomaly_type = anomaly_type
            self.label_has_anomaly = anomaly_type is not None
            self.stratum = anomaly_type or "NORMAL"

    class _Manifest:
        def __init__(self):
            self._train = [_Entry("s1", "CPU"), _Entry("s2")]
            self._probe = []

        def by_split(self, name):
            return list(self._train) if name == "train" else []

        def probe_entries(self):
            return list(self._probe)

        def id_sets(self):
            return {"train": {"s1", "s2", "s3"}}

    class _Graph:
        signature = [0.0, 1.0]

    class _Router:
        def route(self, sample_id, signature):
            if sample_id == "s1":
                return RouteDecision(
                    sample_id, "routed", "S1", "G", 0.9, {"S1": 0.9, "G": 0.1}
                )
            return RouteDecision(sample_id, "guard", None, None, 0.0, {})

    class _Profile:
        def get(self, dotted, default=None):
            return {
                "sft_data.min_target_ratio_abs": 0.1,
                "sft_data.max_gt_fallback_rate_abs": 1.0,
            }.get(dotted, default)

    def _record(sample_id, anomaly_type=None):
        label = {
            "has_anomaly": anomaly_type is not None,
            "anomaly_type": anomaly_type,
            "affected_entity_level": "node" if anomaly_type else None,
            "affected_entity": "node-1" if anomaly_type else None,
            "failure_type": None,
            "anomaly_start": None,
            "anomaly_end": None,
        }
        return {
            "window_start": "2022-05-01 00:00:00",
            "window_end": "2022-05-01 00:01:00",
            "services": ["svc"],
            "traces": "[T00] span\n",
            "metrics": "[M00] metric <ts><ts/>\n",
            "logs": "[L00] log\n",
            "timeseries": [[1.0]],
            "label": label,
        }

    strategy = Strategy(
        "S1", "resource first", "cpu rises",
        [Step(0, "scan cpu metrics", "M")], signature_d1="M",
    )
    library = Library(strategies=[strategy])
    import tempfile

    selftest_dir = pathlib.Path(tempfile.mkdtemp(prefix="sft_selftest_"))
    context = RunContext(
        run_dir=selftest_dir,
        profile=_Profile(),
        manifest=_Manifest(),
        library=library,
        router=_Router(),
        graphs={"s1": _Graph(), "s2": _Graph()},
        index={"s1": _record("s1", "CPU"), "s2": _record("s2")},
        digests={"s1": "", "s2": ""},
        guidance="",
    )
    blind_output = (
        "[Select] primary S1 (why: cpu); fallback G\n"
        "[S1.1] [M00] cpu rises\n"
        "**1. Explanation:**\n[M00] supports CPU.\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>A. The window contains a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    blind_attempt = Attempt(
        sample_id="s1", strategy_id="S1", branch="routed", primary="S1",
        fallback="G", prompt="prompt-s1", output=blind_output,
        parsed=parse_target(blind_output), pred_is_anomaly=True, pred_type="CPU",
        ad_correct=True, ati_correct=True, composite=1.0, parse_ok=True, valid=True,
    )
    gt_output = (
        "**1. Explanation:**\nNo entity-level deviation.\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>B. The window does not contain a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>None</type>"
    )

    class _Executor:
        def generate(self, prompts):
            return [gt_output for _ in prompts]

    rows, decisions, stats = select_targets(
        context, [blind_attempt], executor=_Executor(), repair_max=0
    )
    assert len(rows) == 2, (rows, decisions)
    assert {row.source for row in rows} == {"blind_success", "gt_rationalization"}
    assert stats["production_lines"]["target_ratio_ok"] is True
    assert stats["source_counts"]["gt_rationalization"] == 1
    assert stats["branch_counts"] == {"guard": 1, "abstain": 0, "routed": 1}
    import shutil

    shutil.rmtree(selftest_dir, ignore_errors=True)
    print("library.build_sft_targets selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--library", default=None)
    parser.add_argument("--model-path", default=None,
                        help="executor override for outer rounds (pi_r)")
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="generation cap; defaults from config/lib_*.yaml: sft_data")
    parser.add_argument("--top-k", type=int, default=0,
                        help="override sft_data.top_k_blind")
    parser.add_argument("--stage", default="all", choices=("blind", "targets", "rollouts", "all"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-probe", action="store_true")
    parser.add_argument("--allow-below-floor", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.stage == "blind":
        return run_blind(args)
    if args.stage == "rollouts":
        return run_rollouts(args)
    if args.stage == "targets":
        return run_targets(args)
    if args.dry_run:
        run_blind(argparse.Namespace(**{**vars(args), "dry_run": True}))
        return 0
    code = run_blind(args)
    if code != 0:
        return code
    return run_targets(args)


if __name__ == "__main__":
    sys.exit(main())
