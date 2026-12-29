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

The training input is a separate render from the generation prompt. Blind solves run
under a forced ``[Select]`` prefill and GT rationalizations run with the reference label
block in the prompt; neither reaches the SFT row. Every input is re-rendered from the
record in the deployed ``self`` form (``--input-mode self``, the default), so ``[Select]``
lives only in the target and a training row matches the evaluator's prompt for the same
window byte for byte. ``--input-mode forced`` exists for a declared forced-deployment
experiment; do not mix the two forms in one dataset.

``--offline-cache`` rebuilds the rows from ``gt_rollouts.jsonl`` and
``blind_repairs.jsonl`` without loading a model; a cache miss is an error instead of a GPU
start.

Validation here is the A-class check only: format, evidence IDs exist, label matches the
ground truth, step count/order matches the selected strategy, and the cited modality
prefixes match the step metadata. It says nothing about whether the evidence supports the
conclusion; that is the B-class check P0 does not implement.

    python -m library.build_sft_targets --stage blind --run-dir results/lib/r0
    python -m library.build_sft_targets --stage targets --run-dir results/lib/r0
    python -m library.build_sft_targets --stage targets --run-dir results/lib/r0 --offline-cache
    python -m library.build_sft_targets --stage rollouts --run-dir results/lib/r0
"""

from __future__ import annotations

import argparse
import hashlib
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
    r"(?im)^\s*\[Select\]\s+primary\s+([A-Za-z0-9_.-]+)"
    r"(?:\s*\(why:\s*([^)\n]*)\))?"
    r"[^\n;]*(?:[;\n]\s*fallback\s+([A-Za-z0-9_.-]+))?"
)
# The reason the old builder hardcoded into every target. Kept as a constant so a cached
# rollout written by it can be recognised and rewritten instead of being shipped again.
CONSTANT_SELECT_REASON = "chosen by the frozen route"
NONE_SELECT_VALUES = {"NONE", "NULL", "NA", "N/A"}
# reject: drop a window whose primary failed but a fallback solved it (the old rule).
# gt_rationalize: keep the route's [Select] and get the target from the GT pass.
FALLBACK_POLICIES = {"reject", "gt_rationalize", "use_topk"}
STEP_LINE_PATTERN = re.compile(
    r"(?im)^\s*\[([A-Za-z0-9_.-]+)\.(\d+)\]\s*(.+?)\s*$"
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
    # The ``why:`` clause of the [Select] line. Generated from the window's own evidence
    # when the model did not write one (see render_select_reason); a constant string
    # teaches nothing, so it is never left in place.
    select_reason: str = ""
    steps: List[Tuple[str, int, str]] = field(default_factory=list)
    verify_line: str = ""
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
            reason = self.select_reason.strip() or CONSTANT_SELECT_REASON
            think_lines.append(
                f"[Select] primary {self.select_primary} "
                f"(why: {reason}); fallback {fallback}"
            )
        for strategy_id, index, text in self.steps:
            think_lines.append(f"[{strategy_id}.{index}] {text}")
        if self.verify_line.strip():
            think_lines.append(f"[Verify] {self.verify_line.strip()}")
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
            # Kept for audit only. The target stage never reads it back: the SFT input
            # is re-rendered from the record, because a rollout written by one process
            # and selected by another must not drive the training text.
            "prompt": self.prompt,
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
    verify_match = re.search(r"(?im)^\s*\[Verify\]\s*(.+?)\s*$", search_space)
    select_primary = select_match.group(1) if select_match else None
    if select_primary and select_primary.strip().upper() in NONE_SELECT_VALUES:
        # The guard prompt used to order a [Select] line while rendering no strategy, so
        # the model wrote ``primary None``. Normalise it to "no selection" instead of
        # rejecting the whole rollout.
        select_primary = None
    return ParsedTarget(
        select_primary=select_primary,
        select_fallback=(
            select_match.group(3) if select_match and select_match.group(3) else None
        ),
        select_reason=(
            (select_match.group(2) or "").strip() if select_match and select_primary else ""
        ),
        steps=steps,
        verify_line=(verify_match.group(1).strip() if verify_match else ""),
        explanation=contents["1"],
        detection=contents["2"],
        type_section=contents["3"],
        think_source=think_source,
        body_source=body_source,
    )


def _clean_think_text(text: str) -> str:
    """Normalize a single <think> step line identically across blind and GT sources."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    cleaned = re.sub(r"^(?:[-*•]\s+)+", "", cleaned)
    cleaned = re.sub(r"^(?:Step\s+\d+\s*[:.)-]?\s*)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\*\*(.+?)\*\*\s*[:.-]?\s*", r"\1: ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_think_steps(parsed: ParsedTarget) -> ParsedTarget:
    """Apply uniform <think> formatting to both blind_success and gt_rationalization.

    Eliminates superficial stylistic cues (markdown bullets, repeated Step prefixes,
    erratic whitespace) that would otherwise leak whether a target came from blind
    rollout or GT rationalization (B4).
    """
    parsed.select_reason = re.sub(r"\s+", " ", str(parsed.select_reason or "")).strip()
    parsed.steps = [
        (strategy_id, index, _clean_think_text(text))
        for strategy_id, index, text in parsed.steps
    ]
    if parsed.verify_line:
        parsed.verify_line = _clean_think_text(parsed.verify_line)
    return parsed


def build_p1_verify_line(
    graph: Any,
    p1_rules: Sequence[Any],
    router_probs: Optional[Mapping[str, float]] = None,
) -> str:
    """Factual, zero-GT-leakage [Verify] summary derived solely from EG + P1 rules + OOS router."""
    from library.knowledge_rules import _rule_triggers

    fired: List[str] = []
    p1_ent = getattr(graph, "p1_entities", None) or {}
    known = (
        set(getattr(graph, "metric_ids", None) or ())
        | set(getattr(graph, "log_ids", None) or ())
        | set(getattr(graph, "span_ids", None) or ())
    )
    for rule in p1_rules:
        if rule.role != "discriminative" or not rule.admitted:
            continue
        if not _rule_triggers(rule, graph):
            continue
        atype = str(rule.anomaly_type or "")
        info = p1_ent.get(atype) or {}
        ent = str(info.get("entity") or "")
        ev_id = str(info.get("evidence_id") or "")
        id_part = f" [{ev_id}]" if (ev_id and (not known or ev_id in known)) else ""
        ent_part = f"@{ent}{id_part}" if ent else id_part
        fired.append(f"{rule.rule_id}({atype}{ent_part})")
    topo = p1_ent.get("topology") or {}
    net_info = p1_ent.get("NETWORK") or {}
    root_ms = float(topo.get("max_root_dur_ms", 0.0))
    gap_ms = float(net_info.get("callee_gap_ms", 0.0))
    gap_edge = str(net_info.get("callee_gap_edge") or "")
    rule_clause = ", ".join(fired[:3]) if fired else "none"
    router_clause = ""
    from knowledge.eg_lite import hide_router_info

    if router_probs and not hide_router_info():
        ranked = sorted(
            ((str(k), float(v)) for k, v in router_probs.items()),
            key=lambda item: (-item[1], item[0]),
        )
        if ranked:
            router_clause = f"router={ranked[0][0]}({ranked[0][1]:.2f}); "
    topo_clause = f"root={root_ms:.1f}ms"
    if gap_edge:
        topo_clause += f", callee_gap({gap_edge})={gap_ms:.1f}ms"
    return f"{router_clause}p1_rules={rule_clause}; {topo_clause}"


def evidence_ids_for(record: Mapping[str, Any]) -> List[str]:
    from knowledge.eg_lite import collect_evidence_ids

    metric_ids, log_ids, span_ids = collect_evidence_ids(record)
    return sorted(set(metric_ids) | set(log_ids) | set(span_ids))


# Which signal a hypothesis entry reads first. The key is the entry's ``target_type``,
# so a hypothesis library routes its own applicability text to the same evidence.
HYPOTHESIS_PRIMARY_SIGNAL = {
    "CPU": "node.M.cpu",
    "MEMORY": "node.M.mem",
    "NETWORK": "edge.latency",
    "DISK": "node.M.disk_io",
}
STRONGEST_DEV_ORDER = (
    "node.M.cpu",
    "node.M.mem",
    "node.M.disk_io",
    "node.M.latency",
    "edge.latency",
)


def _short_number(value: float) -> str:
    from knowledge.eg_lite import _fmt_value

    return _fmt_value(float(value))


def _signal_reason_text(entry: Mapping[str, Any], fallback_name: str) -> str:
    """One grounded clause about a signal: entity, level move, z and the cited id."""
    extras = entry.get("extras") or {}
    entity = str(entry.get("entity") or "").strip()
    series = str(entry.get("metric_name") or fallback_name).strip()
    ids = entry.get("evidence_ids") or []
    metric_id = str(ids[0]) if ids else ""
    pieces: List[str] = []
    if metric_id:
        pieces.append(metric_id)
    label = " ".join(part for part in (entity, series) if part)
    if label:
        pieces.append(label)
    baseline = extras.get("baseline_median")
    value = extras.get("value_at_window")
    relative = extras.get("signed_relative")
    z_score = extras.get("floored_z", extras.get("robust_z"))
    if baseline is not None and value is not None and relative is not None:
        pieces.append(
            f"{_short_number(float(baseline))}->{_short_number(float(value))}"
            f" ({float(relative) * 100:+.0f}%, "
            + (
                "z=flat)"
                if z_score is None or float(z_score) <= 1e-9
                else f"z={float(z_score):.1f})"
            )
        )
    return " ".join(pieces).strip()


def _error_clause(graph: Any) -> str:
    signals = getattr(graph, "signals", {}) or {}
    spans = signals.get("node.T.err_span") or {}
    extras = spans.get("extras") or {}
    count = int(extras.get("err_span_count", 0.0)) if spans.get("present") else 0
    return f"{count} err spans"


def render_select_reason(graph: Any, strategy: Any, primary_id: Optional[str] = None) -> str:
    """A deterministic, evidence-citing ``why`` clause for the [Select] line.

    The reason is read off the window's own signals, never off a label: a fixed string
    ("chosen by the frozen route") teaches the model nothing, and the reason is what the
    model would have to produce at deployment to justify a choice.
    """
    if graph is None or strategy is None:
        return ""
    signals = getattr(graph, "signals", {}) or {}
    target = str(getattr(strategy, "target_type", "") or "").upper()
    primary_id = primary_id or getattr(strategy, "strategy_id", None)
    if target in ("JVM", "CODE_ERROR", "PORT_MISCONFIG"):
        info = (getattr(graph, "p1_entities", None) or {}).get(target) or {}
        ev_id = str(info.get("evidence_id") or "").strip()
        ent = str(info.get("entity") or "").strip()
        metric = str(info.get("metric") or "").strip()
        med = info.get("med")
        val = info.get("val")
        rel = info.get("pos_rel")
        fz = info.get("pos_fz")
        if ev_id or metric:
            pieces: List[str] = []
            if ev_id:
                pieces.append(ev_id)
            label = " ".join(part for part in (ent, metric) if part)
            if label:
                pieces.append(label)
            if target == "JVM" and med is not None and val is not None and rel is not None and (float(med) != 0.0 or float(rel) != 0.0):
                z_part = (
                    "z=flat)"
                    if fz is None or float(fz) <= 1e-9
                    else f"z={float(fz):.1f})"
                )
                pieces.append(
                    f"{_short_number(float(med))}->{_short_number(float(val))}"
                    f" ({float(rel) * 100:+.0f}%, {z_part}"
                )
            elif fz is not None and float(fz) > 0.0:
                pieces.append(f"sig={float(fz):.1f}")
            text = " ".join(pieces).strip()
            if text:
                return text
    if target in HYPOTHESIS_PRIMARY_SIGNAL:
        name = HYPOTHESIS_PRIMARY_SIGNAL[target]
        entry = signals.get(name) or {}
        if entry.get("present"):
            text = _signal_reason_text(entry, name)
            if target == "NETWORK":
                text = f"{text}; {_error_clause(graph)}".strip("; ")
            if text:
                return text
    if target == "NORMAL":
        # The exclusion hypothesis has to cite what it ruled out. The statement is a
        # measurement (largest move + error count), not a claim about the label.
        errors = _error_clause(graph)
        strongest: Optional[Tuple[float, Mapping[str, Any]]] = None
        for name in STRONGEST_DEV_ORDER:
            entry = signals.get(name) or {}
            if not entry.get("present"):
                continue
            strength = abs(float(entry.get("value", 0.0)))
            if strongest is None or strength > strongest[0]:
                strongest = (strength, entry)
        if strongest is not None:
            extras = strongest[1].get("extras") or {}
            ids = strongest[1].get("evidence_ids") or []
            metric_id = str(ids[0]) if ids else ""
            relative = float(extras.get("signed_relative", 0.0))
            return (
                f"highest move {relative * 100:+.0f}%"
                + (f" on {metric_id}" if metric_id else "")
                + f"; {errors}"
            )
        return errors
    # ``G`` and mined entries have no target layer: cite the strongest move instead.
    best: Optional[Tuple[float, str]] = None
    for name in STRONGEST_DEV_ORDER:
        entry = signals.get(name) or {}
        if not entry.get("present"):
            continue
        text = _signal_reason_text(entry, name)
        if not text:
            continue
        strength = abs(float(entry.get("value", 0.0)))
        if best is None or strength > best[0]:
            best = (strength, text)
    if best is not None:
        return best[1]
    return _error_clause(graph)


def resolve_select_reason(
    context: "RunContext", entry: Any, parsed: ParsedTarget
) -> str:
    """Keep the model's grounded reason; otherwise render one from the evidence.

    A blind solve often writes a usable ``why``; a GT rationalization never sees the
    [Select] line (it is prefilled), so its reason must be rendered. Cached rollouts from
    the old builder carry the constant string, which is treated as "missing".
    """
    existing = (parsed.select_reason or "").strip()
    if (
        existing
        and existing.lower() != CONSTANT_SELECT_REASON
        and EVIDENCE_TOKEN.search(existing)
    ):
        return existing
    graph = context.graphs.get(entry.sample_id)
    strategy = context.library.get(parsed.select_primary) if parsed.select_primary else None
    return render_select_reason(graph, strategy, parsed.select_primary)


def step_modality(strategy: Any, index: int) -> Optional[str]:
    if strategy is None:
        return None
    for step in strategy.steps:
        if step.index == index - 1:
            return (step.modality or "X").upper()
    return None


def coerce_step_schema(parsed: ParsedTarget, strategy: Any) -> List[str]:
    """Drop a single trailing summary step the model appended after the last real step.

    ``library_it0`` entries have N steps; many correct rollouts execute 1..N and then
    write an extra N+1 "evaluate anomaly rules" line, because the global entry has that
    shape. Strict equality rejected those rollouts outright (126 GT + 240 blind in the
    r0 audit), so exactly this one shape is truncated to the schema. Any other index
    difference, a step that cites another entry, or two extra steps stay errors.
    """
    if strategy is None or not parsed.steps:
        return []
    expected = list(range(1, len(strategy.steps) + 1))
    indexes = [index for _, index, _ in parsed.steps]
    ids = {strategy_id for strategy_id, _, _ in parsed.steps}
    if indexes == expected + [len(strategy.steps) + 1] and ids == {strategy.strategy_id}:
        parsed.steps = parsed.steps[: len(expected)]
        return [f"dropped trailing step {strategy.strategy_id}.{len(expected) + 1}"]
    if (
        len(expected) >= 2
        and indexes == expected[:-1]
        and ids == {strategy.strategy_id}
        and parsed.class_value in ("A", "B")
        and str(getattr(strategy.steps[-1], "text", "") or "").strip().lower().startswith("conclude")
    ):
        verdict_label = (
            "NORMAL"
            if parsed.class_value == "B"
            else (str(parsed.type_value or "").strip().upper() or "anomaly")
        )
        parsed.steps.append(
            (
                strategy.strategy_id,
                expected[-1],
                f"Conclude {verdict_label} based on the verified evidence above.",
            )
        )
        return [f"appended terminal conclude step {strategy.strategy_id}.{expected[-1]}"]
    return []


def validate_target(
    parsed: ParsedTarget,
    strategy: Any,
    gt_is_anomaly: bool,
    gt_type: Optional[str],
    evidence_ids: Sequence[str],
) -> List[str]:
    """A-class checks. Returns the list of failures; empty means usable."""
    from knowledge.eg_lite import no_p1_card
    from library.prompts import LABEL_MENTION_PATTERN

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

    if no_p1_card():
        # Transfer and held-out runs, where most targets are written with the label in
        # view. The [Verify] line is left out because it is dropped from the target.
        written = "\n".join(
            [parsed.select_reason, parsed.explanation, parsed.detection,
             parsed.type_section, *(text for _, _, text in parsed.steps)]
        )
        if (
            class_value == "B"
            and type_value is not None
            and type_value.strip().upper() != "NONE"
        ):
            errors.append(
                f"class B (no anomaly) must be paired with <type>None</type>, "
                f"not {type_value!r}"
            )
        mention = LABEL_MENTION_PATTERN.search(written)
        if mention:
            errors.append(
                f"the answer says {mention.group(0)!r}: never mention a label, a "
                "reference or the ground truth; argue from the evidence IDs alone"
            )

    if not parsed.explanation.strip():
        errors.append("Explanation is empty")

    known = set(evidence_ids)
    cited = set()
    for _, _, text in parsed.steps:
        cited.update(EVIDENCE_TOKEN.findall(text))
    cited.update(EVIDENCE_TOKEN.findall(parsed.explanation))
    cited.update(EVIDENCE_TOKEN.findall(parsed.select_reason))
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
    from helper.prompt import AIOPS2021_LABEL_BLOCK, AIOPS2022_LABEL_BLOCK, NEZHA_LABEL_BLOCK

    label = record.get("label") or {}
    if "affected_pod" in label and "affected_entity" not in label:
        return NEZHA_LABEL_BLOCK.format(
            has_anomaly=label.get("has_anomaly"),
            affected_pod=label.get("affected_pod"),
            anomaly_type=label.get("anomaly_type"),
            failure_type=label.get("failure_type"),
            anomaly_start=label.get("anomaly_start"),
            anomaly_end=label.get("anomaly_end"),
        )
    if "affected_service" in label and "affected_entity" not in label:
        return AIOPS2021_LABEL_BLOCK.format(
            has_anomaly=label.get("has_anomaly"),
            affected_service=label.get("affected_service"),
            anomaly_type=label.get("anomaly_type"),
            failure_type=label.get("failure_type"),
            anomaly_start=label.get("anomaly_start"),
            anomaly_end=label.get("anomaly_end"),
        )
    return AIOPS2022_LABEL_BLOCK.format(
        has_anomaly=label.get("has_anomaly"),
        affected_entity_level=label.get("affected_entity_level"),
        affected_entity=label.get("affected_entity"),
        anomaly_type=label.get("anomaly_type"),
        failure_type=label.get("failure_type"),
        anomaly_start=label.get("anomaly_start"),
        anomaly_end=label.get("anomaly_end"),
    )


def render_target_prompt(
    record: Mapping[str, Any],
    library: Any,
    digest: str,
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    label_block: str = "",
    guard_branch: bool = False,
    select_mode: str = "forced",
    dataset: Optional[str] = None,
    candidate_ids: Optional[Sequence[str]] = None,
    allowed_types: Optional[Sequence[str]] = None,
    library_block: Optional[str] = None,
) -> str:
    """Render one library prompt; ``select_mode`` decides whether the entry is forced.

    ``forced`` is the generation shape: the frozen route's entry is prefilled so the
    executor solves the window along that path, and a GT-conditioned call sees the
    reference label. ``self`` is the deployment shape and the only one written into
    ``TargetRow.input``. Both go through :func:`library.prompts.render_deploy_prompt`,
    the same renderer the evaluator uses.
    """
    from helper.prompt import LIB_EMPTY_LIBRARY
    from library.prompts import render_deploy_prompt

    if guard_branch:
        library_block = LIB_EMPTY_LIBRARY
    elif library_block is not None:
        pass
    elif candidate_ids:
        # Library.render(only=...) preserves fixed library.strategies order (no order leakage).
        library_block = library.render(only=list(candidate_ids))
    else:
        library_block, _ = library.render_budgeted()
    _, prompt = render_deploy_prompt(
        record,
        library,
        digest,
        select_mode=select_mode,
        strategy_id=strategy_id,
        fallback_id=fallback_id,
        label_block=label_block,
        library_block=library_block,
        has_strategy_block=not guard_branch,
        dataset=dataset or "aiops2022",
        allowed_types=allowed_types,
    )
    return prompt


def shuffled_library_block(library: Any, sample_id: str) -> str:
    """The library block with the non-G cards in a per-sample deterministic order."""
    head = [s for s in library.strategies if s.strategy_id == "G"]
    rest = sorted(
        (s for s in library.strategies if s.strategy_id != "G"),
        key=lambda s: hashlib.sha256(f"{sample_id}:{s.strategy_id}".encode()).hexdigest(),
    )
    return library._render_subset(head + rest)


def context_render_kwargs(context: "RunContext") -> Dict[str, Any]:
    """Dataset and type space shared by every prompt of one run."""
    return {
        "dataset": getattr(context.manifest, "dataset", None),
        "allowed_types": context.allowed_types,
    }


def _build_sft_input(
    context: "RunContext",
    entry: Any,
    record: Mapping[str, Any],
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    input_mode: str = "self",
) -> str:
    """The user message of one SFT row: the deployment render, nothing else.

    The input must not depend on how the target was produced. A blind solve runs under a
    forced prefill and a GT rationalization runs with the reference label in the prompt;
    neither may reach the training text, so the input is re-rendered from the record.

    ``guard`` windows also get the full library block, because that is what the
    evaluator renders at deployment; the guard/no-strategy decision lives in the target
    output, not in the input.
    """
    return render_target_prompt(
        record,
        context.library,
        context.digests.get(entry.sample_id, ""),
        strategy_id,
        fallback_id,
        select_mode=input_mode,
        candidate_ids=context.emb_candidates(entry.sample_id),
        library_block=(
            shuffled_library_block(context.library, entry.sample_id)
            if context.shuffle_library
            else None
        ),
        **context_render_kwargs(context),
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
    crossfit: bool = False
    fold_routers: Dict[int, Any] = field(default_factory=dict)
    p1_rules: List[Any] = field(default_factory=list)
    p1_verify_enabled: bool = False
    emb_routes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    emb_routes_path: str = ""
    # Transfer / held-out runs. ``allowed_types`` is None for in-domain runs, which
    # keeps their prompts unchanged.
    allowed_types: Optional[Tuple[str, ...]] = None
    excluded_types: Tuple[str, ...] = ()
    shuffle_library: bool = False
    # Slow-path / hard-normal filtering (Route 1). Empty means keep all D_tr NORMALs.
    dropped_normal_ids: set = field(default_factory=set)
    normal_filter_stats: Dict[str, Any] = field(default_factory=dict)

    def configure_normal_filter(
        self,
        skip_guard_normals: bool = False,
        guard_p_thr: float = 0.85,
        max_normal_ratio: float = 0.0,
        open_world_gate_path: Optional[pathlib.Path] = None,
        include_probe: bool = False,
    ) -> "RunContext":
        """Optionally drop easy guard NORMAL rows and cap remaining NORMALs by hardness.

        Leaves existing runs unchanged when ``skip_guard_normals`` is False and
        ``max_normal_ratio <= 0``. Uses OOF ``router_fold{0,1}.json`` when ``crossfit``
        is enabled so hardness ranking stays out-of-sample.
        """
        if not skip_guard_normals and float(max_normal_ratio or 0.0) <= 0.0:
            self.dropped_normal_ids = set()
            self.normal_filter_stats = {}
            return self

        gate = None
        disc_rules: List[Any] = []
        if open_world_gate_path is not None:
            from library.open_world_gate import OpenWorldGate, discriminative_rules

            if not open_world_gate_path.exists():
                raise SystemExit(
                    f"[sft] missing --open-world-gate file: {open_world_gate_path}"
                )
            gate = OpenWorldGate.load(open_world_gate_path)
            # Same guard condition as inference: a fired P1 rule keeps the window.
            disc_rules = discriminative_rules(self.run_dir / "knowledge_rules.json")

        base_entries = self.entries(include_probe=include_probe)
        normals = [e for e in base_entries if not e.label_has_anomaly]
        anomalies = [e for e in base_entries if e.label_has_anomaly]

        dropped_guard: set = set()
        remaining_normals: List[Tuple[float, str]] = []
        for entry in normals:
            graph = self.graphs.get(entry.sample_id)
            p_norm: Optional[float] = None
            if self.crossfit and self.fold_routers and graph is not None:
                dec = self.route(entry)
                probs = dict(dec.probabilities or {})
                h_probs = {k: float(v) for k, v in probs.items() if k != "G"}
                total_p = sum(h_probs.values()) or 1.0
                p_norm = h_probs.get("H_NORM", 0.0) / total_p
            elif self.router is not None and not self.crossfit and graph is not None:
                dec = self.route(entry)
                probs = dict(dec.probabilities or {})
                h_probs = {k: float(v) for k, v in probs.items() if k != "G"}
                total_p = sum(h_probs.values()) or 1.0
                p_norm = h_probs.get("H_NORM", 0.0) / total_p

            ood_excess = 0.0
            if gate is not None and graph is not None:
                ood_excess, _, _ = gate.envelope.evaluate_graph(graph)
            elif graph is not None and (getattr(graph, "p1_features", None) or {}):
                # Fallback unsupervised hardness signal when no gate file is supplied.
                ood_excess = max(
                    (float(v) for v in graph.p1_features.values() if float(v) > 0.0),
                    default=0.0,
                )

            if skip_guard_normals and p_norm is not None and p_norm >= float(guard_p_thr):
                in_envelope = gate is None or ood_excess < float(gate.tau_ood)
                if in_envelope and not self._any_rule_fired(disc_rules, graph):
                    dropped_guard.add(entry.sample_id)
                    continue

            # Hardness: prefer lowest p_NORM (closest to anomaly), break ties by highest OOD excess.
            hardness = (1.0 - p_norm) if p_norm is not None else ood_excess
            remaining_normals.append((hardness, entry.sample_id))

        dropped_cap: set = set()
        if float(max_normal_ratio or 0.0) > 0.0 and anomalies:
            cap = max(1, int(round(float(max_normal_ratio) * len(anomalies))))
            if len(remaining_normals) > cap:
                # Sort hardest first (highest hardness, then deterministic sample_id).
                remaining_normals.sort(key=lambda item: (-item[0], item[1]))
                for _, sid in remaining_normals[cap:]:
                    dropped_cap.add(sid)

        self.dropped_normal_ids = dropped_guard | dropped_cap
        self.normal_filter_stats = {
            "skip_guard_normals": bool(skip_guard_normals),
            "guard_p_thr": float(guard_p_thr),
            "max_normal_ratio": float(max_normal_ratio or 0.0),
            "open_world_gate": str(open_world_gate_path) if open_world_gate_path else "",
            "p1_discriminative_rules": len(disc_rules),
            "raw_normals": len(normals),
            "dropped_guard_normals": len(dropped_guard),
            "capped_normals": len(dropped_cap),
            "kept_normals": len(normals) - len(self.dropped_normal_ids),
            "kept_anomalies": len(anomalies),
        }
        print(f"[sft] normal filter: {self.normal_filter_stats}")
        return self

    @staticmethod
    def _any_rule_fired(rules: Sequence[Any], graph: Any) -> bool:
        if not rules:
            return False
        from library.open_world_gate import any_rule_fired

        return any_rule_fired(rules, graph)

    def configure_types(
        self,
        allowed_types: Optional[str] = None,
        exclude_types: Optional[str] = None,
        shuffle_library: bool = False,
    ) -> "RunContext":
        def split_csv(value: Optional[str]) -> Tuple[str, ...]:
            return tuple(t.strip().upper() for t in (value or "").split(",") if t.strip())

        self.excluded_types = split_csv(exclude_types)
        allowed = split_csv(allowed_types)
        if not allowed and self.excluded_types:
            from library.prompts import ALLOWED_ANOMALY_TYPES_BY_DATASET

            allowed = ALLOWED_ANOMALY_TYPES_BY_DATASET[str(self.manifest.dataset)]
        allowed = tuple(t for t in allowed if t not in self.excluded_types)
        self.allowed_types = allowed or None
        self.shuffle_library = bool(shuffle_library)
        return self

    def is_excluded(self, entry: Any) -> bool:
        return bool(
            entry.label_has_anomaly
            and str(entry.anomaly_type or "").upper() in self.excluded_types
        )

    def emb_candidates(self, sample_id: str) -> Optional[List[str]]:
        if not self.emb_routes:
            return None
        info = self.emb_routes.get(sample_id)
        if not info:
            raise KeyError(f"sample_id {sample_id!r} missing from --emb-routes ({self.emb_routes_path})")
        cands = [str(s) for s in (info.get("top2_plus_norm") or []) if s]
        return cands or None

    def emb_top1(self, sample_id: str) -> Optional[str]:
        if not self.emb_routes:
            return None
        info = self.emb_routes.get(sample_id) or {}
        top1 = str(info.get("top1") or "").strip()
        return top1 or None

    @classmethod
    def load(
        cls,
        run_dir: pathlib.Path,
        profile: Any,
        library_path: Optional[pathlib.Path] = None,
        crossfit: bool = False,
        emb_routes_path: Optional[pathlib.Path] = None,
    ) -> "RunContext":
        from knowledge.eg_lite import (
            eg_config_from_profile,
            graph_vector_for_dimensions,
            load_eg_split,
            render_digest_with_p1,
        )
        from library.coverage_runner import build_sample_index
        from library.router import Router
        from library.rules import RuleSet
        from library.split import SplitManifest
        from library.strategy import Library
        from library.prompts import assemble_guidance

        manifest = SplitManifest.load(run_dir / "split_manifest.json")
        library = Library.load(library_path or latest_library(run_dir))
        router = Router.load(run_dir / "router.json")
        fold_routers: Dict[int, Any] = {}
        if crossfit:
            missing = [
                fold for fold in (0, 1)
                if not (run_dir / f"router_fold{fold}.json").exists()
            ]
            if missing:
                raise SystemExit(
                    f"[sft] --crossfit needs router_fold{{0,1}}.json, missing "
                    f"{missing}\n"
                    f"fix: python -m library.router_fit --run-dir {run_dir} "
                    f"--route-target hypothesis --crossfit (a mined library has to be "
                    f"rebuilt with --init-mode hypothesis first)"
                )
            fold_routers = {
                fold: Router.load(run_dir / f"router_fold{fold}.json")
                for fold in (0, 1)
            }
        graphs = {g.sample_id: g for g in load_eg_split(run_dir / "eg.jsonl", manifest)}
        index = build_sample_index(run_dir)
        eg_config = eg_config_from_profile(profile, run_dir)
        p1_rules: List[Any] = []
        p1_verify_enabled = bool(
            eg_config.digest_version == "digest-p1"
            or profile.get("sft_data.faithfulness_checks")
        )
        rules_path = run_dir / "knowledge_rules.json"
        from knowledge.eg_lite import no_p1_card

        if no_p1_card():
            p1_verify_enabled = False
        if p1_verify_enabled and rules_path.exists():
            p1_rules = list(RuleSet.load(rules_path).rules)
        digests: Dict[str, str] = {}
        from knowledge.eg_lite import hide_router_info as _hide_router

        for sample_id, graph in graphs.items():
            router_probs = None
            if (
                not _hide_router()
                and p1_verify_enabled
                and p1_rules
                and eg_config.digest_version == "digest-p1"
            ):
                active_router = router
                if crossfit:
                    fold = manifest.crossfit_fold_of(sample_id)
                    if fold in fold_routers:
                        active_router = fold_routers[fold]
                vec = graph_vector_for_dimensions(
                    graph, getattr(active_router, "dimension_names", None)
                )
                router_probs = active_router.probabilities(vec)
            digests[sample_id] = render_digest_with_p1(
                graph, eg_config, p1_rules, router_probs=router_probs
            )
        emb_routes: Dict[str, Dict[str, Any]] = {}
        emb_routes_str = ""
        if emb_routes_path is not None:
            if not emb_routes_path.exists():
                raise SystemExit(f"[sft] missing --emb-routes file: {emb_routes_path}")
            emb_routes = json.loads(emb_routes_path.read_text(encoding="utf-8"))
            emb_routes_str = str(emb_routes_path)
            print(f"[sft] loaded --emb-routes {emb_routes_path} ({len(emb_routes)} rows)")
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
            crossfit=crossfit,
            fold_routers=fold_routers,
            p1_rules=p1_rules,
            p1_verify_enabled=p1_verify_enabled,
            emb_routes=emb_routes,
            emb_routes_path=emb_routes_str,
        )

    def entries(self, include_probe: bool = False) -> List[Any]:
        train = [
            entry
            for entry in self.manifest.by_split("train")
            if not self.is_excluded(entry)
            and entry.sample_id not in self.dropped_normal_ids
        ]
        if include_probe or self.crossfit:
            # Cross-fitting frees the 480 probe rows: each one is routed by the router
            # fitted on the other fold, so it is out-of-sample like every other row.
            return sorted(train, key=lambda entry: entry.sample_id)
        probe_ids = {entry.sample_id for entry in self.manifest.probe_entries()}
        return sorted(
            [entry for entry in train if entry.sample_id not in probe_ids],
            key=lambda entry: entry.sample_id,
        )

    def route(self, entry: Any) -> Any:
        """Route one entry with the model that did not see its fold (crossfit)."""
        if self.crossfit:
            fold = self.manifest.crossfit_fold_of(entry.sample_id)
            router = self.fold_routers.get(fold)
            if router is not None:
                return router.route(
                    entry.sample_id,
                    self.signature(entry.sample_id, router=router),
                )
        return self.router.route(
            entry.sample_id,
            self.signature(entry.sample_id, router=self.router),
        )

    def signature(self, sample_id: str, router: Any = None) -> Sequence[float]:
        from knowledge.eg_lite import graph_vector_for_dimensions

        graph = self.graphs.get(sample_id)
        if graph is None:
            raise KeyError(f"no EG signature for {sample_id}")
        active = router or self.router
        dims = getattr(active, "dimension_names", None) if active is not None else None
        return graph_vector_for_dimensions(graph, dims)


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
    from knowledge.eg_lite import hide_router_info as _hide_router

    no_router = _hide_router()
    entries = context.entries(include_probe=include_probe)
    entries = limit_entries(entries, limit)
    planned: List[Tuple[Any, Any, str, str, str, Optional[str]]] = []
    for entry in entries:
        record = context.index.get(entry.sample_id)
        if record is None:
            continue
        route = context.route(entry)
        if no_router:
            plans: List[Tuple[Optional[str], Optional[str]]] = [(None, None)]
            eff_select_mode = "self"
            eff_guard = False
        elif route.branch == "guard":
            plans = [(None, None)]
            eff_select_mode = "forced"
            eff_guard = True
        else:
            plans = [
                (strategy_id, route.fallback)
                for strategy_id in rank_strategies(route, top_k)
            ]
            eff_select_mode = "forced"
            eff_guard = False
        for strategy_id, fallback_id in plans:
            prompt = render_target_prompt(
                record,
                context.library,
                context.digests.get(entry.sample_id, ""),
                strategy_id,
                fallback_id,
                guard_branch=eff_guard,
                select_mode=eff_select_mode,
                candidate_ids=context.emb_candidates(entry.sample_id),
                **context_render_kwargs(context),
            )
            for _ in range(max(1, n_per_strategy)):
                planned.append((entry, record, route, strategy_id, prompt, fallback_id))

    if executor is None:
        raise SystemExit(
            "[sft] generation needs a GPU executor; pass --dry-run to plan only"
        )
    prompts = [item[4] for item in planned]
    outputs = executor.generate(prompts)
    if len(outputs) != len(prompts):
        raise RuntimeError(
            f"[sft] {len(prompts)} blind prompts returned {len(outputs)} outputs"
        )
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
        eff_strategy_id = strategy_id
        cand_ids = context.emb_candidates(entry.sample_id)
        if parsed is None:
            errors = [f"unparseable output: {parse_error}"]
        else:
            if no_router:
                eff_strategy_id = parsed.select_primary or (cand_ids[0] if cand_ids else "G")
                if not parsed.select_primary:
                    parsed.select_primary = eff_strategy_id
                    if cand_ids:
                        parsed.select_fallback = next(
                            (s for s in cand_ids if s != eff_strategy_id), eff_strategy_id
                        )
                    else:
                        parsed.select_fallback = fallback_id or "G"
                elif cand_ids and not parsed.select_fallback:
                    parsed.select_fallback = next(
                        (s for s in cand_ids if s != eff_strategy_id), eff_strategy_id
                    )
                strategy = context.library.get(eff_strategy_id)
                errors = validate_target(
                    parsed,
                    strategy,
                    entry.label_has_anomaly,
                    entry.anomaly_type,
                    evidence_ids_for(record),
                )
                if cand_ids and eff_strategy_id not in cand_ids:
                    errors.append(
                        f"selected strategy {eff_strategy_id!r} outside emb candidates {cand_ids}"
                    )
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
        if no_router:
            strategy_id = eff_strategy_id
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


def _repair_prompt(errors: Sequence[str], output: str) -> str:
    return REPAIR_PROMPT.format(errors="\n".join(f"- {e}" for e in errors), output=output)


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
        prompt = _repair_prompt(errors, output)
        output = executor.generate([prompt])[0]
        try:
            parsed = parse_target(output)
        except ValueError as exc:
            errors = [f"unparseable repair: {exc}"]
            continue
        if attempt.strategy_id and not parsed.select_primary:
            parsed.select_primary = attempt.strategy_id
            parsed.select_fallback = attempt.fallback
        coerce_step_schema(parsed, strategy)
        errors = validate_target(parsed, strategy, gt_is_anomaly, gt_type, evidence_ids)
        if not errors:
            return parsed, []
    return None, errors


def _gt_prompt(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    guard_branch: bool,
) -> str:
    from knowledge.eg_lite import no_p1_card
    from library.prompts import (
        LABEL_PRIVACY_NOTE,
        default_strip_dates,
        strip_calendar_dates,
    )

    label_block = label_block_for(record)
    if no_p1_card():
        if default_strip_dates():
            label_block = strip_calendar_dates(label_block)
        label_block = f"{label_block}\n{LABEL_PRIVACY_NOTE}"
    return render_target_prompt(
        record,
        context.library,
        context.digests.get(entry.sample_id, ""),
        strategy_id,
        fallback_id,
        label_block=label_block,
        guard_branch=guard_branch,
        candidate_ids=context.emb_candidates(entry.sample_id),
        **context_render_kwargs(context),
    )


def _check_gt_output(
    context: RunContext,
    entry: Any,
    strategy_id: Optional[str],
    fallback_id: Optional[str],
    evidence: Sequence[str],
    output: str,
) -> Tuple[Optional[ParsedTarget], List[str]]:
    try:
        parsed = parse_target(output)
    except ValueError as exc:
        return None, [f"unparseable GT target: {exc}"]
    if strategy_id and not parsed.select_primary:
        parsed.select_primary = strategy_id
        parsed.select_fallback = fallback_id
    strategy = context.library.get(strategy_id) if strategy_id else None
    coerce_step_schema(parsed, strategy)
    errors = validate_target(
        parsed, strategy, entry.label_has_anomaly, entry.anomaly_type, evidence
    )
    return parsed, errors


def _gt_strategy_id(context: RunContext, entry: Any) -> str:
    """The library entry a label-conditioned target is written under (no-router mode)."""
    key = (entry.anomaly_type or "NORMAL").upper() if entry.label_has_anomaly else "NORMAL"
    strategy_id = {
        "NORMAL": "H_NORM",
        "CPU": "H_CPU",
        "MEMORY": "H_MEM",
        "NETWORK": "H_NET",
        "DISK": "H_DISK",
        "JVM": "H_JVM",
        "CODE_ERROR": "H_CODE",
        "PORT_MISCONFIG": "H_PORT",
    }.get(key, "G")
    return strategy_id if context.library.get(strategy_id) is not None else "G"


def prefetch_target_generations(
    context: RunContext,
    entries: Sequence[Any],
    grouped: Mapping[str, List[Attempt]],
    executor: Any,
    gt_cache: Mapping[str, Any],
    repair_cache: Mapping[str, Any],
    repair_max: int,
) -> None:
    """Generate the repair and GT prompts of the target stage in batches.

    The assembly loop asks for one prompt at a time, which costs a few seconds each and
    takes hours when most blind solves fail. This pass only fills the executor's
    prompt-keyed memo; the loop still builds every prompt and runs every check itself,
    so a prompt that was not predicted here is generated serially as before.
    """
    first: List[str] = []
    pending: List[Tuple[Any, str, List[str], str]] = []
    for entry in entries:
        record = context.index.get(entry.sample_id)
        if record is None or context.emb_candidates(entry.sample_id):
            continue
        candidates = grouped.get(entry.sample_id, [])
        for attempt in candidates:
            refresh_attempt(
                attempt, context, record, entry.label_has_anomaly, entry.anomaly_type
            )
        if any(attempt.ad_correct and attempt.valid for attempt in candidates):
            continue
        cached_repair = repair_cache.get(entry.sample_id)
        if candidates and candidates[0].ad_correct and cached_repair is None:
            first.append(_repair_prompt(candidates[0].errors, candidates[0].output))
        if entry.sample_id in gt_cache or (cached_repair or {}).get("valid"):
            continue
        strategy_id = _gt_strategy_id(context, entry)
        prompt = _gt_prompt(context, entry, record, strategy_id, "G", False)
        first.append(prompt)
        pending.append((entry, strategy_id, evidence_ids_for(record), prompt))
    executor.prefetch(first)
    second: List[str] = []
    if repair_max > 0:
        for entry, strategy_id, evidence, prompt in pending:
            output = executor.generate([prompt])[0]
            parsed, errors = _check_gt_output(
                context, entry, strategy_id, "G", evidence, output
            )
            if parsed is None or errors:
                second.append(_repair_prompt(errors or ["validation failed"], output))
    executor.prefetch(second)
    print(f"[sft] batched generation: {len(first)} first-pass, {len(second)} repair prompts")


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


def drop_verify_line_without_card(parsed: Any) -> None:
    from knowledge.eg_lite import no_p1_card

    if no_p1_card():
        parsed.verify_line = ""


def _target_row_from_parsed(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    route: Any,
    parsed: ParsedTarget,
    strategy_id: Optional[str],
    source: str,
    input_mode: str = "self",
) -> TargetRow:
    guard_branch = route.branch == "guard"
    fallback_id = None if guard_branch else route.fallback
    parsed.select_reason = resolve_select_reason(context, entry, parsed)
    drop_verify_line_without_card(parsed)
    if context.p1_verify_enabled and context.p1_rules and not parsed.verify_line:
        graph = context.graphs.get(entry.sample_id)
        if graph is not None:
            parsed.verify_line = build_p1_verify_line(
                graph, context.p1_rules, router_probs=getattr(route, "probabilities", None)
            )
    normalize_think_steps(parsed)
    return TargetRow(
        sample_id=entry.sample_id,
        input=_build_sft_input(
            context, entry, record, strategy_id, fallback_id, input_mode
        ),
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
    input_mode: str = "self",
) -> Tuple[Optional[TargetRow], str, List[str]]:
    """GT-conditioned rationalization, then the input is rebuilt without the label."""
    guard_branch = route.branch == "guard"
    strategy_id = None if guard_branch else (route.primary or "G")
    fallback_id = None if guard_branch else route.fallback
    evidence = evidence_ids_for(record)
    cached = (gt_cache or {}).get(entry.sample_id)
    if cached is not None:
        # Every cached row is re-parsed and re-validated with the current checks and the
        # current library. A row rejected under an older schema rule (e.g. a step whose
        # modality was corrected) must become usable without regenerating it; returning
        # the stored errors verbatim would make a validation fix unreachable.
        errors = list(cached.get("errors") or [])
        try:
            parsed = parse_target(str(cached.get("output") or ""))
        except ValueError as exc:
            return None, "rejected", [f"cached GT output unparseable: {exc}"]
        if strategy_id and not parsed.select_primary:
            parsed.select_primary = strategy_id
            parsed.select_fallback = fallback_id
        strategy = context.library.get(strategy_id) if strategy_id else None
        coerce_step_schema(parsed, strategy)
        errors = validate_target(
            parsed, strategy, entry.label_has_anomaly, entry.anomaly_type, evidence
        )
        stale_strategy = bool(
            strategy_id
            and parsed.select_primary
            and parsed.select_primary != strategy_id
        )
        if errors and not (executor is not None and stale_strategy):
            return None, "rejected", errors
        if not errors:
            if not cached.get("valid") and gt_cache_path is not None:
                # Persist the recovery so a later pass does not re-check the same rows.
                _append_gt_cache(
                    gt_cache_path,
                    {
                        "sample_id": entry.sample_id,
                        "output": parsed.assistant_message(),
                        "valid": True,
                        "errors": [],
                    },
                )
            return (
                _target_row_from_parsed(
                    context, entry, record, route, parsed, strategy_id,
                    "gt_rationalization", input_mode,
                ),
                "gt_rationalization",
                [],
            )
        # The route primary changed (e.g. tau or the library changed): the cached output
        # is written under another entry, so it is a cache miss, not a rejection. Fall
        # through and regenerate with the current strategy.
    prompt = _gt_prompt(context, entry, record, strategy_id, fallback_id, guard_branch)
    output = executor.generate([prompt])[0]
    parsed, errors = _check_gt_output(
        context, entry, strategy_id, fallback_id, evidence, output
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
    row = _target_row_from_parsed(
        context, entry, record, route, parsed, strategy_id, "gt_rationalization",
        input_mode,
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
    coerce_step_schema(parsed, strategy)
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
    input_mode: str = "self",
    h_norm_guard_p: float = 0.0,
) -> Tuple[List[TargetRow], List[TargetDecision], Dict[str, Any]]:
    """Decide the source for every eligible window and build the training rows.

    ``input_mode`` is the form of the SFT input, not of the generation prompt. The
    deployed form is ``self``, so ``[Select]`` appears only in the target.
    """
    if fallback_policy not in FALLBACK_POLICIES:
        raise ValueError(
            f"fallback_policy must be one of {sorted(FALLBACK_POLICIES)}, "
            f"got {fallback_policy!r}"
        )
    if fallback_policy == "use_topk":
        raise ValueError(
            "fallback_policy='use_topk' would write a non-route entry into [Select] and "
            "needs the v4 relaxation select_in_router_topk; use 'gt_rationalize'"
        )
    if input_mode not in ("self", "forced"):
        raise ValueError(f"input_mode must be self or forced, got {input_mode!r}")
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
        "blind_class_a_type_none": 0,
        "blind_repaired": 0,
        "gt_attempted": 0,
        "gt_rejected": 0,
        "fallback_success": 0,
        "fallback_rationalized": 0,
        "branch_guard_anomaly_dropped": 0,
        "h_norm_guard_anomaly_dropped": 0,
        "emb_cand_miss_total": 0,
        "emb_cand_miss_gt_rationalized": 0,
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

    from knowledge.eg_lite import hide_router_info

    if (
        hide_router_info()
        and hasattr(executor, "prefetch")
        and not getattr(executor, "offline", False)
    ):
        prefetch_target_generations(
            context, entries, grouped, executor, gt_cache, repair_cache, repair_max
        )

    for entry in entries:
        record = context.index.get(entry.sample_id)
        if record is None:
            continue
        counters["eligible"] += 1
        branch_key = (entry.anomaly_type or "NORMAL").upper() if entry.label_has_anomaly else "NORMAL"
        per_type.setdefault(branch_key, {"targets": 0, "rejected": 0, "total": 0})
        per_type[branch_key]["total"] += 1
        from types import SimpleNamespace
        from knowledge.eg_lite import hide_router_info as _hide_router

        no_router = _hide_router()
        cand_ids = context.emb_candidates(entry.sample_id)
        is_emb_miss = False
        candidates = grouped.get(entry.sample_id, [])
        if no_router:
            _gt_sid = _gt_strategy_id(context, entry)
            if cand_ids:
                blind_ok_cand = next(
                    (
                        a
                        for a in candidates
                        if a.ad_correct and a.valid and a.strategy_id in cand_ids
                    ),
                    None,
                )
                if blind_ok_cand is not None:
                    _prim = str(blind_ok_cand.strategy_id)
                elif _gt_sid in cand_ids:
                    _prim = _gt_sid
                else:
                    # Do NOT inject GT strategy into prompt on embedding miss: keep
                    # training distribution faithful and let step 6 falsify/switch.
                    is_emb_miss = True
                    counters["emb_cand_miss_total"] += 1
                    emb_t1 = context.emb_top1(entry.sample_id)
                    _prim = emb_t1 if (emb_t1 and emb_t1 in cand_ids) else cand_ids[0]
                _fb = next((s for s in cand_ids if s != _prim), _prim)
            else:
                _prim = (
                    candidates[0].strategy_id
                    if (candidates and candidates[0].ad_correct and candidates[0].valid)
                    else _gt_sid
                )
                _fb = "G"
            route = SimpleNamespace(
                branch="routed",
                primary=_prim,
                fallback=_fb,
                probabilities={},
                p_primary=0.0,
            )
            for attempt in candidates:
                attempt.branch = "routed"
        else:
            route = context.route(entry)
        for attempt in candidates:
            refresh_attempt(
                attempt,
                context,
                record,
                entry.label_has_anomaly,
                entry.anomaly_type,
            )
            if cand_ids and attempt.strategy_id not in cand_ids:
                attempt.errors.append(
                    f"selected strategy {attempt.strategy_id!r} outside emb candidates {cand_ids}"
                )
                attempt.valid = False
        counters["blind_invalid_attempts"] += sum(
            1 for attempt in candidates if not attempt.valid
        )
        from library.metrics import normalize_type

        counters["blind_class_a_type_none"] += sum(
            1
            for attempt in candidates
            if attempt.pred_is_anomaly is True
            and normalize_type(attempt.pred_type) is None
        )
        if no_router:
            primary_attempts = [
                attempt for attempt in candidates if attempt.ad_correct and attempt.valid
            ] or list(candidates)
        else:
            primary_attempts = [
                attempt
                for attempt in candidates
                if attempt.strategy_id == route.primary
                and attempt.branch == route.branch
            ]
        primary_attempt = primary_attempts[0] if primary_attempts else None
        primary_correct = bool(primary_attempt and primary_attempt.ad_correct)
        topk_correct = any(attempt.ad_correct for attempt in candidates)

        # High-confidence quiet H_NORM anti-flip data-branch guard (P2 Option 2):
        # training an anomaly target when the calibrated router assigns p_NORM >= thr
        # and zero P1 discriminative rules fired teaches the model to flip quiet normal
        # windows into false positives under the 7.45:1 deployment prior.
        if (
            h_norm_guard_p > 0.0
            and entry.label_has_anomaly
            and route.branch == "routed"
            and route.primary
            and float(route.p_primary or 0.0) >= h_norm_guard_p
        ):
            prim_strat = context.library.get(route.primary)
            prim_tgt = str(getattr(prim_strat, "target_type", "") or "").upper()
            if prim_tgt == "NORMAL":
                graph = context.graphs.get(entry.sample_id)
                fired_any = False
                if graph is not None and context.p1_rules:
                    from library.knowledge_rules import _rule_triggers

                    fired_any = any(
                        _rule_triggers(rule, graph)
                        for rule in context.p1_rules
                        if rule.role == "discriminative" and rule.admitted
                    )
                if not fired_any:
                    counters["h_norm_guard_anomaly_dropped"] += 1
                    counters["rejected"] += 1
                    source_counts["rejected"] += 1
                    per_type[branch_key]["rejected"] += 1
                    decisions.append(
                        TargetDecision(
                            entry.sample_id,
                            route.branch,
                            route.primary,
                            "rejected",
                            f"GT is anomalous inside high-confidence quiet {route.primary} "
                            f"(p={float(route.p_primary):.2f} >= {h_norm_guard_p:.2f}, "
                            "no P1 rule fired); anti-flip guard drops sample",
                            len(candidates),
                            primary_correct,
                            topk_correct,
                            None,
                        )
                    )
                    continue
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
                target = _row_from_attempt(
                    context, entry, record, route, primary_attempt, "blind_success",
                    input_mode,
                )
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
            if fallback_policy == "reject":
                counters["rejected"] += 1
                source_counts["rejected"] += 1
                per_type[branch_key]["rejected"] += 1
                decisions.append(
                    TargetDecision(
                        entry.sample_id, route.branch, route.primary, "rejected",
                        "primary failed but a fallback entry solved it; "
                        "fallback_policy=reject keeps the [Select] label on the route",
                        len(candidates), primary_correct, topk_correct, None,
                    )
                )
                continue
            # gt_rationalize: keep the route's [Select] and get a target from the
            # GT-conditioned pass. The fallback success is evidence that the window is
            # solvable, not a licence to rewrite the selection label.
            counters["fallback_rationalized"] += 1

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
            gt_cache=gt_cache, gt_cache_path=gt_cache_path, input_mode=input_mode,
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
        if is_emb_miss:
            counters["emb_cand_miss_gt_rationalized"] += 1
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
        context, entries, rows, decisions, counters, source_counts, branch_counts,
        per_type, input_mode, crossfit=context.crossfit,
    )
    return rows, decisions, stats


def _row_from_attempt(
    context: RunContext,
    entry: Any,
    record: Mapping[str, Any],
    route: Any,
    attempt: Attempt,
    source: str,
    input_mode: str = "self",
) -> TargetRow:
    assert attempt.parsed is not None
    guard_branch = route.branch == "guard"
    attempt.parsed.select_reason = resolve_select_reason(
        context, entry, attempt.parsed
    )
    drop_verify_line_without_card(attempt.parsed)
    if context.p1_verify_enabled and context.p1_rules and not attempt.parsed.verify_line:
        graph = context.graphs.get(entry.sample_id)
        if graph is not None:
            attempt.parsed.verify_line = build_p1_verify_line(
                graph, context.p1_rules, router_probs=getattr(route, "probabilities", None)
            )
    normalize_think_steps(attempt.parsed)
    return TargetRow(
        sample_id=entry.sample_id,
        # Re-rendered from the record: the rollout's own prompt is a generation prompt
        # (forced prefill, and for a GT fallback a reference label) and must not be
        # reused as training text.
        input=_build_sft_input(
            context,
            entry,
            record,
            None if guard_branch else attempt.strategy_id,
            None if guard_branch else attempt.fallback,
            input_mode,
        ),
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


def _label_of(row: Any) -> str:
    label = getattr(row, "label", None) or (row.get("label") if isinstance(row, Mapping) else None) or {}
    if not label.get("has_anomaly"):
        return "NORMAL"
    return str(label.get("anomaly_type") or "NORMAL").upper()


def _label_x_source(
    rows: Sequence[TargetRow],
    per_type: Mapping[str, Mapping[str, int]],
) -> Tuple[Dict[str, Dict[str, int]], Optional[float]]:
    """Given labels by target source, plus the GT/blind imbalance across labels.

    If anomalies arrive mostly from GT rationalization and NORMAL rows mostly from blind
    solves, the model can learn the label from the text style instead of the evidence.
    The gap makes that measurable instead of an assumption.
    """
    observed = {_label_of(r) for r in rows} | set(per_type.keys())
    if "CODE_ERROR" in observed or "PORT_MISCONFIG" in observed:
        labels = ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK", "JVM", "CODE_ERROR", "PORT_MISCONFIG")
    elif "JVM" in observed:
        labels = ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK", "JVM")
    else:
        labels = ("NORMAL", "CPU", "MEMORY", "NETWORK", "DISK")
    table: Dict[str, Dict[str, int]] = {
        label: {"blind_success": 0, "gt_rationalization": 0, "rejected": 0}
        for label in labels
    }
    for row in rows:
        label = _label_of(row)
        bucket = table.setdefault(
            label, {"blind_success": 0, "gt_rationalization": 0, "rejected": 0}
        )
        if row.source in bucket:
            bucket[row.source] += 1
    for label, counts in per_type.items():
        bucket = table.setdefault(
            label, {"blind_success": 0, "gt_rationalization": 0, "rejected": 0}
        )
        bucket["rejected"] += int(counts.get("rejected", 0))
    normal = table["NORMAL"]
    normal_total = normal["blind_success"] + normal["gt_rationalization"]
    anomaly_total = sum(
        table[label]["blind_success"] + table[label]["gt_rationalization"]
        for label in labels if label != "NORMAL"
    )
    anomaly_gt = sum(table[label]["gt_rationalization"] for label in labels if label != "NORMAL")
    if not normal_total or not anomaly_total:
        return table, None
    gap = abs(anomaly_gt / anomaly_total - normal["gt_rationalization"] / normal_total)
    return table, round(gap, 4)


def _build_stats(
    context: RunContext,
    entries: Sequence[Any],
    rows: Sequence[TargetRow],
    decisions: Sequence[TargetDecision],
    counters: Mapping[str, int],
    source_counts: Mapping[str, int],
    branch_counts: Mapping[str, int],
    per_type: Mapping[str, Mapping[str, int]],
    input_mode: str = "self",
    crossfit: bool = False,
) -> Dict[str, Any]:
    from library.strategy import Library

    # Targets are produced only on D_tr \ D_probe (960). Using |D_tr| as the
    # denominator would require 90% of the eligible set to succeed by construction
    # (864/960), because D_probe is never a target; the line therefore uses the S4
    # eligible count. The D_tr ratio is kept for traceability and for the report.
    eligible = max(counters.get("eligible", 0), 1)
    d_tr_size = len(context.manifest.id_sets()["train"])
    label_x_source, source_gap = _label_x_source(rows, per_type)
    target_ratio = len(rows) / eligible
    target_ratio_d_tr = len(rows) / max(d_tr_size, 1)
    min_ratio = float(context.profile.get("sft_data.min_target_ratio_abs") or 0.6)
    max_fallback = float(context.profile.get("sft_data.max_gt_fallback_rate_abs") or 0.6)
    gt_attempted = int(counters.get("gt_attempted", 0))
    fallback_rat = int(counters.get("fallback_rationalized", 0))
    pure_gt_count = max(0, gt_attempted - fallback_rat)
    gt_rate = gt_attempted / eligible
    pure_gt_rate = pure_gt_count / eligible
    fallback_rat_rate = fallback_rat / eligible
    faithfulness_violations = 0
    if context.p1_rules and context.p1_verify_enabled:
        from library.knowledge_rules import check_faithfulness

        for row in rows:
            graph = context.graphs.get(row.sample_id)
            if graph is not None and check_faithfulness(
                row.output, graph, context.p1_rules, require_verify=True
            ):
                faithfulness_violations += 1
    production = {
        "min_target_ratio_abs": min_ratio,
        "max_gt_fallback_rate_abs": max_fallback,
        "denominator": (
            "D_tr (crossfit: every row is out-of-sample for the router that routes it)"
            if crossfit
            else "D_tr \\ D_probe (S4-eligible)"
        ),
        "eligible": eligible,
        "n_d_tr": d_tr_size,
        "crossfit": bool(crossfit),
        "target_ratio": round(target_ratio, 4),
        "target_ratio_d_tr": round(target_ratio_d_tr, 4),
        "gt_fallback_rate": round(gt_rate, 4),
        "pure_gt_fallback_rate": round(pure_gt_rate, 4),
        "fallback_rationalized_rate": round(fallback_rat_rate, 4),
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
        "input_mode": input_mode,
        "source_counts": dict(source_counts),
        "label_x_source": label_x_source,
        "source_imbalance_gap": source_gap,
        "fallback_rationalized": fallback_rat,
        "pure_gt_fallback_count": pure_gt_count,
        "pure_gt_fallback_rate": round(pure_gt_rate, 4),
        "fallback_rationalized_rate": round(fallback_rat_rate, 4),
        "think_normalized": True,
        "p1_verify_enabled": bool(context.p1_verify_enabled and context.p1_rules),
        "faithfulness_violations": faithfulness_violations,
        "h_norm_guard_anomaly_dropped": counters.get("h_norm_guard_anomaly_dropped", 0),
        "emb_routes_path": context.emb_routes_path,
        "emb_cand_miss_total": counters.get("emb_cand_miss_total", 0),
        "emb_cand_miss_gt_rationalized": counters.get("emb_cand_miss_gt_rationalized", 0),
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
        "blind_class_a_type_none": {
            "count": counters.get("blind_class_a_type_none", 0),
            "rate": round(
                counters.get("blind_class_a_type_none", 0)
                / max(counters.get("blind_attempts", 0), 1),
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
        "crossfit": bool(crossfit),
        "split_policy": (
            "crossfit: every D_tr row is routed by the router_fold fitted on the other "
            "fold, so [Select] stays out-of-sample on all 1440 rows"
            if crossfit
            else "targets are built on D_tr \\ D_probe; the [Select] label is the "
            "frozen router's out-of-sample decision, never a label read"
        ),
    }


def _route_distribution(context: RunContext, entries: Sequence[Any]) -> Dict[str, Any]:
    branch_counts = {"guard": 0, "abstain": 0, "routed": 0}
    primary_counts: Dict[str, int] = {}
    for entry in entries:
        if entry.sample_id not in context.graphs:
            continue
        route = context.route(entry)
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


HYPOTHESIS_ID_BY_TYPE = {
    "CPU": "H_CPU",
    "MEMORY": "H_MEM",
    "NETWORK": "H_NET",
    "DISK": "H_DISK",
    "JVM": "H_JVM",
    "CODE_ERROR": "H_CODE",
    "PORT_MISCONFIG": "H_PORT",
}


def transfer_violations(context: RunContext, path: pathlib.Path) -> Optional[Dict[str, int]]:
    """Count forbidden content in the S5 training text of a transfer / held-out run.

    Returns None for in-domain runs. Held-out labels are checked where they would act as
    labels: the K1 entries, the allowed list, strategy ids and ``<type>`` tags. Metric
    family words such as ``disk`` are evidence vocabulary and stay.
    """
    from knowledge.eg_lite import no_p1_card
    from library.prompts import (
        LABEL_MENTION_PATTERN,
        P1_RULE_ID_PATTERN,
        default_strip_dates,
    )

    if not (no_p1_card() or context.allowed_types):
        return None
    counts = {"rows_with_p1_router": 0, "rows_with_dis_rule": 0,
              "rows_with_date": 0, "rows_with_held_out_label": 0,
              "rows_with_label_mention": 0}
    date_pattern = re.compile(r"\b20\d\d-\d\d-\d\d")
    held = context.excluded_types
    allowed_line = "/".join(context.allowed_types or ())
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            messages = json.loads(line)["messages"]
            text = "\n".join(str(m.get("content") or "") for m in messages)
            if no_p1_card():
                counts["rows_with_label_mention"] += bool(
                    LABEL_MENTION_PATTERN.search(str(messages[-1].get("content") or ""))
                )
                counts["rows_with_p1_router"] += "p1-router" in text
                counts["rows_with_dis_rule"] += bool(P1_RULE_ID_PATTERN.search(text))
            if default_strip_dates():
                counts["rows_with_date"] += bool(date_pattern.search(text))
            leaked = any(
                f"<type>{name}</type>" in text
                or f"\n- {name}:" in text
                or f"\n- {HYPOTHESIS_ID_BY_TYPE[name]} (" in text
                for name in held
            )
            if allowed_line and f"allowed categories {allowed_line}." not in text:
                leaked = True
            counts["rows_with_held_out_label"] += leaked
    return counts


def _make_executor(profile: Any, temperature: float, max_tokens: int) -> Any:
    from library.cli import make_executor

    return make_executor(profile, temperature=temperature, max_tokens=max_tokens)


class _LazyExecutor:
    """Start the vLLM executor on the first generation call, not on construction.

    ``--stage targets`` can be served entirely from ``gt_rollouts.jsonl`` and
    ``blind_repairs.jsonl``. Loading a model for that case wastes a GPU and fails on a
    CPU box, so the executor is built only when a cache miss actually needs generation.
    ``offline`` turns a miss into an error with a runnable fix instead of a silent GPU
    start.
    """

    def __init__(
        self,
        profile: Any,
        temperature: float,
        max_tokens: int,
        offline: bool = False,
    ) -> None:
        self.profile = profile
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.offline = offline
        self._executor: Any = None
        self._memo: Dict[str, str] = {}
        self.generated = 0
        self.serial = 0

    def _ensure(self) -> Any:
        if self._executor is not None:
            return self._executor
        if self.offline:
            raise SystemExit(
                "[sft] --offline-cache was given but the target stage needs generation:\n"
                "[sft]   gt_rollouts.jsonl / blind_repairs.jsonl do not cover every sample\n"
                "[sft] fix: rerun without --offline-cache:\n"
                "[sft]      python -m library.build_sft_targets --stage targets "
                "--run-dir <run-dir> --model-path <reference-model>"
            )
        self.profile.require_gpu("sft-data")
        self._executor = _make_executor(
            self.profile, temperature=self.temperature, max_tokens=self.max_tokens
        )
        return self._executor

    def _run(self, prompts: Sequence[str]) -> List[str]:
        outputs = self._ensure().generate(prompts)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f"[sft] {len(prompts)} prompts returned {len(outputs)} outputs; "
                "they can no longer be matched to samples"
            )
        self.generated += len(prompts)
        return outputs

    def prefetch(self, prompts: Sequence[str]) -> None:
        """Generate ``prompts`` as one batch and keep each output under its prompt."""
        missing = list(dict.fromkeys(p for p in prompts if p not in self._memo))
        if missing:
            self._memo.update(zip(missing, self._run(missing)))

    def generate(self, prompts: Sequence[str]) -> List[str]:
        missing = [p for p in prompts if p not in self._memo]
        fresh = dict(zip(missing, self._run(missing))) if missing else {}
        self.serial += len(missing)
        return [self._memo[p] if p in self._memo else fresh[p] for p in prompts]

    def close(self) -> None:
        if self._executor is not None:
            self._executor.close()
            self._executor = None


def run_blind(args: argparse.Namespace) -> int:
    from library.profile import load_profile, read_float

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    emb_routes_path = pathlib.Path(args.emb_routes) if getattr(args, "emb_routes", None) else None
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
        crossfit=bool(getattr(args, "crossfit", False)),
        emb_routes_path=emb_routes_path,
    ).configure_types(
        allowed_types=getattr(args, "allowed_types", None),
        exclude_types=getattr(args, "exclude_types", None),
        shuffle_library=getattr(args, "shuffle_library", False),
    ).configure_normal_filter(
        skip_guard_normals=bool(getattr(args, "skip_guard_normals", False)),
        guard_p_thr=float(getattr(args, "guard_p_thr", 0.85) or 0.85),
        max_normal_ratio=float(getattr(args, "max_normal_ratio", 0.0) or 0.0),
        open_world_gate_path=(
            pathlib.Path(args.open_world_gate)
            if getattr(args, "open_world_gate", None)
            else None
        ),
        include_probe=bool(getattr(args, "include_probe", False)),
    )
    top_k = int(args.top_k or profile.get("sft_data.top_k_blind") or 2)
    entries = limit_entries(context.entries(include_probe=args.include_probe), args.limit)
    if args.dry_run:
        planned = 0
        for entry in entries:
            if entry.sample_id not in context.graphs:
                continue
            route = context.route(entry)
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
        temperature=read_float(profile, "coverage.temperature", 0.0),
        max_tokens=max_tokens,
    )
    try:
        attempts = generate_attempts(
            context,
            top_k=top_k,
            limit=args.limit,
            n_per_strategy=1,
            temperature=read_float(profile, "coverage.temperature", 0.0),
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
    from library.profile import load_profile, read_float

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    emb_routes_path = pathlib.Path(args.emb_routes) if getattr(args, "emb_routes", None) else None
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
        crossfit=bool(getattr(args, "crossfit", False)),
        emb_routes_path=emb_routes_path,
    ).configure_types(
        allowed_types=getattr(args, "allowed_types", None),
        exclude_types=getattr(args, "exclude_types", None),
        shuffle_library=getattr(args, "shuffle_library", False),
    )
    top_k = int(args.top_k or profile.get("sft_data.top_k_blind") or 2)
    n = int(profile.get("outer.rollout_n") or 2)
    # ``rollout_n`` is per sample, not per strategy. With top_k entries the draw is
    # spread over them so the round's generation budget stays near the profile value.
    n_per_strategy = max(1, n // max(top_k, 1))
    temperature = read_float(profile, "outer.rollout_temperature", 1.0)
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
    from library.profile import load_profile, read_float

    run_dir = pathlib.Path(args.run_dir)
    profile = load_profile(args.profile)
    if getattr(args, "model_path", None):
        profile.params["dataset_llm_path"] = args.model_path
    emb_routes_path = pathlib.Path(args.emb_routes) if getattr(args, "emb_routes", None) else None
    context = RunContext.load(
        run_dir,
        profile,
        pathlib.Path(args.library) if args.library else None,
        crossfit=bool(getattr(args, "crossfit", False)),
        emb_routes_path=emb_routes_path,
    ).configure_types(
        allowed_types=getattr(args, "allowed_types", None),
        exclude_types=getattr(args, "exclude_types", None),
        shuffle_library=getattr(args, "shuffle_library", False),
    ).configure_normal_filter(
        skip_guard_normals=bool(getattr(args, "skip_guard_normals", False)),
        guard_p_thr=float(getattr(args, "guard_p_thr", 0.85) or 0.85),
        max_normal_ratio=float(getattr(args, "max_normal_ratio", 0.0) or 0.0),
        open_world_gate_path=(
            pathlib.Path(args.open_world_gate)
            if getattr(args, "open_world_gate", None)
            else None
        ),
        include_probe=bool(getattr(args, "include_probe", False)),
    )
    blind_path = run_dir / "blind_rollouts.jsonl"
    if not blind_path.exists():
        raise SystemExit(
            f"[sft] missing {blind_path}\n"
            f"fix: python -m library.build_sft_targets --stage blind --run-dir {run_dir}"
        )
    attempts = read_attempts(blind_path)
    input_mode = str(getattr(args, "input_mode", "self") or "self")
    if input_mode not in ("self", "forced"):
        raise SystemExit(
            f"[sft] --input-mode must be self or forced, got {input_mode!r}"
        )
    repair_max = int(profile.get("sft_data.gt_repair_max") or 1)
    fallback_policy = str(
        getattr(args, "fallback_policy", None)
        or profile.get("sft_data.fallback_policy")
        or "gt_rationalize"
    )
    if args.dry_run:
        print(
            f"[sft] dry run: {len(attempts)} blind attempts ready for target selection "
            f"over {len(context.entries())} windows; input_mode={input_mode}"
        )
        return 0
    max_tokens = int(
        args.max_tokens
        or profile.get("sft_data.gt_max_tokens")
        or 4096
    )
    executor = _LazyExecutor(
        profile,
        temperature=read_float(profile, "coverage.temperature", 0.0),
        max_tokens=max_tokens,
        offline=bool(getattr(args, "offline_cache", False)),
    )
    try:
        rows, decisions, stats = select_targets(
            context,
            attempts,
            executor=executor,
            repair_max=repair_max,
            limit=args.limit,
            fallback_policy=fallback_policy,
            input_mode=input_mode,
            h_norm_guard_p=float(getattr(args, "h_norm_guard_p", 0.0) or 0.0),
        )
        stats["h_norm_guard_p"] = round(float(getattr(args, "h_norm_guard_p", 0.0) or 0.0), 4)
    finally:
        executor.close()
    print(
        f"[sft] inputs={input_mode} generated_prompts={executor.generated} "
        f"one_at_a_time={executor.serial}"
    )
    excluded = [
        entry for entry in context.manifest.by_split("train") if context.is_excluded(entry)
    ]
    stats["allowed_types"] = list(context.allowed_types or ())
    stats["excluded_types"] = list(context.excluded_types)
    stats["excluded_count"] = len(excluded)
    stats["shuffle_library"] = context.shuffle_library
    stats["norm_stats"] = (run_dir / "metric_norm_stats.json").exists()
    if context.normal_filter_stats:
        stats["s4_normal_filter"] = dict(context.normal_filter_stats)
    paths = write_targets(run_dir, rows, decisions, stats)
    violations = transfer_violations(context, paths["messages_text"])
    if violations is not None:
        print(f"[sft] transfer assertions: {violations}")
        if any(violations.values()):
            print("[sft] STOP: the training text leaks forbidden content", file=sys.stderr)
            return 3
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
    assert restored.prompt == attempt.prompt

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
        # Enough of a signal to render an evidence-citing [Select] reason: the reason
        # must come from the window, so the fake graph carries one real-looking row.
        signals = {
            "node.M.cpu": {
                "value": 0.42,
                "extras": {
                    "baseline_median": 0.21,
                    "value_at_window": 0.42,
                    "signed_relative": 1.0,
                    "robust_z": 3.5,
                },
                "entity": "node-1",
                "metric_name": "container_cpu_usage_seconds",
                "evidence_ids": ["M00"],
                "present": True,
                "digest_line": "M00 node-1 container_cpu_usage_seconds +100%",
            }
        }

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
    # The [Select] reason must be evidence-driven: a constant string teaches nothing.
    reasons = [
        match.group(1)
        for row in rows
        if (match := re.search(r"\(why:\s*(.*?)\);\s*fallback", row.output))
    ]
    assert reasons, rows
    assert all(reason.strip() for reason in reasons), reasons
    assert all(reason.strip() != CONSTANT_SELECT_REASON for reason in reasons), reasons
    assert any(
        re.search(r"\b[MLT]\d+\b", reason) for reason in reasons
    ), f"no reason cites an evidence id: {reasons}"
    assert stats["production_lines"]["target_ratio_ok"] is True
    assert stats["source_counts"]["gt_rationalization"] == 1
    assert stats["branch_counts"] == {"guard": 1, "abstain": 0, "routed": 1}
    assert stats["input_mode"] == "self"

    # Every training input is the deployment render: complete, evidence present, and
    # byte-identical to what the evaluator would send for the same window. A blind solve
    # ran under a forced prefill and the GT row ran with the reference label, so neither
    # generation prompt may appear in the training text.
    from library.prompts import render_deploy_prompt

    for row in rows:
        assert row.input.strip(), row.sample_id
        assert "### Input Evidence" in row.input, row.sample_id
        assert "### Reference label" not in row.input, row.sample_id
        assert "(forced by the router)" not in row.input, row.sample_id
        _, deploy = render_deploy_prompt(
            context.index[row.sample_id],
            library,
            context.digests[row.sample_id],
            select_mode="self",
        )
        assert row.input == deploy, f"SFT input != deployment prompt: {row.sample_id}"
    # The generation shape keeps the prefill; only the training text drops it.
    assert "(forced by the router)" in render_target_prompt(
        _record("s1", "CPU"), library, "", "S1", "G"
    )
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
    parser.add_argument(
        "--input-mode",
        default="self",
        choices=("self", "forced"),
        help="form of the SFT input; self is the deployed form and the default",
    )
    parser.add_argument(
        "--offline-cache",
        action="store_true",
        help="rebuild targets from gt_rollouts.jsonl / blind_repairs.jsonl only",
    )
    parser.add_argument("--include-probe", action="store_true")
    parser.add_argument(
        "--crossfit",
        action="store_true",
        help="use all of D_tr via router_fold{0,1}.json (needs router_fit --crossfit)",
    )
    parser.add_argument(
        "--fallback-policy",
        default=None,
        choices=sorted(FALLBACK_POLICIES),
        help="default from sft_data.fallback_policy (gt_rationalize)",
    )
    parser.add_argument(
        "--h-norm-guard-p",
        type=float,
        default=0.0,
        help="drop GT-anomalous S4 targets when calibrated H_NORM p_primary >= thr and no P1 rule fires",
    )
    parser.add_argument(
        "--emb-routes",
        default=None,
        help="JSON mapping sample_id -> {top1, top2_plus_norm} from library.emb_selector",
    )
    parser.add_argument("--allow-below-floor", action="store_true")
    parser.add_argument(
        "--allowed-types",
        default=None,
        help="comma-separated type space written into every prompt (transfer runs)",
    )
    parser.add_argument(
        "--exclude-types",
        default=None,
        help="comma-separated held-out types: their windows never enter S4/S5",
    )
    parser.add_argument(
        "--shuffle-library",
        action="store_true",
        help="shuffle non-G card order per sample in the SFT input",
    )
    parser.add_argument(
        "--skip-guard-normals",
        action="store_true",
        help="drop D_tr NORMAL windows cleanly handled by Stage-1 guard (Route 1 slow-path SFT)",
    )
    parser.add_argument(
        "--guard-p-thr",
        type=float,
        default=0.85,
        help="p_NORM threshold for --skip-guard-normals",
    )
    parser.add_argument(
        "--open-world-gate",
        default=None,
        help="optional open_world_gate.json path for OOD-aware --skip-guard-normals / ranking",
    )
    parser.add_argument(
        "--max-normal-ratio",
        type=float,
        default=0.0,
        help="cap remaining D_tr NORMAL windows to ratio * n_anomalies (hardest first; 0 disables)",
    )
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
