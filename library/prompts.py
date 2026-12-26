"""Prompt assembly for the library pipeline.

One function builds every prompt shape, and the five ablation groups are expressed as
two controlled arguments:

``digest_block``    "" or the rendered digest
``library_block``   "" (no strategy), a single entry (group A/B), or the whole library

Everything else -- task, K1 guidance, evidence, output format -- is byte-identical
across the groups. That is what makes group D vs E a measurement of the library and
group B vs A a measurement of the digest, instead of a mixture of several changes.

Two prompt orders exist and they are **not** interchangeable:

``cover``   evidence first, library last, so the coverage matrix shares a prefix across
            strategies and vLLM's prefix cache can be reused. Measurements made under
            this order only describe this order.
``eval``    task + K1 + digest + library + evidence, the deployment shape. Blind solving,
            SFT target generation and every evaluation use this order.

The coverage-matrix cache key includes ``block_order`` exactly because of that.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from helper.prompt import (  # noqa: E402
    LIB_EMPTY_LIBRARY,
    LIB_FORCED_PREFILL,
    LIB_INPUT,
    LIB_RATIONALE,
)
from helper.validate_context_evidence import fill_timeseries_placeholders  # noqa: E402

BLOCK_ORDERS = ("cover", "eval")
SELECT_MODES = ("forced", "self")
ABLATION_GROUPS = ("A", "B", "C", "D", "E")
# T2 prompt ablation: where the library block lives, and how many entries it carries.
# ``user`` is the deployed shape every earlier number was measured under.
LIBRARY_POSITIONS = ("user", "system")

EVIDENCE_MARKER = "### Input Evidence"
UNFILLED_PLACEHOLDERS: Tuple[str, ...] = (
    "{window_block}",
    "{trace_text}",
    "{metric_text}",
    "{log_text}",
    "{digest_block}",
    "{library_block}",
    "{label_block}",
    "{select_rules_block}",
    "{forced_block}",
)


def find_unfilled_placeholders(text: str) -> List[str]:
    """Return any template placeholder tokens that survived rendering."""
    value = str(text or "")
    return [token for token in UNFILLED_PLACEHOLDERS if token in value]


# Calendar date prefixes (YYYY-MM-DD or YYYY/MM/DD) followed by a time-of-day
# separator (' ', 'T', or '['), plus any standalone ISO calendar date inside
# free-form logs. Preserves HH:MM:SS(.mmm) and [HH:MM, ...] alignment.
_CALENDAR_DATE_PREFIX_RE = re.compile(
    r"\b(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])(?:[ T]|(?=\[))"
)
_CALENDAR_DATE_BARE_RE = re.compile(
    r"\b(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])[-/](?:0[1-9]|[12]\d|3[01])\b"
)


def default_strip_dates(explicit: Optional[bool] = None) -> bool:
    """Resolve calendar-date stripping from an explicit flag or LIB_STRIP_DATES."""
    if explicit is not None:
        return bool(explicit)
    return str(os.environ.get("LIB_STRIP_DATES", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def strip_calendar_dates(text: str) -> str:
    """Remove calendar dates while preserving HH:MM:SS and [HH:MM, ...] alignment."""
    cleaned = _CALENDAR_DATE_PREFIX_RE.sub("", str(text or ""))
    return _CALENDAR_DATE_BARE_RE.sub("<DATE>", cleaned)


@dataclass
class PromptSpec:
    """Everything that determines a rendered prompt, and therefore a cache key."""

    block_order: str
    select_mode: str
    group: str = ""
    strategy_id: str = ""
    fallback_id: str = ""
    digest_version: str = "digest-lite-1"
    library_hash: str = ""
    library_version: int = 0
    template_hash: str = ""
    library_position: str = "user"
    library_top_k: int = 0
    # Hash of the *rendered* digest of this sample. ``digest_version`` alone does not
    # identify the text: a code change under the same version name (the level gate in
    # IMP-017) silently reuses cells measured on the old prompt otherwise.
    digest_hash: str = ""
    # Strip YYYY-MM-DD / YYYY/MM/DD calendar dates from rendered evidence/digest to
    # prevent date-shortcut leakage across datasets with anomaly-only calendar days.
    strip_dates: bool = False

    def key_fields(self) -> Dict[str, Any]:
        fields: Dict[str, Any] = {
            "block_order": self.block_order,
            "select_mode": self.select_mode,
            "group": self.group,
            "strategy_id": self.strategy_id,
            "fallback_id": self.fallback_id,
            "digest_version": self.digest_version,
            "digest_hash": self.digest_hash,
            "library_hash": self.library_hash,
            "library_version": self.library_version,
            "template_hash": self.template_hash,
            "library_position": self.library_position,
            "library_top_k": self.library_top_k,
        }
        if self.strip_dates:
            fields["strip_dates"] = True
        return fields


def template_hash() -> str:
    """Hash of the templates, so editing any slot or instruction invalidates caches."""
    from helper.prompt import LIB_OUTPUT_FORMAT, LIB_SELECT_RULES

    payload = (
        LIB_INPUT
        + LIB_RATIONALE
        + LIB_EMPTY_LIBRARY
        + LIB_SELECT_RULES
        + LIB_OUTPUT_FORMAT
        + LIB_FORCED_PREFILL
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def render_evidence_block(
    record: Mapping[str, Any],
    *,
    strip_dates: Optional[bool] = None,
) -> str:
    """The window / traces / metrics / logs block, values filled in.

    The evidence layer stores ``<ts><ts/>`` slots plus a parallel ``timeseries`` list;
    filling them here keeps the stored record reusable across numeric formats.
    """
    if record.get("pods") is not None and not record.get("services"):
        observed_line = f"- observed_pods: {', '.join(record.get('pods') or [])}\n"
    else:
        observed_line = f"- observed_services: {', '.join(record.get('services') or [])}\n"
    text = (
        "Window:\n"
        f"- start: {record.get('window_start')}\n"
        f"- end: {record.get('window_end')}\n"
        f"{observed_line}"
        f"- span_count: {len((record.get('traces') or '').strip().split(chr(10)))}\n"
        f"- metric_count: {len(record.get('timeseries') or [])}\n"
        f"- log_count: {len((record.get('logs') or '').strip().split(chr(10)))}\n"
        "\nTraces:\n"
        f"{                  record.get('traces') or ''}\n"
        "\nMetrics:\n"
        f"{record.get('metrics') or ''}\n"
        "\nLogs:\n"
        f"{record.get('logs') or ''}"
    )
    rendered = fill_timeseries_placeholders(text, record.get("timeseries") or [])
    if default_strip_dates(strip_dates):
        rendered = strip_calendar_dates(rendered)
    return rendered


def build_prompt(
    record: Mapping[str, Any],
    guidance: str,
    allowed_types: Sequence[str],
    situation: str,
    spec: PromptSpec,
    library_block: str = "",
    digest_block: str = "",
    label_block: str = "",
    has_strategy_block: bool = True,
) -> str:
    """Render one prompt. ``spec`` decides the order and the forced-select prefill.

    Only the user-message shape is produced here. For ``library_position == "system"``
    the caller must use :func:`build_chat_prompt`, which returns the two messages; a
    silent user placement would make the T2 comparison measure the wrong thing.
    """
    if spec.library_position not in LIBRARY_POSITIONS:
        raise ValueError(
            f"library_position must be one of {LIBRARY_POSITIONS}, "
            f"got {spec.library_position!r}"
        )
    if spec.library_position != "user":
        raise ValueError(
            "build_prompt renders the user-message shape only; use build_chat_prompt "
            "for library_position='system'"
        )
    template = _select_template(label_block)
    use_strip_dates = bool(spec.strip_dates or default_strip_dates())
    evidence = render_evidence_block(record, strip_dates=use_strip_dates)
    if use_strip_dates and digest_block:
        digest_block = strip_calendar_dates(digest_block)
    task = template.replace(
        "{anomaly_type_guidance}", guidance
    ).replace(
        "{allowed_anomaly_types}", "/".join(allowed_types)
    ).replace(
        "{situation}", situation
    )

    if spec.block_order == "cover":
        body = _order_cover(task, evidence, library_block, digest_block, label_block)
    elif spec.block_order == "eval":
        body = _order_eval(
            task, evidence, library_block, digest_block, label_block,
            select_mode=spec.select_mode,
            strategy_id=spec.strategy_id,
            fallback_id=spec.fallback_id,
            has_strategy_block=has_strategy_block,
        )
    else:
        raise ValueError(f"block_order must be one of {BLOCK_ORDERS}, got {spec.block_order!r}")
    leftover = find_unfilled_placeholders(body)
    if leftover:
        raise AssertionError(f"rendered prompt kept unfilled placeholders: {leftover}")
    if body.count(EVIDENCE_MARKER) != 1:
        raise AssertionError(
            f"rendered prompt must contain {EVIDENCE_MARKER!r} once, found {body.count(EVIDENCE_MARKER)}"
        )
    return body


def build_chat_prompt(
    record: Mapping[str, Any],
    guidance: str,
    allowed_types: Sequence[str],
    situation: str,
    spec: PromptSpec,
    library_block: str = "",
    digest_block: str = "",
    label_block: str = "",
    has_strategy_block: bool = True,
) -> Tuple[str, str]:
    """``(system, user)`` for the T2 placement ablation.

    ``user`` is the unchanged deployed shape. ``system`` moves only the candidate
    strategy block into the system message; everything else stays in the user message,
    so the difference between the two variants is the placement and nothing else.
    """
    from dataclasses import replace

    if spec.library_position not in LIBRARY_POSITIONS:
        raise ValueError(
            f"library_position must be one of {LIBRARY_POSITIONS}, "
            f"got {spec.library_position!r}"
        )
    if spec.library_position == "user":
        return "", build_prompt(
            record,
            guidance,
            allowed_types,
            situation,
            spec,
            library_block=library_block,
            digest_block=digest_block,
            label_block=label_block,
            has_strategy_block=has_strategy_block,
        )
    body = library_block.strip()
    if not body:
        return "", build_prompt(
            record,
            guidance,
            allowed_types,
            situation,
            replace(spec, library_position="user"),
            digest_block=digest_block,
            label_block=label_block,
            has_strategy_block=has_strategy_block,
        )
    system = (
        "The candidate analysis strategies for this window are provided here. "
        "Follow the strategy selection procedure in the user message.\n\n" + body
    )
    user = build_prompt(
        record,
        guidance,
        allowed_types,
        situation,
        replace(spec, library_position="user"),
        digest_block=digest_block,
        label_block=label_block,
        has_strategy_block=has_strategy_block,
    )
    return system, user


def _select_template(label_block: str) -> str:
    """One template for every group; only the label block picks the S4 variant."""
    return LIB_RATIONALE if label_block else LIB_INPUT


def _fill_slots(
    template: str,
    library_block: str,
    digest_block: str,
    label_block: str,
    has_strategy_block: bool = True,
    forced_block: str = "",
) -> str:
    # The [Select] instructions are part of the library slot, not of the task: rendering
    # them for a group that carries no strategy told the model to write a [Select] line
    # with no candidate, and 17 of 18 guard rows were then rejected as malformed.
    from helper.prompt import LIB_SELECT_RULES

    text = template
    text = text.replace("{digest_block}", _digest_block(digest_block))
    text = text.replace("{library_block}", library_block.strip())
    text = text.replace("{label_block}", label_block.strip())
    text = text.replace(
        "{select_rules_block}", LIB_SELECT_RULES.strip() if has_strategy_block else ""
    )
    text = text.replace("{forced_block}", forced_block.strip())
    return _collapse_blank_runs(text)


DIGEST_HEADING = (
    "### Signal Summary\n"
    "Computed deviations at the window minute, each with the evidence ID it comes from. "
    "These are measurements, not conclusions."
)


def _digest_block(digest_block: str) -> str:
    body = digest_block.strip()
    if not body:
        return ""
    if body.startswith("###"):
        return body
    return f"{DIGEST_HEADING}\n{body}"


def digest_block_text(digest_block: str) -> str:
    """The exact text the ``{digest_block}`` slot receives.

    The I8 control (``self_disc + digest``) inserts a digest into a prompt that was
    authored without one, so it has to use the same rendering the library prompts use.
    """
    return _digest_block(digest_block)


def _collapse_blank_runs(text: str) -> str:
    """Drop the empty slots so an absent block leaves no gap.

    A group without a digest must not differ from a group with one by whitespace only,
    otherwise the byte-diff assertion in the smoke check cannot be exact.
    """
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def _order_eval(
    task: str,
    evidence: str,
    library_block: str,
    digest_block: str,
    label_block: str,
    select_mode: str,
    strategy_id: str,
    fallback_id: str,
    has_strategy_block: bool = True,
) -> str:
    """Deployment order: task + guidance, digest, library, instructions, then evidence."""
    if select_mode not in SELECT_MODES:
        raise ValueError(f"select_mode must be one of {SELECT_MODES}, got {select_mode!r}")
    # A forced-selection directive only makes sense when a strategy block is actually
    # present. Placing it in `{forced_block}` (before output format and evidence) keeps
    # the directive inside the instruction block rather than dangling at the tail of 6k
    # tokens of telemetry, which triggered `<class>A` + `<type>None` contradictions.
    forced_block = ""
    if select_mode == "forced" and strategy_id and has_strategy_block:
        forced_block = LIB_FORCED_PREFILL.format(
            strategy_id=strategy_id, fallback_id=fallback_id or strategy_id
        )
    head = _fill_slots(
        task,
        library_block,
        digest_block,
        label_block,
        has_strategy_block=has_strategy_block,
        forced_block=forced_block,
    )
    return f"{head}\n\n{_fill_slots(EVIDENCE_MARKER + chr(10) + evidence, '', '', '', has_strategy_block=False)}"


def _order_cover(
    task: str,
    evidence: str,
    library_block: str,
    digest_block: str,
    label_block: str,
) -> str:
    """Coverage order: evidence right after the task header, instructions after it.

    Only used for the coverage matrix. Splitting the template at the ``{digest_block}``
    slot is what makes this correct: everything before that slot is the stable task
    header, everything after it is the instruction tail that carries the digest and the
    library. An earlier version split at ``### Strategy Selection``, which sits *after*
    the library slot, so the head kept the slots and blanked them -- every cell was
    rendered without a strategy at all, and the matrix silently measured the same prompt
    for every entry.

    A cell measured here says "under the cover shape, this strategy does/does not solve
    this sample" and must never be read as a blind-solve or an SFT result.
    """
    slot = task.find("{digest_block}")
    if slot < 0:
        head, tail = task, ""
    else:
        head, tail = task[:slot], task[slot:]
    head = _fill_slots(head, "", "", "")
    tail = _fill_slots(tail, library_block, digest_block, label_block)
    return f"{head}\n\n{EVIDENCE_MARKER}\n{evidence}\n\n{tail}"


def build_group_prompt(
    group: str,
    record: Mapping[str, Any],
    guidance: str,
    allowed_types: Sequence[str],
    situation: str,
    spec: PromptSpec,
    library_text: str = "",
    r0_text: str = "",
    digest_text: str = "",
) -> str:
    """One of the five ablation groups. The only differences are the two blocks."""
    if group not in ABLATION_GROUPS:
        raise ValueError(f"group must be one of {ABLATION_GROUPS}, got {group!r}")
    library_block = {
        "A": r0_text,
        "B": r0_text,
        "C": library_text,
        "D": library_text,
        "E": LIB_EMPTY_LIBRARY,
    }[group]
    digest_block = {
        "A": "",
        "B": digest_text,
        "C": "",
        "D": digest_text,
        "E": digest_text,
    }[group]
    return build_prompt(
        record,
        guidance,
        allowed_types,
        situation,
        spec,
        library_block=library_block,
        digest_block=digest_block,
        # Group E carries no strategy, so forced selection has nothing to force. The flag
        # keeps the instruction tail identical while suppressing a prefill that would
        # otherwise claim a strategy exists.
        has_strategy_block=group != "E",
    )


def strip_controlled_blocks(
    prompt: str,
    library_texts: Any,
    digest_text: str = "",
    select_rules_text: str = "",
) -> str:
    """Remove every controlled block that could have been inserted.

    ``library_texts`` may be one string or a list; the caller passes every library
    rendering that occurs across the five groups (whole library, single R0 entry, the
    explicit "none" block). Longer blocks go first because a single-entry block is a
    line-for-line subset of the whole-library block. Whatever a given group did not
    receive is simply absent, so the replace is a no-op for it.
    """
    candidates: List[str] = []
    if isinstance(library_texts, str):
        candidates = [library_texts]
    else:
        candidates = [text for text in library_texts if text]
    candidates = [text for text in candidates if text and text.strip()]
    candidates.sort(key=len, reverse=True)

    text = prompt
    for block in candidates:
        text = text.replace(block.strip(), "")
    # The [Select] instructions are part of the library slot: a group that renders no
    # candidate strategy must not be told to write a [Select] line. Stripping them from
    # every group keeps the five-way comparison meaningful.
    if select_rules_text:
        text = text.replace(select_rules_text.strip(), "")
    # The forced-selection directive belongs to the same controlled variable as the
    # library block: it only exists when a strategy block does.
    text = re.sub(
        r"\n*(?:Forced strategy assignment:\s*)?\[Select\] primary \S+ \(forced by the router\); fallback \S+"
        r"(?:\nYou must use strategy \S+, instantiate its steps in order with evidence IDs, and then output sections 1, 2, and 3\.)?\n*",
        "\n\n",
        text,
    )
    if digest_text:
        text = text.replace(digest_text.strip(), "")
        if not digest_text.lstrip().startswith("###"):
            text = text.replace(DIGEST_HEADING, "")
    return _collapse_blank_runs(text)


def assert_controlled(
    prompts: Mapping[str, str],
    library_text: str,
    digest_text: str,
    r0_text: str,
    empty_library_text: str = "",
) -> Dict[str, Any]:
    """Verify the five group prompts differ only in the controlled blocks.

    Called from the smoke check; returns the comparison so the report can print it
    instead of asserting invisibly.
    """
    from helper.prompt import LIB_SELECT_RULES

    blocks = [library_text, r0_text, empty_library_text]
    stripped = {
        group: strip_controlled_blocks(
            prompt, blocks, digest_text, select_rules_text=LIB_SELECT_RULES
        )
        for group, prompt in prompts.items()
    }
    reference = stripped.get("A", "")
    mismatched = {
        group: len(text) - len(reference)
        for group, text in stripped.items()
        if text != reference
    }
    return {
        "identical_after_stripping": not mismatched,
        "mismatched_groups": mismatched,
        "reference_group": "A",
        "note": (
            "A and B render R0 only; C and D render the library; E renders the explicit "
            "none block and no forced-selection prefill. After removing those blocks and "
            "the prefill line, the five prompts must be byte-identical."
        ),
    }


# The library pipeline uses the 4-class set so its numbers stay comparable with the
# 4-class historical baseline (F1 0.7188 / P 0.6525).
ALLOWED_ANOMALY_TYPES: Tuple[str, ...] = ("CPU", "MEMORY", "NETWORK", "DISK")
ALLOWED_ANOMALY_TYPES_BY_DATASET: Dict[str, Tuple[str, ...]] = {
    "aiops2022": ("CPU", "MEMORY", "NETWORK", "DISK"),
    "aiops2021": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM"),
    "aiops2025": ("CPU", "MEMORY", "NETWORK", "DISK", "JVM", "CODE_ERROR", "PORT_MISCONFIG"),
    "nezha": ("CPU", "NETWORK", "CODE_ERROR"),
}
SITUATION = "microservice"


def render_deploy_prompt(
    record: Mapping[str, Any],
    library: Any,
    digest: str,
    *,
    select_mode: str = "self",
    strategy_id: Optional[str] = None,
    fallback_id: Optional[str] = None,
    label_block: str = "",
    library_block: Optional[str] = None,
    library_position: str = "user",
    library_top_k: int = 0,
    has_strategy_block: bool = True,
    dataset: str = "aiops2022",
    strip_dates: Optional[bool] = None,
    allowed_types: Optional[Sequence[str]] = None,
) -> Tuple[str, str]:
    """The deployment prompt, rendered in exactly one place.

    Returns ``(system, user)``. ``self`` is the deployed form: the model writes the
    ``[Select]`` line itself, so no prefill is appended and ``strategy_id`` does not
    enter the prompt. ``forced`` appends the frozen route's entry and is only used for
    target generation and the forced evaluation ablation.

    The D_val/test evaluator and the SFT row builder both call this. That is what makes
    a training input and a deployment prompt for the same window byte-identical by
    construction, instead of two renderers that have to be kept in sync by hand.
    """
    if select_mode not in SELECT_MODES:
        raise ValueError(
            f"select_mode must be one of {SELECT_MODES}, got {select_mode!r}"
        )
    forced = select_mode == "forced"
    use_strip_dates = default_strip_dates(strip_dates)
    spec = PromptSpec(
        block_order="eval",
        select_mode=select_mode,
        strategy_id=(strategy_id or "") if forced else "",
        fallback_id=(fallback_id or "") if forced else "",
        template_hash=template_hash(),
        library_hash=library.hash(),
        library_version=library.version,
        digest_version=library.digest_version,
        library_position=library_position,
        library_top_k=library_top_k,
        strip_dates=use_strip_dates,
    )
    block = library.render_budgeted()[0] if library_block is None else library_block
    allowed = ALLOWED_ANOMALY_TYPES_BY_DATASET.get(
        str(dataset or "aiops2022").lower(), ALLOWED_ANOMALY_TYPES
    )
    if allowed_types is not None:
        # Transfer / held-out runs: the prompt's own lists are the only valid label and
        # strategy space. In-domain prompts pass None and stay byte-identical.
        allowed = tuple(str(t).upper() for t in allowed_types)
        block = f"{block}\n{type_space_rule(allowed)}"
    return build_chat_prompt(
        record,
        assemble_guidance(dataset=dataset, allowed_types=allowed_types),
        allowed,
        SITUATION,
        spec,
        library_block=block,
        digest_block=digest,
        label_block=label_block,
        has_strategy_block=has_strategy_block,
    )


# Ids of the supervised P1 rules (``DIS_CPU_1``). The word boundary matters: raw
# evidence contains names such as ``REDIS_ADDR``.
P1_RULE_ID_PATTERN = re.compile(r"\bDIS_[A-Z]")
# Instructions that point at the P1 card, which transfer prompts do not contain.
P1_CARD_REFERENCE_PATTERN = re.compile(r"\bP1 (?:rule|card|discriminative|verification)")


# Wording that refers to the reference label. A GT-conditioned rationalization reads
# the label, and an answer that cites it teaches the model to cite something that does
# not exist at test time.
LABEL_MENTION_PATTERN = re.compile(
    r"\blabel(?:s|l?ed|l?ing)?\b|\breferences?\b|\bground[- ]?truth\b|\btruth\b|\bGT\b"
    r"|\bhas_anomaly\b|\banomaly_(?:start|end|type)\b|\bfailure_type\b"
    r"|\baffected_(?:pod|service|entity)(?:_level)?\b",
    re.IGNORECASE,
)

LABEL_PRIVACY_NOTE = (
    "This block is for you only. The reader of your answer never sees it: argue from "
    "the evidence IDs alone, and do not mention the reference, the label, the ground "
    "truth or any of the field names above."
)


def type_space_rule(allowed: Sequence[str]) -> str:
    """The closing constraint of the strategy block when the type space is explicit."""
    return (
        "Use only the strategy ids listed above, and report only one of these anomaly "
        f"types: {'/'.join(allowed)}."
    )


def assemble_guidance(
    dataset: str = "aiops2022", allowed_types: Optional[Sequence[str]] = None
) -> str:
    """K1 anomaly-type guidance, matched to the active dataset's class specs."""
    from helper.prompt import (
        AIOPS2021_ANOMALY_TYPE_SPECS,
        AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS,
        AIOPS2025_ANOMALY_TYPE_SPECS_7CLASS,
        NEZHA_ANOMALY_TYPE_SPECS,
    )
    from helper.validate_context_evidence import build_anomaly_type_guidance

    tag = str(dataset or "aiops2022").lower()
    if tag == "aiops2021":
        specs = AIOPS2021_ANOMALY_TYPE_SPECS
    elif tag == "aiops2025":
        specs = AIOPS2025_ANOMALY_TYPE_SPECS_7CLASS
    elif tag == "nezha":
        specs = NEZHA_ANOMALY_TYPE_SPECS
    else:
        specs = AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS
    if allowed_types is not None:
        # Keep the requested order and prefer the active dataset's wording; a type it
        # does not define is borrowed from the first dataset spec that does.
        registry: Dict[str, Any] = {}
        for group in (
            specs,
            AIOPS2025_ANOMALY_TYPE_SPECS_7CLASS,
            AIOPS2021_ANOMALY_TYPE_SPECS,
            AIOPS2022_ANOMALY_TYPE_SPECS_4CLASS,
            NEZHA_ANOMALY_TYPE_SPECS,
        ):
            for item in group:
                registry.setdefault(str(item["name"]).upper(), item)
        specs = tuple(registry[str(name).upper()] for name in allowed_types)
    return build_anomaly_type_guidance(specs)


def prompt_cache_key(
    spec: PromptSpec,
    sample_id: str,
    strategy_hash: str,
    model_weight_hash: str,
    system_prompt_hash: str,
    decoding_config_hash: str,
    seed: int,
    dataset_split_hash: str,
    parser_version: str,
    evidence_order: str = "window_traces_metrics_logs",
) -> str:
    """The cache key: every input and execution condition, nothing else.

    A cell may be reused only when all of these match. Adding a field is safe; leaving
    one out silently mixes two different measurements -- the failure mode this key
    exists to prevent.
    """
    payload = {
        **spec.key_fields(),
        "sample_id": sample_id,
        "strategy_hash": strategy_hash,
        "model_weight_hash": model_weight_hash,
        "prompt_template_hash": spec.template_hash or template_hash(),
        "system_prompt_hash": system_prompt_hash,
        "evidence_order": evidence_order,
        "decoding_config_hash": decoding_config_hash,
        "seed": seed,
        "dataset_split_hash": dataset_split_hash,
        "parser_version": parser_version,
    }
    return hashlib.sha1(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the library prompt shapes.")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.show:
        print("templates: LIB_INPUT / LIB_INPUT_NO_LIBRARY / LIB_RATIONALE")
        print(f"template_hash={template_hash()}")
        print(f"block_orders={BLOCK_ORDERS} select_modes={SELECT_MODES} groups={ABLATION_GROUPS}")
        sys.exit(0)
    parser.error("give --show")
