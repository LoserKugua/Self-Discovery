"""Prompt builder and zero-leak audit for Baseline 4 (Few-Shot RAG + SOP Agent)."""

from __future__ import annotations

import pathlib
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.rag_sop.retriever import TicketEntry, anonymize_case_text  # noqa: E402
from knowledge.eg_lite import _INJECTION_LOG_RE, strip_injection_logs  # noqa: E402
from library.entity_rename import rename as rename_target  # noqa: E402
from library.open_world_attrib import (  # noqa: E402
    candidate_entities,
    compact_evidence,
    deviating_entities,
    human_knowledge,
    knowledge_block,
    option_order,
    strip_dates,
)
from library.strategy import Library  # noqa: E402
from library.xfer_rl_data import CAUSE  # noqa: E402

LIBRARY_PATHS = {
    "aiops2021": pathlib.Path("results/lib/aiops2021_p2_hybrid/library_it0.json"),
    "aiops2022": pathlib.Path("results/lib/p2_hybrid_clean/library_it0.json"),
    "aiops2025": pathlib.Path("results/lib/aiops2025_p2_hybrid_v2_sft/library_it0.json"),
    "nezha": pathlib.Path("results/lib/nezha_p2_hybrid/library_it0.json"),
}
DATE_RE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
ROUTER_LEAK_RE = re.compile(
    r"(?<![a-z])router(?![a-z])|posterior|probabilit|p1-router|DIS_",
    re.I,
)
# Sanitize library strategy card phrasing that mentions P1/router metadata
_SOP_SCRUB_RE = re.compile(r"\bP1\b\s*", re.I)


def load_sop_knowledge(dataset: str) -> Dict[str, Dict[str, str]]:
    """Load structured SOP guides and check cards from ``library_it0.json`` without router info."""
    lib_path = LIBRARY_PATHS[dataset]
    library = Library.load(lib_path)
    raw = human_knowledge(dataset, library)
    clean: Dict[str, Dict[str, str]] = {}
    for kind, entry in raw.items():
        clean_entry = {}
        for field_name, val in entry.items():
            txt = _SOP_SCRUB_RE.sub("", str(val or ""))
            txt = re.sub(r"p1-router", "telemetry", txt, flags=re.I)
            txt = re.sub(r"\bDIS_[A-Z0-9_]+\b", "rule", txt)
            txt = re.sub(r"\bposterior\b", "evidence", txt, flags=re.I)
            txt = re.sub(r"\bprobabilit(?:y|ies)\b", "likelihood", txt, flags=re.I)
            clean_entry[field_name] = txt.strip()
        clean[kind] = clean_entry
    return clean


def render_example_block(
    idx: int,
    example_record: Mapping[str, Any],
    example_type: str,
    example_gold: str,
    cfg: Any,
    dataset: str,
    anonymize: bool = False,
) -> str:
    """Render one concise solved historical ticket case for few-shot RAG prompting."""
    clean_rec = strip_injection_logs(dict(example_record))
    entities = candidate_entities(clean_rec, dataset)
    dev_lines = [
        f"- {name}: {metric} z={z:+.1f}"
        for name, metric, z in deviating_entities(clean_rec, cfg, dataset)[:5]
    ]
    ev_body = strip_dates(
        compact_evidence(
            clean_rec,
            cfg,
            dataset,
            max_series=15,
            per_metric=3,
            max_logs=8,
            max_spans=8,
        )
    )
    shown_gold = str(example_gold or "").strip()
    if anonymize:
        full_case = "\n".join(dev_lines) + "\n" + ev_body
        anon_case, anon_gold, _ = anonymize_case_text(full_case, entities, shown_gold)
        split_lines = anon_case.split("\n", len(dev_lines))
        if len(dev_lines) > 0:
            dev_lines = split_lines[: len(dev_lines)]
            ev_body = split_lines[len(dev_lines)]
        else:
            ev_body = anon_case
        shown_gold = anon_gold
    dev_text = "\n".join(dev_lines) or "none"
    return (
        f"#### Historical Case {idx}\n"
        f"Top deviating entities:\n{dev_text}\n"
        f"{ev_body}\n"
        f"Diagnosis: <type>{example_type}</type> <entity>{shown_gold}</entity>"
    )


def render_examples_section(
    entries: Sequence[TicketEntry],
    cfg: Any,
    dataset: str,
    anonymize: bool = False,
) -> str:
    if not entries:
        return "none"
    blocks = [
        render_example_block(
            idx=i,
            example_record=entry.record,
            example_type=entry.true_type,
            example_gold=entry.gold_entity,
            cfg=cfg,
            dataset=dataset,
            anonymize=anonymize,
        )
        for i, entry in enumerate(entries, 1)
    ]
    return "\n\n".join(blocks)


def build_rag_sop_request(
    record: Mapping[str, Any],
    cfg: Any,
    dataset: str,
    sample_id: str,
    kinds: Sequence[str],
    knowledge: Mapping[str, Mapping[str, str]],
    examples_text: str,
    *,
    salt: str = "",
    view_rename_inventory: Optional[Sequence[str]] = None,
    max_tokens: int = 384,
    temperature: float = 0.0,
    n: int = 1,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Build one RAG+SOP prompt request aligned with Route 4/5 output format.

    When ``view_rename_inventory`` is provided, ``library.entity_rename.rename`` is applied
    strictly to the target window section so the SOP and historical-case prefix stays
    byte-identical across all views.
    """
    clean_rec = strip_injection_logs(dict(record))
    entities = candidate_entities(clean_rec, dataset)
    if salt:
        from library.open_world_attrib import _rng

        _rng("entities", salt, sample_id).shuffle(entities)
    # Keep SOP candidate order fixed per sample_id across views so prefix caching hits 100%
    order = option_order(sample_id, kinds, "" if view_rename_inventory is not None else salt)
    sop_block = knowledge_block(order, "card", knowledge, {k: k for k in order})

    dev_lines = [
        f"- {name}: {metric} z={z:+.1f}"
        for name, metric, z in deviating_entities(clean_rec, cfg, dataset)[:8]
    ]
    evidence = strip_dates(compact_evidence(clean_rec, cfg, dataset))

    prefix = (
        "You diagnose a microservice system. A detector has already established that the "
        "current window below is abnormal. Follow the SOP checks and reference the historical "
        "cases (their symptoms illustrate fault patterns; always diagnose the current window "
        "from its own evidence). Decide which one of the candidate fault types caused it and "
        "which entity is the root cause.\n\n"
        f"### Candidate fault types and SOP checks\n{sop_block}\n\n"
        f"### Retrieved historical tickets\n{examples_text or 'none'}\n\n"
    )
    target_section = (
        f"### Entities by largest metric deviation\n{chr(10).join(dev_lines) or 'none'}\n\n"
        f"### Evidence\n{evidence}\n\n"
        f"### Entity list\n{', '.join(entities)}\n\n"
    )
    suffix = (
        "### Answer\nThe entity is the service when the whole service is affected, otherwise "
        "the pod or node.\n"
        f"First write at most 100 words of analysis: {CAUSE}. Then write exactly:\n"
        "<type>one name from the candidate list</type>\n"
        "<entity>one name from the entity list</entity>"
    )

    back_map: Dict[str, str] = {}
    if view_rename_inventory is not None:
        target_section, _, back_map = rename_target(
            target_section, "", f"{sample_id}|{salt}", view_rename_inventory
        )

    user = prefix + target_section + suffix
    row: Dict[str, Any] = {
        "id": sample_id,
        "user": user,
        "thinking": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "n": n,
    }
    return row, back_map


def audit_prompt_text(text: str) -> Dict[str, int]:
    """Count residual calendar dates, fault-injector log lines, and router-leak tokens."""
    date_hits = len(DATE_RE.findall(text))
    inj_hits = 1 if _INJECTION_LOG_RE.search(text) else 0
    router_hits = len(ROUTER_LEAK_RE.findall(text))
    return {
        "date_hits": date_hits,
        "injection_log_hits": inj_hits,
        "router_leak_hits": router_hits,
    }
