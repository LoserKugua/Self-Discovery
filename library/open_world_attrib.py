"""Slow-path attribution: name the fault type and entity of a window already flagged abnormal.

The gate decides *whether* a window is abnormal; these prompts only ask *what* it is, so
they offer no NORMAL option. An arm is ``<evidence>-<knowledge>-<answer>``:

    evidence   full     every trace, metric and log row of the window
               compact  deviating series, error logs and the slow/failed spans, leaf first
    knowledge  name     type names only
               guide    plus the one-paragraph definition of each type
               card     plus the strategy card (applicability and checks) of each type
    answer     direct   the answer tags only, first-token log-probabilities kept
               cot      a short evidence-grounded analysis before the tags
               think    the model's own reasoning mode, then the tags

``anon`` replaces every type name by an arbitrary symbol, so the answer has to follow the
description and not the name.

    python -m library.open_world_attrib --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

EVIDENCE = ("full", "compact")
KNOWLEDGE = ("name", "guide", "card")
ANSWERS = ("direct", "cot", "think")
SYMBOLS = ("K7", "Q2", "V9", "X4", "Z6", "W3", "Y8", "J5", "R1")
TYPE_TAG = re.compile(r"<type>\s*([^<\n]+?)\s*(?:</type>|$)", re.I)
ENTITY_TAG = re.compile(r"<entity>\s*([^<\n]+?)\s*(?:</entity>|$)", re.I)
RANK_TAG = re.compile(r"<rank>\s*([^<\n]+?)\s*(?:</rank>|$)", re.I)
ERROR_TEXT = re.compile(
    r"exception|timeout|refused|oom|out of memory|error|fail|unavailable|lookup|reset"
    r"|full gc|allocation", re.I)


def split_arm(arm: str) -> Tuple[str, str, str]:
    evidence, knowledge, answer = arm.split("-")
    if evidence not in EVIDENCE or knowledge not in KNOWLEDGE or answer not in ANSWERS:
        raise ValueError(f"unknown arm {arm!r}")
    return evidence, knowledge, answer


# --------------------------------------------------------------------------- #
# evidence
# --------------------------------------------------------------------------- #


def _short(value: float) -> str:
    return f"{value:.4g}"


def service_of(entity: Any) -> str:
    """Service stem of a pod or service name; node names are returned unchanged."""
    text = str(entity or "").strip().lower().split("/")[-1].split(".")[0]
    text = re.sub(r"-(?:grpc|http)$", "", text)
    if re.match(r"(?:node-|aiops-k8s-)\d", text):
        return text
    # nezha pods end in a 5-hex hash, AIOps pods in a replica number (optionally "2-1").
    text = re.sub(r"-(?=[0-9a-f]*\d)[0-9a-f]{5}$", "", text)
    return re.sub(r"2?-\d+$", "", text)


def _is_entity(name: str) -> bool:
    return bool(re.match(r"^[A-Za-z][\w-]*$", name)) and name.lower() not in ("none", "unknown")


def candidate_entities(record: Mapping[str, Any], dataset: str) -> List[str]:
    """Every service, pod and node the evidence names, i.e. what an answer may cite."""
    from knowledge.signals import canonical_entity, parse_logs, parse_metric_series, parse_spans

    names = {s.pod for s in parse_spans(record)} | {x[1] for x in parse_logs(record)}
    for item in parse_metric_series(record, dataset=dataset):
        names.add(item.entity)
        names.add(item.host_node)
    for key in ("logs", "traces"):
        names |= set(re.findall(r"\bnode_name=([\w-]+)", str(record.get(key) or "")))
    clean = {canonical_entity(str(n).split("/")[-1]) for n in names if n}
    clean = {n for n in clean if _is_entity(n)}
    lowered = {c.lower() for c in clean}
    clean |= {s for s in (service_of(n) for n in sorted(clean)) if s and s not in lowered}
    return sorted(clean)


def series_z(item: Any, record: Mapping[str, Any], config: Any, dataset: str) -> float:
    """Signed deviation of one series on the scale fitted for its dataset.

    aiops2022 scales describe minute-to-minute changes, so only the jump at or just after
    the window minute may be divided by them; a level that was high before the window is
    measured against the normal P90 instead, capped at 10 because hosts differ in their
    usual level. The other datasets fit the level itself.
    """
    from knowledge.signals import (
        _aiops2025_series_deviation, _series_deviation, window_minute_index,
    )

    if dataset == "aiops2022":
        index = window_minute_index(record, item.timestamps)
        stats = config.metric_stats(item.name) or {}
        middle, high = float(stats.get("med_val") or 0.0), float(stats.get("p90_val") or 0.0)
        best = 0.0
        if index is not None and index < len(item.values) and high > middle \
                and item.values[index] > high:
            best = min((item.values[index] - middle) / (high - middle), 10.0)
        for i in (index, index + 1) if index is not None else ():
            if 0 < i < len(item.values):
                _, relative, floored, _, _ = _series_deviation(item, i, config)
                signed = floored if relative >= 0 else -floored
                # A zero baseline has no relative change; its direction is the value itself.
                if relative == 0.0 and item.values[i] < 0:
                    signed = -floored
                best = signed if abs(signed) > abs(best) else best
        return max(-500.0, min(500.0, best))
    up = _aiops2025_series_deviation(item, config, +1)[0]
    down = _aiops2025_series_deviation(item, config, -1)[0]
    return up if up >= down else -down


def ranked_series(record: Mapping[str, Any], config: Any, dataset: str) -> List[Tuple]:
    """``(|z|, signed z, series)`` by deviation from the D_tr NORMAL scale, largest first."""
    from knowledge.signals import parse_metric_series

    rows = []
    for item in parse_metric_series(record, dataset=dataset):
        if item.values:
            z = series_z(item, record, config, dataset)
            rows.append((abs(z), z, item))
    rows.sort(key=lambda r: (-r[0], r[2].metric_id))
    return rows


def _span_lines(record: Mapping[str, Any], limit: int) -> List[str]:
    from knowledge.signals import HEALTHY_SPAN_STATUS, parse_spans

    spans = parse_spans(record)
    by_id = {s.span_id: s for s in spans}
    child_ms: Dict[str, float] = {}
    for span in spans:
        if span.parent_id != span.span_id:
            child_ms[span.parent_id] = child_ms.get(span.parent_id, 0.0) + span.duration_ms

    def depth(span: Any) -> int:
        level, current, visited = 0, span, set()
        while current.parent_id in by_id and current.span_id not in visited:
            visited.add(current.span_id)
            current = by_id[current.parent_id]
            level += 1
        return level

    own = {id(s): max(s.duration_ms - child_ms.get(s.span_id, 0.0), 0.0) for s in spans}
    failed = [s for s in spans
              if str(s.status or "").strip().upper() not in HEALTHY_SPAN_STATUS]
    keep = failed[:limit]
    chosen = {id(s) for s in keep}
    for span in sorted(spans, key=lambda s: -own[id(s)]):
        if len(keep) >= limit:
            break
        if id(span) not in chosen:
            keep.append(span)
    keep.sort(key=lambda s: (-depth(s), s.label))
    lines = [f"Spans (failed or slow, deepest callee first; {len(keep)} of {len(spans)}, "
             f"{len(failed)} failed):"]
    for span in keep:
        caller = by_id.get(span.parent_id)
        status = f" status={span.status}" if span.status else ""
        source = f" caller={caller.pod}" if caller is not None and caller is not span else ""
        lines.append(f"[{span.label}] depth={depth(span)} {span.pod} {span.operation}{status} "
                     f"dur={_short(span.duration_ms)}ms self={_short(own[id(span)])}ms{source}")
    return lines


def compact_evidence(record: Mapping[str, Any], config: Any, dataset: str,
                     max_series: int = 45, per_metric: int = 5, max_logs: int = 25,
                     max_spans: int = 16) -> str:
    from knowledge.signals import ERROR_SEVERITIES, parse_logs

    out = _span_lines(record, max_spans)
    ranked = ranked_series(record, config, dataset)
    counts: Dict[str, int] = {}
    chosen = []
    for score, z, item in ranked:
        if score < 1.0 or len(chosen) >= max_series:
            break
        if counts.get(item.name, 0) < per_metric:
            counts[item.name] = counts.get(item.name, 0) + 1
            chosen.append((z, item))
    out.append(f"\nMetric series by deviation from normal windows ({len(chosen)} of "
               f"{len(ranked)}; z in units of the normal spread; one value per minute):")
    for z, item in chosen:
        out.append(f"[{item.metric_id}] {item.entity} {item.name}: "
                   f"{', '.join(_short(v) for v in item.values)} (z={z:+.1f})")
    if not chosen:
        out.append("none above 1.0")

    logs = parse_logs(record)
    shown, templates = [], set()
    for log_id, pod, severity, line in logs:
        message = line.split("message=", 1)[-1]
        if severity not in ERROR_SEVERITIES and not ERROR_TEXT.search(message):
            continue
        key = (pod, re.sub(r"\d+", "#", message)[:80])
        if key not in templates:
            templates.add(key)
            shown.append(f"[{log_id}] {pod} {severity} {message[:280]}")
    out.append(f"\nWarning and error logs ({min(len(shown), max_logs)} distinct, "
               f"{len(logs)} log rows in total):")
    out += shown[:max_logs] or ["none"]
    return "\n".join(out)


def full_evidence(record: Mapping[str, Any]) -> str:
    from utils.timeseries_prompt import fill_timeseries_placeholders_strict

    body = "\n\n".join(f"{name}:\n{record.get(key) or 'None'}" for name, key in
                       (("Traces", "traces"), ("Metrics", "metrics"), ("Logs", "logs")))
    return fill_timeseries_placeholders_strict(
        body, record.get("timeseries") or [], error_prefix="open_world_attrib")


def strip_dates(text: str) -> str:
    return re.sub(r"\b20\d\d-\d\d-\d\d[ T]?", "", text)


# --------------------------------------------------------------------------- #
# knowledge
# --------------------------------------------------------------------------- #


def human_knowledge(dataset: str, library: Any) -> Dict[str, Dict[str, str]]:
    """``{type: {"guide", "card"}}`` from the hand-written definitions and cards."""
    from library.prompts import ALLOWED_ANOMALY_TYPES_BY_DATASET, assemble_guidance

    cards = {s.target_type: s for s in library.strategies if s.target_type}
    out: Dict[str, Dict[str, str]] = {}
    for kind in ALLOWED_ANOMALY_TYPES_BY_DATASET[dataset]:
        text = assemble_guidance(dataset=dataset, allowed_types=(kind,))
        body = text.split(f"- {kind}: ", 1)[1].strip()
        card = cards[kind]
        steps = "\n".join(f"  {i}. {s.text}" for i, s in enumerate(card.steps, 1))
        out[kind] = {"guide": body, "card": f"applies when: {card.applicability}\n{steps}"}
    return out


def knowledge_block(kinds: Sequence[str], level: str, knowledge: Mapping[str, Mapping[str, str]],
                    names: Mapping[str, str]) -> str:
    """The candidate list. A type without an entry is listed by name alone."""
    lines = []
    for kind in kinds:
        entry = knowledge.get(kind) or {}
        lines.append(f"- {names[kind]}")
        if level in ("guide", "card") and entry.get("guide"):
            lines.append("  " + entry["guide"].replace("\n", "\n  "))
        if level == "card" and entry.get("card"):
            lines.append("  Checks: " + entry["card"].replace("\n", "\n  "))
    text = "\n".join(lines)
    if any(names[k] != k for k in kinds):
        # Descriptions name their own and rival types; the symbols must hide both.
        for kind in sorted(kinds, key=len, reverse=True):
            text = re.sub(rf"(?<![\w.]){kind}(?!\w|\.\w)", names[kind], text)
    return text


# --------------------------------------------------------------------------- #
# prompt and answer
# --------------------------------------------------------------------------- #


def _rng(*parts: str) -> random.Random:
    return random.Random(int(hashlib.sha1("|".join(parts).encode()).hexdigest()[:12], 16))


def option_order(sample_id: str, kinds: Sequence[str], salt: str = "") -> List[str]:
    """A per-window order, so a position preference cannot favour one type."""
    order = sorted(kinds)
    _rng("order", salt, sample_id).shuffle(order)
    return order


def symbol_names(sample_id: str, kinds: Sequence[str], salt: str = "") -> Dict[str, str]:
    symbols = _rng("symbol", salt, sample_id).sample(SYMBOLS, len(kinds))
    return dict(zip(sorted(kinds), symbols))


def build_request(
    record: Mapping[str, Any], digest: str, config: Any, dataset: str, sample_id: str,
    kinds: Sequence[str], arm: str, knowledge: Mapping[str, Mapping[str, str]],
    anon: bool = False, salt: str = "", rename: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """One row for ``open_world_infer`` plus the ``names`` needed to read the answer."""
    evidence, level, answer = split_arm(arm)
    order = option_order(sample_id, kinds, salt)
    names = symbol_names(sample_id, kinds, salt) if anon else {k: (rename or {}).get(k, k) for k in sorted(kinds)}
    body = compact_evidence(record, config, dataset) if evidence == "compact" \
        else full_evidence(record)
    tags = ("<type>one name from the candidate list</type>\n"
            "<entity>one name from the entity list</entity>")
    if answer == "direct":
        how = f"Answer with exactly these two lines and nothing else:\n{tags}"
    else:
        how = ("First write at most 120 words of analysis: name the strongest candidate and its "
               "closest rival, cite the evidence IDs that separate them, and prefer the deepest "
               "failing component over callers that only show its symptoms. Then write exactly:\n"
               "<rank>all candidate names, most likely first, comma separated</rank>\n" + tags)
    user = (
        "You diagnose a microservice system. A detector has already established that the window "
        "below is abnormal. Decide which one of the candidate fault types caused it and which "
        "entity is the root cause.\n\n"
        f"### Candidate fault types\n{knowledge_block(order, level, knowledge, names)}\n\n"
        f"### Signal summary\n{digest or 'none'}\n\n"
        f"### Evidence\n{strip_dates(body)}\n\n"
        f"### Entity list\n{', '.join(candidate_entities(record, dataset))}\n\n"
        "### Answer\n"
        f"Candidate names: {', '.join(names[k] for k in order)}. The entity is the service when "
        f"the whole service is affected, otherwise the pod or node.\n{how}"
    )
    row: Dict[str, Any] = {"id": sample_id, "user": user, "names": names,
                           "thinking": answer == "think",
                           "max_tokens": {"direct": 48, "cot": 700, "think": 9000}[answer]}
    if answer == "direct":
        row.update(prefill="<type>", logprobs=20)
    return row


def build_entity_request(
    record: Mapping[str, Any], config: Any, dataset: str, sample_id: str, hint: bool,
    salt: str = "", samples: int = 0,
) -> Dict[str, Any]:
    """Root-cause entity only: no fault types, so nothing ties the answer to known ones.

    ``hint`` adds the entities with the largest deviations. ``samples`` asks for that many
    draws at temperature 1, whose frequencies rank the entities behind the first answer.
    """
    entities = candidate_entities(record, dataset)
    if salt:
        _rng("entities", salt, sample_id).shuffle(entities)
    summary = ""
    if hint:
        lines = [f"- {name}: {metric} z={z:+.1f}"
                 for name, metric, z in deviating_entities(record, config, dataset)[:8]]
        summary = ("### Entities by largest metric deviation\n"
                   + ("\n".join(lines) or "none") + "\n\n")
    user = (
        "You diagnose a microservice system. A detector has already established that the window "
        "below is abnormal. Decide which entity is the root cause. Prefer the deepest failing "
        "component over callers that only show its symptoms.\n\n"
        f"{summary}### Evidence\n{strip_dates(compact_evidence(record, config, dataset))}\n\n"
        f"### Entity list\n{', '.join(entities)}\n\n"
        "### Answer\nThe entity is the service when the whole service is affected, otherwise "
        "the pod or node. Answer with exactly this line and nothing else:\n"
        "<entity>one name from the entity list</entity>")
    row: Dict[str, Any] = {"id": sample_id, "user": user, "max_tokens": 32,
                           "prefill": "<entity>"}
    if samples:
        row.update(n=samples, temperature=1.0)
    return row


def deviating_entities(record: Mapping[str, Any], config: Any,
                       dataset: str) -> List[Tuple[str, str, float]]:
    """``(entity, metric, signed z)``, one row per component, largest deviation first."""
    out: Dict[str, Tuple[str, str, float]] = {}
    for _, z, item in ranked_series(record, config, dataset):
        if item.entity:
            out.setdefault(service_of(item.entity), (item.entity, item.name, z))
    return list(out.values())


def ranked_entities(texts: Sequence[str]) -> List[str]:
    """Components by answer frequency; ties keep the order of appearance."""
    counts: Dict[str, int] = {}
    for text in texts:
        found = ENTITY_TAG.findall(str(text))
        if found and found[-1].strip():
            name = service_of(found[-1])
            counts[name] = counts.get(name, 0) + 1
    return sorted(counts, key=lambda name: -counts[name])


def parse_answer(text: str, names: Mapping[str, str]) -> Dict[str, Any]:
    """Type, ranking and entity of one answer; ``type`` is None when it is not offered."""
    final = str(text).split("</think>")[-1]
    back = {v.upper(): k for k, v in names.items()}

    def last(pattern: Any) -> str:
        found = pattern.findall(final)
        return found[-1].strip() if found else ""

    kind = back.get(last(TYPE_TAG).upper().strip("*` "))
    rank = [back[x.strip().upper()] for x in last(RANK_TAG).split(",")
            if x.strip().upper() in back]
    return {"type": kind, "rank": list(dict.fromkeys(([kind] if kind else []) + rank)),
            "entity": last(ENTITY_TAG) or None}


def type_logprobs(first_logprobs: Optional[Mapping[str, float]],
                names: Mapping[str, str]) -> Dict[str, float]:
    """Log-probability of each type name from the first answer token."""
    out: Dict[str, float] = {}
    for kind, name in names.items():
        hits = [lp for token, lp in (first_logprobs or {}).items()
                if token.strip() and name.upper().startswith(token.strip().upper())]
        out[kind] = max(hits) if hits else -20.0
    return out


# --------------------------------------------------------------------------- #
# entity labels
# --------------------------------------------------------------------------- #


def gold_entity(label: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """``(entity, level)`` of the reference; the field name differs per dataset."""
    for key in ("affected_entity", "affected_pod", "affected_service", "instance"):
        value = str(label.get(key) or "").strip()
        if value and value.lower() != "none":
            level = "pod" if key == "affected_pod" else "service"
            return value, str(label.get("affected_entity_level") or level)
    return None, ""


def entity_match(predicted: Optional[str], gold: Optional[str], either_end: bool = False) -> bool:
    """Same node, or same service: pods of one service are replicas of the same component.

    Network faults of aiops2025 name both ends of an edge, "a, b". With ``either_end`` one end
    is enough; the default asks for the whole label, as in Route 2 and Route 3.
    """
    if either_end and gold:
        return any(entity_match(predicted, end.strip()) for end in gold.split(","))
    return bool(predicted and gold) and service_of(predicted) == service_of(gold)


def selftest() -> int:
    names = symbol_names("w1", ("CPU", "DISK", "JVM"))
    assert len(set(names.values())) == 3 and names == symbol_names("w1", ("JVM", "CPU", "DISK"))
    text = (f"why\n<rank>{names['JVM']}, {names['CPU']}</rank>\n<type>{names['CPU']}</type>\n"
            "<entity>cartservice-1</entity>")
    parsed = parse_answer(text, names)
    assert parsed["type"] == "CPU" and parsed["rank"] == ["CPU", "JVM"]
    assert parsed["entity"] == "cartservice-1"
    assert parse_answer("<type>NORMAL</type>", names)["type"] is None
    assert parse_answer("<think><type>x</type></think><type>CPU", {"CPU": "CPU"})["type"] == "CPU"
    knowledge = {"CPU": {"guide": "A CPU rise, not DISK.", "card": "Check container.cpu"}}
    block = knowledge_block(("CPU", "DISK"), "card", knowledge, {"CPU": "K7", "DISK": "Q2"})
    assert "CPU" not in block and "K7 rise, not Q2" in block and "container.cpu" in block
    assert knowledge_block(("CPU",), "name", knowledge, {"CPU": "CPU"}) == "- CPU"
    assert service_of("recommendationservice-0") == "recommendationservice"
    assert service_of("ts-security-service-6490f") == "ts-security-service"
    assert service_of("aiops-k8s-08") == "aiops-k8s-08" and service_of("node-6") == "node-6"
    assert entity_match("cartservice-1", "cartservice") and not entity_match("node-5", "node-6")
    assert entity_match("MG01", "MG01") and not entity_match("MG01", "MG02")
    assert not entity_match(None, "MG02")
    edge = "checkoutservice, shippingservice"
    assert not entity_match("shippingservice-0", edge) and entity_match("shippingservice-0", edge, True)
    assert not entity_match("cartservice", edge, True) and not entity_match("", edge, True)
    scores = type_logprobs({"C": -0.1, "MEM": -2.0},
                         {"CPU": "CPU", "MEMORY": "MEMORY", "DISK": "DISK"})
    assert scores == {"CPU": -0.1, "MEMORY": -2.0, "DISK": -20.0}
    assert sorted(option_order("x", ("A", "B", "C"))) == ["A", "B", "C"]
    assert len({tuple(option_order(str(i), ("A", "B", "C"))) for i in range(60)}) == 6
    said = [f"<entity>{name}</entity>" for name in ("a-0", "b-1", "b-2", "")]
    assert ranked_entities(said) == ["b", "a"]
    print("[attrib] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
