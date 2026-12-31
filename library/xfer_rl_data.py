"""Prompts, reward metadata and k-shot tickets for adaptation to a new system (Route 4).

A ticket is one fault injection: windows of the same component and type less than 20 minutes
apart. ``draw_tickets`` orders the injections of every type once per seed and takes the first
``k``, so a smaller budget is always a subset of a larger one with the same seed.

    python -m library.xfer_rl_data --selftest
"""

from __future__ import annotations

import argparse
import pathlib
import random
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.open_world_attrib import (  # noqa: E402
    _rng, candidate_entities, compact_evidence, deviating_entities, entity_match, gold_entity,
    knowledge_block, option_order, service_of, strip_dates,
)

MODES = ("cot", "direct", "cot-entity")
ID_LINE = re.compile(r"^\[([MTL]\d+)\] (.*)$", re.M)
CAUSE = ("name the deepest failing component, rule out upstream callers that only show its "
         "symptoms, and cite the evidence IDs you rely on, such as [M12] or [T03]")


def gold_names(label: Mapping[str, Any]) -> List[str]:
    """Reference components; an edge fault of aiops2025 names both ends of the edge."""
    gold = gold_entity(label)[0]
    return [x.strip() for x in str(gold or "").split(",") if x.strip()]


def callers_of(record: Mapping[str, Any], gold: Sequence[str]) -> List[str]:
    """Services above the true component on some call path of the window."""
    from knowledge.signals import parse_spans

    spans = parse_spans(record)
    by_id = {s.span_id: s for s in spans}
    out: Set[str] = set()
    for span in spans:
        if not any(entity_match(span.pod, g) for g in gold):
            continue
        current, visited = span, {span.span_id}
        while current.parent_id in by_id and current.parent_id not in visited:
            current = by_id[current.parent_id]
            visited.add(current.span_id)
            out.add(service_of(current.pod))
    return sorted(out - {service_of(g) for g in gold})


def build_request(
    record: Mapping[str, Any], config: Any, dataset: str, sample_id: str,
    kinds: Sequence[str], knowledge: Mapping[str, Mapping[str, str]], mode: str, salt: str = "",
) -> Dict[str, Any]:
    """One prompt. ``salt`` changes the order of the candidate types and entities."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    entities = candidate_entities(record, dataset)
    if salt:
        _rng("entities", salt, sample_id).shuffle(entities)
    order = option_order(sample_id, kinds, salt)
    lines = [f"- {name}: {metric} z={z:+.1f}"
             for name, metric, z in deviating_entities(record, config, dataset)[:8]]
    kinds_block, goal = "", "which entity is the root cause"
    tags = "<entity>one name from the entity list</entity>"
    if mode != "cot-entity":
        block = knowledge_block(order, "guide", knowledge, {k: k for k in order})
        kinds_block = f"### Candidate fault types\n{block}\n\n"
        goal = "which one of the candidate fault types caused it and " + goal
        tags = "<type>one name from the candidate list</type>\n" + tags
    how = (f"Answer with exactly these two lines and nothing else:\n{tags}" if mode == "direct"
           else f"First write at most 100 words of analysis: {CAUSE}. Then write exactly:\n{tags}")
    evidence = strip_dates(compact_evidence(record, config, dataset))
    user = (
        "You diagnose a microservice system. A detector has already established that the window "
        f"below is abnormal. Decide {goal}.\n\n{kinds_block}"
        f"### Entities by largest metric deviation\n{chr(10).join(lines) or 'none'}\n\n"
        f"### Evidence\n{evidence}\n\n### Entity list\n{', '.join(entities)}\n\n"
        "### Answer\nThe entity is the service when the whole service is affected, otherwise "
        f"the pod or node.\n{how}")
    row: Dict[str, Any] = {"id": sample_id, "user": user,
                           "max_tokens": 48 if mode == "direct" else 384}
    if mode == "direct":
        row["prefill"] = "<type>"
    return row


def solution_meta(record: Mapping[str, Any], dataset: str, kinds: Sequence[str], kind: str,
                  prompt: str, mode: str) -> Dict[str, Any]:
    """What the reward needs. Evidence IDs count only when the prompt shows them."""
    gold = gold_names(record["label"])
    stems = {service_of(g) for g in gold}
    shown = ID_LINE.findall(prompt)
    related = [i for i, text in shown
               if stems & {service_of(t) for t in re.findall(r"[\w./-]+", text)}]
    return {"types": sorted(kinds), "type": kind, "gold": gold,
            "listed": sorted({service_of(e) for e in candidate_entities(record, dataset)}),
            "callers": callers_of(record, gold), "ids": [i for i, _ in shown],
            "gold_ids": related, "entity_only": mode == "cot-entity",
            "needs_analysis": mode != "direct"}


def listed_gold(record: Mapping[str, Any], dataset: str) -> str:
    """The reference as the entity list spells it, or "" when the evidence lacks it."""
    gold = gold_names(record["label"])
    names = candidate_entities(record, dataset)
    exact = [n for n in names if n.lower() in {g.lower() for g in gold}]
    return (exact or [n for n in names if any(entity_match(n, g) for g in gold)] or [""])[0]


def order_injections(injection: Mapping[str, str], blocked: Iterable[str],
                     seed: int) -> Dict[str, List[str]]:
    """``{type: injections in the order they are drawn}`` without the blocked ones."""
    out: Dict[str, List[str]] = {}
    for name in sorted(set(injection.values()) - set(blocked)):
        out.setdefault(name.split("|")[0], []).append(name)
    for kind, names in out.items():
        random.Random(f"tickets|{seed}|{kind}").shuffle(names)
    return out


def draw_tickets(injection: Mapping[str, str], blocked: Iterable[str], k: int, seed: int,
                 cap: int) -> Tuple[List[str], Dict[str, int]]:
    """Window ids of ``k`` injections per type (0: all), at most ``cap`` per injection.

    Also returns how many injections each type really has in the draw.
    """
    order = order_injections(injection, blocked, seed)
    chosen = {name for names in order.values() for name in (names[:k] if k else names)}
    windows: Dict[str, List[str]] = {}
    for sample_id, name in sorted(injection.items()):
        if name in chosen:
            windows.setdefault(name, []).append(sample_id)
    picked: List[str] = []
    for name in sorted(windows):
        rows = windows[name]
        picked += rows if len(rows) <= cap else random.Random(f"cap|{name}").sample(rows, cap)
    return sorted(picked), {t: len(v[:k] if k else v) for t, v in order.items()}


def assert_separate(train: Iterable[str], test: Iterable[str],
                    injection: Mapping[str, str]) -> None:
    shared = {injection[i] for i in train} & {injection[i] for i in test}
    if shared:
        raise SystemExit(f"[xfer] injections on both sides: {sorted(shared)[:5]}")


def selftest() -> int:
    injection = {f"{kind}-{j}-{w}": f"{kind}|svc{j}|0"
                 for kind in ("CPU", "DISK") for j in range(6) for w in range(5)}
    blocked = {"CPU|svc0|0"}
    small, count = draw_tickets(injection, blocked, 2, 0, 3)
    large, _ = draw_tickets(injection, blocked, 4, 0, 3)
    full, all_count = draw_tickets(injection, blocked, 0, 0, 3)
    assert set(small) < set(large) < set(full) and count == {"CPU": 2, "DISK": 2}
    assert len(small) == 12 and all_count == {"CPU": 5, "DISK": 6}
    assert small != draw_tickets(injection, blocked, 2, 1, 3)[0]
    assert draw_tickets(injection, blocked, 10, 0, 3)[1] == {"CPU": 5, "DISK": 6}
    held = [i for i, name in injection.items() if name in blocked]
    assert_separate(full, held, injection)
    try:
        assert_separate(full, [next(iter(full))], injection)
        raise AssertionError("an overlap went unnoticed")
    except SystemExit:
        pass
    assert gold_names({"affected_service": "checkoutservice, shippingservice"}) == [
        "checkoutservice", "shippingservice"]
    assert gold_names({"affected_pod": "cartservice-1"}) == ["cartservice-1"]
    shown = ID_LINE.findall("x\n[M12] cartservice-1 cpu: 1\n[T03] depth=1 a b\nsee [M1]")
    assert [i for i, _ in shown] == ["M12", "T03"]
    print("[xfer_rl_data] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
