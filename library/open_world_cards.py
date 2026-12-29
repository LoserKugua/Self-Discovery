"""Write the definition and strategy card of a new fault type from a few example windows.

The model sees ``k`` windows of the new type (compact evidence), the definitions of the
known types, and no name for the new one: it is called ``NOVEL_FAULT`` everywhere, because
a name such as MEMORY would already carry the diagnosis. The answer is one JSON object
that must pass the same schema checks as a hand-written ``Strategy``.

    python -m library.open_world_cards --selftest
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

NOVEL = "NOVEL_FAULT"
MODALITIES = ("L", "T", "M", "LT", "LM", "TM", "LTM")
MAX_STEPS, MAX_STEP_WORDS, MAX_GUIDE_WORDS = 6, 14, 120
# Placeholder for the "nothing known" arm: the type can only win by exclusion.
UNKNOWN_GUIDE = "A fault that matches none of the other candidate types."


def pick_support(windows: Sequence[Tuple[str, str]], k: int, draw: int) -> List[str]:
    """``k`` sample ids of ``(sample_id, window_start)``, spread over time, one set per draw."""
    ordered = [sid for sid, _ in sorted(windows, key=lambda w: (w[1], w[0]))]
    if len(ordered) < k:
        raise ValueError(f"{len(ordered)} windows, {k} requested")
    # The draw shifts the grid by a golden-ratio step, so the sets differ and stay spread.
    offset = (draw * 0.618034) % 1.0
    return [ordered[int((i + offset) * len(ordered) / k) % len(ordered)] for i in range(k)]


def card_request(examples: Sequence[str], known: Mapping[str, Mapping[str, str]],
                 request_id: str, n: int = 4) -> Dict[str, Any]:
    known_text = "\n".join(f"- {kind}: {entry['guide'].splitlines()[0]}"
                           for kind, entry in known.items())
    windows = "\n\n".join(f"#### Example window {i}\n{text}"
                          for i, text in enumerate(examples, 1))
    user = (
        "You maintain the fault knowledge base of a microservice system. The abnormal windows "
        f"below share one new fault type that the base does not cover, called {NOVEL}. Write "
        "its entry, so that another engineer can recognise further windows of the same type "
        "and tell them from the known types.\n\n"
        f"### Known types\n{known_text}\n\n### Example windows of {NOVEL}\n{windows}\n\n"
        "### Task\nFind what the examples share and what separates them from every known type. "
        "Describe the kind of signal (metric names, span status, log messages, direction of "
        "change). Do not mention pod, service or node names, timestamps or evidence IDs: the "
        "next occurrence will hit another entity. Ignore small fluctuations that every window "
        "shows.\nAnswer with one JSON object and nothing else:\n"
        '{"definition": "at most 100 words, starts with what the fault is, then strong and weak '
        'evidence", "applies_when": "one short clause", "steps": [{"modality": "one of '
        'L, T, M, LT, LM, TM, LTM", "check": "at most 12 words"}]}\n'
        "Give 3 to 6 steps. L means logs, T traces, M metrics."
    )
    return {"id": request_id, "user": user, "max_tokens": 900, "n": n,
            "temperature": 0.7 if n > 1 else 0.0}


def parse_card(text: str, forbidden: Sequence[str] = ()) -> Tuple[Optional[Dict[str, str]], str]:
    """``({"guide", "card"}, "")`` or ``(None, reason)``; ``forbidden`` are entity names."""
    from library.strategy import Step, Strategy

    match = re.search(r"\{.*\}", str(text).split("</think>")[-1], re.S)
    if not match:
        return None, "no JSON object"
    try:
        raw = json.loads(match.group(0))
        steps = [(str(s["modality"]).strip().upper(), " ".join(str(s["check"]).split()))
                 for s in raw["steps"]]
        guide = " ".join(str(raw["definition"]).split())
        when = " ".join(str(raw["applies_when"]).split())
    except (ValueError, KeyError, TypeError) as error:
        return None, f"bad JSON: {error!r}"
    if not guide or len(guide.split()) > MAX_GUIDE_WORDS:
        return None, "definition is empty or too long"
    bad = [m for m, _ in steps if m not in MODALITIES]
    if bad:
        return None, f"unknown modality {bad[0]!r}"
    entry = Strategy("H_NOVEL", "auto", when, [Step(i, t, m) for i, (m, t) in enumerate(steps)])
    problems = entry.validate(MAX_STEPS, MAX_STEP_WORDS)
    if problems:
        return None, problems[0]
    everything = f"{guide} {when} {' '.join(t for _, t in steps)}".lower()
    for name in forbidden:
        if re.search(rf"(?<![\w-]){re.escape(name.lower())}(?![\w-])", everything):
            return None, f"names the entity {name}"
    body = "\n".join(f"  {i}. {t}" for i, (_, t) in enumerate(steps, 1))
    return {"guide": guide, "card": f"applies when: {when}\n{body}"}, ""


def first_valid(texts: Sequence[str], forbidden: Sequence[str]
                ) -> Tuple[Optional[Dict[str, str]], List[str]]:
    reasons = []
    for text in texts:
        card, reason = parse_card(text, forbidden)
        if card:
            return card, reasons
        reasons.append(reason)
    return None, reasons


def selftest() -> int:
    good = {"definition": "Memory pressure on one component.", "applies_when": "working set jumps",
            "steps": [{"modality": "M", "check": "Read the working set"},
                      {"modality": "L", "check": "Scan logs for oom kills"},
                      {"modality": "LTM", "check": "Conclude"}]}
    card, reason = parse_card("Here:\n" + json.dumps(good), ("cartservice",))
    assert card and not reason and "1. Read the working set" in card["card"]
    named = dict(good, definition="cartservice memory pressure")
    assert parse_card(json.dumps(named), ("cartservice",))[1] == "names the entity cartservice"
    wrong = dict(good, steps=[{"modality": "Q", "check": "x"}])
    assert "modality" in parse_card(json.dumps(wrong))[1]
    assert parse_card("nothing")[0] is None and parse_card('{"a": 1}')[0] is None
    long = dict(good, steps=[{"modality": "M", "check": "word " * 20}])
    assert "words" in parse_card(json.dumps(long))[1]
    chosen, reasons = first_valid(["no", json.dumps(good)], ())
    assert chosen == card and len(reasons) == 1
    windows = [(f"s{i:02d}", f"t{i:02d}") for i in range(20)]
    sets = [pick_support(windows, 5, d) for d in range(3)]
    assert all(len(set(s)) == 5 for s in sets) and sets[0] != sets[1] != sets[2]
    request = card_request(["w"], {"CPU": {"guide": "A CPU rise.\nmore"}}, "x")
    assert "CPU: A CPU rise." in request["user"] and "more" not in request["user"]
    print("[cards] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
