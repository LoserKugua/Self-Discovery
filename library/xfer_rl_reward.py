"""Topology-aware verifiable rewards for few-shot adaptation to a new system (Route 4).

    R = r_entity + r_type + r_faith + r_fmt

``r_entity``  1.0 for the true component, ``-XFER_CALLER_PENALTY`` (0.2) for an upstream caller
              of it, -0.5 for a name outside the entity list, otherwise 0
``r_type``    ``XFER_TYPE_REWARD`` (0.5) for the true type, 0 in entity-only rows
``r_faith``   0.2 when the component is right, the analysis keeps the word limit, and every
              cited evidence ID exists and at least one belongs to the true component
``r_fmt``     0.1 for a closed answer after a non-empty analysis, otherwise -0.3

ms-swift loads this file with ``--external_plugins library/xfer_rl_reward.py --reward_funcs
xfer_entity xfer_type xfer_faith xfer_fmt --reward_weights 1 1 1 1``. The ``solution`` column
holds the JSON of :func:`library.xfer_rl_data.solution_meta`. The same grading selects the
chains of the source model and of the offline baseline.

    python -m library.xfer_rl_reward --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.open_world_attrib import entity_match, service_of  # noqa: E402

WORD_LIMIT = 120
CITED = re.compile(r"\b([MTL]\d+)\b")
TYPE_LINE = re.compile(r"<type>\s*([^<>\n]+?)\s*</type>", re.I)
ENTITY_LINE = re.compile(r"<entity>\s*([^<>\n]+?)\s*</entity>", re.I)
FAITH, FORMAT, BROKEN, UNLISTED = 0.2, 0.1, -0.3, -0.5


def _setting(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def read_answer(text: str, meta: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Analysis, type and entity of a complete answer; None when a part is missing.

    Exactly one tag of each kind is allowed, so listing several guesses earns nothing.
    """
    body = str(text or "").split("</think>")[-1]
    types, entities = TYPE_LINE.findall(body), ENTITY_LINE.findall(body)
    if len(entities) != 1 or len(types) != (0 if meta.get("entity_only") else 1):
        return None
    if body[body.lower().rfind("</entity>") + len("</entity>"):].strip(" \n`*"):
        return None
    kind = types[0].upper().strip("*` ") if types else None
    if kind is not None and kind not in meta["types"]:
        return None
    return {"analysis": re.split(r"<type>|<entity>", body, maxsplit=1, flags=re.I)[0].strip(),
            "type": kind, "entity": entities[0].strip("*` ")}


def is_true_entity(name: str, meta: Mapping[str, Any]) -> bool:
    return any(entity_match(name, gold) for gold in meta["gold"])


def grade(text: str, meta: Mapping[str, Any]) -> Dict[str, float]:
    answer = read_answer(text, meta)
    if answer is None or (meta.get("needs_analysis", True) and not answer["analysis"]):
        return {"entity": 0.0, "type": 0.0, "faith": 0.0, "fmt": BROKEN}
    out = {"entity": 0.0, "type": 0.0, "faith": 0.0, "fmt": FORMAT}
    name = service_of(answer["entity"])
    if is_true_entity(answer["entity"], meta):
        out["entity"] = 1.0
        cited = set(CITED.findall(answer["analysis"]))
        if cited and cited <= set(meta["ids"]) and cited & set(meta["gold_ids"]) \
                and len(answer["analysis"].split()) <= WORD_LIMIT:
            out["faith"] = FAITH
    elif name not in meta["listed"]:
        out["entity"] = UNLISTED
    elif name in meta["callers"]:
        out["entity"] = -_setting("XFER_CALLER_PENALTY", 0.2)
    if answer["type"] is not None and answer["type"] == meta["type"]:
        out["type"] = _setting("XFER_TYPE_REWARD", 0.5)
    return out


def is_good_chain(text: str, meta: Mapping[str, Any]) -> bool:
    """Right component, right type and a valid citation: fit to be imitated."""
    marks = grade(text, meta)
    return marks["entity"] == 1.0 and marks["faith"] > 0 and (
        bool(meta.get("entity_only")) or marks["type"] > 0)


try:
    from swift.rewards import ORM as _ORM
    from swift.rewards import orms as _orms
except Exception:  # the inference environment has no ms-swift
    _ORM, _orms = object, None


def _reward_class(part: str) -> type:
    class PartORM(_ORM):  # type: ignore[misc,valid-type]
        def __call__(self, completions: Sequence[str], solution: Sequence[Any] = (),
                     **kwargs: Any) -> List[float]:
            return [grade(text, json.loads(raw) if isinstance(raw, str) else raw)[part]
                    for text, raw in zip(completions, solution)]

    PartORM.__name__ = f"Xfer{part.title()}ORM"
    return PartORM


if isinstance(_orms, dict):
    for _part in ("entity", "type", "faith", "fmt"):
        _orms[f"xfer_{_part}"] = _reward_class(_part)


def selftest() -> int:
    meta = {"types": ["CPU", "NETWORK"], "type": "CPU", "gold": ["cartservice-1"],
            "listed": ["cartservice", "frontend", "adservice"], "callers": ["frontend"],
            "ids": ["M1", "M2", "T1"], "gold_ids": ["M2"]}

    def total(text: str, m: Mapping[str, Any] = meta) -> float:
        return round(sum(grade(text, m).values()), 3)

    def answer(why: str, kind: str, name: str) -> str:
        return f"{why}\n<type>{kind}</type>\n<entity>{name}</entity>"

    assert total(answer("CPU rises [M2].", "CPU", "cartservice")) == 1.8
    assert total(answer("CPU rises [M1].", "CPU", "cartservice")) == 1.6    # not its evidence
    assert total(answer("CPU [M2] and [M9].", "CPU", "cartservice")) == 1.6  # invented ID
    assert total(answer("x " * 121 + "[M2]", "CPU", "cartservice")) == 1.6   # too long
    assert total(answer("[M2]", "NETWORK", "cartservice")) == 1.3
    assert total(answer("[M2]", "CPU", "frontend-0")) == 0.4                 # caller
    assert total(answer("[M2]", "CPU", "adservice")) == 0.6                  # unrelated
    assert total(answer("[M2]", "CPU", "redis")) == 0.1                      # not listed
    assert total("[M2] <type>CPU</type>\n<entity>cartserv") == -0.3
    assert total(answer("", "CPU", "cartservice")) == -0.3                   # no analysis
    assert total(answer("[M2]", "DISK", "cartservice")) == -0.3              # not a candidate
    both = answer("[M2]", "CPU", "cartservice") + "\n<entity>frontend</entity>"
    assert total(both) == -0.3                                               # two guesses
    assert total(answer("[M2]", "CPU", "cartservice") + " more") == -0.3
    pair = {**meta, "gold": ["checkoutservice", "shippingservice"],
            "listed": ["shippingservice"], "callers": []}
    assert total(answer("[M2]", "CPU", "shippingservice"), pair) == 1.8
    only = {**meta, "entity_only": True}
    assert total("[M2]\n<entity>cartservice</entity>", only) == 1.3
    assert is_good_chain(answer("[M2]", "CPU", "cartservice"), meta)
    assert not is_good_chain(answer("[M1]", "CPU", "cartservice"), meta)
    assert not is_good_chain(answer("[M2]", "NETWORK", "cartservice"), meta)
    reward = _reward_class("entity")()
    assert reward([answer("[M2]", "CPU", "cartservice")], [json.dumps(meta)]) == [1.0]
    print("[xfer_rl_reward] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
