"""Combine several answers of the diagnosis model with models of the same tickets (Route 5).

One greedy answer throws away how sure the model is, what a router fitted on the same tickets
says about the type, and what the name-free ranker says about the component. ``fuse`` scores
every pair of component and type by

    log(vote share + EPS) + router_weight * log(router posterior + EPS_ROUTER)
                          + ranker_weight * log(ranker probability + EPS_ROUTER)

where the vote share is half the joint frequency and half the product of both marginals, since a
handful of samples is too few to estimate the pairs alone.

    python -m library.diagnosis_fusion --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.open_world_attrib import ENTITY_TAG, TYPE_TAG, service_of  # noqa: E402

EPS, EPS_ROUTER = 0.01, 0.02
Pair = Tuple[str, str]


def read_pair(text: str) -> Optional[Pair]:
    """``(component stem, type)`` of one answer, None when a tag is missing."""
    body = str(text).split("</think>")[-1]
    entity, kind = ENTITY_TAG.findall(body), TYPE_TAG.findall(body)
    if not entity or not kind:
        return None
    return service_of(entity[-1]), kind[-1].upper().strip("*` ")


def shares(pairs: Iterable[Optional[Pair]]) -> Dict[Pair, float]:
    counts = Counter(p for p in pairs if p)
    total = sum(counts.values())
    return {p: n / total for p, n in counts.items()} if total else {}


def mix(parts: Sequence[Tuple[float, Mapping[Pair, float]]]) -> Dict[Pair, float]:
    """Weighted mean of vote shares; a source without readable answers does not count."""
    out: Counter = Counter()
    total = 0.0
    for weight, part in parts:
        if weight and part:
            total += weight
            for pair, share in part.items():
                out[pair] += weight * share
    return {p: v / total for p, v in out.items()} if total else {}


def fuse(votes: Mapping[Pair, float], router: Optional[Mapping[str, float]] = None,
         router_weight: float = 0.0, ranker: Optional[Mapping[str, float]] = None,
         ranker_weight: float = 0.0, head: Optional[Mapping[str, float]] = None,
         head_weight: float = 0.0) -> Tuple[List[str], str]:
    """Components, most likely first, and the type of the best pair.

    ``head`` is a second opinion on the type. Without votes the other sources decide alone.
    """
    names, kinds = Counter(), Counter()
    for (name, kind), share in votes.items():
        names[name] += share
        kinds[kind] += share
    if router and (router_weight or not votes):
        kinds.update({k: 0.0 for k in router})
    if head and (head_weight or not votes):
        kinds.update({k: 0.0 for k in head})
    if ranker and (ranker_weight or not votes):
        names.update({n: 0.0 for n in ranker})
    if not votes:
        router_weight, ranker_weight, head_weight = 1.0, 1.0, 1.0
    if not names or not kinds:
        return sorted(names), max(router, key=router.get) if router else ""
    best: Dict[str, Tuple[float, str]] = {}
    for name in names:
        extra = ranker_weight * math.log(ranker.get(name, 0.0) + EPS_ROUTER) \
            if ranker and ranker_weight else 0.0
        for kind in kinds:
            share = 0.5 * votes.get((name, kind), 0.0) + 0.5 * names[name] * kinds[kind]
            score = math.log(share + EPS) + extra
            if router and router_weight:
                score += router_weight * math.log(router.get(kind, 0.0) + EPS_ROUTER)
            if head and head_weight:
                score += head_weight * math.log(head.get(kind, 0.0) + EPS_ROUTER)
            if name not in best or (score, kind) > best[name]:
                best[name] = (score, kind)
    order = sorted(best, key=lambda n: (-best[n][0], n))
    return order, best[order[0]][1]


def selftest() -> int:
    assert read_pair("x</think><type>cpu</type>\n<entity>cartservice-1</entity>") == (
        "cartservice", "CPU")
    assert read_pair("<type>CPU</type>") is None
    votes = shares([("a", "CPU")] * 5 + [("a", "DISK")] * 4 + [("b", "DISK")] + [None])
    assert abs(sum(votes.values()) - 1) < 1e-9
    assert fuse(votes) == (["a", "b"], "CPU")
    # The router settles a close call but does not overrule a clear one.
    assert fuse(votes, {"CPU": 0.1, "DISK": 0.9}, 0.6)[1] == "DISK"
    assert fuse(shares([("a", "CPU")] * 10), {"CPU": 0.3, "DISK": 0.7}, 0.6)[1] == "CPU"
    assert fuse({}, {"CPU": 0.3, "DISK": 0.7}, 0.6) == ([], "DISK") and fuse({}) == ([], "")
    assert fuse(votes, head={"CPU": 0.1, "DISK": 0.9}, head_weight=0.6)[1] == "DISK"
    ranker = {"a": 0.2, "b": 0.1, "c": 0.7}
    assert fuse({}, {"CPU": 0.3, "DISK": 0.7}, 0, ranker) == (["c", "a", "b"], "DISK")
    assert fuse(votes, None, 0, ranker, 0.0)[0] == ["a", "b"]
    assert fuse(votes, None, 0, ranker, 0.3)[0][0] == "a"
    assert fuse(shares([("a", "CPU"), ("b", "CPU")]), None, 0, ranker, 1.0)[0] == ["a", "b", "c"]
    both = mix([(1.0, {("a", "CPU"): 1.0}), (1.0, {}), (3.0, {("b", "CPU"): 1.0})])
    assert both == {("a", "CPU"): 0.25, ("b", "CPU"): 0.75}
    print("[diagnosis_fusion] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
