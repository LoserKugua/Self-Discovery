"""Consistent renaming of the components of one prompt (Route 5).

A few tickets name a few components, and a model trained on them learns to repeat those
names. ``rename`` exchanges the names of interchangeable components (services of one
application, hosts, numbered instances such as Tomcat01..04) everywhere in a prompt: entity
list, metrics, spans, operation names and logs. The answer moves along with the evidence, so
only the evidence can explain it. Pod hashes are redrawn, stores and gateways keep their name.

    python -m library.entity_rename --selftest
"""

from __future__ import annotations

import argparse
import pathlib
import random
import re
import sys
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.open_world_attrib import _rng, service_of  # noqa: E402

ENTITY_LIST = re.compile(r"^### Entity list\n(.*)$", re.M)
FIXED = re.compile(r"redis|mysql|mongo|tidb|tikv|servicetest|istio")
CAMEL = {name.lower(): name for name in (
    "AdService", "CartService", "CheckoutService", "CurrencyService", "EmailService", "Frontend",
    "PaymentService", "ProductCatalogService", "RecommendationService", "ShippingService")}
HASH = re.compile(r"-(?=[0-9a-f]*\d)[0-9a-f]{5}$")


def group_of(stem: str) -> str:
    """Components of one group may swap names; an empty string keeps the name."""
    if FIXED.search(stem):
        return ""
    if re.match(r"(?:node-|aiops-k8s-)\d", stem):
        return "host"
    if stem.startswith("ts-"):
        return "train-ticket"
    numbered = re.match(r"([a-z]+?)[ab]?\d+$", stem)
    if numbered:
        return numbered.group(1)
    return "shop" if stem in CAMEL else ""


def members_of(names: Iterable[str]) -> Dict[str, List[str]]:
    """``{group: component stems}`` of all exchangeable components in ``names``."""
    groups: Dict[str, List[str]] = {}
    for name in names:
        for part in name.lower().split("_"):          # an edge names both ends
            stem = service_of(part)
            if group_of(stem) and stem not in groups.setdefault(group_of(stem), []):
                groups[group_of(stem)].append(stem)
    return groups


def draw_mapping(names: Sequence[str], rng: random.Random,
                 known: Iterable[str] = ()) -> Tuple[Dict[str, str], Dict[str, str]]:
    """``(stem -> stem, pod hash -> pod hash)`` for the components in ``names``.

    New names come from ``names`` and from ``known``, the other components of the system: a
    prompt that lists a single Tomcat has nothing to exchange it with.
    """
    groups, more = members_of(names), members_of(known)
    hashes: Dict[str, str] = {}
    for name in names:
        for part in name.lower().split("_"):          # an edge names both ends
            found = HASH.search(part)
            if found:
                hashes[found.group()[1:]] = f"{rng.randrange(16 ** 4):04x}{rng.randrange(10)}"
    stems: Dict[str, str] = {}
    for group in sorted(groups):
        members = sorted(groups[group])
        pool = sorted(set(members) | set(more.get(group, ())))
        stems.update(zip(members, rng.sample(pool, len(members))))
    return stems, hashes


def renamer(stems: Dict[str, str], hashes: Dict[str, str]) -> Callable[[str], str]:
    """All replacements happen in one pass, so exchanged names never collide."""
    bare = {s[3:].replace("-", ""): t[3:].replace("-", "")       # /api/v1/routeservice/...
            for s, t in stems.items() if s.startswith("ts-")}
    table = {**bare, **stems, **hashes}
    if not table:
        return lambda text: text
    parts = []
    for name in sorted(table, key=lambda n: (-len(n), n)):
        tail = r"(?!\d)" if name[-1].isdigit() else r"(?![A-Za-z])"
        parts.append(re.escape(name) + (r"(?![0-9A-Za-z])" if name in hashes else tail))
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + ")", re.I)

    def swap(match: "re.Match[str]") -> str:
        old = match.group()
        new = table[old.lower()]
        if old == old.lower():
            return new
        if new in CAMEL:
            return CAMEL[new]
        letters = re.match(r"[A-Za-z]+", new)
        if old[:2].isupper() and letters:
            return new.upper()
        if old[0].isupper():
            return new[0].upper() + new[1:]
        # dockerA1: only the letter in front of the number is a capital
        return re.sub(r"[a-z](?=\d+$)", lambda m: m.group().upper(), new)

    return lambda text: pattern.sub(swap, text)


def rename(prompt: str, answer: str, salt: str,
           known: Iterable[str] = ()) -> Tuple[str, str, Dict[str, str]]:
    """Renamed prompt and answer, and the stem mapping back to the real names."""
    listed = ENTITY_LIST.search(prompt)
    names = listed.group(1).split(", ") if listed else []
    stems, hashes = draw_mapping(names, _rng("rename", salt), known)
    apply = renamer(stems, hashes)
    return apply(prompt), apply(answer), {new: old for old, new in stems.items()}


def restore(name: str, back: Dict[str, str]) -> str:
    """The real component stem behind a renamed answer."""
    stem = service_of(name)
    return back.get(stem, stem)


def selftest() -> int:
    prompt = ("- frontend_cartservice: EdgeLatency z=+1\n[T01] depth=1 frontend-91acc "
              "hipstershop.CartService/GetCart caller=frontend-91acc\n[M01] frontend "
              "FrontendLatency.P95: 1\n[M02] node-1 cpu: 2\n[M03] node-10 cpu: 3\n"
              "[L01] ts-route-service-c2d74 GET /api/v1/routeservice/routes ts-order-other-service\n"
              "### Entity list\nfrontend, frontend-91acc, cartservice-f013e, frontend_cartservice, "
              "node-1, node-10, ts-route-service-c2d74, ts-order-service, ts-order-other-service, "
              "redis-cart\n")
    changed = 0
    for i in range(40):
        text, answer, back = rename(prompt, "<entity>frontend-91acc</entity>", str(i))
        name = re.search(r"<entity>(.*)<", answer).group(1)
        assert restore(name, back) == "frontend" and "91acc" not in text + answer
        assert name in re.search(r"### Entity list\n(.*)", text).group(1).split(", ")
        assert "FrontendLatency" in text and "redis-cart" in text and "EdgeLatency" in text
        swapped = name.startswith("cartservice")
        changed += swapped
        assert ("hipstershop.Frontend/GetCart" in text) == swapped
        assert sorted(back) == sorted(back.values())
        assert (back["node-1"] == "node-10") == ("[M02] node-10 cpu: 2" in text)
        route = back and next(new for new, old in back.items() if old == "ts-route-service")
        assert f"/api/v1/{route[3:].replace('-', '')}/routes" in text
        # Applying the inverse gives the stems back.
        undo = renamer({new: old for new, old in back.items()}, {})
        assert "[M01] frontend FrontendLatency" in undo(text)
    assert 5 < changed < 35
    vm = "[M0] MG01 JVM: 1\n[T1] dockerA1 caller=Tomcat02\n### Entity list\nMG01, MG02, dockerA1, dockerB2, Tomcat01, Tomcat02\n"
    seen = {rename(vm, "", str(i))[0] for i in range(40)}
    assert any("[M0] MG02" in s for s in seen) and any("dockerB2 caller=Tomcat01" in s for s in seen)
    assert not any(re.search(r"tomcat|DOCKER|mg0", s) for s in seen)
    lone = "[M0] Tomcat01 x: 1\n### Entity list\nTomcat01\n"
    drawn = {rename(lone, "", str(i), ("Tomcat02", "Tomcat03"))[0][5:13] for i in range(40)}
    assert drawn == {"Tomcat01", "Tomcat02", "Tomcat03"}
    assert rename(prompt, "", "a") == rename(prompt, "", "a")
    print("[entity_rename] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
