"""Name-free ranking of the components of a window (Route 5).

Every candidate component gets a few numbers that mean the same in every system: how far its
metrics leave the normal range per resource family, how slow its own spans are against the
normal windows, failed spans, error logs, and its place on the call path. A conditional logit
over the candidates of a window is fitted on source windows and tickets, so it cannot learn
component names. ``Baseline`` holds the normal self time of every service and operation.

    python -m library.component_ranker --selftest
"""

from __future__ import annotations

import argparse
import math
import pathlib
import re
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.open_world_attrib import (  # noqa: E402
    ERROR_TEXT, candidate_entities, ranked_series, service_of,
)

FAMILIES = {
    "jvm": r"jvm|heap|gc",
    "cpu": r"cpu(?!wio)",
    "memory": r"mem|working_set|rss|cache",
    "disk": r"disk|filesystem|fs_|fsava|fsutil|\bio\b|wio|iops",
    "network": r"tcp|packet|rtt|receive|transmit|network|net_|edgelatency|retrans|bytes",
    "service": r"latency|duration|rrt|response|error|success|fail|timeout|request",
}
FAMILY_OF_TYPE = {"CPU": "cpu", "MEMORY": "memory", "DISK": "disk", "NETWORK": "network",
                  "JVM": "jvm", "CODE_ERROR": "service", "PORT_MISCONFIG": "service"}
NAMES = tuple(f"z_{f}" for f in FAMILIES) + (
    "z_any", "z_top", "z_match", "z_edge_callee", "z_edge_caller", "slow", "slow_top",
    "self_share", "failed", "failed_leaf", "errors", "depth", "is_host", "in_trace")


SPAN_HEAD = "Spans (failed or slow, deepest callee first"
SPAN_LINE = re.compile(r"^\[T\d+\] depth=\d+ (?P<pod>\S+) (?P<operation>.*?)(?: status=\S*)? "
                       r"dur=\S+ms self=\S+ms", re.M)


def families_of(metric: str) -> List[str]:
    text = metric.lower()
    return [f for f, pattern in FAMILIES.items() if re.search(pattern, text)]


def edge_of(entity: str) -> Tuple[str, str]:
    """``(caller, callee)`` when a metric belongs to a call edge, else two empty strings."""
    parts = str(entity).split(".")
    if len(parts) >= 4 and parts[1] in ("source", "destination"):
        return service_of(parts[2]), service_of(parts[3])
    if "_" in str(entity):
        caller, callee = str(entity).split("_", 1)
        return service_of(caller), service_of(callee)
    return "", ""


def own_times(record: Mapping[str, Any]) -> List[Tuple[Any, float]]:
    from knowledge.signals import parse_spans

    spans = parse_spans(record)
    child: Dict[str, float] = {}
    for s in spans:
        if s.parent_id != s.span_id:
            child[s.parent_id] = child.get(s.parent_id, 0.0) + s.duration_ms
    return [(s, max(s.duration_ms - child.get(s.span_id, 0.0), 0.0)) for s in spans]


class Baseline:
    """Median and spread of log self time per service and operation in normal windows."""

    def __init__(self, records: Sequence[Mapping[str, Any]]):
        values: Dict[Tuple[str, str], List[float]] = {}
        for record in records:
            for span, own in own_times(record):
                values.setdefault((service_of(span.pod), span.operation), []).append(
                    math.log1p(own))
        self.stats = {}
        for key, xs in values.items():
            if len(xs) >= 5:
                xs.sort()
                middle = xs[len(xs) // 2]
                self.stats[key] = middle, max(xs[int(0.95 * (len(xs) - 1))] - middle, 0.2)

    def annotate(self, text: str) -> str:
        """Add the normal self time (median to 95th percentile) to the span lines of a prompt."""
        def add(found: Any) -> str:
            stats = self.stats.get((service_of(found["pod"]), found["operation"]))
            if not stats:
                return found[0]
            low, high = (math.expm1(x) for x in (stats[0], stats[0] + stats[1]))
            return f"{found[0]} normal={low:.3g}-{high:.3g}ms"

        lines, count = SPAN_LINE.subn(add, text)
        if count:
            lines = lines.replace(SPAN_HEAD, SPAN_HEAD + "; normal = usual self time of the "
                                  "same call in normal windows", 1)
        return lines

    def excess(self, span: Any, own: float) -> float:
        found = self.stats.get((service_of(span.pod), span.operation))
        return (math.log1p(own) - found[0]) / found[1] if found else 0.0


def features(record: Mapping[str, Any], config: Any, dataset: str, baseline: Baseline,
             ) -> Dict[str, Dict[str, float]]:
    """``{component: features}``; ``z_match`` is filled in by :func:`matrix`."""
    from knowledge.signals import ERROR_SEVERITIES, HEALTHY_SPAN_STATUS, parse_logs

    names = {service_of(e) for e in candidate_entities(record, dataset) if "_" not in e}
    out = {n: dict.fromkeys(NAMES, 0.0) for n in sorted(names) if n}

    def raise_to(name: str, key: str, value: float) -> None:
        if name in out:
            out[name][key] = max(out[name][key], value)

    for size, _, item in ranked_series(record, config, dataset):
        value = math.log1p(size)
        caller, callee = edge_of(item.entity)
        if caller:
            raise_to(caller, "z_edge_caller", value)
            raise_to(callee, "z_edge_callee", value)
            continue
        name = service_of(item.entity)
        raise_to(name, "z_any", value)
        for family in families_of(item.name):
            raise_to(name, f"z_{family}", value)
    spans = own_times(record)
    by_id = {s.span_id: s for s, _ in spans}
    parents = {s.parent_id for s, _ in spans}
    total = sum(own for _, own in spans) or 1.0
    for span, own in spans:
        name = service_of(span.pod)
        if name not in out:
            continue
        level, current, visited = 0, span, set()
        while current.parent_id in by_id and current.span_id not in visited:
            visited.add(current.span_id)
            current = by_id[current.parent_id]
            level += 1
        raise_to(name, "slow", math.log1p(max(baseline.excess(span, own), 0.0)))
        raise_to(name, "depth", math.log1p(level))
        out[name]["in_trace"] = 1.0
        out[name]["self_share"] += own / total
        if str(span.status or "").strip().upper() not in HEALTHY_SPAN_STATUS:
            out[name]["failed"] = 1.0
            if span.span_id not in parents:
                out[name]["failed_leaf"] = 1.0
    for _, pod, severity, line in parse_logs(record):
        if severity in ERROR_SEVERITIES or ERROR_TEXT.search(line.split("message=", 1)[-1]):
            name = service_of(pod)
            if name in out:
                out[name]["errors"] += 1.0
    for name, row in out.items():
        row["errors"] = math.log1p(row["errors"])
        row["is_host"] = float(bool(re.match(r"(?:node-|aiops-k8s-)\d", name)))
    for key, top in (("z_any", "z_top"), ("slow", "slow_top")):
        best = max((r[key] for r in out.values()), default=0.0)
        for row in out.values():
            row[top] = float(best > 0 and row[key] == best)
    return out


def matrix(rows: Mapping[str, Mapping[str, float]], types: Mapping[str, float]):
    """Features of the candidates of one window; ``types`` are the odds of the fault types."""
    import numpy as np

    table = []
    for row in rows.values():
        match = sum(p * row[f"z_{FAMILY_OF_TYPE[t]}"] for t, p in types.items())
        plain = [match if n == "z_match" else row[n] for n in NAMES]
        # The same resource reading means more when the type points at that resource.
        table.append(plain + [types.get(t, 0.0) * row[x] for t in FAMILY_OF_TYPE
                              for x in (f"z_{FAMILY_OF_TYPE[t]}", "slow", "is_host",
                                        "z_edge_callee")])
    return np.array(table, float)


def log_softmax(x):
    import numpy as np

    top = x.max()
    return x - top - np.log(np.exp(x - top).sum())


def fit(windows: Sequence[Tuple[Any, Any, float]], ridge: float = 1.0):
    """Conditional logit weights; a window is ``(matrix, true-candidate mask, weight)``."""
    import numpy as np
    from scipy.optimize import minimize

    windows = [w for w in windows if w[1].any()]
    scale = np.vstack([w[0] for w in windows]).std(0)
    scale = np.where(scale > 1e-9, scale, 1.0)
    table = np.vstack([w[0] for w in windows]) / scale
    group = np.repeat(np.arange(len(windows)), [len(w[1]) for w in windows])
    truth = np.concatenate([w[1] for w in windows]).astype(bool)
    weight = np.array([w[2] for w in windows], float)
    weight = weight / weight.mean()
    size = len(windows)

    def loss(beta):
        score = table @ beta
        top = np.full(size, -np.inf)
        np.maximum.at(top, group, score)
        e = np.exp(score - top[group])
        everything = np.bincount(group, e, size)
        right = np.bincount(group, e * truth, size)
        value = weight @ (np.log(everything) - np.log(right + 1e-300))
        pull = weight[group] * (e / everything[group] - e * truth / (right[group] + 1e-300))
        return value + ridge * beta @ beta / 2, table.T @ pull + ridge * beta

    return minimize(loss, np.zeros(table.shape[1]), jac=True, method="L-BFGS-B").x / scale


def selftest() -> int:
    import numpy as np

    assert families_of("OSLinux-CPU_CPU.CPUWio") == ["cpu", "disk"]
    assert "memory" in families_of("container_memory_working_set_MB")
    assert edge_of("frontend-0.source.frontend.shippingservice") == ("frontend", "shippingservice")
    assert edge_of("frontend_cartservice") == ("frontend", "cartservice")
    assert edge_of("cartservice-1") == ("", "") and set(FAMILY_OF_TYPE.values()) <= set(FAMILIES)
    baseline = Baseline([])
    baseline.stats = {("cart", "/Get"): (math.log1p(4.0), 0.5), ("mg", ""): (math.log1p(1.0), 1.0)}
    shown = baseline.annotate(
        f"{SPAN_HEAD}; 3 of 3):\n[T1] depth=2 cart-0 /Get status=0 dur=9ms self=8ms caller=web-1\n"
        "[T2] depth=1 web-1 / status=0 dur=9ms self=1ms\n"
        "[T3] depth=1 MG  status=OK dur=2ms self=2ms")
    assert "self=8ms normal=4-7.24ms caller=web-1\n" in shown and "self=1ms\n" in shown
    assert shown.endswith("self=2ms normal=1-4.44ms") and "; normal = " in shown.split("\n")[0]
    rng = np.random.default_rng(0)
    windows = []
    for _ in range(300):
        x = rng.normal(size=(6, 3))
        p = np.exp(2 * x[:, 0] - x[:, 1])
        windows.append((x, np.arange(6) == rng.choice(6, p=p / p.sum()), 1.0))
    beta = fit(windows)
    assert abs(beta[0] - 2) < 0.5 and abs(beta[1] + 1) < 0.5 and abs(beta[2]) < 0.3
    assert abs(np.exp(log_softmax(np.array([1.0, 2.0]))).sum() - 1) < 1e-9
    rows = {"a": {**dict.fromkeys(NAMES, 0.0), "z_cpu": 2.0}}
    assert matrix(rows, {"CPU": 0.5})[0, NAMES.index("z_match")] == 1.0
    print("[component_ranker] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
