"""Name-free fault type classifier fitted on the tickets (Route 5).

It reads the component features of ``library/component_ranker.py`` and keeps, per feature, the
largest and second largest value over all components and the largest over hosts and over
services. A multinomial logit with a ridge penalty maps them to the fault types. It sees how
slow calls are against the normal windows, which the prompt of the language model does not show.

    python -m library.type_head --selftest
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.component_ranker import NAMES  # noqa: E402

# Ranks and flags of a component say nothing once the maximum over the components is taken.
USED = tuple(n for n in NAMES if n not in ("z_match", "z_top", "slow_top", "is_host", "in_trace"))


def vector(rows: Mapping[str, Mapping[str, float]]):
    import numpy as np

    table = np.array([[row[n] for n in USED] for row in rows.values()], float)
    host = np.array([row["is_host"] for row in rows.values()]) > 0
    zero = np.zeros(len(USED))
    order = np.sort(table, axis=0)[::-1]
    return np.concatenate([
        order[0], order[1] if len(order) > 1 else zero,
        table[host].max(0) if host.any() else zero,
        table[~host].max(0) if (~host).any() else zero])


def ticket_weights(kinds: Sequence[str], injections: Sequence[str]) -> List[float]:
    """Types count equally, then injections within a type, then windows of an injection."""
    size = Counter(zip(kinds, injections))
    per_type = Counter(kind for kind, _ in size)
    return [1 / (size[pair] * per_type[pair[0]]) for pair in zip(kinds, injections)]


def fit(table: Any, kinds: Sequence[str], weights: Sequence[float], ridge: float,
        ) -> Callable[[Any], List[Dict[str, float]]]:
    """Return a function from a feature table to one ``{type: probability}`` per row."""
    import numpy as np
    from scipy.optimize import minimize

    classes = sorted(set(kinds))
    truth = np.array([[k == c for c in classes] for k in kinds], float)
    middle, scale = table.mean(0), table.std(0)
    scale = np.where(scale > 1e-9, scale, 1.0)

    def design(x):
        return np.c_[(x - middle) / scale, np.ones(len(x))]

    def softmax(score):
        e = np.exp(score - score.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    x = design(table)
    w = np.array(weights, float)
    w = (w / w.mean())[:, None]

    def loss(flat):
        beta = flat.reshape(x.shape[1], -1)
        p = softmax(x @ beta)
        free = beta.copy()
        free[-1] = 0            # the intercept is not penalised
        value = -(w * truth * np.log(p + 1e-300)).sum() + ridge * (free ** 2).sum() / 2
        return value, (x.T @ (w * (p - truth)) + ridge * free).ravel()

    beta = minimize(loss, np.zeros(x.shape[1] * len(classes)), jac=True,
                    method="L-BFGS-B").x.reshape(x.shape[1], -1)
    return lambda rows: [dict(zip(classes, map(float, p))) for p in softmax(design(rows) @ beta)]


def selftest() -> int:
    import numpy as np

    blank = dict.fromkeys(NAMES, 0.0)
    rows = {"a": {**blank, "z_cpu": 2.0}, "b": {**blank, "z_cpu": 1.0, "is_host": 1.0}}
    v, n, at = vector(rows), len(USED), USED.index("z_cpu")
    assert [v[at], v[n + at], v[2 * n + at], v[3 * n + at]] == [2.0, 1.0, 1.0, 2.0]
    assert vector({"a": blank}).shape == v.shape
    assert ticket_weights(["A", "A", "A", "B"], ["x", "x", "y", "z"]) == [0.25, 0.25, 0.5, 1.0]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 4))
    kinds = ["A" if a > 0 else "B" for a in x[:, 0]]
    odds = fit(x, kinds, [1.0] * 200, 1.0)(x)
    assert np.mean([max(p, key=p.get) == k for p, k in zip(odds, kinds)]) > 0.95
    assert abs(sum(odds[0].values()) - 1) < 1e-9
    print("[type_head] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
