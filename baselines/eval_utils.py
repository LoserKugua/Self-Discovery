"""Reusable evaluation primitives for Route 6 comparisons and Stage 0 analyses.

    python -m baselines.eval_utils --selftest
"""

from __future__ import annotations

import argparse
import pathlib
import sys
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from library.diagnosis_fusion import Pair, mix, shares  # noqa: E402
from library.open_world_attrib import entity_match, service_of  # noqa: E402
from library.xfer_rl_reward import is_true_entity  # noqa: E402

METRIC_KEYS = ("entity1", "entity3", "type", "joint", "strict1")
DEFAULT_INJECTION_GAP_SEC = 1200.0


def _parse_window_time(sample_id: str) -> float:
    """Epoch seconds from ``YYYY-MM-DD HH:MM:SS(.fff)|hash`` sample IDs."""
    stamp = str(sample_id).split("|", 1)[0].strip()
    return datetime.fromisoformat(stamp).timestamp()


def cluster_injections(rows: Sequence[Mapping[str, Any]],
                       gap_sec: float = DEFAULT_INJECTION_GAP_SEC) -> Dict[str, str]:
    """Map ``sample_id -> injection_id`` using equal type+component and ``<= gap_sec`` chains."""
    chains: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    seen: set = set()
    for row in rows:
        sid = str(row["id"])
        if sid in seen:
            continue
        seen.add(sid)
        true_type = str(row["true_type"])
        gold = row.get("gold") or []
        comp_key = ",".join(sorted({service_of(g) for g in gold if g}))
        key = f"{true_type}|{comp_key}"
        chains[key].append((_parse_window_time(sid), sid))
    out: Dict[str, str] = {}
    for key, items in chains.items():
        idx, last = 0, None
        for ts, sid in sorted(items):
            if last is not None and ts - last > gap_sec:
                idx += 1
            last = ts
            out[sid] = f"{key}|{idx}"
    return out


def grade_prediction(entities: Sequence[str], pred_type: str, true_type: str,
                     gold: Sequence[str]) -> List[float]:
    """Return ``[entity1, entity3, type_ok, joint, strict1]`` as floats in ``{0.0, 1.0}``."""
    meta = {"gold": list(gold), "type": str(true_type)}
    top = list(entities[:3])
    hits = [bool(is_true_entity(name, meta)) for name in top]
    e1 = bool(hits and hits[0])
    e3 = any(hits)
    t_ok = str(pred_type).upper().strip() == str(true_type).upper().strip()
    strict1 = bool(e1 and entity_match(top[0], ", ".join(meta["gold"])))
    return [float(e1), float(e3), float(t_ok), float(e1 and t_ok), float(strict1)]


def aggregate_by_injection(window_preds: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate window-level predictions into incident-level predictions per ``injection``.

    Components are ranked by reciprocal-rank sum ``1 / (rank + 1)`` over each window's
    ``entities[:3]`` (ties broken by Top-1 count then alphabetical name). Fault type is
    selected by majority vote (ties broken alphabetically).
    """
    import numpy as np

    grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in window_preds:
        grouped[str(row["injection"])].append(row)
    incidents: List[Dict[str, Any]] = []
    scores_by_type: Dict[str, List[List[float]]] = defaultdict(list)
    all_scores: List[List[float]] = []
    for inj_id in sorted(grouped):
        items = grouped[inj_id]
        true_type = str(items[0]["true_type"])
        gold = list(items[0]["gold"])
        rr_weight: Dict[str, float] = defaultdict(float)
        top1_count: Counter = Counter()
        type_votes: Counter = Counter()
        for item in items:
            ents = list(item.get("entities") or [])
            seen_in_win: set = set()
            for rank, ent in enumerate(ents[:3]):
                stem = service_of(ent)
                if not stem or stem in seen_in_win:
                    continue
                seen_in_win.add(stem)
                rr_weight[stem] += 1.0 / (rank + 1)
                if rank == 0:
                    top1_count[stem] += 1
            pred_t = str(item.get("type") or "").upper().strip()
            if pred_t:
                type_votes[pred_t] += 1
        ranked = sorted(rr_weight, key=lambda n: (-rr_weight[n], -top1_count[n], n))
        best_type = sorted(type_votes, key=lambda t: (-type_votes[t], t))[0] if type_votes else ""
        sc = grade_prediction(ranked, best_type, true_type, gold)
        incidents.append({
            "injection": inj_id,
            "true_type": true_type,
            "gold": gold,
            "n_windows": len(items),
            "type": best_type,
            "entities": ranked[:3],
            "scores": sc,
        })
        scores_by_type[true_type].append(sc)
        all_scores.append(sc)
    micro_arr = 100.0 * np.mean(all_scores, axis=0) if all_scores else np.zeros(len(METRIC_KEYS))
    macro_arr = (
        100.0 * np.mean([np.mean(scores_by_type[t], axis=0) for t in sorted(scores_by_type)], axis=0)
        if scores_by_type else np.zeros(len(METRIC_KEYS))
    )
    return {
        "n_injections": len(incidents),
        "n_windows": len(window_preds),
        "macro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in macro_arr])),
        "micro": dict(zip(METRIC_KEYS, [round(float(x), 1) for x in micro_arr])),
        "incidents": incidents,
    }


def bootstrap_averager(rows: Sequence[Mapping[str, Any]], seed: int = 0,
                       boot: int = 1000) -> Callable[[Any], Any]:
    """Return a function mapping ``(n_windows, M)`` arrays to ``(boot + 1, M)`` type-macro draws."""
    import numpy as np

    rng = np.random.default_rng(seed)
    kinds = np.array([str(r["true_type"]) for r in rows])
    names = np.array([str(r["injection"]) for r in rows])
    weights = np.ones((boot + 1, len(rows)), dtype=float)
    for t in np.unique(kinds):
        mask = kinds == t
        groups, inverse = np.unique(names[mask], return_inverse=True)
        counts = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=boot)
        weights[1:, mask] = counts[:, inverse]
    masks = [kinds == t for t in np.unique(kinds)]

    def mean(values: Any) -> Any:
        arr = np.asarray(values, dtype=float)
        parts = [weights[:, m] @ arr[m] / weights[:, m].sum(1, keepdims=True) for m in masks]
        return 100.0 * np.mean(parts, axis=0)

    return mean


def pooled_draws(parts: Mapping[Any, Any], keys: Iterable[Any]) -> Any:
    """Mean over ticket draws and budgets within a source-target pair, then over pairs."""
    import numpy as np

    by_pair: Dict[Any, List[Any]] = defaultdict(list)
    for key in keys:
        by_pair[key[:2]].append(parts[key])
    return np.mean([np.mean(v, axis=0) for v in by_pair.values()], axis=0)


def summarize_interval(draws: Any, keys: Sequence[str] = METRIC_KEYS) -> Dict[str, List[float]]:
    """Convert ``(boot + 1, M)`` draws into ``{metric: [point, ci_low, ci_high]}``."""
    import numpy as np

    low, high = np.percentile(draws[1:], (2.5, 97.5), axis=0)
    return {
        k: [round(float(draws[0, i]), 1), round(float(low[i]), 1), round(float(high[i]), 1)]
        for i, k in enumerate(keys)
    }


def subsample_r5_votes(greedy_pair: Optional[Pair], draw_pairs: Sequence[Optional[Pair]],
                       view_pairs: Sequence[Optional[Pair]], n_draws: int,
                       n_views: int) -> Dict[Pair, float]:
    """Mix Route 5 greedy, sampled, and renamed-view votes under a fixed call budget.

    Total LLM calls per window is ``1 + n_draws + n_views``.
    """
    if n_draws == 0 and n_views == 0:
        return {greedy_pair: 1.0} if greedy_pair else {}
    vote_part = shares([greedy_pair] * 2 + list(draw_pairs[:n_draws]))
    if n_views == 0:
        return vote_part
    view_part = shares(list(view_pairs[:n_views]))
    return mix([(1.0, vote_part), (1.0, view_part)])


def selftest() -> int:
    import numpy as np

    # 1. cluster_injections splits chains across > 20 min gaps and merges close ones
    sample_rows = [
        {"id": "2025-06-06 08:00:00.000|a", "true_type": "CPU", "gold": ["cartservice-1"]},
        {"id": "2025-06-06 08:05:00.000|b", "true_type": "CPU", "gold": ["cartservice-2"]},
        {"id": "2025-06-06 08:40:00.000|c", "true_type": "CPU", "gold": ["cartservice-1"]},
        {"id": "2025-06-06 08:01:00.000|d", "true_type": "DISK", "gold": ["node-1"]},
    ]
    injs = cluster_injections(sample_rows)
    assert injs["2025-06-06 08:00:00.000|a"] == injs["2025-06-06 08:05:00.000|b"]
    assert injs["2025-06-06 08:40:00.000|c"] != injs["2025-06-06 08:00:00.000|a"]
    assert injs["2025-06-06 08:01:00.000|d"].startswith("DISK|node-1|")

    # 2. grade_prediction checks dual-endpoint either-end vs strict1
    s_dual = grade_prediction(["checkoutservice", "frontend"], "NETWORK", "NETWORK",
                              ["checkoutservice", "shippingservice"])
    assert s_dual == [1.0, 1.0, 1.0, 1.0, 0.0], s_dual
    s_single = grade_prediction(["cartservice", "frontend"], "CPU", "CPU", ["cartservice-0"])
    assert s_single == [1.0, 1.0, 1.0, 1.0, 1.0], s_single
    s_miss = grade_prediction(["frontend", "cartservice"], "DISK", "CPU", ["cartservice-0"])
    assert s_miss == [0.0, 1.0, 0.0, 0.0, 0.0], s_miss

    # 3. aggregate_by_injection corrects one noisy window via RR + majority vote
    win_preds = [
        {"id": "w1", "injection": "CPU|cart|0", "true_type": "CPU", "gold": ["cart"],
         "entities": ["cart", "frontend", "ad"], "type": "CPU"},
        {"id": "w2", "injection": "CPU|cart|0", "true_type": "CPU", "gold": ["cart"],
         "entities": ["cart", "ad", "frontend"], "type": "CPU"},
        {"id": "w3", "injection": "CPU|cart|0", "true_type": "CPU", "gold": ["cart"],
         "entities": ["frontend", "cart", "email"], "type": "DISK"},
        {"id": "w4", "injection": "DISK|node-1|0", "true_type": "DISK", "gold": ["node-1"],
         "entities": ["node-2", "node-1"], "type": "DISK"},
    ]
    agg = aggregate_by_injection(win_preds)
    assert agg["n_injections"] == 2 and agg["n_windows"] == 4
    assert agg["micro"]["entity1"] == 50.0 and agg["micro"]["entity3"] == 100.0
    assert agg["micro"]["type"] == 100.0 and agg["micro"]["joint"] == 50.0
    assert agg["macro"] == agg["micro"]

    # 4. bootstrap_averager + pooled_draws + summarize_interval
    rows_b = [{"true_type": "CPU", "injection": "i1"}, {"true_type": "CPU", "injection": "i2"},
              {"true_type": "DISK", "injection": "i3"}]
    avg = bootstrap_averager(rows_b, seed=0, boot=200)
    vals = np.array([[1.0, 1.0, 1.0, 1.0, 1.0],
                     [0.0, 1.0, 1.0, 0.0, 0.0],
                     [1.0, 1.0, 0.0, 0.0, 0.0]])
    draws = avg(vals)
    assert draws.shape == (201, 5)
    assert abs(draws[0, 0] - 75.0) < 1e-6
    iv = summarize_interval(pooled_draws({("25", "21", 5, 0): draws}, [("25", "21", 5, 0)]))
    assert iv["entity1"][0] == 75.0 and iv["entity1"][1] <= 75.0 <= iv["entity1"][2]

    # 5. subsample_r5_votes for N in {1, 3, 5, 9, 19}
    gp: Pair = ("a", "CPU")
    dp = [("a", "CPU"), ("b", "DISK")] * 5
    vp = [("a", "CPU"), ("c", "CPU")] * 4
    assert subsample_r5_votes(gp, dp, vp, 0, 0) == {gp: 1.0}
    for nd, nv in ((1, 1), (2, 2), (4, 4), (10, 8)):
        mixed = subsample_r5_votes(gp, dp, vp, nd, nv)
        assert abs(sum(mixed.values()) - 1.0) < 1e-9
    print("[baselines.eval_utils] selftest ok")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    sys.exit(selftest())
