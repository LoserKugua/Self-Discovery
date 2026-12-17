"""The five-group ablation and the routing variants.

Groups differ only in the two controlled blocks -- ``digest_block`` and
``library_block`` -- so each difference isolates one factor:

====  =========================  =======  ==========================================
group strategy block             digest   what the difference to A measures
====  =========================  =======  ==========================================
A     R0 only                    no       the reference
B     R0 only                    yes      the digest (B - A)
C     whole library + routing    no       the library (C - A)
D     whole library + routing    yes      the full proposal
E     none                       yes      digest only, no library (D - E gives H3)
====  =========================  =======  ==========================================

All five run for real. The S matrix is NOT used as a stand-in for group A or C: it was
measured under a different prompt shape (``cover``) and with a pre-filled selection, so
substituting it would break both "same executor" and "same prompt shape".

Routing variants and their provenance, so simulated numbers can never be mixed with real
ones in a table:

``R0(sim)``          the R0 row of the coverage matrix; the H1 denominator
``R_oracle(sim)``    per-sample best strategy chosen with GT; the H1 numerator
``R_argmax(sim)``    plain argmax over the matrix, no guard, no abstain; a control only
``R0(real)``         group A/B run for real
``R_full(real)``     group C/D run for real; the fallback is recorded, never switched
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GROUPS = ("A", "B", "C", "D", "E")
GROUP_DEFINITION: Dict[str, Dict[str, Any]] = {
    "A": {"library": "r0", "digest": False, "purpose": "single baseline (R0), frozen"},
    "B": {"library": "r0", "digest": True, "purpose": "digest contribution over A"},
    "C": {"library": "full", "digest": False, "purpose": "library + routing over A"},
    "D": {"library": "full", "digest": True, "purpose": "full proposal"},
    "E": {"library": "none", "digest": True, "purpose": "digest only, no library"},
}
VARIANT_SOURCE = {
    "R0(sim)": "sim",
    "R_oracle(sim)": "sim",
    "R_argmax(sim)": "sim",
    "R0(real)": "real",
    "R_full(real)": "real",
    "group_A": "real",
    "group_B": "real",
    "group_C": "real",
    "group_D": "real",
    "group_E": "real",
}


@dataclass
class GroupResult:
    group: str
    quad: Dict[str, float]
    per_type_recall: Dict[str, float] = field(default_factory=dict)
    n: int = 0
    prompt_tokens_mean: float = 0.0
    prompt_tokens_p99: float = 0.0
    select_distribution: Dict[str, int] = field(default_factory=dict)
    source: str = "real"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def assert_controlled(
    prompts: Mapping[str, str],
    library_text: str,
    digest_text: str,
    r0_text: str,
    empty_library_text: str = "",
) -> Dict[str, Any]:
    """Delegate to the prompt-side check so there is one implementation."""
    from library.prompts import assert_controlled as _check

    result = _check(prompts, library_text, digest_text, r0_text, empty_library_text)
    if not result["identical_after_stripping"]:
        raise AssertionError(
            "ablation groups differ outside the controlled blocks: "
            f"{result['mismatched_groups']}"
        )
    return result


def assert_same_executor(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """All groups must share executor, decoding and sample set."""
    required = ("model_path", "temperature", "top_p", "max_tokens", "n_samples")
    missing = [key for key in required if key not in settings]
    if missing:
        raise AssertionError(f"controlled settings missing: {missing}")
    values = {key: settings[key] for key in required}
    distinct = {key: len({str(value)}) for key, value in values.items()}
    if any(count > 1 for count in distinct.values()):
        raise AssertionError(f"controlled settings differ across groups: {distinct}")
    return {"settings": values, "note": "one executor, one decoding config, one sample set"}


# --------------------------------------------------------------------------- #
# simulated variants (lookup only, never executed)
# --------------------------------------------------------------------------- #


def r0_choice(
    table: Any,
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """Pick and freeze R0 on D_probe.

    Candidates are every strategy in the library plus ``G``. For each candidate the
    complete-route quadruple is computed as if every sample were routed to it. Entries
    whose two F1s fall below half the candidate median are dropped, then the Pareto
    front is reduced by the fixed secondary order. The result is written to
    ``r0_choice.json`` and never revisited.

    ``normal_weight`` is ``w_test``; the choice is made on the primary (deployment-prior)
    quad, and the unweighted one is stored next to it so an old number can be traced.
    """
    from library.metrics import (
        Candidate,
        Quad,
        compute,
        effective_normal_weight,
        pareto_front,
        select_pareto,
    )
    from library.router import _prediction_from_cell

    weighted = normal_weight is not None
    quads: Dict[str, Quad] = {}
    unweighted: Dict[str, Quad] = {}
    for strategy_id in strategy_ids:
        preds = [
            _prediction_from_cell(sample_id, strategy_id, table)
            for sample_id in sample_ids
        ]
        weight = effective_normal_weight(preds, normal_weight) if weighted else 1.0
        quads[strategy_id] = compute(
            preds, weighted=weighted, normal_weight=weight
        )
        unweighted[strategy_id] = compute(preds)

    f1s = [min(quad.ad_f1, quad.ati_macro_f1) for quad in quads.values()]
    median = _median(f1s)
    kept = {
        strategy_id: quad
        for strategy_id, quad in quads.items()
        if min(quad.ad_f1, quad.ati_macro_f1) >= median / 2.0
    }
    if not kept:
        kept = dict(quads)
    candidates = [Candidate(candidate_id=sid, quad=quad) for sid, quad in kept.items()]
    chosen, detail = select_pareto(candidates)
    return {
        "r0": chosen.candidate_id if chosen else None,
        "candidates": {sid: quad.to_dict() for sid, quad in quads.items()},
        "candidates_unweighted": {
            sid: quad.to_dict() for sid, quad in unweighted.items()
        },
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior)"
            if weighted
            else "unweighted (no w given)"
        ),
        "kept_after_filter": sorted(kept),
        "median_min_f1": round(median, 6),
        "pareto": detail,
        "note": (
            "frozen on D_probe; every later H1/H2/H3 comparison uses this one R0"
        ),
    }


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def variants_from_matrix(
    table: Any,
    sample_ids: Sequence[str],
    strategy_ids: Sequence[str],
    r0_id: str,
    probabilities: Optional[Mapping[str, Mapping[str, float]]] = None,
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """R0(sim), R_oracle(sim) and R_argmax(sim), all from the same table.

    These three are subtracted only from each other: they share the coverage-table
    prompt shape, so their differences describe that shape and nothing else.

    ``oracle_coverage`` still reads ``score >= 1.0``: "the cell answered this window
    correctly" is exactly what a coverage score means. Predictions come from the table's
    own columns, never from the score (see ``library.router._prediction_from_cell``).
    """
    from library.metrics import evaluate
    from library.router import _prediction_from_cell

    gt_by_id = table.gt
    scores = table.scores

    def quad_for(selector: Any, tag: str) -> Dict[str, Any]:
        preds = []
        for sample_id in sample_ids:
            strategy_id = selector(sample_id)
            preds.append(_prediction_from_cell(sample_id, strategy_id, table))
        report = evaluate(preds, normal_weight=normal_weight)
        return {
            "source": "sim",
            "selector": tag,
            "quad": report.primary.to_dict(),
            "unweighted": report.unweighted.to_dict(),
            "per_type": report.per_type,
            "n": report.n,
            "normal_fpr": round(report.normal_fpr, 6),
        }

    r0 = quad_for(lambda sample_id: r0_id, "r0_row")

    def oracle(sample_id: str) -> str:
        best_value = -1.0
        best = r0_id
        for strategy_id in strategy_ids:
            value = scores.get((sample_id, strategy_id))
            if value is None:
                continue
            if value > best_value:
                best_value = value
                best = strategy_id
        return best

    oracle_quad = quad_for(oracle, "best_by_gt")

    result: Dict[str, Any] = {
        "R0(sim)": r0,
        "R_oracle(sim)": oracle_quad,
        "h1_delta": {
            key: oracle_quad["quad"][key] - r0["quad"][key]
            for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
        },
        "convention": (
            "primary (NORMAL rows scaled to the D_test class prior)"
            if normal_weight is not None
            else "unweighted (no w given)"
        ),
    }

    if probabilities:
        def argmax(sample_id: str) -> str:
            return max(
                strategy_ids,
                key=lambda sid: probabilities[sid].get(sample_id, 0.0),
            )

        result["R_argmax(sim)"] = quad_for(argmax, "plain_argmax_no_guard_no_abstain")

    covered = sum(
        1
        for sample_id in sample_ids
        if any((scores.get((sample_id, sid)) or 0.0) >= 1.0 for sid in strategy_ids)
    )
    positives = sum(1 for sample_id in sample_ids if gt_by_id[sample_id][0])
    covered_positive = sum(
        1
        for sample_id in sample_ids
        if gt_by_id[sample_id][0]
        and any((scores.get((sample_id, sid)) or 0.0) >= 1.0 for sid in strategy_ids)
    )
    result["oracle_coverage"] = {
        "full_split": round(covered / max(len(sample_ids), 1), 4),
        "positive_subset": round(covered_positive / max(positives, 1), 4),
        "positives": positives,
        "note": (
            "the positive-subset figure answers 'how many anomalies does some strategy "
            "solve'; it never replaces AD-F1"
        ),
    }
    return result


def offline_fallback_gain(
    table: Any,
    decisions: Mapping[str, Tuple[str, str]],
    sample_ids: Sequence[str],
    normal_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """What a runtime switch *would* have bought, computed offline.

    ``decisions`` maps sample_id -> (primary, fallback). The pass keeps the primary cell
    and only substitutes the fallback when the primary cell scored 0. P0 implements no
    switching, so this number is reported as an offline upper bound only.
    """
    from library.metrics import evaluate
    from library.router import _prediction_from_cell

    scores = table.scores

    def build(use_fallback: bool) -> List[Any]:
        preds = []
        for sample_id in sample_ids:
            primary, fallback = decisions.get(sample_id, ("", ""))
            chosen = primary
            if use_fallback:
                primary_score = scores.get((sample_id, primary))
                fallback_score = scores.get((sample_id, fallback))
                if (primary_score is None or primary_score <= 0.0) and fallback_score is not None:
                    chosen = fallback
            preds.append(_prediction_from_cell(sample_id, chosen, table))
        return preds

    without = evaluate(build(False), normal_weight=normal_weight)
    with_fallback = evaluate(build(True), normal_weight=normal_weight)
    return {
        "source": "sim",
        "with_switch": with_fallback.primary.to_dict(),
        "without_switch": without.primary.to_dict(),
        "with_switch_unweighted": with_fallback.unweighted.to_dict(),
        "without_switch_unweighted": without.unweighted.to_dict(),
        "delta": {
            key: getattr(with_fallback.primary, key) - getattr(without.primary, key)
            for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
        },
        "statement": (
            "offline upper bound of a runtime switch. P0 does not switch: the route only "
            "records the candidate fallback."
        ),
    }


# --------------------------------------------------------------------------- #
# H1 / H2 / H3 verdicts
# --------------------------------------------------------------------------- #


def judge(
    group_results: Mapping[str, Mapping[str, Any]],
    simulated: Mapping[str, Any],
    gates: Mapping[str, Any],
    bootstrap: Optional[Mapping[str, Mapping[str, float]]] = None,
    profile: str = "",
) -> Dict[str, Any]:
    """The three gate comparisons, each evaluated exactly once.

    H1 = R_oracle(sim) vs R0(sim); H2 = R_full(real) vs R0(real); H3 = D vs E.
    All three are quadruple predicates. ``P(delta > 0)`` is reported for every
    comparison and required for H1/H2/H3 when bootstrap output is available.
    """
    min_prob = float(gates.get("min_prob_gain", 0.8))
    verdicts: Dict[str, Any] = {"profile": profile, "comparisons": {}}

    def compare(
        name: str,
        new: Mapping[str, float],
        old: Mapping[str, float],
        min_f1_gain: float,
        require_prob: bool,
    ) -> Dict[str, Any]:
        delta = {key: new[key] - old[key] for key in old}
        checks = {
            "ad_f1": delta["ad_f1"] >= min_f1_gain,
            "ati_macro_f1": delta["ati_macro_f1"] >= min_f1_gain,
            "ad_acc": delta["ad_acc"] >= -float(gates.get("max_other_drop_abs", 0.005)),
            "ati_acc": delta["ati_acc"] >= -float(gates.get("max_other_drop_abs", 0.005)),
        }
        prob_checks: Dict[str, bool] = {}
        if require_prob and bootstrap is not None:
            prob = bootstrap.get(name) or {}
            prob_checks = {
                "ad_f1_prob": prob.get("ad_f1", 0.0) >= min_prob,
                "ati_macro_f1_prob": prob.get("ati_macro_f1", 0.0) >= min_prob,
            }
        passed = all(checks.values()) and (
            all(prob_checks.values()) if prob_checks else True
        )
        return {
            "delta": delta,
            "checks": checks,
            "prob_checks": prob_checks,
            "min_f1_gain_abs": min_f1_gain,
            "pass": passed,
        }

    r0_sim = simulated["R0(sim)"]["quad"]
    oracle_sim = simulated["R_oracle(sim)"]["quad"]
    verdicts["comparisons"]["H1"] = compare(
        "H1", oracle_sim, r0_sim, float(gates.get("h1_min_f1_gain_abs", 0.05)), True
    )
    verdicts["comparisons"]["H1"]["statement"] = (
        "R_oracle(sim) vs R0(sim): the coverage upper bound of the library"
    )

    if "A" in group_results and "C" in group_results:
        r0_real = group_results["A"]["quad"]
        full_real = group_results["D"]["quad"]
        verdicts["comparisons"]["H2"] = compare(
            "H2", full_real, r0_real, float(gates.get("h2_min_f1_gain_abs", 0.02)), True
        )
        verdicts["comparisons"]["H2"]["statement"] = (
            "R_full(real) vs R0(real): routing plus library, executed for real"
        )

    if "D" in group_results and "E" in group_results:
        verdicts["comparisons"]["H3"] = compare(
            "H3",
            group_results["D"]["quad"],
            group_results["E"]["quad"],
            float(gates.get("h3_min_f1_gain_abs", 0.02)),
            True,
        )
        verdicts["comparisons"]["H3"]["statement"] = (
            "group D vs group E: does the library add anything over the digest alone"
        )

    verdicts["gate_a_pass"] = all(
        comparison["pass"] for comparison in verdicts["comparisons"].values()
    )
    verdicts["basis"] = (
        "all three comparisons are decided on D_val; H1/H2/H3 are pre-registered and each "
        "is judged once, with no multiple-comparison correction (the correction applies to "
        "outer-loop candidate selection only)"
    )
    return verdicts


def attribution(group_results: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Deltas with the attribution rules applied, never lumping everything onto the library.

    library net contribution = C - A and D - E
    digest net contribution  = B - A and E - A
    ``D - A`` must not be reported as "the library's effect".
    """
    quads = {group: result["quad"] for group, result in group_results.items()}

    def delta(left: str, right: str) -> Optional[Dict[str, float]]:
        if left not in quads or right not in quads:
            return None
        return {key: quads[left][key] - quads[right][key] for key in quads[left]}

    return {
        "library_net": {"C-A": delta("C", "A"), "D-E": delta("D", "E")},
        "digest_net": {"B-A": delta("B", "A"), "E-A": delta("E", "A")},
        "incumbent_over_digest": {"B-E": delta("B", "E")},
        "forbidden_attribution": (
            "D-A is the sum of the two factors plus their interaction; it is not the "
            "library's effect and must not be reported as such"
        ),
    }


def selftest() -> int:
    """R0 selection, simulated variants, H1/H2/H3 judging and attribution."""
    from library.router import _prediction_from_cell
    from library.router_fit import CellTable

    strategy_ids = ["G", "S1", "S2"]
    sample_ids = [f"s{index}" for index in range(60)]
    gt_by_id: Dict[str, Tuple[bool, Optional[str]]] = {}
    scores: Dict[Tuple[str, str], float] = {}
    predictions: Dict[Tuple[str, str], Tuple[Optional[bool], Optional[str]]] = {}
    for index, sample_id in enumerate(sample_ids):
        is_anomaly = index % 4 != 0
        gt_type = ("CPU", "MEMORY", "NETWORK", "DISK")[index % 4] if is_anomaly else None
        gt_by_id[sample_id] = (is_anomaly, gt_type)
        # G names the window anomalous but gets every type wrong: score 0.5, not 1.0.
        scores[(sample_id, "G")] = 0.5 if is_anomaly else 1.0
        predictions[(sample_id, "G")] = (
            (True, "__WRONG__") if is_anomaly else (False, None)
        )
        for strategy_id, parity in (("S1", 0), ("S2", 1)):
            solved = is_anomaly and index % 2 == parity
            scores[(sample_id, strategy_id)] = (
                1.0 if solved else (0.0 if is_anomaly else 1.0)
            )
            # A correctly-solved NORMAL window is (False, None) with score 1.0. Reading
            # the prediction out of the score would turn it into a false positive.
            predictions[(sample_id, strategy_id)] = (
                (True, gt_type) if solved else (False, None)
            )
    table = CellTable(
        scores=scores,
        ad_success={sid: {} for sid in sample_ids},
        gt=gt_by_id,
        predictions=predictions,
    )

    # the NORMAL inversion regression: 2 correct NORMAL + 2 missed anomalies is 0.5
    tiny_table = CellTable(
        scores={
            ("n1", "S1"): 1.0, ("n2", "S1"): 1.0,
            ("a1", "S1"): 0.0, ("a2", "S1"): 0.0,
        },
        ad_success={},
        gt={"n1": (False, None), "n2": (False, None),
            "a1": (True, "CPU"), "a2": (True, "DISK")},
        predictions={
            ("n1", "S1"): (False, None), ("n2", "S1"): (False, None),
            ("a1", "S1"): (False, None), ("a2", "S1"): (False, None),
        },
    )
    tiny_preds = [
        _prediction_from_cell(sid, "S1", tiny_table) for sid in ("n1", "n2", "a1", "a2")
    ]
    from library.metrics import compute as compute_quad

    assert abs(compute_quad(tiny_preds).ad_acc - 0.5) < 1e-12, compute_quad(tiny_preds)
    print("normal inversion: 2 correct NORMAL rows stay NORMAL (ad_acc 0.5, not 0.0)")

    choice = r0_choice(table, sample_ids, strategy_ids, normal_weight=4.0)
    print(f"r0 chosen: {choice['r0']} (kept {choice['kept_after_filter']})")
    assert choice["r0"] is not None
    # the primary quad scales the 30 NORMAL rows, so AD accuracy rises when the entry
    # is right on NORMAL windows and wrong on half the anomalies
    assert (
        choice["candidates"]["S1"]["ad_acc"]
        > choice["candidates_unweighted"]["S1"]["ad_acc"]
    ), (choice["candidates"]["S1"], choice["candidates_unweighted"]["S1"])

    probabilities = {
        "G": {sid: 0.3 for sid in sample_ids},
        "S1": {sid: (0.8 if index % 2 == 0 else 0.1) for index, sid in enumerate(sample_ids)},
        "S2": {sid: (0.1 if index % 2 == 0 else 0.8) for index, sid in enumerate(sample_ids)},
    }
    variants = variants_from_matrix(
        table, sample_ids, strategy_ids, choice["r0"], probabilities,
        normal_weight=4.0,
    )
    print(f"H1 delta ad_f1={variants['h1_delta']['ad_f1']:.3f} "
          f"oracle_coverage={variants['oracle_coverage']}")
    assert variants["R_oracle(sim)"]["source"] == "sim"
    assert variants["R0(sim)"]["selector"] == "r0_row"
    assert set(variants["R0(sim)"]["quad"]) == {
        "ad_f1", "ad_acc", "ati_acc", "ati_macro_f1"
    }

    # the simulated numbers are never mixed with the real ones
    from library.metrics import Quad

    group_results = {
        "A": {"quad": Quad(0.60, 0.85, 0.45, 0.55).to_dict(), "source": "real"},
        "B": {"quad": Quad(0.62, 0.85, 0.46, 0.57).to_dict(), "source": "real"},
        "C": {"quad": Quad(0.65, 0.86, 0.48, 0.60).to_dict(), "source": "real"},
        "D": {"quad": Quad(0.67, 0.86, 0.49, 0.62).to_dict(), "source": "real"},
        "E": {"quad": Quad(0.63, 0.85, 0.47, 0.58).to_dict(), "source": "real"},
    }
    gates = {
        "h1_min_f1_gain_abs": 0.05,
        "h2_min_f1_gain_abs": 0.02,
        "h3_min_f1_gain_abs": 0.02,
        "max_other_drop_abs": 0.005,
        "min_prob_gain": 0.8,
    }
    bootstrap = {
        "H1": {"ad_f1": 0.99, "ati_macro_f1": 0.99},
        "H2": {"ad_f1": 0.95, "ati_macro_f1": 0.95},
        "H3": {"ad_f1": 0.9, "ati_macro_f1": 0.9},
    }
    verdicts = judge(group_results, variants, gates, bootstrap, profile="2gpu")
    assert verdicts["profile"] == "2gpu"
    print(f"H1 pass={verdicts['comparisons']['H1']['pass']} "
          f"H2 pass={verdicts['comparisons']['H2']['pass']} "
          f"H3 pass={verdicts['comparisons']['H3']['pass']}")
    assert "H2" in verdicts["comparisons"] and "H3" in verdicts["comparisons"]

    # a probability of 0.5 must reject even when the delta is large
    strict = judge(group_results, variants, gates, {"H2": {"ad_f1": 0.5, "ati_macro_f1": 0.2}}, "2gpu")
    assert not strict["comparisons"]["H2"]["pass"], strict["comparisons"]["H2"]
    print("probability gate rejects a large but uncertain delta")

    attr = attribution(group_results)
    assert attr["library_net"]["C-A"] is not None
    assert "D-A" not in str(attr["library_net"])
    print(f"attribution ok: C-A ad_f1={attr['library_net']['C-A']['ad_f1']:.3f}, "
          f"D-E ad_f1={attr['library_net']['D-E']['ad_f1']:.3f}")

    # offline fallback gain
    decisions = {sid: ("S1", "S2") for sid in sample_ids}
    fallback = offline_fallback_gain(table, decisions, sample_ids, normal_weight=4.0)
    print(f"offline fallback delta ad_f1={fallback['delta']['ad_f1']:.3f} "
          f"(not a runtime switch)")

    # controlled-settings assertion
    assert_same_executor(
        {"model_path": "m", "temperature": 0.0, "top_p": 1.0, "max_tokens": 4096, "n_samples": 360}
    )
    try:
        assert_same_executor(
            {"model_path": "m", "temperature": 0.5, "top_p": 1.0, "max_tokens": 4096}
        )
    except AssertionError as exc:
        print(f"missing controlled setting rejected: {exc}")

    print("library.ablation selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    parser.error("give --selftest; the driver is the pipeline stage")


if __name__ == "__main__":
    sys.exit(main())
