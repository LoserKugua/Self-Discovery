"""Verifiable reward functions (ORM plugins) for P3 RLVR / ms-swift GRPO.

Implements Implement.md §8:

    R(y | x) = r_ans + 0.1 * r_fmt + 0.2 * r_faith * I[r_ans > 0]

Can be imported directly by ms-swift via ``--external_plugins library/rlvr_reward.py``
with ``--reward_funcs rlvr_ans rlvr_fmt rlvr_faith --reward_weights 1.0 0.1 0.2`` or
tested standalone in any environment without ms-swift installed:

    python -m library.rlvr_reward --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CLASS_TAG_RE = re.compile(r"(?is)<class>\s*([AB])\b[^<]*</class>")
TYPE_TAG_RE = re.compile(r"(?is)<type>\s*([^<>\n]+?)\s*</type>")
EVIDENCE_ID_RE = re.compile(r"\b([MLT]\d+)\b")
VERIFY_TAG_RE = re.compile(r"(?im)^\s*\[Verify\]")

DEFAULT_ALLOWED_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
AIOPS2021_ALLOWED_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK", "JVM")
NONE_TOKENS = {"NONE", "N/A", "NULL", "NORMAL", "NO ANOMALY", ""}


def _resolve_lambda_fp(explicit: Optional[float] = None) -> float:
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get("RLVR_LAMBDA_FP", "").strip()
    if raw:
        return float(raw)
    try:
        from library.profile import load_profile

        val = load_profile("2gpu").get("rl.lambda_fp")
        if val is not None:
            return float(val)
    except Exception:
        pass
    return 1.0


def parse_solution_meta(raw: Any) -> Dict[str, Any]:
    """Decode the per-row ``solution`` metadata payload."""
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, Mapping):
                return dict(loaded)
        except json.JSONDecodeError:
            pass
    return {}


def allowed_types_for_meta(meta: Mapping[str, Any]) -> Tuple[str, ...]:
    explicit = meta.get("allowed_types")
    if isinstance(explicit, (list, tuple)) and explicit:
        return tuple(str(t).upper() for t in explicit)
    dataset = str(meta.get("dataset") or "").lower()
    if dataset == "aiops2021":
        return AIOPS2021_ALLOWED_TYPES
    return DEFAULT_ALLOWED_TYPES


def extract_prediction(
    text: str, allowed_types: Sequence[str]
) -> Tuple[Optional[bool], Optional[str], bool]:
    """Extract ``(pred_is_anomaly, pred_type, illegal_format)`` from a completion.

    Uses the final ``<class>`` and ``<type>`` tags so reasoning text inside ``<think>``
    cannot shadow the final answer.
    """
    body = text or ""
    if "</think>" in body:
        body = body.split("</think>")[-1]

    class_matches = list(CLASS_TAG_RE.finditer(body))
    if not class_matches:
        return None, None, True
    cls_letter = class_matches[-1].group(1).upper()

    type_matches = list(TYPE_TAG_RE.finditer(body))
    raw_type = type_matches[-1].group(1).strip().upper() if type_matches else ""
    allowed_set = {str(t).upper() for t in allowed_types}

    if cls_letter == "B":
        if raw_type in NONE_TOKENS:
            return False, None, False
        if raw_type in allowed_set:
            return False, None, True
        return False, None, True

    # cls_letter == "A"
    if raw_type in allowed_set:
        return True, raw_type, False
    return True, None, True


def _resolve_env_float(env_name: str, default: float, explicit: Optional[float] = None) -> float:
    if explicit is not None:
        return float(explicit)
    raw = os.environ.get(env_name, "").strip()
    if raw:
        return float(raw)
    return float(default)


def compute_r_ans(
    text: str,
    meta: Mapping[str, Any],
    lambda_fp: Optional[float] = None,
    wrong_ati_reward: Optional[float] = None,
    fn_penalty: Optional[float] = None,
) -> float:
    """Answer reward with asymmetric NORMAL false-positive penalty ``-lambda_fp``."""
    lam = _resolve_lambda_fp(lambda_fp)
    wrong_ati = _resolve_env_float("RLVR_WRONG_ATI_REWARD", 0.2, wrong_ati_reward)
    fn_pen = _resolve_env_float("RLVR_FN_PENALTY", 0.0, fn_penalty)
    allowed = allowed_types_for_meta(meta)
    pred_is_anom, pred_type, illegal = extract_prediction(text, allowed)
    if pred_is_anom is None or illegal:
        return -0.5

    gt_is_anom = bool(meta.get("gt_is_anomaly", False))
    gt_type = str(meta.get("gt_type") or "").strip().upper()

    if not gt_is_anom:
        if not pred_is_anom:
            return 1.0
        return -float(lam)

    # GT is anomaly
    if not pred_is_anom:
        return float(fn_pen)
    if pred_type == gt_type:
        return 1.0
    return float(wrong_ati)


def compute_r_fmt(text: str, meta: Mapping[str, Any]) -> float:
    """Structural format compliance reward in ``[0.0, 1.0]``."""
    from library.build_sft_targets import parse_target

    raw = text or ""
    val = 0.0
    try:
        parsed = parse_target(raw)
    except ValueError:
        return 0.0

    # Sections 1/2/3 present in order with valid single class/type tags
    if parsed.class_value in ("A", "B") and parsed.type_value is not None:
        val += 0.4
    elif parsed.class_value in ("A", "B"):
        val += 0.2

    known_strategies = {str(s) for s in (meta.get("strategy_ids") or ())}
    if parsed.select_primary and parsed.select_fallback:
        if not known_strategies or (
            parsed.select_primary in known_strategies
            and parsed.select_fallback in known_strategies
        ):
            val += 0.3
        else:
            val += 0.1

    if parsed.steps:
        val += 0.2

    require_verify = bool(meta.get("require_verify", True))
    if not require_verify or VERIFY_TAG_RE.search(raw):
        val += 0.1

    return round(min(1.0, val), 4)


def compute_r_faith(
    text: str,
    meta: Mapping[str, Any],
    r_ans: float,
) -> float:
    """Evidence and P1-rule faithfulness reward in ``[0.0, 1.0]``, gated on ``r_ans > 0``."""
    if r_ans <= 0.0:
        return 0.0

    raw = text or ""
    known_ids = {str(eid) for eid in (meta.get("known_ids") or ())}
    cited = set(EVIDENCE_ID_RE.findall(raw))

    if known_ids and (cited - known_ids):
        # Fabricated evidence IDs zero out the faithfulness bonus.
        return 0.0

    val = 0.4  # zero fabricated IDs
    if cited:
        val += 0.2

    allowed = allowed_types_for_meta(meta)
    pred_is_anom, pred_type, illegal = extract_prediction(raw, allowed)
    if pred_is_anom is None or illegal:
        return 0.0

    if pred_is_anom and pred_type:
        nec_map = meta.get("necessary_families") or {}
        req_prefixes = [str(p).upper() for p in (nec_map.get(pred_type) or ())]
        cited_prefixes = {eid[0].upper() for eid in cited if eid}
        if not req_prefixes or all(p in cited_prefixes for p in req_prefixes):
            val += 0.2

        fired_types = {str(t).upper() for t in (meta.get("p1_disc_fired_types") or ())}
        own_pos_map = meta.get("p1_own_pos") or {}
        own_val = float(own_pos_map.get(pred_type, 1.0)) if pred_type in own_pos_map else 1.0
        other_fired = fired_types - {pred_type}
        contradiction = bool(other_fired and own_val <= 0.5)
        if not contradiction:
            val += 0.2
    else:
        # NORMAL answer: reward explicit verification block or concrete evidence check.
        if VERIFY_TAG_RE.search(raw):
            val += 0.2
        if cited:
            val += 0.2

    return round(min(1.0, val), 4)


def grade_completion(
    text: str,
    meta: Mapping[str, Any],
    lambda_fp: Optional[float] = None,
    fmt_weight: float = 0.1,
    faith_weight: float = 0.2,
) -> Dict[str, float]:
    """Return per-component and total verifiable rewards for one completion."""
    r_ans = compute_r_ans(text, meta, lambda_fp=lambda_fp)
    r_fmt = compute_r_fmt(text, meta)
    r_faith = compute_r_faith(text, meta, r_ans=r_ans)
    total = r_ans + float(fmt_weight) * r_fmt + float(faith_weight) * r_faith
    return {
        "r_ans": round(r_ans, 4),
        "r_fmt": round(r_fmt, 4),
        "r_faith": round(r_faith, 4),
        "r_total": round(total, 4),
    }


def _iter_pairs(
    completions: Sequence[str],
    solution: Optional[Sequence[Any]] = None,
) -> Iterable[Tuple[str, Dict[str, Any]]]:
    sols = list(solution) if solution is not None else [{}] * len(completions)
    if len(sols) < len(completions):
        sols.extend([{}] * (len(completions) - len(sols)))
    for text, raw_sol in zip(completions, sols):
        yield str(text or ""), parse_solution_meta(raw_sol)


# --------------------------------------------------------------------------- #
# ms-swift ORM plugin registration (no-op when swift is not installed)
# --------------------------------------------------------------------------- #

try:
    from swift.rewards import ORM as _SwiftORM
    from swift.rewards import orms as _swift_orms
except Exception:  # pragma: no cover - mindlog env has no swift installed
    _SwiftORM = object  # type: ignore[misc,assignment]
    _swift_orms = None


class RLVRAnswerORM(_SwiftORM):
    """Primary answer accuracy + asymmetric NORMAL false-positive penalty ``-lambda_fp``."""

    def __call__(
        self,
        completions: Sequence[str],
        solution: Optional[Sequence[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        return [
            compute_r_ans(text, meta)
            for text, meta in _iter_pairs(completions, solution)
        ]


class RLVRFormatORM(_SwiftORM):
    """Format compliance reward ``r_fmt`` in ``[0, 1]``."""

    def __call__(
        self,
        completions: Sequence[str],
        solution: Optional[Sequence[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        return [
            compute_r_fmt(text, meta)
            for text, meta in _iter_pairs(completions, solution)
        ]


class RLVRFaithfulnessORM(_SwiftORM):
    """Evidence + P1 faithfulness reward ``r_faith * I[r_ans > 0]`` in ``[0, 1]``."""

    def __call__(
        self,
        completions: Sequence[str],
        solution: Optional[Sequence[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        out: List[float] = []
        for text, meta in _iter_pairs(completions, solution):
            r_ans = compute_r_ans(text, meta)
            out.append(compute_r_faith(text, meta, r_ans=r_ans))
        return out


class RLVRTotalORM(_SwiftORM):
    """Combined single-scalar convenience ORM ``r_ans + 0.1*r_fmt + 0.2*r_faith*I[r_ans>0]``."""

    def __call__(
        self,
        completions: Sequence[str],
        solution: Optional[Sequence[Any]] = None,
        **kwargs: Any,
    ) -> List[float]:
        return [
            grade_completion(text, meta)["r_total"]
            for text, meta in _iter_pairs(completions, solution)
        ]


if isinstance(_swift_orms, dict):
    _swift_orms["rlvr_ans"] = RLVRAnswerORM
    _swift_orms["rlvr_fmt"] = RLVRFormatORM
    _swift_orms["rlvr_faith"] = RLVRFaithfulnessORM
    _swift_orms["rlvr_total"] = RLVRTotalORM


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #


def selftest() -> int:
    meta_cpu = {
        "sample_id": "s_cpu",
        "dataset": "aiops2022",
        "gt_is_anomaly": True,
        "gt_type": "CPU",
        "known_ids": ["M00", "M01", "T00", "L00"],
        "necessary_families": {"CPU": ["M", "T"]},
        "p1_disc_fired_types": ["CPU"],
        "p1_own_pos": {"CPU": 8.5, "DISK": 0.1},
        "strategy_ids": ["G", "H_NORM", "H_CPU", "H_MEM", "H_NET", "H_DISK"],
        "require_verify": True,
    }
    meta_norm = {
        "sample_id": "s_norm",
        "dataset": "aiops2022",
        "gt_is_anomaly": False,
        "gt_type": None,
        "known_ids": ["M00", "T00"],
        "necessary_families": {},
        "p1_disc_fired_types": [],
        "p1_own_pos": {"CPU": 0.2},
        "strategy_ids": ["G", "H_NORM", "H_CPU", "H_MEM", "H_NET", "H_DISK"],
        "require_verify": True,
    }

    good_cpu = (
        "<think>\n"
        "[Select] primary H_CPU (why: M00 cpu spike); fallback H_NORM\n"
        "[H_CPU.1] M00 shows cpu spike and T00 confirms latency.\n"
        "[Verify] router=H_CPU(0.92); p1_rules=DIS_CPU_1\n"
        "</think>\n"
        "**1. Explanation:**\nM00 and T00 confirm CPU saturation.\n\n"
        "**2. Anomaly Detection:**\n"
        "<class>A. The window contains a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>CPU</type>"
    )
    g = grade_completion(good_cpu, meta_cpu, lambda_fp=1.0)
    assert g == {"r_ans": 1.0, "r_fmt": 1.0, "r_faith": 1.0, "r_total": 1.3}, g

    # Fabricated ID drops r_faith to 0
    fab_cpu = good_cpu.replace("M00", "M99")
    g_fab = grade_completion(fab_cpu, meta_cpu, lambda_fp=1.0)
    assert g_fab["r_ans"] == 1.0 and g_fab["r_faith"] == 0.0, g_fab

    # Wrong ATI gives partial r_ans=0.2 (or custom 0.4); contradiction with P1 reduces r_faith
    wrong_ati = good_cpu.replace("<type>CPU</type>", "<type>DISK</type>")
    g_ati = grade_completion(wrong_ati, meta_cpu, lambda_fp=1.0)
    assert g_ati["r_ans"] == 0.2 and g_ati["r_faith"] < 1.0, g_ati
    assert compute_r_ans(wrong_ati, meta_cpu, lambda_fp=2.0, wrong_ati_reward=0.4, fn_penalty=-0.2) == 0.4

    # FN gives r_ans=0 (or custom -0.2) and gates r_faith to 0
    fn_cpu = (
        "<think>\n[Select] primary H_NORM (why: M00 flat); fallback G\n"
        "[H_NORM.1] M00 flat.\n[Verify] router=H_NORM(0.7)\n</think>\n"
        "**1. Explanation:**\nNormal.\n\n**2. Anomaly Detection:**\n"
        "<class>B. The window does not contain a supported anomaly.</class>\n\n"
        "**3. Anomaly Type Identification:**\n<type>None</type>"
    )
    g_fn = grade_completion(fn_cpu, meta_cpu, lambda_fp=1.0)
    assert g_fn["r_ans"] == 0.0 and g_fn["r_faith"] == 0.0, g_fn
    assert compute_r_ans(fn_cpu, meta_cpu, lambda_fp=2.0, wrong_ati_reward=0.4, fn_penalty=-0.2) == -0.2

    # NORMAL TN vs FP with lambda_fp sensitivity
    g_tn = grade_completion(fn_cpu, meta_norm, lambda_fp=2.0)
    assert g_tn["r_ans"] == 1.0 and g_tn["r_faith"] == 1.0, g_tn
    for lam in (0.5, 1.0, 2.0):
        g_fp = grade_completion(good_cpu, meta_norm, lambda_fp=lam)
        assert g_fp["r_ans"] == -lam and g_fp["r_faith"] == 0.0, (lam, g_fp)

    # Illegal type or class A + type None gives -0.5 and gates r_faith=0
    bad_type = good_cpu.replace("<type>CPU</type>", "<type>...</type>")
    g_bad = grade_completion(bad_type, meta_cpu, lambda_fp=1.0)
    assert g_bad["r_ans"] == -0.5 and g_bad["r_faith"] == 0.0, g_bad

    # ORM callable batch check
    sols = [json.dumps(meta_cpu), json.dumps(meta_norm)]
    ans_vals = RLVRAnswerORM()([good_cpu, good_cpu], solution=sols)
    fmt_vals = RLVRFormatORM()([good_cpu, good_cpu], solution=sols)
    faith_vals = RLVRFaithfulnessORM()([good_cpu, good_cpu], solution=sols)
    assert ans_vals[0] == 1.0 and ans_vals[1] < 0.0, ans_vals
    assert fmt_vals == [1.0, 1.0], fmt_vals
    assert faith_vals == [1.0, 0.0], faith_vals

    print("library.rlvr_reward selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
