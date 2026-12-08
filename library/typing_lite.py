"""Deterministic step modality typing (typing-lite).

A step's modality is decided only by which evidence-ID prefixes it cites:
``T##`` -> T, ``M##`` -> M, ``L##`` -> L. No LLM, no check-type ontology, no scope.

P0 deliberately stops here: depth is fixed at ``d = 1`` and the structural signature
is the first step's modality. The opus distribution (L 47% / T 37% / LT 10% / M 4%)
is a sanity reference for that signature, not a target.

A step that cites no evidence, or only ids that do not exist in the record, is typed
``X`` (untyped). It is never guessed from wording.

    python -m library.typing_lite --help
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODALITIES = ("L", "T", "M")
MODALITY_COMBOS = ("L", "T", "M", "LT", "LM", "TM", "LTM", "X")

METRIC_ID = re.compile(r"\b(M\d+)\b")
LOG_ID = re.compile(r"\b(L\d+)\b")
SPAN_ID = re.compile(r"\b(T\d+)\b")
# Real span ids in aiops2022 are short hex hashes and are cited bare (e.g. "span 4b9af"),
# while the rendered trace block labels rows as [T00]. Accept both spellings.
BARE_SPAN_ID = re.compile(r"\b(?:span|span_id)[ =:]*([0-9a-f]{5,})\b", re.IGNORECASE)

# Reasoning steps extracted from a candidate trajectory. The shipped candidates use
# "Step N: ..." inside a step-by-step section and "->" separated paths; both are
# handled so the typer works on either shape.
STEP_LINE = re.compile(r"^\s*(?:[-*]\s*)?(?:Step\s*\d+\s*[:.)]\s*)?(.+)$", re.IGNORECASE)
ARROW_SPLIT = re.compile(r"\s*(?:->|→|=>)\s*")
STEP_PREFIX = re.compile(r"^\s*(?:[-*]\s*)?(?:Step\s*\d+\s*[:.)]\s*)?", re.IGNORECASE)


@dataclass
class TypedStep:
    index: int
    text: str
    modality: str
    cited_metric_ids: List[str] = field(default_factory=list)
    cited_log_ids: List[str] = field(default_factory=list)
    cited_span_ids: List[str] = field(default_factory=list)
    untyped_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TypedTrajectory:
    sample_id: str
    source: str
    score: float
    steps: List[TypedStep]
    signature_d1: str
    signature_d2: str
    gt_is_anomaly: bool = False
    gt_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["modality_sequence"] = [step.modality for step in self.steps]
        return payload


def extract_steps(text: str) -> List[str]:
    """Steps of a free-form reasoning text, in order.

    Order of preference:
    1. an explicit "CoT Path" section, split on arrows -- these are the concise path steps
    2. "Step N:" lines
    3. any remaining non-empty lines
    """
    if not text:
        return []
    body = text
    path_match = re.search(
        r"(?:\*\*)?\s*\d*\.?\s*CoT\s*Path\s*(?:\*\*)?\s*:?\s*\n?(.+?)(?:\n\s*\n|\*\*|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if path_match:
        candidate = path_match.group(1).strip()
        pieces = [piece.strip() for piece in ARROW_SPLIT.split(candidate) if piece.strip()]
        if len(pieces) >= 2:
            return [_clean(step) for step in pieces]

    numbered = re.findall(r"^\s*Step\s*\d+\s*[:.)]\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
    if numbered:
        return [_clean(step) for step in numbered if step.strip()]

    lines = [line for line in body.split("\n") if line.strip()]
    return [_clean(line) for line in lines]


def _clean(step: str) -> str:
    text = STEP_PREFIX.sub("", step.strip())
    text = text.strip(" -*`")
    return re.sub(r"\s+", " ", text)


def type_step(
    text: str,
    metric_ids: Optional[Sequence[str]] = None,
    log_ids: Optional[Sequence[str]] = None,
    span_ids: Optional[Sequence[str]] = None,
) -> TypedStep:
    """Modality of one step, from the ids it cites and nothing else."""
    known_metrics = set(metric_ids or [])
    known_logs = set(log_ids or [])
    known_spans = set(span_ids or [])

    cited_metrics = METRIC_ID.findall(text)
    cited_logs = LOG_ID.findall(text)
    cited_spans = SPAN_ID.findall(text) + BARE_SPAN_ID.findall(text)

    # Keep only ids that exist in the record: an id that is not in the evidence
    # cannot establish modality.
    valid_metrics = [mid for mid in cited_metrics if not known_metrics or mid in known_metrics]
    valid_logs = [lid for lid in cited_logs if not known_logs or lid in known_logs]
    valid_spans = [sid for sid in cited_spans if not known_spans or sid in known_spans]

    if not (valid_metrics or valid_logs or valid_spans):
        cited_any = bool(cited_metrics or cited_logs or cited_spans)
        reason = "cited ids not present in the evidence" if cited_any else "no evidence cited"
        return TypedStep(
            index=-1,
            text=text,
            modality="X",
            untyped_reason=reason,
        )

    letters = []
    if valid_logs:
        letters.append("L")
    if valid_spans:
        letters.append("T")
    if valid_metrics:
        letters.append("M")
    return TypedStep(
        index=-1,
        text=text,
        modality="".join(letters),
        cited_metric_ids=sorted(set(valid_metrics)),
        cited_log_ids=sorted(set(valid_logs)),
        cited_span_ids=sorted(set(valid_spans)),
    )


def extract_executed_steps(text: str) -> List[str]:
    """Steps of an already-instantiated analysis, i.e. the ``Step N:`` bodies.

    The CoT-Path splitter is for free-form candidates; once a target has been
    instantiated the step sequence is the numbered body, and each body is what cites
    evidence. Falls back to the CoT path when no numbered body exists.
    """
    numbered = re.findall(
        r"^\s*Step\s*\d+\s*[:.)]\s*(.+)$", text or "", re.IGNORECASE | re.MULTILINE
    )
    if numbered:
        return [_clean(step) for step in numbered if step.strip()]
    return extract_steps(text)


def type_trajectory(
    text: str,
    sample_id: str,
    metric_ids: Optional[Sequence[str]] = None,
    log_ids: Optional[Sequence[str]] = None,
    span_ids: Optional[Sequence[str]] = None,
    source: str = "",
    score: float = 0.0,
    gt_is_anomaly: bool = False,
    gt_type: Optional[str] = None,
    step_mode: str = "path",
) -> TypedTrajectory:
    if step_mode not in ("path", "executed"):
        raise ValueError(f"unknown step_mode {step_mode!r}")
    raw_steps = (
        extract_executed_steps(text) if step_mode == "executed" else extract_steps(text)
    )
    steps: List[TypedStep] = []
    for index, raw in enumerate(raw_steps):
        typed = type_step(raw, metric_ids, log_ids, span_ids)
        typed.index = index
        steps.append(typed)
    signature_d1 = steps[0].modality if steps else "X"
    signature_d2 = "".join(step.modality for step in steps[:2]) or "X"
    return TypedTrajectory(
        sample_id=sample_id,
        source=source,
        score=float(score),
        steps=steps,
        signature_d1=signature_d1,
        signature_d2=signature_d2,
        gt_is_anomaly=gt_is_anomaly,
        gt_type=gt_type,
    )


def group_by_signature(
    trajectories: Sequence[TypedTrajectory],
) -> Dict[str, List[TypedTrajectory]]:
    """Groups keyed by the depth-1 signature, which is the only depth P0 uses."""
    groups: Dict[str, List[TypedTrajectory]] = {}
    for trajectory in trajectories:
        groups.setdefault(trajectory.signature_d1, []).append(trajectory)
    return dict(sorted(groups.items(), key=lambda item: -len(item[1])))


def signature_distribution(
    trajectories: Sequence[TypedTrajectory], depth: int = 1
) -> Dict[str, int]:
    counter: Counter = Counter()
    for trajectory in trajectories:
        if depth == 1:
            counter[trajectory.signature_d1] += 1
        elif depth == 2:
            counter[trajectory.signature_d2] += 1
        else:
            raise ValueError("only depth 1 and 2 exist in the lite typer")
    return dict(counter.most_common())


# --------------------------------------------------------------------------- #
# loaders for the shipped rollout / training files
# --------------------------------------------------------------------------- #


def load_discovery_work(path: pathlib.Path) -> List[Dict[str, Any]]:
    """Rows of a discovery-work file: ``input``, ``label``, ``rationale_candidates``."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def score_trajectory(text: str, label: Mapping[str, Any]) -> float:
    """1 / 0.5 / 0, identical to ``score_rationale_candidate`` in the GVM script.

    Kept here so the library path does not import a 3000-line module just for this.
    """
    has_anomaly = bool(label.get("has_anomaly"))
    expected_class = "A" if has_anomaly else "B"
    expected_type = str(label.get("anomaly_type")) if has_anomaly else "None"
    predicted_class = _parse_class(text)
    predicted_type = _parse_type(text)
    if predicted_class != expected_class:
        return 0.0
    if predicted_type != expected_type:
        return 0.5
    return 1.0


CLASS_PATTERN = re.compile(r"<class>\s*([AB])\.", re.IGNORECASE | re.DOTALL)
TYPE_PATTERN = re.compile(r"<type>\s*([^<>\n]+?)\s*</type>", re.IGNORECASE)


def _parse_class(text: str) -> Optional[str]:
    match = CLASS_PATTERN.search(text or "")
    return match.group(1).upper() if match else None


def _parse_type(text: str) -> Optional[str]:
    match = TYPE_PATTERN.search(text or "")
    if not match:
        return None
    return match.group(1).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        default="dataset/data/aiops_align/aiops2022/pos1_neg6/"
        "aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_train.jsonl",
        help="instantiated targets (input/output/label), the file the typing is for",
    )
    parser.add_argument(
        "--candidates",
        default="dataset/data/aiops_align/aiops2022/pos1_neg6/"
        ".aiops2022_self_disc_llm_Qwen3.5-9B_1800_no_discovery_work.jsonl.tmp",
        help="free-form rollout candidates, typed only as a reference distribution",
    )
    parser.add_argument("--out", default="results/lib/r0/typed_rollouts.jsonl")
    parser.add_argument("--report", default="results/lib/r0/typing_report.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--only-correct",
        action="store_true",
        default=True,
        help="keep only targets whose own output scores 1.0 (the default for mining)",
    )
    args = parser.parse_args()

    from knowledge.eg_lite import (
        _default_evidence_path,
        collect_evidence_ids,
        load_records,
        sample_id_for,
    )

    evidence_path = _default_evidence_path("aiops2022", "train")
    by_start = {}
    for record in load_records(evidence_path, split="train"):
        by_start.setdefault(str(record.get("window_start") or ""), []).append(record)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target_stats = _type_file(
        pathlib.Path(args.targets),
        out_path,
        by_start,
        step_mode="executed",
        source="self_disc_target",
        only_correct=args.only_correct,
        limit=args.limit,
        append=False,
        score_source="own_output",
    )
    candidate_stats = _type_file(
        pathlib.Path(args.candidates),
        out_path,
        by_start,
        step_mode="path",
        source="without_gt_candidate",
        only_correct=False,
        limit=args.limit,
        append=True,
        score_source="label",
    )

    report = {
        "sources": {
            "targets": {
                "path": args.targets,
                "step_mode": "executed",
                "note": "step = instantiated Step N body; this is the file mining reads",
                **target_stats,
            },
            "candidates": {
                "path": args.candidates,
                "step_mode": "path",
                "note": "step = CoT-Path arrow segment; reference distribution only",
                **candidate_stats,
            },
        },
        "opus_reference_share": {"L": 0.47, "T": 0.37, "LT": 0.10, "M": 0.04},
        "note": (
            "the opus shares come from a differently typed corpus (richer check-type "
            "ontology) and are a sanity reference, not a target; see docs/library.md"
        ),
    }
    report_path = pathlib.Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[typing] wrote {out_path}")
    print(f"[typing] wrote {report_path}")
    print(f"[typing] targets signature_d1={target_stats['signature_d1']}")
    print(f"[typing] targets untyped_step_rate={target_stats['untyped_step_rate']}")
    print(f"[typing] candidates signature_d1={candidate_stats['signature_d1']}")
    return 0


def _type_file(
    path: pathlib.Path,
    out_path: pathlib.Path,
    by_start: Dict[str, List[Mapping[str, Any]]],
    step_mode: str,
    source: str,
    only_correct: bool,
    limit: int,
    append: bool,
    score_source: str,
) -> Dict[str, Any]:
    """Type every trajectory of one file and append it to ``out_path``."""
    from knowledge.eg_lite import collect_evidence_ids, sample_id_for

    signatures: Counter = Counter()
    untyped = 0
    total_steps = 0
    kept = 0
    skipped_score = 0
    skipped_unmatched = 0
    with path.open("r", encoding="utf-8") as handle, out_path.open(
        "a" if append else "w", encoding="utf-8"
    ) as sink:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if limit and kept >= limit:
                break
            start = _prompt_window_start(row.get("input") or "")
            candidates = by_start.get(start or "")
            if not candidates:
                skipped_unmatched += 1
                continue
            record = candidates[0]
            sample_id = sample_id_for(record)
            metric_ids, log_ids, span_ids = collect_evidence_ids(record)
            label = row.get("label") or {}
            if score_source == "own_output":
                texts = [row.get("output") or ""]
                scores = [score_trajectory(texts[0], label)]
            else:
                texts = list(row.get("rationale_candidates") or [])
                scores = [score_trajectory(text, label) for text in texts]
            for rank, (text, score) in enumerate(zip(texts, scores)):
                if only_correct and score < 1.0:
                    skipped_score += 1
                    continue
                typed = type_trajectory(
                    text,
                    sample_id=sample_id,
                    metric_ids=metric_ids,
                    log_ids=log_ids,
                    span_ids=span_ids,
                    source=f"{source}#{rank}",
                    score=score,
                    gt_is_anomaly=bool(label.get("has_anomaly")),
                    gt_type=(str(label.get("anomaly_type")) if label.get("has_anomaly") else None),
                    step_mode=step_mode,
                )
                signatures[typed.signature_d1] += 1
                untyped += sum(1 for step in typed.steps if step.modality == "X")
                total_steps += len(typed.steps)
                sink.write(json.dumps(typed.to_dict(), ensure_ascii=False) + "\n")
            kept += 1

    return {
        "rows_kept": kept,
        "skipped_by_score": skipped_score,
        "skipped_unmatched": skipped_unmatched,
        "signature_d1": dict(signatures.most_common()),
        "signature_d1_share": {
            key: round(value / max(sum(signatures.values()), 1), 4)
            for key, value in signatures.most_common()
        },
        "untyped_steps": untyped,
        "total_steps": total_steps,
        "untyped_step_rate": round(untyped / max(total_steps, 1), 4),
    }


def _prompt_window_start(prompt: str) -> Optional[str]:
    match = re.search(r"- start: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)", prompt)
    return match.group(1) if match else None


if __name__ == "__main__":
    sys.exit(main())
