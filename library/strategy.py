"""Strategy schema, library rendering, hashing and leave-one-out.

A strategy is a typed step sequence with an applicability condition. The library is
capped at ``library.max_strategies`` entries, each entry at ``max_steps`` steps of
``max_words_per_step`` words, and the whole rendering at ``prompt_token_budget``
tokens. The caps are hard because the block goes into every prompt.

``G`` is always present: the existing single global meta-cot becomes one fixed entry.
It is both a best-single candidate and the abstain fallback, so the fallback can be
read straight off the coverage table without an extra generation.

Ordering for truncation (L0.3 does none -- it needs ``loo_quad`` first):

1. keep entries with ``exclusive_type_coverage > 0``
2. then by how much the two F1s drop when the entry is removed
3. mean AUC only breaks ties

Truncation never sorts by overall mean AUC: that systematically kills a niche strategy
that is the only solver of one hard type.

    python -m library.strategy --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GLOBAL_ENTRY_ID = "G"
STRATEGY_SCHEMA_VERSION = 1


@dataclass
class Step:
    """One typed step: text plus the modality it cites evidence from."""

    index: int
    text: str
    modality: str          # L / T / M / LT / LM / TM / LTM / X
    check_type: str = ""   # empty in P0: no check-type ontology yet
    scope: str = ""        # empty in P0: no scope ontology yet

    def render(self) -> str:
        return f"[{self.modality}] {self.text}" if self.modality else self.text

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Step":
        return cls(
            index=int(raw.get("index", 0)),
            text=str(raw.get("text") or ""),
            modality=str(raw.get("modality") or "X"),
            check_type=str(raw.get("check_type") or ""),
            scope=str(raw.get("scope") or ""),
        )


@dataclass
class CoverageStats:
    """Coverage-side numbers. Empty until the coverage matrix exists."""

    coverage_share: Optional[float] = None
    per_type_coverage: Dict[str, float] = field(default_factory=dict)
    exclusive_type_coverage: int = 0
    loo_quad: Optional[Dict[str, float]] = None
    mean_auc: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CoverageStats":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in (raw or {}).items() if key in known})


@dataclass
class Strategy:
    """One library entry."""

    strategy_id: str
    name: str
    applicability: str
    steps: List[Step]
    applicability_pred: str = ""
    signature_d1: str = "X"
    source_operator: str = "init"
    parent_ids: List[str] = field(default_factory=list)
    group_key: str = ""
    group_success_rate: Optional[float] = None
    coverage: CoverageStats = field(default_factory=CoverageStats)
    round_index: int = 0
    layer: int = 1
    mutation_rules: List[str] = field(default_factory=list)
    schema_version: int = STRATEGY_SCHEMA_VERSION

    # -- validation ---------------------------------------------------------
    def validate(self, max_steps: int, max_words: int) -> List[str]:
        """Problems that make this entry unrenderable. Empty list means valid."""
        problems: List[str] = []
        if not self.steps:
            problems.append("no steps")
        if len(self.steps) > max_steps:
            problems.append(f"{len(self.steps)} steps > {max_steps}")
        for step in self.steps:
            words = len(step.text.split())
            if words > max_words and self.strategy_id != GLOBAL_ENTRY_ID:
                problems.append(f"step {step.index} has {words} words > {max_words}")
            if not step.text.strip():
                problems.append(f"step {step.index} is empty")
        if self.strategy_id != GLOBAL_ENTRY_ID and not self.applicability.strip():
            problems.append("applicability text is empty")
        return problems

    # -- rendering ----------------------------------------------------------
    def render(self) -> str:
        lines = [f"- {self.strategy_id} ({self.name})"]
        if self.applicability:
            lines.append(f"  applies when: {self.applicability}")
        for step in self.steps:
            lines.append(f"  {step.index + 1}. {step.render()}")
        return "\n".join(lines)

    def prompt_signature(self) -> str:
        """Everything that changes the rendered text, and nothing else."""
        payload = [
            self.strategy_id,
            self.name,
            self.applicability,
            [[step.modality, step.text] for step in self.steps],
        ]
        return hashlib.sha1(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["steps"] = [step.to_dict() for step in self.steps]
        payload["coverage"] = self.coverage.to_dict()
        payload["strategy_hash"] = self.prompt_signature()
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Strategy":
        return cls(
            strategy_id=str(raw.get("strategy_id") or ""),
            name=str(raw.get("name") or ""),
            applicability=str(raw.get("applicability") or ""),
            steps=[Step.from_dict(step) for step in raw.get("steps") or []],
            applicability_pred=str(raw.get("applicability_pred") or ""),
            signature_d1=str(raw.get("signature_d1") or "X"),
            source_operator=str(raw.get("source_operator") or "init"),
            parent_ids=list(raw.get("parent_ids") or []),
            group_key=str(raw.get("group_key") or ""),
            group_success_rate=raw.get("group_success_rate"),
            coverage=CoverageStats.from_dict(raw.get("coverage") or {}),
            round_index=int(raw.get("round_index") or 0),
            layer=int(raw.get("layer") or 1),
            mutation_rules=list(raw.get("mutation_rules") or []),
            schema_version=int(raw.get("schema_version") or STRATEGY_SCHEMA_VERSION),
        )


def make_global_entry(steps: Sequence[str], applicability: str = "") -> Strategy:
    """``G``: the existing single global meta-cot, as one fixed library entry.

    Its steps are the ``optimized_path`` the classic pipeline already mines, so the
    library always contains the incumbent. That makes ``G`` the natural abstain
    fallback and keeps best-single comparable with the historical baseline.
    """
    return Strategy(
        strategy_id=GLOBAL_ENTRY_ID,
        name="global meta-cot (incumbent)",
        applicability=applicability or "always applicable; the incumbent chain",
        steps=[
            Step(index=index, text=text, modality="X")
            for index, text in enumerate(steps)
        ],
        signature_d1="G",
        source_operator="init",
        group_key="G",
    )


@dataclass
class Library:
    """An ordered set of strategies plus the rendering budget rules."""

    strategies: List[Strategy]
    max_strategies: int = 8
    max_steps: int = 8
    max_words: int = 8
    prompt_token_budget: int = 1500
    version: int = 0
    round_index: int = 0
    digest_version: str = "digest-lite-1"

    # -- access -------------------------------------------------------------
    def ids(self) -> List[str]:
        return [strategy.strategy_id for strategy in self.strategies]

    def get(self, strategy_id: str) -> Optional[Strategy]:
        for strategy in self.strategies:
            if strategy.strategy_id == strategy_id:
                return strategy
        return None

    def candidates(self) -> List[Strategy]:
        """Non-``G`` entries, i.e. what routing actually chooses between."""
        return [s for s in self.strategies if s.strategy_id != GLOBAL_ENTRY_ID]

    def problems(self) -> Dict[str, List[str]]:
        found: Dict[str, List[str]] = {}
        seen: set = set()
        for strategy in self.strategies:
            issues = strategy.validate(self.max_steps, self.max_words)
            if strategy.strategy_id in seen:
                issues.append("duplicate strategy_id")
            seen.add(strategy.strategy_id)
            if issues:
                found[strategy.strategy_id] = issues
        if len(self.strategies) > self.max_strategies:
            found.setdefault("__library__", []).append(
                f"{len(self.strategies)} entries > {self.max_strategies}"
            )
        return found

    # -- rendering ----------------------------------------------------------
    def render(self, only: Optional[Sequence[str]] = None) -> str:
        chosen = (
            [s for s in self.strategies if s.strategy_id in set(only)]
            if only is not None
            else self.strategies
        )
        if not chosen:
            return ""
        body = "\n".join(strategy.render() for strategy in chosen)
        return (
            "### Candidate Analysis Strategies\n"
            "Each strategy is a typed reasoning path. Pick one by its id before "
            "instantiating it.\n"
            f"{body}"
        )

    def render_budgeted(
        self, tokenizer: Any = None, budget: Optional[int] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Render and, when over budget, cut in the fixed priority order.

        The order is the one documented at the top of this module. When a tokenizer is
        not supplied the token count is approximated as ``chars / 4`` and the report
        says so.
        """
        limit = budget if budget is not None else self.prompt_token_budget
        report: Dict[str, Any] = {"budget": limit, "dropped": [], "tokenizer": None}
        kept = list(self.strategies)

        def count(text: str) -> int:
            if tokenizer is not None:
                return len(tokenizer(text, add_special_tokens=False)["input_ids"])
            return max(1, len(text) // 4)

        while kept:
            text = self._render_subset(kept)
            tokens = count(text)
            report["tokens"] = tokens
            if tokens <= limit:
                report["tokenizer"] = "hf" if tokenizer is not None else "chars/4"
                return text, report
            victim = _truncation_victim(kept)
            if victim is None:
                report["tokenizer"] = "hf" if tokenizer is not None else "chars/4"
                report["kept"] = [s.strategy_id for s in kept]
                return text, report
            kept = [s for s in kept if s.strategy_id != victim]
            report["dropped"].append(victim)
        report["tokens"] = 0
        report["tokenizer"] = "hf" if tokenizer is not None else "chars/4"
        return "", report

    def _render_subset(self, strategies: Sequence[Strategy]) -> str:
        body = "\n".join(strategy.render() for strategy in strategies)
        return (
            "### Candidate Analysis Strategies\n"
            "Each strategy is a typed reasoning path. Pick one by its id before "
            "instantiating it.\n"
            f"{body}"
        )

    # -- identity -----------------------------------------------------------
    def hash(self) -> str:
        """Content hash over the rendered prompt signatures and the budget rules."""
        payload = {
            "schema": STRATEGY_SCHEMA_VERSION,
            "digest_version": self.digest_version,
            "max_strategies": self.max_strategies,
            "max_steps": self.max_steps,
            "max_words": self.max_words,
            "prompt_token_budget": self.prompt_token_budget,
            "strategies": [
                [s.strategy_id, s.prompt_signature()] for s in self.strategies
            ],
        }
        return hashlib.sha1(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def short_hash(self) -> str:
        return self.hash()[:8]

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "round_index": self.round_index,
            "library_hash": self.hash(),
            "digest_version": self.digest_version,
            "max_strategies": self.max_strategies,
            "max_steps": self.max_steps,
            "max_words": self.max_words,
            "prompt_token_budget": self.prompt_token_budget,
            "strategies": [strategy.to_dict() for strategy in self.strategies],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Library":
        return cls(
            strategies=[Strategy.from_dict(s) for s in raw.get("strategies") or []],
            max_strategies=int(raw.get("max_strategies") or 8),
            max_steps=int(raw.get("max_steps") or 8),
            max_words=int(raw.get("max_words") or 8),
            prompt_token_budget=int(raw.get("prompt_token_budget") or 1500),
            version=int(raw.get("version") or 0),
            round_index=int(raw.get("round_index") or 0),
            digest_version=str(raw.get("digest_version") or "digest-lite-1"),
        )

    def save(self, path: pathlib.Path) -> pathlib.Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: pathlib.Path) -> "Library":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # -- leave-one-out ------------------------------------------------------
    def leave_one_out(
        self,
        evaluate_without: Any,
        baseline_quad: Any,
    ) -> Dict[str, Dict[str, Any]]:
        """``loo_quad`` / ``exclusive_type_coverage`` per entry.

        ``evaluate_without(library_without_m)`` must return an object exposing
        ``primary`` (a metric quadruple) and ``exclusive_by_type`` (dict type ->
        count of samples only that entry solved). Because the coverage table is
        already on disk, this costs no generation.
        """
        results: Dict[str, Dict[str, Any]] = {}
        for strategy in self.strategies:
            subset = [s for s in self.strategies if s.strategy_id != strategy.strategy_id]
            trial = Library(
                strategies=subset,
                max_strategies=self.max_strategies,
                max_steps=self.max_steps,
                max_words=self.max_words,
                prompt_token_budget=self.prompt_token_budget,
                version=self.version,
                round_index=self.round_index,
                digest_version=self.digest_version,
            )
            outcome = evaluate_without(trial)
            quad = outcome.primary
            delta = {
                key: getattr(quad, key) - getattr(baseline_quad, key)
                for key in ("ad_f1", "ad_acc", "ati_acc", "ati_macro_f1")
            }
            exclusive = int(sum((outcome.exclusive_by_type or {}).values())) if hasattr(
                outcome, "exclusive_by_type"
            ) else 0
            results[strategy.strategy_id] = {
                "loo_quad_delta": delta,
                "exclusive_type_coverage": exclusive,
                "kept_by_rule_1": exclusive > 0,
                "f1_drop_abs": -min(delta["ad_f1"], delta["ati_macro_f1"]),
            }
            strategy.coverage.loo_quad = delta
            strategy.coverage.exclusive_type_coverage = exclusive
        return results


def _truncation_victim(strategies: Sequence[Strategy]) -> Optional[str]:
    """Which entry to drop first when the rendering is over budget.

    ``G`` is never dropped (it is the abstain fallback). Entries with exclusive type
    coverage are protected. Among the rest, the one whose removal costs least wins:
    smallest ``loo_quad`` F1 drop first, then lowest mean AUC.
    """
    droppable = [
        strategy
        for strategy in strategies
        if strategy.strategy_id != GLOBAL_ENTRY_ID
        and strategy.coverage.exclusive_type_coverage <= 0
    ]
    if not droppable:
        return None
    droppable.sort(key=_truncation_key)
    return droppable[0].strategy_id


def _truncation_key(strategy: Strategy) -> Tuple[float, float, str]:
    loo = strategy.coverage.loo_quad or {}
    drop = -min(
        float(loo.get("ad_f1", 0.0) or 0.0),
        float(loo.get("ati_macro_f1", 0.0) or 0.0),
    )
    auc = float(strategy.coverage.mean_auc or 0.0)
    return (drop, auc, strategy.strategy_id)


def truncate_by_rule(library: Library) -> Tuple[Library, List[str]]:
    """Apply the hard entry cap with the documented order, never by mean AUC alone."""
    if len(library.strategies) <= library.max_strategies:
        return library, []
    kept = list(library.strategies)
    dropped: List[str] = []
    while len(kept) > library.max_strategies:
        victim = _truncation_victim(kept)
        if victim is None:
            break
        kept = [s for s in kept if s.strategy_id != victim]
        dropped.append(victim)
    return (
        Library(
            strategies=kept,
            max_strategies=library.max_strategies,
            max_steps=library.max_steps,
            max_words=library.max_words,
            prompt_token_budget=library.prompt_token_budget,
            version=library.version,
            round_index=library.round_index,
            digest_version=library.digest_version,
        ),
        dropped,
    )


# --------------------------------------------------------------------------- #
# selftest
# --------------------------------------------------------------------------- #


def selftest() -> int:
    steps = ["Scan resource metrics", "Compare against baseline", "Confirm the type"]
    library = Library(
        strategies=[
            make_global_entry(["Check traces", "Check logs", "Conclude"]),
            Strategy(
                strategy_id="S1",
                name="resource first",
                applicability="one entity deviates in a resource metric",
                steps=[Step(index=i, text=t, modality=m) for i, (t, m) in enumerate(
                    zip(steps, ("M", "M", "M"))
                )],
                signature_d1="M",
            ),
            Strategy(
                strategy_id="S2",
                name="trace first",
                applicability="error spans present",
                steps=[Step(index=0, text="Read span statuses", modality="T")],
                signature_d1="T",
            ),
        ]
    )
    assert not library.problems(), library.problems()
    rendered = library.render()
    assert "S1 (resource first)" in rendered and "G (global meta-cot" in rendered, rendered
    h1 = library.hash()

    # schema round trip
    clone = Library.from_dict(json.loads(json.dumps(library.to_dict())))
    assert clone.hash() == h1, "hash changed across a round trip"
    assert [s.strategy_id for s in clone.strategies] == ["G", "S1", "S2"]
    print(f"schema round trip ok, hash={h1[:8]}")

    # rendering budget: drop order is loo_quad first, not mean AUC
    library.strategies[1].coverage = CoverageStats(
        exclusive_type_coverage=0, loo_quad={"ad_f1": -0.001, "ati_macro_f1": -0.001}, mean_auc=0.95
    )
    library.strategies[2].coverage = CoverageStats(
        exclusive_type_coverage=0, loo_quad={"ad_f1": -0.05, "ati_macro_f1": -0.03}, mean_auc=0.55
    )
    text, report = library.render_budgeted(budget=1)
    assert "S1" in report["dropped"], report
    _ = text
    print(f"budget drop order ok: dropped={report['dropped']} (S1 has the higher mean AUC)")

    # exclusive coverage protects an entry even with a tiny loo effect
    library.strategies[2].coverage = CoverageStats(
        exclusive_type_coverage=3, loo_quad={"ad_f1": -0.002, "ati_macro_f1": -0.002}, mean_auc=0.5
    )
    victim = _truncation_victim(library.strategies)
    assert victim == "S1", f"exclusive entry was picked as the victim: {victim}"
    print("exclusive coverage protection ok")

    # G is never dropped
    tiny = Library(strategies=[make_global_entry(["a b"])])
    assert _truncation_victim(tiny.strategies) is None
    print("G is never dropped")

    # hard caps
    capped, dropped = truncate_by_rule(
        Library(strategies=library.strategies, max_strategies=2)
    )
    assert len(capped.strategies) == 2, [s.strategy_id for s in capped.strategies]
    assert "G" in capped.ids()
    print(f"entry cap ok: kept={capped.ids()} dropped={dropped}")

    # validation catches the caps
    bad = Library(
        strategies=[
            Strategy(
                strategy_id="S9",
                name="too long",
                applicability="x",
                steps=[Step(index=0, text=" ".join(["word"] * 12), modality="M")],
            )
        ]
    )
    assert "S9" in bad.problems()
    print("step cap validation ok")

    print("library.strategy selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--library", default=None, help="library json to re-hash")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.library:
        library = Library.load(pathlib.Path(args.library))
        print(f"hash={library.hash()} short={library.short_hash()}")
        print(f"entries={library.ids()}")
        problems = library.problems()
        if problems:
            print(f"problems={json.dumps(problems, ensure_ascii=False)}")
            return 1
        print("no schema problems")
        return 0
    parser.error("give --selftest or --library")


if __name__ == "__main__":
    sys.exit(main())
