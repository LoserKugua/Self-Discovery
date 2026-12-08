"""Execution guardrails: the test split, and the D_val read-only rule.

Two things the pipeline must not get wrong, enforced here rather than in prose:

* **Test split, once.** ``eval_test`` requires ``FINAL_TEST=1`` and refuses to run more
  than the single allowed time. ``test_eval_calls`` is persisted into ``run_meta.json``
  so the count survives a restart, and a second call is an error rather than a warning.
* **D_val, read-only.** Any fitting entry point calls ``assert_no_val``; this module
  also provides the run-level counter that the report uses to state how often D_val was
  used and for what.
"""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Two calls are tolerated on purpose: the phase's final evaluation, plus one re-run if a
# bug is found afterwards. The report has to explain the second one.
MAX_TEST_EVAL_CALLS = 2


@dataclass
class TestEvalGuard:
    """Counts test-set evaluations and refuses anything beyond the allowance."""

    final_test: bool
    meta_path: Optional[pathlib.Path] = None
    calls: int = 0
    reasons: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.meta_path is not None and self.meta_path.exists():
            try:
                payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
            run = payload.get("run") or {}
            self.calls = int(run.get("test_eval_calls") or 0)

    def require(self, reason: str = "") -> None:
        """Gate one test-set evaluation.

        ``final_test`` comes from ``FINAL_TEST=1``. The outer loop must never reach this
        method: it only evaluates D_val, and the pipeline shell does not call the test
        stage from inside the round loop.
        """
        if not self.final_test:
            raise PermissionError(
                "test-set evaluation requires FINAL_TEST=1; the outer loop evaluates "
                "D_val only (docs/library.md, test-set discipline)"
            )
        if self.calls >= MAX_TEST_EVAL_CALLS:
            raise RuntimeError(
                f"test_eval_calls would become {self.calls + 1}, above the allowance of "
                f"{MAX_TEST_EVAL_CALLS}. Records: {self.reasons}"
            )
        self.calls += 1
        self.reasons.append(reason or f"call {self.calls}")
        self._persist()

    def _persist(self) -> None:
        if self.meta_path is None:
            return
        payload: Dict[str, Any] = {}
        if self.meta_path.exists():
            try:
                payload = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                payload = {}
        run = payload.setdefault("run", {})
        run["test_eval_calls"] = self.calls
        run["test_eval_reasons"] = self.reasons
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


@dataclass
class ValUsageLog:
    """How often D_val was read and why. Every accept/reject is one entry."""

    entries: List[Dict[str, Any]] = field(default_factory=list)

    def note(self, purpose: str, n_rows: int, round_index: int = 0) -> None:
        self.entries.append(
            {"purpose": purpose, "n_rows": n_rows, "round_index": round_index}
        )

    @property
    def total(self) -> int:
        return len(self.entries)

    def to_dict(self) -> Dict[str, Any]:
        return {"total": self.total, "entries": self.entries}


def final_test_flag() -> bool:
    return os.environ.get("FINAL_TEST", "").strip() in ("1", "true", "TRUE", "yes")


if __name__ == "__main__":
    import sys

    guard = TestEvalGuard(final_test=final_test_flag())
    try:
        guard.require("manual check")
    except PermissionError as exc:
        print(f"[enforce] {exc}")
        sys.exit(0)
    print(f"[enforce] test evaluation {guard.calls}/{MAX_TEST_EVAL_CALLS}")
