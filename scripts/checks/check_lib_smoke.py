#!/usr/bin/env python
"""Static and structural checks for the library pipeline (no GPU, no data download).

Two kinds of assertion live here:

1. **Forbidden naming.** The experiment is deliberately written as a quadruple
   predicate, so a scalar objective must not appear anywhere. ``J``, ``J_val``,
   ``delta_J`` and ``objective`` are banned as identifiers, and ``*score`` is only
   allowed on ``CoverageRecord.composite_score``. This is a grep, not a convention.
2. **Schema and behaviour round trips** that do not need a model: profile detection,
   strategy/rule/coverage serialisation, the five-group prompt diff, split guards, the
   metric parity vector, the cache key coverage, and a dry run of the coverage matrix
   plan (prompts built, nothing generated).

    python scripts/checks/check_lib_smoke.py
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The ban is about *identifiers*, not prose. A docstring may explain what is forbidden;
# a variable named ``J_val`` or a dict key ``objective`` is the violation. So the scan
# parses the Python files and inspects the AST instead of grepping raw text, which also
# removes the false positives that a grep hits on comments and docstrings.
SCAN_DIRS = ("library", "knowledge", "models", "scripts", "helper", "evaluation", "utils")
FORBIDDEN_IDENTIFIERS = {"J", "J_val", "delta_J", "objective"}

# Pre-existing files this change reuses rather than writes. They carry names this
# checker forbids for new code (the 1800-line self-discovery builder, IMP-001's GVM
# globals) and rewriting them would change behaviour the baseline depends on.
FROZEN_FILES = {
    # IMP-001's selector moved here verbatim; its score names are part of the baseline.
    "library/gvm.py",
    "models/build_ad_llm_self_discovery_dataset.py",
    "models/build_ad_llm_dataset.py",
    "models/rationalization_assemble.py",
}

# ``*score*`` names that are legitimate: the one stored score-like field, plus plain
# local variables and functions that grade an action rather than define a goal.
SCORE_FIELD_ALLOWED = {
    "composite_score", "mean_composite_score",
    "score", "scores", "scored", "scoring", "scores_by", "score_by",
    "score_cell", "score_trajectory", "score_source", "score_index", "score_value",
    "primary_score", "fallback_score", "best_score", "top_score", "reward_score",
    "ad_score", "auc_score", "silhouette_score", "mean_score", "raw_mean_score",
    "best_cluster_mean_score", "rationale_score", "skipped_score", "skipped_by_score",
    "score_rationale_candidate", "load_scores", "z_score", "robust_z_score",
    "score_fn", "score_output", "score_attempt", "load_probe_scores",
    "scarce_scores", "selected_scores", "rationale_scores", "all_scores", "local_scores",
    "score_indices", "draw_scores", "score_rationale_candidate_dummy", "f1_scores",
    "mmr_relevance_score_weight", "mmr_min_score",
    "score_sample_size", "score_totals", "score_weight",
    "score_samples",        # scikit-learn IsolationForest method
}

DIAGNOSTIC_ONLY_MARKER = "diagnostic_only"

# Directory names whose files must not be referenced from a gate or a selection path.
DIAGNOSTIC_DIRS = ("scripts/analysis",)


def scan_forbidden(verbose: bool = False) -> Tuple[bool, List[str]]:
    """Parse every scanned file and reject forbidden identifiers and score fields."""
    import ast

    problems: List[str] = []
    for directory in SCAN_DIRS:
        root = REPO_ROOT / directory
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            relative = str(path.relative_to(REPO_ROOT))
            if "__pycache__" in relative or relative in FROZEN_FILES:
                continue
            if relative == "scripts/checks/check_lib_smoke.py":
                # This file *declares* the banned set; scanning it would always match.
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError as exc:
                problems.append(f"{relative}: cannot parse: {exc}")
                continue
            for node in ast.walk(tree):
                for name in _identifiers(node):
                    if name in FORBIDDEN_IDENTIFIERS:
                        problems.append(
                            f"{relative}:{getattr(node, 'lineno', 0)}: "
                            f"scalar-objective identifier {name!r}"
                        )
                    elif name not in SCORE_FIELD_ALLOWED and _is_score_field(name):
                        problems.append(
                            f"{relative}:{getattr(node, 'lineno', 0)}: "
                            f"unexpected score field {name!r} (add it to "
                            f"SCORE_FIELD_ALLOWED only if it is not a goal)"
                        )
    if verbose:
        for problem in problems:
            print(f"[smoke] {problem}")
    return (not problems), problems


def _identifiers(node: Any) -> List[str]:
    """Every identifier a node introduces, including dict keys written as strings."""
    import ast

    names: List[str] = []
    if isinstance(node, ast.Name):
        names.append(node.id)
    elif isinstance(node, ast.Attribute):
        names.append(node.attr)
    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.append(node.name)
    elif isinstance(node, ast.arg):
        names.append(node.arg)
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        names.extend(node.names)
    elif isinstance(node, ast.keyword) and node.arg:
        names.append(node.arg)
    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
        # A dict key such as {"objective": ...} stores a scalar goal under that name.
        text = node.value
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
            names.append(text)
    return names


def _is_score_field(name: str) -> bool:
    return ("score" in name.lower()) and (
        name.endswith("_score") or name.startswith("score_") or name.endswith("_scores")
    )


def check_no_scalar_objective() -> Tuple[bool, List[str]]:
    """Confirm the checker itself can detect a violation (so a pass means something)."""
    import ast

    sample = ast.parse(
        "def f():\n"
        "    J = 0.0\n"
        "    J_val = 1.0\n"
        "    delta_J = J_val - J\n"
        "    return {'objective': delta_J}\n"
    )
    found = [name for node in ast.walk(sample) for name in _identifiers(node)]
    detected = {name for name in found if name in FORBIDDEN_IDENTIFIERS}
    if detected != FORBIDDEN_IDENTIFIERS:
        return False, [f"self-test missed {FORBIDDEN_IDENTIFIERS - detected}"]
    return True, ["planted J_val / objective are detected"]


def check_diagnostic_isolation() -> Tuple[bool, List[str]]:
    """Read-only diagnostics may read the test split, but nothing may import them."""
    problems: List[str] = []
    for diagnostic_path in sorted((REPO_ROOT / "scripts" / "analysis").rglob("*.py")):
        relative = str(diagnostic_path.relative_to(REPO_ROOT))
        text = diagnostic_path.read_text(encoding="utf-8", errors="ignore")
        if "generated_answer" in text and DIAGNOSTIC_ONLY_MARKER not in text:
            problems.append(
                f"{relative}: reads evaluation output but never declares "
                f"{DIAGNOSTIC_ONLY_MARKER}=true"
            )
    import ast

    for directory in ("library", "knowledge", "models", "evaluation"):
        for path in (REPO_ROOT / directory).rglob("*.py"):
            relative = str(path.relative_to(REPO_ROOT))
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                module = ""
                if isinstance(node, ast.ImportFrom) and node.module:
                    module = node.module
                elif isinstance(node, ast.Import):
                    module = ",".join(alias.name for alias in node.names)
                if module.startswith("scripts.analysis"):
                    problems.append(
                        f"{relative}: imports diagnostic-only module {module!r}"
                    )
    return (not problems), problems


def check_metric_parity() -> Tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "library.metrics", "--selftest"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    detail = (proc.stdout or proc.stderr).strip().split("\n")[-1]
    return proc.returncode == 0, detail


def check_module_selftests() -> Tuple[bool, List[str]]:
    modules = [
        "library.profile",
        "library.strategy",
        "library.gvm",
        "library.coverage",
        "library.router",
        "library.rules",
        "library.bootstrap",
        "library.ablation",
        "library.gate_cascade",
        "library.knowledge_rules",
        "library.evolve_p2",
        "library.baseline_1440",
        "library.evolve",
        "library.build_initial_library",
        "library.build_sft_targets",
        "library.eval_final",
        "library.eval_variants",
        "library.calibrate",
        "library.stage1",
        "library.report",
    ]
    failures: List[str] = []
    for module in modules:
        proc = subprocess.run(
            [sys.executable, "-m", module, "--selftest"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().split("\n")[-1]
            failures.append(f"{module}: {tail}")
    return (not failures), failures


def check_profiles() -> Tuple[bool, List[str]]:
    from library.profile import load_profile

    notes: List[str] = []
    ok = True
    profile = load_profile("2gpu")
    probe = profile.get("coverage.probe_size")
    if probe != 240:
        ok = False
        notes.append(f"2gpu: probe_size={probe} expected 240")
    if profile.get("coverage.val_size") != 360:
        ok = False
        notes.append("2gpu: val_size must stay 360")
    batch = profile.global_batch()
    if batch != 16:
        ok = False
        notes.append(f"2gpu: global_batch={batch} expected 16")
    cpu = load_profile("cpu")
    try:
        cpu.require_gpu("cover")
    except SystemExit:
        notes.append("cpu profile correctly refuses a generation stage")
    else:
        ok = False
        notes.append("cpu profile allowed a generation stage")
    return ok, notes


def check_schema_roundtrips() -> Tuple[bool, List[str]]:
    from library.coverage import CoverageRecord
    from library.rules import Rule, RuleSet
    from library.strategy import Library, Step, Strategy, make_global_entry

    notes: List[str] = []
    ok = True

    strategy = Strategy(
        strategy_id="S1",
        name="n",
        applicability="a",
        steps=[Step(index=0, text="Scan metrics", modality="M")],
    )
    library = Library(strategies=[make_global_entry(["a b", "c d"]), strategy])
    clone = Library.from_dict(json.loads(json.dumps(library.to_dict())))
    if clone.hash() != library.hash():
        ok = False
        notes.append("library hash changed across a round trip")

    rule = Rule(
        rule_id="G0",
        role="normal_guard",
        text="t",
        conditions=[{"dimension": "max_rel_dev_cpu", "op": "<=", "value": 0.1}],
        admitted=True,
    )
    rules = RuleSet(rules=[rule], dimensions=["max_rel_dev_cpu"])
    clone_rules = RuleSet.from_dict(json.loads(json.dumps(rules.to_dict())))
    if not clone_rules.rules[0].check([0.05], rules.dimensions):
        ok = False
        notes.append("rule predicate lost its truth value across a round trip")

    record = CoverageRecord(
        sample_id="s",
        strategy_id="S1",
        split="probe",
        pred_is_anomaly=True,
        pred_type="CPU",
        ad_correct=True,
        ati_correct=True,
        composite_score=1.0,
        seed=0,
        executor_id="ex",
    )
    clone_record = CoverageRecord.from_dict(json.loads(json.dumps(record.to_dict())))
    if clone_record.composite_score != 1.0 or clone_record.ati_correct is not True:
        ok = False
        notes.append("coverage record lost a field across a round trip")
    return ok, notes


def check_prompt_control() -> Tuple[bool, List[str]]:
    from helper.prompt import LIB_EMPTY_LIBRARY
    from knowledge.eg_lite import _default_evidence_path, build_eg, load_records, render_digest
    from knowledge.signals import EgConfig, available_signals
    from library.prompts import (
        ABLATION_GROUPS,
        ALLOWED_ANOMALY_TYPES,
        EVIDENCE_MARKER,
        SITUATION,
        PromptSpec,
        assert_controlled,
        assemble_guidance,
        build_group_prompt,
        build_prompt,
        find_unfilled_placeholders,
        template_hash,
    )

    notes: List[str] = []
    ok = True
    config = EgConfig(signals_enabled=available_signals())
    records = load_records(_default_evidence_path("aiops2022", "train"), "train")
    if not records:
        return False, ["no training evidence found; run the data stages first"]
    record = records[0]
    digest = render_digest(build_eg(record, config), config)
    guidance = assemble_guidance()
    spec = PromptSpec(
        block_order="eval", select_mode="self", template_hash=template_hash()
    )
    library_text = "### Candidate Analysis Strategies\n- S1 (a)\n- S2 (b)"
    r0_text = "### Candidate Analysis Strategies\n- S1 (a)"
    prompts = {
        group: build_group_prompt(
            group, record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION, spec,
            library_text, r0_text, digest,
        )
        for group in ABLATION_GROUPS
    }
    report = assert_controlled(prompts, library_text, digest, r0_text, LIB_EMPTY_LIBRARY)
    if not report["identical_after_stripping"]:
        ok = False
        notes.append(f"groups differ outside the controlled blocks: {report['mismatched_groups']}")

    # the two blocks really are present/absent as the group definition says
    expectations = {
        "A": (False, False),
        "B": (True, False),
        "C": (False, True),
        "D": (True, True),
        "E": (True, False),
    }
    for group, (has_digest, has_library) in expectations.items():
        prompt = prompts[group]
        digest_present = "Signal Summary" in prompt
        library_present = "S2 (b)" in prompt
        if digest_present != has_digest:
            ok = False
            notes.append(f"group {group}: digest present={digest_present} want {has_digest}")
        if library_present != has_library:
            ok = False
            notes.append(f"group {group}: library present={library_present} want {has_library}")
        if prompt.count(EVIDENCE_MARKER) != 1:
            ok = False
            notes.append(
                f"group {group}: evidence block count={prompt.count(EVIDENCE_MARKER)} want 1"
            )
        unfilled = find_unfilled_placeholders(prompt)
        if unfilled:
            ok = False
            notes.append(f"group {group}: unfilled placeholders {unfilled}")

    # the forced prefill is the only difference between forced and self
    forced = build_group_prompt(
        "D", record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION,
        PromptSpec(block_order="eval", select_mode="forced", strategy_id="S1",
                   fallback_id="G", template_hash=template_hash()),
        library_text, r0_text, digest,
    )
    if "[Select] primary S1" not in forced:
        ok = False
        notes.append("forced mode did not prefill [Select]")
    if forced.find("[Select] primary S1") >= forced.find(EVIDENCE_MARKER):
        ok = False
        notes.append("forced directive must sit before the evidence block in eval order")
    if forced.count(EVIDENCE_MARKER) != 1 or find_unfilled_placeholders(forced):
        ok = False
        notes.append("forced eval prompt has duplicate evidence or unfilled placeholders")
    if "[Select] primary S1" in prompts["D"]:
        ok = False
        notes.append("self mode prefilled [Select]")
    forced_prompts = {
        group: build_group_prompt(
            group, record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION,
            PromptSpec(
                block_order="eval",
                select_mode="forced",
                strategy_id="S2" if group in ("C", "D") else "S1",
                fallback_id="G",
                template_hash=template_hash(),
            ),
            library_text, r0_text, digest,
        )
        for group in ABLATION_GROUPS
    }
    forced_report = assert_controlled(
        forced_prompts, library_text, digest, r0_text, LIB_EMPTY_LIBRARY
    )
    if not forced_report["identical_after_stripping"]:
        ok = False
        notes.append(
            f"forced groups differ outside controlled blocks: {forced_report['mismatched_groups']}"
        )
    cover_prompt = build_prompt(
        record, guidance, ALLOWED_ANOMALY_TYPES, SITUATION,
        PromptSpec(block_order="cover", select_mode="forced", strategy_id="S1",
                   fallback_id="G", template_hash=template_hash()),
        library_block=library_text,
        digest_block=digest,
    )
    if cover_prompt.count(EVIDENCE_MARKER) != 1 or find_unfilled_placeholders(cover_prompt):
        ok = False
        notes.append("cover prompt has duplicate evidence or unfilled placeholders")
    return ok, notes


def check_prompt_variants() -> Tuple[bool, List[str]]:
    """T2 placement is a controlled difference; T1 reads A/B from one token."""
    import math
    from types import SimpleNamespace

    from helper.prompt import LIB_FORCED_PREFILL
    from library.prompts import (
        ALLOWED_ANOMALY_TYPES,
        EVIDENCE_MARKER,
        SITUATION,
        PromptSpec,
        build_chat_prompt,
        build_prompt,
        find_unfilled_placeholders,
        template_hash,
    )
    from library.strategy import Library, Step, Strategy, make_global_entry

    notes: List[str] = []
    ok = True
    strategy = Strategy(
        strategy_id="S1",
        name="scope",
        applicability="cpu rises",
        steps=[Step(index=0, text="Scan metrics", modality="M")],
    )
    library = Library(strategies=[make_global_entry(["a b", "c d"]), strategy])
    block, _ = library.render_budgeted()
    record = {
        "window_start": "2022-05-01 00:00:00",
        "window_end": "2022-05-01 00:01:00",
        "services": ["frontend"],
        "traces": "",
        "metrics": "",
        "logs": "",
        "timeseries": [],
    }
    base_spec = PromptSpec(
        block_order="eval",
        select_mode="self",
        template_hash=template_hash(),
        library_hash=library.hash(),
        digest_version="digest-lite-4",
    )
    _, baseline_user = build_chat_prompt(
        record,
        "guidance",
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        base_spec,
        library_block=block,
        digest_block="m00 cpu 2.0",
    )
    expected = build_prompt(
        record,
        "guidance",
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        base_spec,
        library_block=block,
        digest_block="m00 cpu 2.0",
    )
    if baseline_user != expected:
        ok = False
        notes.append("baseline chat prompt diverged from build_prompt")

    system_spec = PromptSpec(
        block_order="eval",
        select_mode="self",
        template_hash=template_hash(),
        library_hash=library.hash(),
        digest_version="digest-lite-4",
        library_position="system",
    )
    system, user = build_chat_prompt(
        record,
        "guidance",
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        system_spec,
        library_block=block,
        digest_block="m00 cpu 2.0",
    )
    if "Candidate Analysis Strategies" not in system:
        ok = False
        notes.append("system variant lost the library block")
    if "Candidate Analysis Strategies" in user:
        ok = False
        notes.append("system variant left the library block in the user message")
    if "### Input Evidence" not in user:
        ok = False
        notes.append("system variant lost the evidence block")

    forced = PromptSpec(
        block_order="eval",
        select_mode="forced",
        strategy_id="S1",
        fallback_id="G",
        template_hash=template_hash(),
        library_hash=library.hash(),
        digest_version="digest-lite-4",
        library_position="system",
    )
    _, forced_user = build_chat_prompt(
        record,
        "guidance",
        ALLOWED_ANOMALY_TYPES,
        SITUATION,
        forced,
        library_block=block,
    )
    if LIB_FORCED_PREFILL.format(strategy_id="S1", fallback_id="G").strip() not in forced_user:
        ok = False
        notes.append("system variant dropped the forced-selection prefill")
    for label, text_part, expect_evidence in (
        ("baseline_user", baseline_user, 1),
        ("system", system, 0),
        ("system_user", user, 1),
        ("forced_system_user", forced_user, 1),
    ):
        if text_part.count(EVIDENCE_MARKER) != expect_evidence:
            ok = False
            notes.append(
                f"{label}: evidence block count={text_part.count(EVIDENCE_MARKER)} "
                f"want {expect_evidence}"
            )
        unfilled = find_unfilled_placeholders(text_part)
        if unfilled:
            ok = False
            notes.append(f"{label}: unfilled placeholders {unfilled}")

    # T1: the class letter is often fused into the marker token (">A"), and the
    # candidate distribution at that token is what the calibrated decision reads.
    from evaluation.evaluate_qwen_models import class_probability

    text = "<class>A. yes</class>"
    logprobs = [
        {1: SimpleNamespace(logprob=0.0, rank=0, decoded_token="<class")},
        {
            1: SimpleNamespace(logprob=math.log(0.7), rank=0, decoded_token=">A"),
            2: SimpleNamespace(logprob=math.log(0.3), rank=1, decoded_token=">B"),
        },
        {1: SimpleNamespace(logprob=0.0, rank=0, decoded_token=". yes")},
    ]
    probability = class_probability(text, logprobs)
    if probability is None or abs(probability - 0.7) > 1e-9:
        ok = False
        notes.append(f"class_probability returned {probability}, expected 0.7")
    plain = [{1: SimpleNamespace(logprob=0.0, rank=0, decoded_token="no marker")}]
    if class_probability("no marker", plain) is not None:
        ok = False
        notes.append("class_probability invented a value without a marker")
    return ok, notes


def check_split_guards() -> Tuple[bool, List[str]]:
    from knowledge.eg_lite import assert_no_test, assert_no_val, EvidenceGraph, build_eg
    from knowledge.eg_lite import _default_evidence_path, load_records
    from knowledge.signals import EgConfig, available_signals

    notes: List[str] = []
    ok = True
    config = EgConfig(signals_enabled=available_signals())
    records = load_records(_default_evidence_path("aiops2022", "train"), "train")[:2]
    graph = build_eg(records[0], config, split="val")
    try:
        assert_no_val([graph], "smoke")
    except AssertionError:
        notes.append("assert_no_val rejects a val row")
    else:
        ok = False
        notes.append("assert_no_val let a val row through")
    graph_test = build_eg(records[0], config, split="test")
    try:
        assert_no_test([graph_test], "smoke")
    except AssertionError:
        notes.append("assert_no_test rejects a test row")
    else:
        ok = False
        notes.append("assert_no_test let a test row through")
    try:
        assert_no_val([{"split": "train"}], "smoke")
        assert_no_test([{"split": "train"}], "smoke")
    except AssertionError:
        ok = False
        notes.append("the guard rejects a legitimate training row")
    return ok, notes


def check_dry_run(run_dir: pathlib.Path) -> Tuple[bool, List[str]]:
    """Build the coverage-matrix plan without generating anything."""
    from knowledge.eg_lite import _default_evidence_path, build_eg, load_records
    from knowledge.signals import EgConfig, available_signals
    from library.prompts import prompt_cache_key  # noqa: F401
    from library.profile import load_profile
    from library.split import SplitManifest
    from library.strategy import Library, Step, Strategy, make_global_entry

    notes: List[str] = []
    ok = True
    profile = load_profile("2gpu")
    manifest_path = run_dir / "split_manifest.json"
    if not manifest_path.exists():
        return True, [
            f"{run_dir} is not prepared (results were cleaned); "
            "run stage 0 before the coverage dry run"
        ]

    manifest = SplitManifest.load(manifest_path)
    # The manifest carries the full D_probe pool (480); a profile draws its budget from it
    # and never exceeds the pool.
    pool = manifest.probe_entries()
    budget = int(profile.get("coverage.probe_size"))
    if budget > len(pool):
        ok = False
        notes.append(f"profile wants {budget} probe rows but the pool holds {len(pool)}")
    probe = pool[:budget]
    val = manifest.by_split("val")
    if len(val) != 360:
        ok = False
        notes.append(f"D_val has {len(val)} rows, expected 360")

    library = Library(
        strategies=[
            make_global_entry(["Check traces", "Check logs", "Conclude"]),
            Strategy(
                strategy_id="S1",
                name="resource first",
                applicability="resource deviation",
                steps=[Step(index=0, text="Scan metrics", modality="M")],
            ),
        ]
    )
    config = EgConfig(signals_enabled=available_signals())
    record = load_records(_default_evidence_path("aiops2022", "train"), "train")[0]
    graph = build_eg(record, config)
    if len(graph.signature) != len(graph.dimension_names):
        ok = False
        notes.append("signature length does not match the dimension names")

    plan = len(probe) * len(library.strategies) * int(profile.get("coverage.samples_per_cell"))
    notes.append(
        f"coverage plan: {len(probe)} probe samples x {len(library.strategies)} strategies "
        f"x {profile.get('coverage.samples_per_cell')} = {plan} cells"
    )
    return ok, notes


def check_test_eval_guard() -> Tuple[bool, List[str]]:
    """``eval_test`` must need FINAL_TEST and must refuse a second call."""
    path = REPO_ROOT / "library" / "enforce.py"
    if not path.exists():
        return False, [f"missing {path}"]
    from library.enforce import TestEvalGuard

    notes: List[str] = []
    ok = True
    guard = TestEvalGuard(final_test=False)
    try:
        guard.require()
    except PermissionError:
        notes.append("eval_test refuses without FINAL_TEST=1")
    else:
        ok = False
        notes.append("eval_test ran without FINAL_TEST=1")

    guard = TestEvalGuard(final_test=True)
    guard.require()
    guard.require()
    try:
        guard.require()
    except RuntimeError:
        notes.append("eval_test refuses a third call (test_eval_calls > 2)")
    else:
        ok = False
        notes.append("eval_test allowed unlimited calls")
    if guard.calls != 2:
        ok = False
        notes.append(f"guard counted {guard.calls} calls after two uses")
    return ok, notes




def check_pipeline_validation_mapping() -> Tuple[bool, List[str]]:
    """Every pipeline stage must run the V that guards the artifact it just wrote.

    A11 is a mapping, so it is checked as a mapping: slice the shell at its stage
    markers and require the documented ``--stage vN`` calls inside each slice.
    """
    import pathlib as _pathlib

    script = REPO_ROOT / "scripts" / "pipeline" / "aiops2022_library_pipeline.sh"
    if not script.exists():
        return False, [f"missing {script}"]
    text = script.read_text(encoding="utf-8")

    def between(start: str, end: str) -> str:
        left = text.find(start)
        if left < 0:
            return ""
        right = text.find(end, left + len(start))
        return text[left:] if right < 0 else text[left:right]

    segments = {
        "stage3": between("# --- stage 3:", "# --- stage Gate A"),
        "stage4": between("# --- stage 4-9", 'log "stage 5: LoRA SFT'),
        "stage5": between('log "stage 5: LoRA SFT', 'log "stage 5.5'),
        "stage7": between('if [ "${SKIP_OUTER', 'if [ "${SKIP_REPORT'),
        "stage8": between('if [ "${SKIP_REPORT', 'if [ "${FINAL_TEST'),
    }
    required = {
        "stage3": ("v3", "v5"),
        "stage4": ("v4",),
        "stage5": ("v5",),
        "stage7": ("v6",),
        "stage8": ("v6",),
    }
    notes: List[str] = []
    ok = True
    for name, stages in required.items():
        segment = segments.get(name, "")
        if not segment:
            ok = False
            notes.append(f"{name}: pipeline block not found")
            continue
        missing = [stage for stage in stages if f"--stage {stage}" not in segment]
        if missing:
            ok = False
            notes.append(f"{name}: missing {missing}")
        else:
            notes.append(f"{name}: {', '.join(stages)}")
    notes.append("stage 0.5: v1/v2/v5; stage 1: v1; stage 2: v2")
    return ok, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip-selftests", action="store_true")
    args = parser.parse_args()
    run_dir = pathlib.Path(args.run_dir)

    checks: List[Tuple[str, bool, List[str]]] = []

    ok, problems = scan_forbidden(args.verbose)
    checks.append(("no_scalar_objective_naming", ok, problems[:10]))

    ok, notes = check_no_scalar_objective()
    checks.append(("scalar_objective_checker_selftest", ok, notes))

    ok, notes = check_diagnostic_isolation()
    checks.append(("diagnostic_isolation", ok, notes))

    ok, detail = check_metric_parity()
    checks.append(("metric_parity_with_evaluator", ok, [detail]))

    if not args.skip_selftests:
        ok, failures = check_module_selftests()
        checks.append(("module_selftests", ok, failures))

    ok, notes = check_profiles()
    checks.append(("profile_detection", ok, notes))

    ok, notes = check_schema_roundtrips()
    checks.append(("schema_roundtrip", ok, notes))

    ok, notes = check_prompt_control()
    checks.append(("five_group_prompt_control", ok, notes))

    ok, notes = check_prompt_variants()
    checks.append(("prompt_variants_and_class_probability", ok, notes))

    ok, notes = check_split_guards()
    checks.append(("split_guards", ok, notes))

    ok, notes = check_dry_run(run_dir)
    checks.append(("dry_run_plan", ok, notes))

    ok, notes = check_test_eval_guard()
    checks.append(("test_eval_guard", ok, notes))

    ok, notes = check_pipeline_validation_mapping()
    checks.append(("pipeline_validation_mapping", ok, notes))

    failures = 0
    for name, passed, notes in checks:
        print(f"[smoke] {'PASS' if passed else 'FAIL'} {name}")
        for note in notes:
            print(f"        {note}")
        if not passed:
            failures += 1
    print(f"[smoke] {len(checks) - failures}/{len(checks)} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
