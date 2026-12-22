"""P1 knowledge layer (CPU only): necessary / discriminative rules and static checks.

This module implements the parts of P1 that do not need a model call:

``necessary(t)``
    A signal family that is present in at least ``necessary_coverage_min_abs`` of the
    ground-truth type-t windows. It is a static precondition, not a classifier.

``discriminative(t vs rest)``
    A one-dimensional EG predicate fitted on D_tr that separates type t from the other
    anomaly types with precision >= ``discriminative_precision_min_abs`` and at least
    ``support_min`` positive windows. It is the part that has to carry entity
    attribution; the current fit reports honestly when no dimension reaches the bar.

``edit check``
    An edit passes only if, for every anomaly type above ``type_share_min_abs``, its
    applicability predicate names at least one family that covers a necessary(t) rule.
    The check is static; it never calls the executor.

The rules are fitted on D_tr and audited on D_val. D_val is read for judgement only.

    python -m library.knowledge_rules --stage fit
    python -m library.knowledge_rules --stage audit
    python -m library.knowledge_rules --stage check-library
    python -m library.knowledge_rules --selftest
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK")
AIOPS2021_ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK", "JVM")
AIOPS2025_ANOMALY_TYPES = ("CPU", "MEMORY", "NETWORK", "DISK", "JVM", "CODE_ERROR", "PORT_MISCONFIG")
NEZHA_ANOMALY_TYPES = ("CPU", "NETWORK", "CODE_ERROR")
ALL_KNOWN_ANOMALY_TYPES = AIOPS2025_ANOMALY_TYPES


def _active_anomaly_types(graphs: Sequence[Any]) -> Tuple[str, ...]:
    observed = {
        str(getattr(g, "gt_type", "") or "").upper()
        for g in graphs
        if getattr(g, "gt_is_anomaly", False) and getattr(g, "gt_type", None)
    }
    if "PORT_MISCONFIG" in observed or (
        "CODE_ERROR" in observed and bool({"MEMORY", "DISK", "JVM"} & observed)
    ):
        return AIOPS2025_ANOMALY_TYPES
    if "CODE_ERROR" in observed:
        return NEZHA_ANOMALY_TYPES
    if "JVM" in observed:
        return AIOPS2021_ANOMALY_TYPES
    return ANOMALY_TYPES
FAMILY_KEYS: Dict[str, Tuple[str, ...]] = {
    "node.M.cpu": ("cpu",),
    "node.M.mem": ("mem",),
    "node.M.disk_io": ("disk",),
    "node.M.latency": ("latency", "net_lat", "root_dur", "leaf_self"),
    "node.T.err_span": ("err_span", "err_span_ratio", "err_span_count", "total_err_spans"),
    "node.T.self_time": ("self_time", "leaf_self"),
    "node.L.severity": ("severity", "kw_hits", "err_log"),
    "edge.latency": ("edge_lat", "edge", "callee_gap", "net_err", "net_retrans"),
}
# Semantically aligned primary dimensions for P1 discriminative rules. Keeping primary
# terms domain-aligned ensures rules capture causal fault signatures instead of spurious
# correlations across unrelated families.
P1_PRIMARY_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "CPU": ("p1_cpu_", "max_rel_dev_cpu", "robust_z_cpu"),
    "MEMORY": ("p1_mem_", "max_rel_dev_mem", "robust_z_mem"),
    "DISK": ("p1_disk_", "max_rel_dev_disk_io", "robust_z_disk_io"),
    "NETWORK": (
        "p1_topo_callee_gap_",
        "p1_topo_edge_dur_ms",
        "p1_topo_root_dur_ms",
        "p1_net_",
        "p1_trace_",
        "p1_total_err_spans",
        "max_edge_lat_dev",
        "robust_z_edge_lat",
    ),
    "JVM": (
        "p1_jvm_",
        "p1_log_gc_",
        "p1_log_err_kw_",
        "p1_log_jvm_",
        "p1_log_slow_",
        "p1_log_err_file",
        "p1_span_st_2",
        "p1_span_st_4",
    ),
    "CODE_ERROR": (
        "p1_code_",
        "p1_log_err_file",
        "p1_log_code_",
        "p1_log_err_sev",
        "p1_span_st_500",
        "p1_span_st_1",
        "p1_span_st_404",
        "p1_net_err_fz",
        "p1_proc_fz",
    ),
    "PORT_MISCONFIG": (
        "p1_port_",
        "p1_span_st_14",
        "p1_span_st_13",
        "p1_log_port_",
        "p1_log_net_warn",
        "p1_log_net_err",
    ),
}
P1_GUARD_DIMS: Tuple[str, ...] = (
    "p1_cpu_pos_fz",
    "p1_cpu_pos_rel",
    "p1_cpu_jump_z",
    "p1_cpu_rate_max",
    "p1_cpu_rate_jump",
    "p1_cpu_over_mem",
    "p1_cpu_over_disk",
    "p1_cpu_over_jvm",
    "p1_cpu_over_edge",
    "p1_mem_pos_fz",
    "p1_mem_pos_rel",
    "p1_mem_jump_z",
    "p1_mem_over_cpu",
    "p1_mem_over_disk",
    "p1_mem_over_jvm",
    "p1_disk_pos_fz",
    "p1_disk_pos_rel",
    "p1_disk_jump_z",
    "p1_disk_fs_fz",
    "p1_disk_sub_hits",
    "p1_disk_over_cpu",
    "p1_disk_over_mem",
    "p1_jvm_pos_fz",
    "p1_jvm_heap_fz",
    "p1_jvm_cpu_fz",
    "p1_jvm_over_cpu",
    "p1_jvm_over_mem",
    "p1_log_gc_cnt",
    "p1_net_bw_fz",
    "p1_trace_max_dur_ms",
    "p1_topo_callee_gap_ms",
    "p1_topo_callee_gap_quiet",
    "p1_net_err_fz",
    "p1_net_timeout_fz",
    "p1_net_edge_gap",
    "p1_net_edge_gap_jump",
    "p1_net_edge_src_max",
    "p1_net_edge_src_jump",
    "p1_net_cli_srv_gap",
    "p1_proc_fz",
    "p1_jvm_sig",
    "p1_code_sig",
    "p1_code_sr_present",
    "p1_code_sr_deficit",
    "p1_code_sr_drop",
    "p1_port_sig",
    "p1_log_err_sev",
    "p1_log_warn_sev",
    "p1_log_net_err",
    "p1_log_net_warn",
    "p1_log_err_file",
    "p1_log_err_file_sev_err",
    "p1_log_slow_file",
    "p1_log_jvm_kw",
    "p1_log_port_kw",
    "p1_log_code_kw",
    "p1_log_dns_kw",
    "p1_span_st_500",
    "p1_span_st_1",
    "p1_span_st_2",
    "p1_span_st_4",
    "p1_span_st_13",
    "p1_span_st_14",
    "p1_span_err_total",
)
EVIDENCE_TOKEN = re.compile(r"\b([MLT]\d+)\b")
VERIFY_TAG = re.compile(r"(?is)\[Verify\]")
PREDICATE_DIMENSION = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<=|>=|<|>|==|=)"
)


def _default_config() -> Dict[str, float]:
    return {
        "necessary_coverage_min_abs": 0.95,
        "discriminative_precision_min_abs": 0.80,
        "support_min": 10,
        "type_share_min_abs": 0.10,
        "max_discriminative_per_type": 2,
        "threshold_grid": 9,
    }


def _config(profile: Any) -> Dict[str, float]:
    values = _default_config()
    section = profile.section("p1") if profile is not None else {}
    for key in values:
        if key in section and section[key] is not None:
            values[key] = section[key]
    values["support_min"] = int(values["support_min"])
    values["max_discriminative_per_type"] = int(values["max_discriminative_per_type"])
    values["threshold_grid"] = int(values["threshold_grid"])
    return values


def load_graphs(run_dir: pathlib.Path) -> List[Any]:
    from knowledge.eg_lite import load_eg_split
    from library.split import SplitManifest

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    return load_eg_split(run_dir / "eg.jsonl", manifest)


def type_share(graphs: Sequence[Any]) -> Dict[str, float]:
    counts = Counter(
        graph.gt_type for graph in graphs if graph.gt_is_anomaly and graph.gt_type
    )
    total = sum(counts.values())
    active = _active_anomaly_types(graphs)
    return {
        label: round(counts.get(label, 0) / max(total, 1), 6)
        for label in active
    }


def _members(graphs: Sequence[Any], split: str, label: Optional[str] = None) -> List[Any]:
    rows = [graph for graph in graphs if graph.split == split and graph.gt_is_anomaly]
    if label is not None:
        rows = [graph for graph in rows if graph.gt_type == label]
    return rows


def _family_present(graph: Any, family: str) -> bool:
    signal = (graph.signals or {}).get(family) or {}
    return bool(signal.get("present")) and bool(signal.get("evidence_ids"))


def fit_necessary(
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> List[Any]:
    """One rule per family present in >= coverage of a type's D_tr windows."""
    from library.rules import Rule

    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    min_coverage = float(config["necessary_coverage_min_abs"])
    families = sorted(
        {family for graph in graphs for family in (graph.signals or {})}
    )
    rules: List[Any] = []
    for label in _active_anomaly_types(graphs):
        if share.get(label, 0.0) < min_share:
            continue
        members = _members(graphs, "train", label)
        if not members:
            continue
        for family in families:
            coverage = sum(1 for graph in members if _family_present(graph, family)) / len(members)
            if coverage < min_coverage:
                continue
            rules.append(
                Rule(
                    rule_id=f"NEC_{label}_{re.sub(r'[^A-Za-z0-9]+', '_', family)}",
                    role="necessary",
                    text=(
                        f"{label}: {family} is present in {coverage:.3f} of D_tr "
                        f"windows (>= {min_coverage})"
                    ),
                    anomaly_type=label,
                    required_signals=[family],
                    coverage=round(coverage, 4),
                    support=len(members),
                    source="fit_necessary",
                    admitted=True,
                )
            )
    return rules


def _graph_features(graph: Any) -> Tuple[List[float], List[str]]:
    """Combined P0 signature and P1 entity/topology features in stable column order."""
    values = [float(v) for v in (getattr(graph, "signature", None) or ())]
    names = list(getattr(graph, "dimension_names", None) or ())
    p1 = getattr(graph, "p1_features", None) or {}
    if p1:
        for key in sorted(p1):
            names.append(str(key))
            values.append(float(p1[key]))
    return values, names


def _thresholds(values: Sequence[float], grid: int) -> List[float]:
    ordered = sorted(set(float(value) for value in values))
    if len(ordered) < 2:
        return []
    picks = []
    for step in range(1, grid + 1):
        index = int(step * (len(ordered) - 1) / (grid + 1))
        picks.append(ordered[index])
    return sorted(set(round(value, 8) for value in picks))


def _pos_quantiles(values: Sequence[float], quantiles: Sequence[float]) -> List[float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return []
    picks = []
    for q in quantiles:
        idx = min(len(ordered) - 1, max(0, int(q * len(ordered))))
        picks.append(round(ordered[idx], 6))
    return sorted(set(picks))


def _stratified_folds(rows: Sequence[Any], n_folds: int = 5) -> List[set]:
    by_label: Dict[str, List[int]] = {}
    for idx, graph in enumerate(rows):
        key = graph.gt_type if (graph.gt_is_anomaly and graph.gt_type) else "NORMAL"
        by_label.setdefault(key, []).append(idx)
    folds: List[set] = [set() for _ in range(n_folds)]
    for indices in by_label.values():
        for pos, idx in enumerate(indices):
            folds[pos % n_folds].add(idx)
    return folds


def _eval_conditions(
    conds: Sequence[Mapping[str, Any]],
    feat_rows: Sequence[Mapping[str, float]],
    indices: Iterable[int],
) -> List[bool]:
    out: List[bool] = []
    for idx in indices:
        row = feat_rows[idx]
        ok = True
        for cond in conds:
            val = row.get(str(cond["dimension"]))
            if val is None or not _satisfies(val, str(cond["op"]), float(cond["value"])):
                ok = False
                break
        out.append(ok)
    return out


def _oof_precision_and_tp(
    cond_specs: Sequence[Tuple[str, str, float]],
    train: Sequence[Any],
    feat_rows: Sequence[Mapping[str, float]],
    label: str,
    folds: Sequence[set],
) -> Tuple[float, int, int]:
    """5-fold stratified OOF evaluation inside D_tr (thresholds refitted per fold)."""
    total_tp = 0
    total_fp = 0
    n = len(train)
    for val_set in folds:
        tr_pos = [i for i in range(n) if i not in val_set and train[i].gt_type == label]
        if not tr_pos:
            continue
        fold_conds = []
        for dim, op, quantile in cond_specs:
            vals = sorted(feat_rows[i].get(dim, 0.0) for i in tr_pos)
            thr = vals[min(len(vals) - 1, max(0, int(quantile * len(vals))))]
            fold_conds.append({"dimension": dim, "op": op, "value": thr})
        for idx in val_set:
            row = feat_rows[idx]
            hit = all(
                _satisfies(row.get(c["dimension"], 0.0), c["op"], c["value"])
                for c in fold_conds
            )
            if not hit:
                continue
            if train[idx].gt_type == label:
                total_tp += 1
            else:
                total_fp += 1
    oof_prec = total_tp / max(total_tp + total_fp, 1)
    return oof_prec, total_tp, total_fp


def fit_discriminative(
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> List[Any]:
    """1-term and 2-term composite EG/P1 predicates for type t vs ALL non-t (incl. NORMAL).

    Optimizes against all non-t windows (including NORMAL) so D_tr fit matches the D_val
    audit definition, and uses 5-fold stratified OOF inside D_tr when sample counts allow
    so rules generalize cleanly to D_val.
    """
    from library.rules import Rule

    train = [graph for graph in graphs if graph.split == "train"]
    share = type_share(train)
    min_share = float(config["type_share_min_abs"])
    min_precision = float(config["discriminative_precision_min_abs"])
    support_min = int(config["support_min"])
    grid = int(config["threshold_grid"])
    max_per_type = int(config["max_discriminative_per_type"])
    if not train:
        return []

    feat_rows: List[Dict[str, float]] = []
    all_dims: List[str] = []
    for idx, graph in enumerate(train):
        vals, names = _graph_features(graph)
        if idx == 0:
            all_dims = list(names)
        feat_rows.append(dict(zip(names, vals)))

    has_p1 = any(name.startswith("p1_") for name in all_dims)
    folds = _stratified_folds(train, n_folds=5)
    rules: List[Any] = []

    for label in _active_anomaly_types(train):
        if share.get(label, 0.0) < min_share:
            continue
        pos_idx = [i for i, g in enumerate(train) if g.gt_type == label]
        neg_idx = [i for i, g in enumerate(train) if g.gt_type != label]
        if len(pos_idx) < support_min or not neg_idx:
            continue

        # Require enough D_tr support so D_val (1/4 size) reliably clears support_min.
        use_oof = has_p1 and len(pos_idx) >= 40
        train_support_min = max(support_min, 40) if use_oof else support_min

        if has_p1:
            prefixes = P1_PRIMARY_PREFIXES.get(label, ())
            primary_dims = [
                d for d in all_dims if any(d.startswith(pref) for pref in prefixes)
            ]
            guard_dims = [d for d in P1_GUARD_DIMS if d in all_dims]
        else:
            primary_dims = list(all_dims)
            guard_dims = []

        # Each candidate: (oof_prec, oof_tp, full_prec, full_tp, full_fp, conditions)
        candidates: List[Tuple[float, int, float, int, int, List[Dict[str, Any]]]] = []
        q_grid = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84)

        # 1. Single-term predicates
        for dim in primary_dims:
            if use_oof:
                pos_vals = sorted(feat_rows[i].get(dim, 0.0) for i in pos_idx)
                for q in q_grid:
                    thr = round(pos_vals[min(len(pos_vals) - 1, int(q * len(pos_vals)))], 6)
                    if thr <= 0.0 and not ("_over_" in dim):
                        continue
                    tp = sum(1 for i in pos_idx if feat_rows[i].get(dim, 0.0) >= thr)
                    if tp < train_support_min:
                        continue
                    fp = sum(1 for i in neg_idx if feat_rows[i].get(dim, 0.0) >= thr)
                    prec = tp / max(tp + fp, 1)
                    if prec < min_precision:
                        continue
                    oof_prec, oof_tp, _ = _oof_precision_and_tp(
                        [(dim, ">=", q)], train, feat_rows, label, folds
                    )
                    if oof_prec < min_precision or oof_tp < train_support_min:
                        continue
                    candidates.append(
                        (
                            oof_prec,
                            oof_tp,
                            prec,
                            tp,
                            fp,
                            [{"dimension": dim, "op": ">=", "value": thr}],
                        )
                    )
            else:
                values = [feat_rows[i].get(dim, 0.0) for i in range(len(train))]
                for threshold in _thresholds(values, grid):
                    for op in (">", "<="):
                        tp = sum(
                            1
                            for i in pos_idx
                            if _satisfies(feat_rows[i].get(dim, 0.0), op, threshold)
                        )
                        if tp < train_support_min:
                            continue
                        fp = sum(
                            1
                            for i in neg_idx
                            if _satisfies(feat_rows[i].get(dim, 0.0), op, threshold)
                        )
                        prec = tp / max(tp + fp, 1)
                        if prec < min_precision:
                            continue
                        if tp == len(pos_idx) and fp == len(neg_idx):
                            continue
                        candidates.append(
                            (
                                prec,
                                tp,
                                prec,
                                tp,
                                fp,
                                [{"dimension": dim, "op": op, "value": threshold}],
                            )
                        )

        # 2. Composite 2-term predicates (primary >= t1 AND guard op2 t2)
        if use_oof and guard_dims:
            q1_grid = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)
            for dim1 in primary_dims:
                pos_vals1 = sorted(feat_rows[i].get(dim1, 0.0) for i in pos_idx)
                for q1 in q1_grid:
                    t1 = round(pos_vals1[min(len(pos_vals1) - 1, int(q1 * len(pos_vals1)))], 6)
                    if t1 <= 0.0 and not ("_over_" in dim1):
                        continue
                    sub_pos = [i for i in pos_idx if feat_rows[i].get(dim1, 0.0) >= t1]
                    if len(sub_pos) < train_support_min:
                        continue
                    sub_neg = [i for i in neg_idx if feat_rows[i].get(dim1, 0.0) >= t1]
                    for dim2 in guard_dims:
                        if dim2 == dim1:
                            continue
                        pos_vals2 = sorted(feat_rows[i].get(dim2, 0.0) for i in pos_idx)
                        for op2, q2_list in ((">=", (0.20, 0.35, 0.50)), ("<=", (0.75, 0.85, 0.92))):
                            for q2 in q2_list:
                                t2 = round(pos_vals2[min(len(pos_vals2) - 1, int(q2 * len(pos_vals2)))], 6)
                                if op2 == ">=" and t2 <= 0.0 and not ("_over_" in dim2):
                                    continue
                                tp = sum(
                                    1
                                    for i in sub_pos
                                    if _satisfies(feat_rows[i].get(dim2, 0.0), op2, t2)
                                )
                                if tp < train_support_min:
                                    continue
                                fp = sum(
                                    1
                                    for i in sub_neg
                                    if _satisfies(feat_rows[i].get(dim2, 0.0), op2, t2)
                                )
                                prec = tp / max(tp + fp, 1)
                                # Require meaningful precision margin over 1-term floor
                                if prec < min_precision + 0.04:
                                    continue
                                oof_prec, oof_tp, _ = _oof_precision_and_tp(
                                    [(dim1, ">=", q1), (dim2, op2, q2)],
                                    train,
                                    feat_rows,
                                    label,
                                    folds,
                                )
                                if oof_prec < min_precision + 0.04 or oof_tp < train_support_min:
                                    continue
                                candidates.append(
                                    (
                                        oof_prec,
                                        oof_tp,
                                        prec,
                                        tp,
                                        fp,
                                        [
                                            {"dimension": dim1, "op": ">=", "value": t1},
                                            {"dimension": dim2, "op": op2, "value": t2},
                                        ],
                                    )
                                )

        # Rank rules: prefer strong OOF precision (>= 0.85) with large OOF support,
        # breaking ties by OOF precision and simpler (1-term) predicates.
        candidates.sort(
            key=lambda item: (
                1 if item[0] >= min_precision + 0.05 else 0,
                item[1],
                round(item[0], 4),
                -len(item[5]),
            ),
            reverse=True,
        )
        chosen: List[Tuple[float, int, float, int, int, List[Dict[str, Any]]]] = []
        used_primary: set = set()
        for item in candidates:
            primary = str(item[5][0]["dimension"])
            if primary in used_primary:
                continue
            used_primary.add(primary)
            chosen.append(item)
            if len(chosen) >= max_per_type:
                break

        for rank, (oof_prec, oof_tp, prec, tp, fp, conds) in enumerate(chosen, start=1):
            cond_text = " AND ".join(
                f"{c['dimension']} {c['op']} {float(c['value']):.4f}" for c in conds
            )
            rules.append(
                Rule(
                    rule_id=f"DIS_{label}_{rank}",
                    role="discriminative",
                    text=(
                        f"{label} vs rest (incl. NORMAL): {cond_text} "
                        f"(D_tr prec {prec:.3f}, sup {tp}, FP {fp}; "
                        f"5-fold OOF prec {oof_prec:.3f}, sup {oof_tp})"
                    ),
                    conditions=conds,
                    anomaly_type=label,
                    precision=round(prec, 4),
                    support=tp,
                    coverage=round(tp / max(len(pos_idx), 1), 4),
                    source="fit_discriminative",
                    admitted=True,
                )
            )
    return rules


def _satisfies(value: float, op: str, threshold: float) -> bool:
    if op == ">":
        return value > threshold
    if op == "<=":
        return value <= threshold
    if op == ">=":
        return value >= threshold
    if op == "<":
        return value < threshold
    raise ValueError(f"unsupported op {op!r}")


def audit_rules(
    rules: Sequence[Any],
    graphs: Sequence[Any],
    split: str,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate necessary coverage and discriminative precision on one split."""
    rows = [graph for graph in graphs if graph.split == split]
    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    min_coverage = float(config["necessary_coverage_min_abs"])
    min_precision = float(config["discriminative_precision_min_abs"])
    support_min = int(config["support_min"])
    out = []
    for rule in rules:
        if rule.role == "necessary" and rule.anomaly_type:
            if share.get(rule.anomaly_type, 0.0) < min_share:
                continue
            members = [
                graph
                for graph in rows
                if graph.gt_is_anomaly and graph.gt_type == rule.anomaly_type
            ]
            coverage = (
                sum(
                    1
                    for graph in members
                    if any(_family_present(graph, family) for family in rule.required_signals)
                )
                / max(len(members), 1)
            )
            passed = coverage >= min_coverage
            out.append(
                {
                    "rule_id": rule.rule_id,
                    "role": rule.role,
                    "anomaly_type": rule.anomaly_type,
                    "required_signals": rule.required_signals,
                    "support": len(members),
                    "coverage": round(coverage, 4),
                    "pass": passed,
                }
            )
        elif rule.role == "discriminative" and rule.anomaly_type:
            triggered = [graph for graph in rows if _rule_triggers(rule, graph)]
            tp = sum(
                1 for graph in triggered if graph.gt_is_anomaly and graph.gt_type == rule.anomaly_type
            )
            precision = tp / max(len(triggered), 1)
            passed = precision >= min_precision and tp >= support_min
            out.append(
                {
                    "rule_id": rule.rule_id,
                    "role": rule.role,
                    "anomaly_type": rule.anomaly_type,
                    "conditions": rule.conditions,
                    "triggered": len(triggered),
                    "support": tp,
                    "precision": round(precision, 4),
                    "coverage": round(
                        tp
                        / max(
                            sum(
                                1
                                for graph in rows
                                if graph.gt_is_anomaly
                                and graph.gt_type == rule.anomaly_type
                            ),
                            1,
                        ),
                        4,
                    ),
                    "pass": passed,
                }
            )
    major_types = [
        label for label in _active_anomaly_types(graphs) if share.get(label, 0.0) >= min_share
    ]
    nec_rows = [row for row in out if row["role"] == "necessary"]
    dis_rows = [row for row in out if row["role"] == "discriminative"]
    nec_covered_types = sorted(
        {row["anomaly_type"] for row in nec_rows if row["pass"]}
    )
    dis_covered_types = sorted(
        {row["anomaly_type"] for row in dis_rows if row["pass"]}
    )
    necessary_gate_pass = bool(nec_rows) and all(r["pass"] for r in nec_rows) and (
        set(major_types).issubset(set(nec_covered_types))
    )
    discriminative_gate_pass = bool(dis_rows) and all(r["pass"] for r in dis_rows) and (
        set(major_types).issubset(set(dis_covered_types))
    )
    return {
        "split": split,
        "n_rows": len(rows),
        "rows": out,
        "n_pass": sum(1 for row in out if row["pass"]),
        "n_rules": len(out),
        "major_types": major_types,
        "necessary_covered_types": nec_covered_types,
        "discriminative_covered_types": dis_covered_types,
        "necessary_gate_pass": necessary_gate_pass,
        "discriminative_gate_pass": discriminative_gate_pass,
        "gate_passed": necessary_gate_pass and discriminative_gate_pass,
    }


def _rule_triggers(rule: Any, graph: Any) -> bool:
    if not rule.conditions:
        return False
    try:
        values, names = _graph_features(graph)
        return bool(rule.check(values, names))
    except (KeyError, ValueError):
        return False


def dimension_family(name: str) -> Optional[str]:
    lowered = name.lower()
    for family, keys in FAMILY_KEYS.items():
        if any(key in lowered for key in keys):
            return family
    return None


def strategy_families(strategy: Any) -> set:
    """Families named by applicability predicate, applicability text, and step texts."""
    families = set()
    predicate = str(getattr(strategy, "applicability_pred", "") or "")
    for dimension in PREDICATE_DIMENSION.findall(predicate):
        family = dimension_family(dimension)
        if family:
            families.add(family)
    step_texts = " ".join(
        str(getattr(step, "text", "") or "") for step in (getattr(strategy, "steps", None) or ())
    )
    combined_text = (
        f"{getattr(strategy, 'applicability', '') or ''} {step_texts}".lower()
    )
    for family, keys in FAMILY_KEYS.items():
        if any(key in combined_text for key in keys):
            families.add(family)
    return families


def static_edit_check(
    library: Any,
    rules: Sequence[Any],
    graphs: Sequence[Any],
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    """Check that each strategy covers necessary(t) for its target type(s).

    For typed hypothesis strategies (``target_type in ANOMALY_TYPES``), only that
    strategy's own target type is required. Untyped strategies and ``NORMAL`` confirm
    coverage across every major type (share >= ``type_share_min_abs``).
    """
    share = type_share([g for g in graphs if g.split == "train"])
    min_share = float(config["type_share_min_abs"])
    necessary = [rule for rule in rules if rule.role == "necessary"]
    rows = []
    for strategy in library.strategies:
        families = strategy_families(strategy)
        target = str(getattr(strategy, "target_type", "") or "").upper()
        if target in ALL_KNOWN_ANOMALY_TYPES:
            required_labels: Sequence[str] = (target,)
        else:
            required_labels = tuple(
                label for label in _active_anomaly_types(graphs) if share.get(label, 0.0) >= min_share
            )
        missing = []
        for label in required_labels:
            type_rules = [rule for rule in necessary if rule.anomaly_type == label]
            if not type_rules:
                continue
            covered = any(set(rule.required_signals) & families for rule in type_rules)
            if not covered:
                missing.append(label)
        rows.append(
            {
                "strategy_id": strategy.strategy_id,
                "target_type": target or None,
                "families": sorted(families),
                "missing_types": missing,
                "pass": not missing,
            }
        )
    return {"rows": rows, "n_pass": sum(1 for row in rows if row["pass"]), "n": len(rows)}


def static_target_check(
    output: str,
    graph: Any,
    rules: Sequence[Any],
) -> List[str]:
    """B-class static subset: a type claim must cite the necessary family's evidence."""
    type_match = re.search(r"(?is)<type>\s*([^<>\n]+?)\s*</type>", output or "")
    if not type_match:
        return ["no <type> tag"]
    claimed = type_match.group(1).strip().upper()
    if claimed not in ALL_KNOWN_ANOMALY_TYPES:
        return []
    cited = set(EVIDENCE_TOKEN.findall(output or ""))
    cited_families = set()
    for family, signal in (graph.signals or {}).items():
        if cited & set(signal.get("evidence_ids") or []):
            cited_families.add(family)
    # Also credit P1 entity-aligned evidence IDs for the claimed type.
    p1_ent = (getattr(graph, "p1_entities", None) or {}).get(claimed) or {}
    p1_ids = {
        str(p1_ent.get(k) or "")
        for k in ("evidence_id", "callee_gap_row", "edge_lat_id", "net_err_id")
        if p1_ent.get(k)
    }
    if cited & p1_ids:
        return []
    type_rules = [
        rule
        for rule in rules
        if rule.role == "necessary" and rule.anomaly_type == claimed
    ]
    if type_rules and not any(
        set(rule.required_signals) & cited_families for rule in type_rules
    ):
        return [
            f"{claimed} target does not cite any necessary family "
            f"({sorted({family for rule in type_rules for family in rule.required_signals})})"
        ]
    return []


def render_execution_card(
    graph: Any,
    rules: Sequence[Any],
    router_probs: Optional[Mapping[str, float]] = None,
) -> str:
    """Factual P1 execution card for one window (uses zero GT labels).

    Evaluates fitted P1 discriminative rules on the window's EG + entity/topology features
    and prints the fired checks, attributed entity IDs, and (when provided) the
    out-of-sample 47-d P1 router posterior so the executor can calibrate its ``[Select]``
    and ``[Verify]`` steps in ``self`` mode without forced prefill.
    """
    known = (
        set(getattr(graph, "metric_ids", None) or ())
        | set(getattr(graph, "log_ids", None) or ())
        | set(getattr(graph, "span_ids", None) or ())
    )
    fired: List[str] = []
    p1_ent = getattr(graph, "p1_entities", None) or {}
    for rule in rules:
        if rule.role != "discriminative" or not rule.admitted:
            continue
        if not _rule_triggers(rule, graph):
            continue
        atype = str(rule.anomaly_type or "")
        info = p1_ent.get(atype) or {}
        entity = str(info.get("entity") or "")
        ev_id = str(info.get("evidence_id") or "")
        id_str = f" [{ev_id}]" if (ev_id and (not known or ev_id in known)) else ""
        ent_str = f" entity={entity}{id_str}" if entity else id_str
        cond_str = " & ".join(
            f"{c['dimension']}{c['op']}{float(c['value']):.2f}"
            for c in (rule.conditions or [])
        )
        fired.append(f"- {rule.rule_id} ({atype}, P={rule.precision}): {cond_str}{ent_str}")

    lines = ["### P1 Verification Card (rule checks on this window)"]
    if router_probs:
        ranked = sorted(
            ((str(k), float(v)) for k, v in router_probs.items()),
            key=lambda item: (-item[1], item[0]),
        )
        if ranked:
            top1_id, top1_p = ranked[0]
            top2_part = (
                f", top2={ranked[1][0]} ({ranked[1][1]:.2f})"
                if len(ranked) > 1
                else ""
            )
            probs_str = ", ".join(f"{sid}={prob:.2f}" for sid, prob in ranked[:8])
            lines.append(
                f"- p1-router (EG+P1 posterior): top1={top1_id} ({top1_p:.2f})"
                f"{top2_part}; probs: {probs_str}"
            )
    if fired:
        lines.extend(fired)
    else:
        lines.append("- no high-precision discriminative rule fired (check whether metrics and trace latency remain within baseline -> NORMAL or weak anomaly)")
    topo = p1_ent.get("topology") or {}
    net_info = p1_ent.get("NETWORK") or {}
    root_ms = float(topo.get("max_root_dur_ms", 0.0))
    gap_ms = float(net_info.get("callee_gap_ms", 0.0))
    gap_edge = str(net_info.get("callee_gap_edge") or "")
    gap_row = str(net_info.get("callee_gap_row") or "")
    if root_ms > 0.0 or gap_ms > 0.0:
        row_tag = f" [{gap_row}]" if (gap_row and (not known or gap_row in known)) else ""
        edge_part = f"; callee_of_gap({gap_edge})={gap_ms:.1f}ms{row_tag}" if gap_edge else ""
        lines.append(f"- topology: on_lat_path root={root_ms:.1f}ms{edge_part}")
    return "\n".join(lines)


def check_faithfulness(
    output: str,
    graph: Any,
    rules: Sequence[Any],
    require_verify: bool = False,
) -> List[str]:
    """B-class faithfulness check (Implement.md §6).

    Checks:
    1. Cited evidence IDs exist in the window and cover ``necessary(claimed)`` or P1 entity IDs.
    2. Every cited ``[M/L/T]`` token actually exists in the window's evidence.
    3. Contradiction check: if a claimed anomaly type has zero observed positive signal in P1
       while a different type's discriminative rule fired, flag an ungrounded type claim.
    4. Optional ``[Verify]`` tag check when P1 verify mode is enabled.
    """
    errors: List[str] = []
    text = output or ""
    if require_verify and not VERIFY_TAG.search(text):
        errors.append("missing [Verify] block in P1 mode")

    known = (
        set(getattr(graph, "metric_ids", None) or ())
        | set(getattr(graph, "log_ids", None) or ())
        | set(getattr(graph, "span_ids", None) or ())
    )
    cited = set(EVIDENCE_TOKEN.findall(text))
    if known:
        fabricated = sorted(cited - known)
        if fabricated:
            errors.append(f"fabricated evidence ids: {fabricated[:5]}")

    errors.extend(static_target_check(text, graph, rules))

    type_match = re.search(r"(?is)<type>\s*([^<>\n]+?)\s*</type>", text)
    claimed = type_match.group(1).strip().upper() if type_match else ""
    if claimed in ALL_KNOWN_ANOMALY_TYPES:
        fired_types = {
            str(rule.anomaly_type)
            for rule in rules
            if rule.role == "discriminative" and rule.admitted and _rule_triggers(rule, graph)
        }
        p1_feats = getattr(graph, "p1_features", None) or {}
        own_signal_key = {
            "CPU": "p1_cpu_pos_fz",
            "MEMORY": "p1_mem_pos_fz",
            "DISK": "p1_disk_pos_fz",
            "NETWORK": "p1_net_bw_fz" if "p1_net_bw_fz" in p1_feats else "p1_topo_callee_gap_ms",
            "JVM": "p1_jvm_pos_fz" if "p1_jvm_pos_fz" in p1_feats else "p1_jvm_sig",
            "CODE_ERROR": "p1_code_sig",
            "PORT_MISCONFIG": "p1_port_sig",
        }[claimed]
        own_val = float(p1_feats.get(own_signal_key, 1.0)) if p1_feats else 1.0
        if claimed == "JVM" and p1_feats:
            own_val = max(
                own_val,
                float(p1_feats.get("p1_log_gc_cnt", 0.0)),
                float(p1_feats.get("p1_jvm_sig", 0.0)),
            )
        elif claimed == "CODE_ERROR" and p1_feats:
            own_val = max(
                own_val,
                float(p1_feats.get("p1_net_err_fz", 0.0)),
                float(p1_feats.get("p1_proc_fz", 0.0)),
                float(p1_feats.get("p1_log_net_err", 0.0)),
            )
        elif claimed == "PORT_MISCONFIG" and p1_feats:
            own_val = max(
                own_val,
                float(p1_feats.get("p1_log_net_err", 0.0)),
                float(p1_feats.get("p1_span_st_14", 0.0)),
            )
        if fired_types and claimed not in fired_types and own_val <= 1.0:
            errors.append(
                f"faithfulness contradiction: claimed {claimed} ({own_signal_key}={own_val:.2f}) "
                f"while discriminative rules fired for {sorted(fired_types)}"
            )
    return errors


def render(rules: Sequence[Any], audit: Optional[Mapping[str, Any]] = None) -> str:
    lines = ["# P1 knowledge rules", ""]
    lines.append(f"- rules: {len(rules)}")
    lines.append("")
    lines.append("| rule | role | type | condition | coverage | precision | support |")
    lines.append("|---|---|---|---|---|---|---|")
    for rule in rules:
        condition = rule.text if rule.role == "necessary" else json.dumps(
            rule.conditions, ensure_ascii=False
        )
        lines.append(
            f"| {rule.rule_id} | {rule.role} | {rule.anomaly_type} | {condition} | "
            f"{rule.coverage} | {rule.precision} | {rule.support} |"
        )
    lines.append("")
    if audit:
        lines.append(f"## Audit on {audit['split']}")
        lines.append("")
        lines.append(f"- pass: {audit['n_pass']}/{audit['n_rules']}")
        if "gate_passed" in audit:
            lines.append(
                f"- P1 CPU rule gate: **{'PASS' if audit['gate_passed'] else 'FAIL'}** "
                f"(necessary={audit.get('necessary_covered_types')}, "
                f"discriminative={audit.get('discriminative_covered_types')})"
            )
        lines.append("")
        lines.append("| rule | type | coverage | precision | support | pass |")
        lines.append("|---|---|---|---|---|---|")
        for row in audit["rows"]:
            lines.append(
                f"| {row['rule_id']} | {row['anomaly_type']} | {row.get('coverage')} | "
                f"{row.get('precision')} | {row.get('support')} | {row['pass']} |"
            )
        lines.append("")
    return "\n".join(lines)


def run_fit(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet

    graphs = load_graphs(run_dir)
    config = _config(profile)
    rules = fit_necessary(graphs, config) + fit_discriminative(graphs, config)
    dims = _graph_features(graphs[0])[1] if graphs else []
    ruleset = RuleSet(
        rules=rules,
        dimensions=dims,
    )
    ruleset.save(run_dir / "knowledge_rules.json")
    (run_dir / "knowledge_rules.md").write_text(
        render(rules, None) + "\n", encoding="utf-8"
    )
    print(
        f"[p1] fitted {len(rules)} rules "
        f"(necessary={sum(1 for r in rules if r.role == 'necessary')}, "
        f"discriminative={sum(1 for r in rules if r.role == 'discriminative')})"
    )
    print(f"[p1] wrote {run_dir / 'knowledge_rules.json'}")
    return {"n": len(rules), "rules": [r.rule_id for r in rules]}


def run_audit(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet

    path = run_dir / "knowledge_rules.json"
    if not path.exists():
        raise SystemExit(
            f"[p1] missing {path}\n"
            f"fix: python -m library.knowledge_rules --stage fit --run-dir {run_dir}"
        )
    rules = RuleSet.load(path).rules
    graphs = load_graphs(run_dir)
    config = _config(profile)
    audit = audit_rules(rules, graphs, "val", config)
    audit["type_share_train"] = type_share([g for g in graphs if g.split == "train"])
    (run_dir / "knowledge_rules_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "knowledge_rules_audit.md").write_text(
        render(rules, audit) + "\n", encoding="utf-8"
    )
    print(
        f"[p1] audit on D_val: {audit['n_pass']}/{audit['n_rules']} pass "
        f"(gate_passed={audit.get('gate_passed')}, "
        f"discriminative_types={audit.get('discriminative_covered_types')})"
    )
    print(f"[p1] wrote {run_dir / 'knowledge_rules_audit.md'}")
    return audit


def run_check_library(run_dir: pathlib.Path, profile: Any) -> Dict[str, Any]:
    from library.rules import RuleSet
    from library.strategy import Library

    rules_path = run_dir / "knowledge_rules.json"
    if not rules_path.exists():
        raise SystemExit(
            f"[p1] missing {rules_path}\n"
            f"fix: python -m library.knowledge_rules --stage fit --run-dir {run_dir}"
        )
    rules = RuleSet.load(rules_path).rules
    graphs = load_graphs(run_dir)
    library = Library.load(_latest_library(run_dir))
    payload = static_edit_check(library, rules, graphs, _config(profile))
    payload["library_hash"] = library.hash()
    (run_dir / "knowledge_rules_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[p1] edit check: {payload['n_pass']}/{payload['n']} strategies pass")
    return payload


def _latest_library(run_dir: pathlib.Path) -> pathlib.Path:
    from library.build_sft_targets import latest_library

    return latest_library(run_dir)


def selftest() -> int:
    """Synthetic graphs: one necessary family, one discriminative dimension."""
    from types import SimpleNamespace

    from library.rules import RuleSet

    def graph(sample_id: str, split: str, label: Optional[str], value: float):
        return SimpleNamespace(
            sample_id=sample_id,
            split=split,
            gt_is_anomaly=label is not None,
            gt_type=label,
            dimension_names=["dim_a", "dim_b"],
            signature=[value, 0.0],
            signals={
                "node.M.cpu": {
                    "present": label == "CPU",
                    "evidence_ids": ["M00"] if label == "CPU" else [],
                },
                "node.M.mem": {
                    "present": label == "MEMORY",
                    "evidence_ids": ["M01"] if label == "MEMORY" else [],
                },
            },
        )

    graphs = []
    for index in range(20):
        graphs.append(graph(f"c{index}", "train", "CPU", 2.0))
        graphs.append(graph(f"m{index}", "train", "MEMORY", 0.0))
    for index in range(5):
        graphs.append(graph(f"cv{index}", "val", "CPU", 2.0))
        graphs.append(graph(f"mv{index}", "val", "MEMORY", 0.0))
    config = _config(None)
    necessary = fit_necessary(graphs, config)
    assert any(rule.required_signals == ["node.M.cpu"] for rule in necessary), necessary
    discriminative = fit_discriminative(graphs, config)
    assert discriminative, "a perfectly separable dimension must fit"
    audit = audit_rules(necessary + discriminative, graphs, "val", config)
    assert audit["n_rules"] >= 2
    rules = RuleSet(rules=necessary + discriminative, dimensions=["dim_a", "dim_b"])
    clone = RuleSet.from_dict(json.loads(json.dumps(rules.to_dict())))
    assert clone.rules[0].anomaly_type in ANOMALY_TYPES
    assert dimension_family("robust_z_mem") == "node.M.mem"
    print("library.knowledge_rules selftest: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--stage", default="fit", choices=("fit", "audit", "check-library"))
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    from library.profile import load_profile

    profile = load_profile(args.profile)
    run_dir = pathlib.Path(args.run_dir)
    if args.stage == "fit":
        run_fit(run_dir, profile)
    elif args.stage == "audit":
        run_audit(run_dir, profile)
    else:
        run_check_library(run_dir, profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())
