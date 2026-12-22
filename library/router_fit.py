"""Fit and freeze the router on D_probe, then pick R0.

Everything here reads D_probe only: ``load_coverage(..., allow_val=False)`` refuses a
matrix row tagged ``val``, and the EG signatures come from ``eg.jsonl`` for the probe
sample ids. R0 is chosen and frozen before any D_val number is looked at, because the
H1 threshold of +0.05 can be manufactured by picking a weak R0 after the fact.

    python -m library.router_fit --run-dir results/lib/r0
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# Raw trace-duration jitter features without per-metric baseline normalization.
# Sensitive to train-vs-test NORMAL selection shift (+24.78 sigma on aiops2022);
# dropping them removes low-signal NORMAL false positives while preserving recall.
UNANCHORED_TRACE_DUR_DIMS: Tuple[str, ...] = (
    "max_self_time_ratio",
    "p1_topo_edge_dur_ms",
    "p1_topo_root_dur_ms",
    "p1_topo_leaf_self_ms",
)


def load_signatures(
    path: pathlib.Path,
    include_p1: bool = False,
    exclude_dims: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, List[float]], List[str]]:
    from knowledge.eg_lite import EvidenceGraph

    excluded = {str(d).strip() for d in (exclude_dims or ()) if str(d).strip()}
    signatures: Dict[str, List[float]] = {}
    names: List[str] = []
    p1_keys: List[str] = []
    keep_indices: Optional[List[int]] = None
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            graph = EvidenceGraph.from_dict(json.loads(line))
            vec = list(graph.signature)
            if include_p1 and graph.p1_features:
                if not p1_keys:
                    p1_keys = sorted(graph.p1_features)
                vec.extend(float(graph.p1_features.get(key, 0.0)) for key in p1_keys)
            if not names:
                full_names = list(graph.dimension_names) + list(p1_keys)
                keep_indices = [
                    idx for idx, dim in enumerate(full_names) if dim not in excluded
                ]
                names = [full_names[idx] for idx in keep_indices]
            if keep_indices is not None and excluded:
                vec = [vec[idx] for idx in keep_indices]
            signatures[graph.sample_id] = vec
    return signatures, names


@dataclass
class CellTable:
    """One coverage matrix, as the lookup-only simulations need it.

    ``scores`` is the mean ``composite_score`` per (sample, strategy) and is only a
    *selection* key: "which entry should solve this window". It is **not** a prediction.
    A correctly-solved NORMAL window scores 1.0 exactly like a correctly-solved anomaly,
    so reading a prediction back out of it inverts every NORMAL row of the split. The
    predictions therefore come from the matrix's own ``pred_is_anomaly`` / ``pred_type``
    columns, aggregated over the cells of that pair.
    """

    scores: Dict[Tuple[str, str], float]
    ad_success: Dict[str, Dict[str, Optional[float]]]
    gt: Dict[str, Tuple[bool, Optional[str]]]
    predictions: Dict[Tuple[str, str], Tuple[Optional[bool], Optional[str]]]

    def prediction(
        self, sample_id: str, strategy_id: str
    ) -> Tuple[bool, Optional[str]]:
        """The cell's own answer, or ``(False, None)`` when the pair was never run."""
        raw = self.predictions.get((sample_id, strategy_id))
        if raw is None or raw[0] is None:
            return False, None
        predicted = bool(raw[0])
        return predicted, (raw[1] if predicted else None)

    def sample_ids(self) -> List[str]:
        return sorted({sample_id for (sample_id, _) in self.scores})


def _aggregate_prediction(cells: Sequence[Any]) -> Tuple[Optional[bool], Optional[str]]:
    """Majority over the cells of one (sample, strategy) pair, deterministic.

    ``coverage.samples_per_cell`` is 1 in the shipped profiles, but a 2-sample cell must
    not silently pick a random seed's answer.
    """
    votes = [cell.pred_is_anomaly for cell in cells if cell.pred_is_anomaly is not None]
    if not votes:
        return None, None
    predicted = sum(1 for vote in votes if vote) * 2 >= len(votes)
    if not predicted:
        return False, None
    types = sorted(str(cell.pred_type) for cell in cells if cell.pred_is_anomaly and cell.pred_type)
    if not types:
        return True, None
    counts: Dict[str, int] = {}
    for value in types:
        counts[value] = counts.get(value, 0) + 1
    return True, sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def cell_table_from_records(records: Sequence[Any]) -> CellTable:
    """Aggregate already-loaded coverage rows into a :class:`CellTable`."""
    score: Dict[Tuple[str, str], float] = {}
    ad: Dict[str, Dict[str, Optional[float]]] = {}
    gt: Dict[str, Tuple[bool, Optional[str]]] = {}
    predictions: Dict[Tuple[str, str], Tuple[Optional[bool], Optional[str]]] = {}
    grouped: Dict[Tuple[str, str], List[Any]] = {}
    for record in records:
        grouped.setdefault((record.strategy_id, record.sample_id), []).append(record)
        gt[record.sample_id] = (record.gt_is_anomaly, record.gt_type)
    for (strategy_id, sample_id), cells in grouped.items():
        score[(sample_id, strategy_id)] = sum(c.composite_score for c in cells) / len(cells)
        ad.setdefault(sample_id, {})[strategy_id] = (
            sum(1.0 for c in cells if c.ad_correct) / len(cells)
        )
        predictions[(sample_id, strategy_id)] = _aggregate_prediction(cells)
    return CellTable(scores=score, ad_success=ad, gt=gt, predictions=predictions)


def load_cell_table(path: pathlib.Path, for_fitting: bool = True) -> CellTable:
    """Read a coverage matrix once and expose scores, successes, GT and predictions.

    ``for_fitting=True`` is the only default and refuses ``split=val``. Reading D_val to
    *judge* a gate is a different operation and has to say so explicitly, which is what
    ``library.gate_a`` does; nothing that fits a model may pass ``False`` here.
    """
    from library.coverage import load_coverage

    return cell_table_from_records(
        load_coverage(path, allow_val=not for_fitting)
    )


def load_scores(
    path: pathlib.Path,
    for_fitting: bool = True,
) -> Tuple[Dict[Tuple[str, str], float], Dict[str, Optional[float]], Dict[str, Tuple[bool, Optional[str]]]]:
    """``(score, ad_success, gt)`` tables. Thin wrapper over :func:`load_cell_table`.

    Anything that needs a prediction must use ``load_cell_table``: the score column
    cannot be inverted into ``pred_is_anomaly``.
    """
    table = load_cell_table(path, for_fitting=for_fitting)
    return table.scores, table.ad_success, table.gt


def fit(
    run_dir: pathlib.Path,
    profile: Any,
    tau_scan: bool = True,
    library_path: Optional[pathlib.Path] = None,
    crossfit: bool = False,
    route_target: Optional[str] = None,
    include_p1: bool = False,
    disable_guard: bool = False,
    prior_calibration: Optional[bool] = None,
    prior_alpha: Optional[float] = None,
    multivariate_guard: bool = False,
    hgb_weight: Optional[float] = None,
    temporal_normal_folds: Optional[bool] = None,
    drop_unanchored_trace_dur: Optional[bool] = None,
    exclude_dims: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    from library.ablation import r0_choice, variants_from_matrix
    from library.coverage import build_matrix, load_coverage
    from library.router import (
        DEFAULT_PRIOR_ALPHA_GRID,
        HypothesisRouterModel,
        MultiLabelModel,
        Router,
        RouterConfig,
        compute_normal_logit_shift,
        fit_hypothesis_oof,
        fit_multivariate_normal_guard,
        fit_normal_guard,
        fit_oof,
        gate_hypothesis_entries,
        hypothesis_target_for,
        scan_prior_alpha,
        scan_tau,
        top1_agreement,
        expected_calibration_error,
    )
    from library.rules import RuleSet, guard_to_rule
    from library.split import SplitManifest
    from library.strategy import Library

    library = Library.load(library_path or (run_dir / "library_it0.json"))
    use_p1 = bool(include_p1 or profile.get("eg.digest_version") == "digest-p1")
    resolved_drop_unanchored = bool(
        profile.get("route.drop_unanchored_trace_dur")
        if drop_unanchored_trace_dur is None
        else drop_unanchored_trace_dur
    )
    resolved_exclude_dims: List[str] = []
    if resolved_drop_unanchored:
        resolved_exclude_dims.extend(UNANCHORED_TRACE_DUR_DIMS)
    if exclude_dims:
        for dim in exclude_dims:
            token = str(dim).strip()
            if token and token not in resolved_exclude_dims:
                resolved_exclude_dims.append(token)
    signatures, names = load_signatures(
        run_dir / "eg.jsonl",
        include_p1=use_p1,
        exclude_dims=resolved_exclude_dims or None,
    )
    if resolved_exclude_dims:
        print(
            f"[router] excluded_dims={resolved_exclude_dims} -> active_dims={len(names)}"
        )
    route_target = str(
        route_target or profile.get("route.route_target") or "coverage_ad"
    )
    if route_target not in ("coverage_ad", "hypothesis"):
        raise SystemExit(
            f"[router] route.route_target={route_target!r} is not supported\n"
            "fix: set route.route_target to coverage_ad or hypothesis in the profile"
        )

    probe_cov_path = run_dir / "coverage_probe.jsonl"
    has_probe_coverage = probe_cov_path.exists()
    if has_probe_coverage:
        table = load_cell_table(probe_cov_path)
        score, ad, gt = table.scores, table.ad_success, table.gt
    elif route_target == "hypothesis" and crossfit:
        table = None
        score, ad, gt = {}, {}, {}
    else:
        raise SystemExit(
            f"[router] missing {probe_cov_path}\n"
            f"fix: python -m library.coverage_runner --stage cover --split probe --run-dir {run_dir}"
        )

    from library.metrics import resolve_normal_weight

    # ``w_test`` is the single weight of the phase; every decision below uses the
    # primary convention (NORMAL rows scaled to the D_test class prior).
    w_test = resolve_normal_weight(run_dir / "split_manifest.json")
    print(f"[router] w_test={w_test} (D_test neg:pos; the split ratio is divided out)")

    manifest = SplitManifest.load(run_dir / "split_manifest.json")
    train_entries = [entry for entry in manifest.by_split("train")]
    gt_by_id = {
        entry.sample_id: (entry.label_has_anomaly, entry.anomaly_type)
        for entry in train_entries
    }
    d_tr_ids = [entry.sample_id for entry in train_entries if entry.sample_id in signatures]
    if has_probe_coverage:
        probe_ids = sorted({sample_id for (sample_id, _) in score})
        probe_ids = [sid for sid in probe_ids if sid in signatures]
    else:
        probe_ids = [e.sample_id for e in manifest.probe_entries() if e.sample_id in signatures]
    print(f"[router] probe samples={len(probe_ids)} strategies={library.ids()}")

    use_prior_cal = bool(
        profile.get("route.prior_calibration")
        if prior_calibration is None
        else prior_calibration
    ) or (prior_alpha is not None and float(prior_alpha) != 0.0)
    alpha_grid = tuple(
        float(v) for v in (profile.get("route.prior_alpha_grid") or DEFAULT_PRIOR_ALPHA_GRID)
    )
    prior_max_ati_drop = float(profile.get("route.prior_max_ati_drop_abs") or 0.02)

    resolved_hgb_weight = float(
        profile.get("route.hypothesis_hgb_weight") or 0.0
        if hgb_weight is None
        else hgb_weight
    )
    resolved_temporal_folds = bool(
        profile.get("route.temporal_normal_folds")
        if temporal_normal_folds is None
        else temporal_normal_folds
    )
    config = RouterConfig(
        oof_folds=int(profile.get("route.oof_folds") or 5),
        guard_min_trigger_rate=float(profile.get("route.guard_min_trigger_rate") or 0.01),
        guard_min_normal_precision=float(profile.get("route.guard_min_normal_precision") or 0.95),
        hypothesis_l2=float(profile.get("route.hypothesis_l2") or 1.0),
        hypothesis_learning_rate=float(profile.get("route.hypothesis_learning_rate") or 0.5),
        hypothesis_max_iter=int(profile.get("route.hypothesis_max_iter") or 800),
        hypothesis_hgb_weight=resolved_hgb_weight,
        temporal_normal_folds=resolved_temporal_folds,
        min_oof_auc=float(profile.get("route.min_oof_auc") or 0.65),
        prior_alpha=float(prior_alpha or 0.0),
        prior_max_ati_drop_abs=prior_max_ati_drop,
    )
    strategy_ids = [s.strategy_id for s in library.strategies]
    target_by_strategy = {
        sid: hypothesis_target_for(library.get(sid)) for sid in strategy_ids
    }

    # -- fit scope -----------------------------------------------------------------
    # coverage_ad reads D_probe (the only split with a coverage row per entry).
    # hypothesis routing needs only signatures + labels, so it fits on D_tr; with
    # --crossfit every sample is routed by a model that did not see its fold.
    if crossfit and route_target != "hypothesis":
        print(
            "[router] --crossfit needs route_target=hypothesis: a coverage_ad head is "
            "trained on the coverage matrix, which only exists for D_probe. "
            "Cross-fit disabled for this run."
        )
        crossfit = False
    if route_target == "hypothesis" and crossfit:
        fit_ids = d_tr_ids
    elif route_target == "hypothesis":
        fit_ids = probe_ids
    else:
        fit_ids = probe_ids
    if route_target == "hypothesis":
        hypothesis_ids = [sid for sid in strategy_ids if target_by_strategy.get(sid)]
        if len(hypothesis_ids) < 2:
            raise SystemExit(
                "[router] route_target=hypothesis needs at least two entries with a "
                "target_type\n"
                "fix: python -m library.build_initial_library --run-dir "
                f"{run_dir} --init-mode hypothesis"
            )
        folds = None
        if crossfit:
            fit_set = set(fit_ids)
            folds = [
                [
                    entry.sample_id
                    for entry in manifest.crossfit_entries(fold)
                    if entry.sample_id in fit_set
                ]
                for fold in (0, 1)
            ]
        features = {sid: signatures[sid] for sid in fit_ids}
        prior_cal_report: Optional[Dict[str, Any]] = None
        selected_alpha = float(prior_alpha or 0.0)
        if use_prior_cal:
            h_norm_split_p = float(profile.get("p2.h_norm_split_p") or 0.90)
            h_cpu_split_p = float(profile.get("p2.h_cpu_split_p") or 0.80)
            prior_cal_report = scan_prior_alpha(
                features,
                gt_by_id,
                hypothesis_ids,
                target_by_strategy,
                config,
                w_test=w_test,
                alpha_grid=([selected_alpha] if prior_alpha is not None else alpha_grid),
                max_ati_drop_abs=prior_max_ati_drop,
                h_norm_split_p=h_norm_split_p,
                h_cpu_split_p=h_cpu_split_p,
            )
            if prior_alpha is None:
                selected_alpha = float(prior_cal_report["chosen_alpha"])
            config.prior_alpha = selected_alpha
            print(
                f"[router] prior calibration (D_tr OOF): alpha={selected_alpha:.2f} "
                f"shift={prior_cal_report['chosen_shift_full']:.4f} "
                f"delta_ad_f1={prior_cal_report['delta_ad_f1']:+.4f} "
                f"delta_ati={prior_cal_report['delta_ati_macro_f1']:+.4f} "
                f"fpr_red={prior_cal_report['fpr_reduction_ratio']*100:.1f}% "
                f"stop_loss_pass={prior_cal_report['stop_loss_pass']}"
            )
        hypothesis_oof = fit_hypothesis_oof(
            features,
            gt_by_id,
            hypothesis_ids,
            target_by_strategy,
            config,
            folds=folds,
            normal_weight=w_test if selected_alpha != 0.0 else None,
            prior_alpha=selected_alpha,
        )
        gate_hypothesis_entries(hypothesis_oof, config.min_oof_auc)
        print(
            "[router] hypothesis oof auc: "
            f"{ {k: None if v is None else round(v, 3) for k, v in hypothesis_oof.oof_auc.items()} }"
        )
        print(
            f"[router] class auc: "
            f"{ {k: None if v is None else round(v, 3) for k, v in hypothesis_oof.class_auc.items()} }"
        )
        print(
            f"[router] gate min_oof_auc={config.min_oof_auc} admitted="
            f"{hypothesis_oof.admitted or '[]'} degraded_to_r0={hypothesis_oof.degraded_to_r0}"
        )
        for strategy_id, reason in hypothesis_oof.reasons.items():
            if strategy_id != "__route__":
                print(f"[router]   {strategy_id}: {reason}")
        if "__route__" in hypothesis_oof.reasons:
            print(f"[router]   route: {hypothesis_oof.reasons['__route__']}")
        oof_probs: Dict[str, Dict[str, float]] = {
            sid: {sample_id: 0.0 for sample_id in fit_ids} for sid in strategy_ids
        }
        for strategy_id in hypothesis_ids:
            scores = hypothesis_oof.probabilities.get(strategy_id) or {}
            oof_probs[strategy_id].update(scores)
        hypothesis_auc = {
            sid: hypothesis_oof.oof_auc.get(sid) for sid in hypothesis_ids
        }
    else:
        prior_cal_report = None
        selected_alpha = 0.0
        hypothesis_oof = None
        hypothesis_ids = []
        features = {sid: signatures[sid] for sid in probe_ids}
        oof = fit_oof(features, ad, strategy_ids, gt, config, head="ad_correct")
        print(f"[router] oof auc: { {k: None if v is None else round(v,3) for k,v in oof.auc.items()} }")
        oof_probs = oof.probabilities
        hypothesis_auc = {}
    agreement = (
        top1_agreement(oof_probs, score, probe_ids, strategy_ids)
        if has_probe_coverage
        else {"top1_agreement": None, "comparable_samples": 0}
    )
    print(f"[router] top1 agreement={agreement['top1_agreement']} "
          f"(comparable {agreement['comparable_samples']})")

    ece: Optional[float] = None
    if route_target == "coverage_ad":
        labels: List[int] = []
        probs: List[float] = []
        for strategy_id in strategy_ids:
            for sample_id in probe_ids:
                value = (ad.get(sample_id) or {}).get(strategy_id)
                if value is None:
                    continue
                labels.append(1 if value >= 0.5 else 0)
                probs.append(oof_probs[strategy_id][sample_id])
        ece = expected_calibration_error(probs, labels)
        print(f"[router] ECE={ece:.4f}")
    else:
        print("[router] ECE not reported: the hypothesis head predicts the layer, not "
              "ad_correct")

    # The guard is fitted on the same scope as the routing heads. In hypothesis mode
    # with --crossfit that is all of D_tr, because a one-dimensional threshold needs
    # rows; it never selects an entry, so it cannot leak [Select].
    from library.router import NormalGuard

    guard_fit_ids = fit_ids if route_target == "hypothesis" and crossfit else probe_ids
    guard_features = {sid: signatures[sid] for sid in guard_fit_ids}
    p1_disc_fired_by_id: Dict[str, bool] = {}
    if multivariate_guard and hypothesis_oof is not None and not disable_guard:
        from knowledge.eg_lite import assert_no_test, assert_no_val, load_eg_split
        from library.knowledge_rules import _rule_triggers
        from library.rules import RuleSet

        rules_path = run_dir / "knowledge_rules.json"
        disc_rules = (
            [
                r for r in RuleSet.load(rules_path).rules
                if r.role == "discriminative" and r.admitted
            ]
            if rules_path.exists()
            else []
        )
        train_graphs = [
            g for g in load_eg_split(run_dir / "eg.jsonl", manifest) if g.split == "train"
        ]
        assert_no_val(train_graphs, context="router_fit.multivariate_guard")
        assert_no_test(train_graphs, context="router_fit.multivariate_guard")
        graph_by_id = {g.sample_id: g for g in train_graphs}
        for sid in guard_fit_ids:
            g = graph_by_id.get(sid)
            p1_disc_fired_by_id[sid] = bool(
                g is not None and any(_rule_triggers(rule, g) for rule in disc_rules)
            )
        guard_oof_probs = oof_probs
        if resolved_temporal_folds:
            # Fit guard on honest contiguous temporal-block OOF (never adjacent-minute folds).
            temp_oof = fit_hypothesis_oof(
                {sid: signatures[sid] for sid in guard_fit_ids},
                {sid: gt_by_id[sid] for sid in guard_fit_ids},
                hypothesis_ids,
                target_by_strategy,
                config,
                folds=None,
                normal_weight=w_test if selected_alpha != 0.0 else None,
                prior_alpha=selected_alpha,
            )
            guard_oof_probs = {
                sid: {sample_id: 0.0 for sample_id in guard_fit_ids}
                for sid in strategy_ids
            }
            for strategy_id in hypothesis_ids:
                guard_oof_probs[strategy_id].update(temp_oof.probabilities.get(strategy_id) or {})
        guard = fit_multivariate_normal_guard(
            guard_oof_probs,
            target_by_strategy,
            p1_disc_fired_by_id,
            {sid: gt_by_id[sid] for sid in guard_fit_ids},
            config,
            w_test=w_test,
            prior_alpha=selected_alpha,
        )
    elif disable_guard:
        guard = NormalGuard(admitted=False, reason="disabled (H_NORM carries normal branch)")
    else:
        guard = fit_normal_guard(guard_features, gt_by_id, names, config)
    print(f"[router] guard admitted={guard.admitted} kind={guard.kind} "
          f"dim={guard.dimension_name} thr={guard.threshold} "
          f"rate={guard.trigger_rate} P(NORM|trig)={guard.normal_precision} "
          f"deploy_P={guard.deploy_normal_precision} scope={len(guard_fit_ids)}")
    if not guard.admitted:
        print(f"[router] guard rejected: {guard.reason}")

    # -- R0 is frozen before the route is built ------------------------------------
    if has_probe_coverage and table is not None:
        choice = r0_choice(table, probe_ids, strategy_ids, normal_weight=w_test)
        (run_dir / "r0_choice.json").write_text(
            json.dumps(choice, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[router] R0 frozen on D_probe: {choice['r0']} "
              f"(kept {choice['kept_after_filter']})")
        for strategy_id, quad in choice["candidates"].items():
            print(f"[router]   {strategy_id}: ad_f1={quad['ad_f1']:.4f} "
                  f"ati_macro_f1={quad['ati_macro_f1']:.4f}")
    else:
        r0_default = str(profile.get("route.global_entry_id") or "G")
        if r0_default not in strategy_ids and strategy_ids:
            r0_default = strategy_ids[0]
        choice = {"r0": r0_default, "kept_after_filter": 0, "candidates": {}}
        print(f"[router] R0 default={r0_default} (CPU hypothesis fit without coverage_probe)")

    degraded = bool(hypothesis_oof and hypothesis_oof.degraded_to_r0)
    if degraded:
        routed_ids = [choice["r0"] or strategy_ids[0]]
        print(f"[router] route degraded to the single entry {routed_ids[0]}")
    elif hypothesis_oof is not None:
        routed_ids = list(hypothesis_oof.admitted)
    else:
        routed_ids = list(strategy_ids)

    scan: Dict[str, Any] = {}
    tau: Optional[float] = None
    if tau_scan and not degraded and has_probe_coverage and table is not None:
        guarded_ids = [
            sid for sid in probe_ids if not guard.triggers(signatures[sid])
        ]
        scan = scan_tau(
            oof_probs, table, guarded_ids,
            profile.get("route.global_entry_id") or "G",
            normal_weight=w_test,
        )
        tau = scan.get("tau_route")
        print(f"[router] tau_route={tau} ({scan.get('reason', '')[:70]})")
    elif degraded:
        print("[router] tau_route disabled: a degraded route has no alternatives to "
              "abstain between")
    elif not has_probe_coverage:
        print("[router] tau_route skipped: no coverage_probe.jsonl in CPU mode")

    # Final heads refit on the whole fit set: the OOF numbers describe generalisation,
    # this model is what D_val actually uses.
    def fit_full(head: str, ids_local: Sequence[str]) -> MultiLabelModel:
        from library.router import _target_matrix

        targets, masks = _target_matrix(ids_local, ad, strategy_ids, head, gt)
        return MultiLabelModel(config, strategy_ids).fit(
            [features[sid] for sid in ids_local], targets, masks
        )

    applicability_preds = {
        s.strategy_id: str(getattr(s, "applicability_pred", "") or "")
        for s in library.strategies
    }

    def build_router(ids: Sequence[str], fit_ids_local: Sequence[str], tau_local: Optional[float]) -> Router:
        if hypothesis_oof is not None:
            fit_labels_local = [
                ("NORMAL" if not gt_by_id.get(sid, (False, None))[0]
                 else str(gt_by_id[sid][1] or "NORMAL").upper())
                for sid in fit_ids_local
            ]
            n_neg_local = sum(1 for lbl in fit_labels_local if lbl == "NORMAL")
            n_pos_local = len(fit_labels_local) - n_neg_local
            shift_local = compute_normal_logit_shift(
                n_neg_local, n_pos_local, w_test, selected_alpha
            )
            from library.router import resolve_hypothesis_classes

            model = HypothesisRouterModel(
                config,
                ids,
                classes=resolve_hypothesis_classes(target_by_strategy, gt_by_id),
                target_by_strategy=target_by_strategy,
                dimension_names=names,
                normal_logit_shift=shift_local,
                prior_alpha=selected_alpha,
            ).fit(
                [signatures[sid] for sid in fit_ids_local],
                fit_labels_local,
            )
            model.fit_intra(
                signatures,
                ad,
                gt_by_id,
                probe_ids,
                applicability_preds=applicability_preds,
                dimension_names=names,
            )
            return Router(
                strategy_ids=ids,
                ad_model=model,
                ati_model=None,
                guard=guard,
                tau_route=tau_local,
                global_entry_id=str(profile.get("route.global_entry_id") or "G"),
                k_fallback=int(profile.get("route.k_fallback") or 2),
                dimension_names=names,
                route_target="hypothesis",
                target_by_strategy=target_by_strategy,
                degraded_to_r0=degraded,
            )
        return Router(
            strategy_ids=ids,
            ad_model=fit_full("ad_correct", fit_ids_local),
            ati_model=fit_full("ati_correct", fit_ids_local),
            guard=guard,
            tau_route=tau_local,
            global_entry_id=str(profile.get("route.global_entry_id") or "G"),
            k_fallback=int(profile.get("route.k_fallback") or 2),
            dimension_names=names,
            route_target="coverage_ad",
            target_by_strategy=target_by_strategy,
            degraded_to_r0=False,
        )

    router = build_router(routed_ids, fit_ids, tau)
    router.save(run_dir / "router.json")
    print(f"[router] wrote {run_dir / 'router.json'} "
          f"(global_batch={profile.global_batch()})")

    fold_routers: Dict[str, Any] = {}
    if crossfit and not degraded:
        for fold in (0, 1):
            fold_ids = [entry.sample_id for entry in manifest.crossfit_entries(fold)
                        if entry.sample_id in signatures]
            other = [entry.sample_id for entry in manifest.crossfit_entries(1 - fold)
                     if entry.sample_id in signatures]
            if not fold_ids or not other:
                continue
            # The router that routes fold f is fitted on the other fold; the guard is
            # refitted on the same rows for the same reason.
            if multivariate_guard and hypothesis_oof is not None and not disable_guard:
                fold_guard = fit_multivariate_normal_guard(
                    guard_oof_probs,
                    target_by_strategy,
                    p1_disc_fired_by_id,
                    {sid: gt_by_id[sid] for sid in other},
                    config,
                    w_test=w_test,
                    prior_alpha=selected_alpha,
                )
            elif disable_guard:
                fold_guard = NormalGuard(
                    admitted=False, reason="disabled (H_NORM carries normal branch)"
                )
            else:
                fold_guard = fit_normal_guard(
                    {sid: signatures[sid] for sid in other}, gt_by_id, names, config
                )
            fold_router = build_router(routed_ids, other, tau)
            fold_router.guard = fold_guard
            path = run_dir / f"router_fold{fold}.json"
            fold_router.save(path)
            fold_routers[str(fold)] = {
                "path": path.name,
                "fitted_on": f"fold {1 - fold}",
                "routes": f"fold {fold}",
                "n_fit": len(other),
                "n_routed": len(fold_ids),
                "guard_admitted": fold_guard.admitted,
            }
            print(f"[router] wrote {path} (fit fold {1 - fold}, routes fold {fold})")
    if not crossfit:
        print("[router] crossfit off: S4 targets can only use D_tr \\\\ D_probe")

    variants: Dict[str, Any] = {}
    if has_probe_coverage and table is not None:
        variants = variants_from_matrix(
            table, probe_ids, strategy_ids, choice["r0"] or strategy_ids[0],
            oof_probs, normal_weight=w_test,
        )
        (run_dir / "variants_probe.json").write_text(
            json.dumps(variants, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print("[router] D_probe simulated variants (not the gate):")
        for name in ("R0(sim)", "R_oracle(sim)", "R_argmax(sim)"):
            if name in variants:
                quad = variants[name]["quad"]
                print(f"[router]   {name}: ad_f1={quad['ad_f1']:.4f} "
                      f"ati_macro_f1={quad['ati_macro_f1']:.4f}")
        print(f"[router]   oracle coverage={variants['oracle_coverage']}")

    # applicability_pred: distilled from the routing head, not learned by the tree from
    # labels. Explicit P2 SPLIT/RESCOPE sibling predicates (including ``p_class`` clauses)
    # are preserved rather than overwritten by a single shared parent-layer tree.
    from library.router import distill_applicability
    from library.rules import predicate_to_rule

    rules_list = [guard_to_rule(guard)]
    predicates = {}
    predicate_scope = routed_ids if hypothesis_oof is not None else strategy_ids
    target_counts: Dict[str, int] = {}
    for sid in strategy_ids:
        tgt = target_by_strategy.get(sid)
        if tgt:
            target_counts[str(tgt).upper()] = target_counts.get(str(tgt).upper(), 0) + 1
    for strategy in library.strategies:
        strategy_id = strategy.strategy_id
        tgt = target_by_strategy.get(strategy_id)
        preserve_explicit = bool(
            strategy.applicability_pred
            and (
                getattr(strategy, "source_operator", "") in ("split", "rescope")
                or (tgt and target_counts.get(str(tgt).upper(), 0) >= 2)
            )
        )
        if preserve_explicit:
            continue
        head = oof_probs.get(strategy_id) or {}
        if strategy_id not in predicate_scope or len(head) < 10:
            continue
        if hypothesis_oof is not None and target_by_strategy.get(strategy_id):
            layer = str(target_by_strategy[strategy_id]).upper()
            binary = [
                1.0 if (not gt_by_id[sid][0] and layer == "NORMAL")
                or (gt_by_id[sid][0] and str(gt_by_id[sid][1] or "").upper() == layer)
                else 0.0
                for sid in fit_ids
            ]
            predicate = distill_applicability(
                strategy_id,
                [features[sid] for sid in fit_ids],
                binary,
                names,
                max_depth=int(profile.get("route.distill_max_depth") or 3),
            )
        else:
            predicate = distill_applicability(
                strategy_id,
                [features[sid] for sid in fit_ids],
                [head.get(sid, 0.0) for sid in fit_ids],
                names,
                max_depth=int(profile.get("route.distill_max_depth") or 3),
            )
        predicates[strategy_id] = predicate
        if predicate.conditions:
            strategy.applicability_pred = predicate.text
            rules_list.append(predicate_to_rule(strategy_id, predicate, strategy.applicability))
    # Written back to the same file: applicability_pred and the coverage fields are not
    # part of prompt_signature(), so the library hash is unchanged and the ablation on disk
    # still refers to the same library.
    library.save(library_path or (run_dir / "library_it0.json"))
    rules = RuleSet(rules=rules_list, dimensions=names)
    rules.save(run_dir / "rules.json")
    print(
        f"[router] wrote {run_dir / 'rules.json'} "
        f"({len(rules_list)} rules: 1 guard + {len(rules_list) - 1} applicability)"
    )

    summary: Dict[str, Any] = {
        "route_target": route_target,
        "hgb_weight": resolved_hgb_weight,
        "temporal_normal_folds": resolved_temporal_folds,
        "drop_unanchored_trace_dur": resolved_drop_unanchored,
        "excluded_dims": resolved_exclude_dims,
        "active_dims": len(names),
        "fit_scope": "D_tr (crossfit)" if crossfit else "D_probe",
        "crossfit": bool(crossfit),
        "n_fit": len(fit_ids),
        "routed_entries": routed_ids,
        "degraded_to_r0": degraded,
        "min_oof_auc": config.min_oof_auc,
        "target_by_strategy": target_by_strategy,
        "probe_samples": len(probe_ids),
        "applicability": {
            strategy_id: predicate.to_dict()
            for strategy_id, predicate in predicates.items()
        },
        "oof_auc": hypothesis_auc if hypothesis_oof is not None else oof.auc,
        "oof_variance": oof.variance if hypothesis_oof is None else {},
        "top1_agreement": agreement,
        "ece": None if ece is None else round(ece, 4),
        "guard": guard.to_dict(),
        "guard_fit_scope": len(guard_fit_ids),
        "tau_scan": scan,
        "tau_route": tau,
        "r0_choice": choice,
        "fold_routers": fold_routers,
        "variants_probe": {
            key: value for key, value in variants.items() if key != "R_argmax(sim)"
        },
        "note": "all numbers here are D_probe / D_tr; the gate is judged on D_val",
    }
    if hypothesis_oof is not None:
        summary["hypothesis"] = hypothesis_oof.to_dict()
    if prior_cal_report is not None:
        summary["prior_calibration"] = prior_cal_report
        summary["prior_alpha"] = selected_alpha
    (run_dir / "router_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="results/lib/r0")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--no-tau-scan", action="store_true")
    parser.add_argument("--library", default=None)
    parser.add_argument(
        "--route-target",
        default=None,
        choices=["coverage_ad", "hypothesis"],
        help="override route.route_target from the profile",
    )
    parser.add_argument(
        "--crossfit",
        action="store_true",
        help="fit the hypothesis heads on all D_tr and write router_fold{0,1}.json",
    )
    parser.add_argument(
        "--include-p1",
        action="store_true",
        help="append P1 entity/topology features from eg.jsonl to the router vector",
    )
    parser.add_argument(
        "--no-guard",
        action="store_true",
        help="disable optional normal_guard (H_NORM carries the normal branch, B7)",
    )
    parser.add_argument(
        "--prior-calibration",
        action="store_true",
        help="scan smooth Bayes deployment-prior shift on D_tr OOF (P2.0 / B8)",
    )
    parser.add_argument(
        "--prior-alpha",
        type=float,
        default=None,
        help="fix prior calibration strength alpha (overrides OOF scan)",
    )
    parser.add_argument(
        "--multivariate-guard",
        action="store_true",
        help="fit D_tr OOF multivariate P1+P2 normal_guard (p_NORM >= thr & no P1 rule fired)",
    )
    parser.add_argument(
        "--hgb-weight",
        type=float,
        default=None,
        help="Product-of-Experts blend weight for shallow HistGradientBoosting (0.0=linear, 0.65=hybrid)",
    )
    parser.add_argument(
        "--temporal-normal-folds",
        action="store_true",
        help="use contiguous chronological NORMAL blocks for OOF prior scan and guard fitting",
    )
    parser.add_argument(
        "--drop-unanchored-trace-dur",
        action="store_true",
        help="exclude unanchored trace-duration jitter features sensitive to selection shift (B8)",
    )
    parser.add_argument(
        "--exclude-dims",
        default=None,
        help="comma-separated feature dimension names to exclude before router fitting",
    )
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return selftest()

    from library.profile import load_profile

    profile = load_profile(args.profile)
    extra_exclude = (
        [item.strip() for item in str(args.exclude_dims).split(",") if item.strip()]
        if args.exclude_dims
        else None
    )
    fit(
        pathlib.Path(args.run_dir), profile,
        tau_scan=not args.no_tau_scan,
        library_path=pathlib.Path(args.library) if args.library else None,
        crossfit=args.crossfit,
        route_target=args.route_target,
        include_p1=args.include_p1,
        disable_guard=args.no_guard,
        prior_calibration=True if args.prior_calibration else None,
        prior_alpha=args.prior_alpha,
        multivariate_guard=bool(args.multivariate_guard),
        hgb_weight=args.hgb_weight,
        temporal_normal_folds=True if args.temporal_normal_folds else None,
        drop_unanchored_trace_dur=True if args.drop_unanchored_trace_dur else None,
        exclude_dims=extra_exclude,
    )
    return 0


def selftest() -> int:
    """Hypothesis routing: learnability, the OOF-AUC gate, and the router round trip."""
    import numpy as np

    from library.router import (
        HYPOTHESIS_CLASSES,
        HypothesisRouterModel,
        Router,
        RouterConfig,
        fit_hypothesis_oof,
        gate_hypothesis_entries,
    )

    rng = np.random.default_rng(11)
    per_class = 200
    centers = {
        "NORMAL": [0.0] * 5,
        "CPU": [3.0, 0.0, 0.0, 0.5, 0.0],
        "MEMORY": [0.0, 3.0, 0.0, 0.0, 0.5],
        "NETWORK": [0.0, 0.0, 3.0, 0.0, 0.0],
        "DISK": [0.5, 0.0, 0.0, 3.0, 0.0],
    }
    sample_ids: List[str] = []
    features: Dict[str, List[float]] = {}
    gt: Dict[str, Tuple[bool, Optional[str]]] = {}
    for label in HYPOTHESIS_CLASSES:
        for index in range(per_class):
            sample_id = f"{label.lower()}{index:03d}"
            sample_ids.append(sample_id)
            # Heavy-tailed on purpose: the raw-vector normaliser from the old router
            # would collapse under this, signed_log1p + winsorizing keeps it.
            noise = rng.standard_normal(5) * 0.7
            features[sample_id] = list(np.array(centers[label]) + noise)
            gt[sample_id] = (label != "NORMAL", None if label == "NORMAL" else label)
    targets = {label: label for label in HYPOTHESIS_CLASSES}
    targets["NORMAL"] = "NORMAL"
    config = RouterConfig(random_state=7, hypothesis_max_iter=400)
    oof = fit_hypothesis_oof(features, gt, list(targets), targets, config)
    print(f"hypothesis oof auc={ {k: round(v, 3) for k, v in oof.oof_auc.items()} }")
    assert all(value is not None for value in oof.oof_auc.values()), oof.oof_auc
    assert min(oof.oof_auc.values()) >= 0.75, oof.oof_auc
    assert oof.accuracy >= 0.7, oof.accuracy

    import copy

    noisy = copy.deepcopy(oof)
    noisy.oof_auc = {sid: 0.58 for sid in oof.oof_auc}
    strict = gate_hypothesis_entries(noisy, min_oof_auc=0.65)
    assert strict.degraded_to_r0 and not strict.admitted, strict.to_dict()
    print("gate: a route whose heads sit at 0.58 degrades to R0")
    relaxed = gate_hypothesis_entries(oof, min_oof_auc=0.65)
    assert len(relaxed.admitted) == 5 and not relaxed.degraded_to_r0, relaxed.admitted
    print(f"gate: 0.65 bar admits {relaxed.admitted}")

    model = HypothesisRouterModel(config, list(targets), target_by_strategy=targets)
    model.fit([features[sid] for sid in sample_ids], [gt[sid][1] or "NORMAL" for sid in sample_ids])
    probabilities = model.predict_proba([features[sid] for sid in sample_ids])
    assert probabilities.shape == (len(sample_ids), 5), probabilities.shape
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    normal_rows = [
        row
        for row, sample_id in enumerate(sample_ids)
        if sample_id.startswith("normal")
    ]
    normal_correct = sum(
        1 for row in normal_rows if max(range(5), key=lambda i: probabilities[row][i]) == 0
    )
    assert normal_correct / max(len(normal_rows), 1) >= 0.85, normal_correct
    print(
        f"hypothesis model: rows sum to one, NORMAL argmax {normal_correct}/"
        f"{len(normal_rows)}"
    )

    router = Router(
        strategy_ids=list(targets),
        ad_model=model,
        guard=None,
        tau_route=0.0,
        dimension_names=[f"dim{i}" for i in range(5)],
        route_target="hypothesis",
        target_by_strategy=targets,
    )
    clone = Router.from_dict(json.loads(json.dumps(router.to_dict())))
    assert clone.route_target == "hypothesis"
    assert clone.probabilities(features["cpu000"])["CPU"] > 0.5
    decision = clone.route("cpu000", features["cpu000"])
    assert decision.branch == "routed" and decision.primary == "CPU", decision
    print("hypothesis router round trip: ok")

    # Two-level hypothesis routing: two sub-strategies sharing target_type="CPU" must both
    # be admitted (never silently dropped) and selected via level-2 predicate/model.
    two_level_targets = dict(targets)
    two_level_targets["CPU.1"] = "CPU"
    two_level_targets["CPU.2"] = "CPU"
    del two_level_targets["CPU"]
    oof_2l = fit_hypothesis_oof(
        features, gt, list(two_level_targets), two_level_targets, config
    )
    gated_2l = gate_hypothesis_entries(oof_2l, min_oof_auc=0.65)
    assert set(gated_2l.admitted) == set(two_level_targets), gated_2l.admitted
    assert min(oof_2l.oof_auc.values()) >= 0.65, oof_2l.oof_auc
    model_2l = HypothesisRouterModel(
        config,
        list(two_level_targets),
        target_by_strategy=two_level_targets,
        dimension_names=[f"dim{i}" for i in range(5)],
    ).fit(
        [features[sid] for sid in sample_ids],
        [gt[sid][1] or "NORMAL" for sid in sample_ids],
    )
    model_2l.fit_intra(
        features,
        {},
        gt,
        sample_ids,
        applicability_preds={"CPU.1": "dim3 > 0.5", "CPU.2": "dim3 <= 0.5"},
        dimension_names=[f"dim{i}" for i in range(5)],
    )
    router_2l = Router(
        strategy_ids=list(two_level_targets),
        ad_model=model_2l,
        guard=None,
        tau_route=0.0,
        dimension_names=[f"dim{i}" for i in range(5)],
        route_target="hypothesis",
        target_by_strategy=two_level_targets,
    )
    clone_2l = Router.from_dict(json.loads(json.dumps(router_2l.to_dict())))
    d_hi = clone_2l.route("cpu_hi", [3.2, 0.0, 0.0, 1.8, 0.0])
    d_lo = clone_2l.route("cpu_lo", [3.2, 0.0, 0.0, -0.5, 0.0])
    assert d_hi.primary == "CPU.1" and d_lo.primary == "CPU.2", (d_hi, d_lo)
    print("two-level hypothesis routing (one type -> two sub-strategies): ok")

    # P2.0 prior calibration & p_class level-2 split round trip.
    from library.router import compute_normal_logit_shift, scan_prior_alpha

    cal = scan_prior_alpha(
        features, gt, list(targets), targets, config, w_test=7.452174,
        alpha_grid=(0.0, 0.5, 1.0),
    )
    assert cal["chosen_alpha"] in (0.0, 0.5, 1.0), cal
    norm_split_targets = dict(targets)
    norm_split_targets["NORMAL.1"] = "NORMAL"
    norm_split_targets["NORMAL.2"] = "NORMAL"
    del norm_split_targets["NORMAL"]
    shift = compute_normal_logit_shift(200, 800, 7.452174, 0.5)
    m_p2 = HypothesisRouterModel(
        config,
        list(norm_split_targets),
        target_by_strategy=norm_split_targets,
        dimension_names=[f"dim{i}" for i in range(5)],
        normal_logit_shift=shift,
        prior_alpha=0.5,
    ).fit(
        [features[sid] for sid in sample_ids],
        [gt[sid][1] or "NORMAL" for sid in sample_ids],
    )
    m_p2.fit_intra(
        features,
        {},
        gt,
        sample_ids,
        applicability_preds={"NORMAL.1": "p_class >= 0.90", "NORMAL.2": "p_class < 0.90"},
        dimension_names=[f"dim{i}" for i in range(5)],
    )
    r_p2 = Router(
        strategy_ids=list(norm_split_targets),
        ad_model=m_p2,
        guard=None,
        tau_route=0.0,
        dimension_names=[f"dim{i}" for i in range(5)],
        route_target="hypothesis",
        target_by_strategy=norm_split_targets,
    )
    r_p2_clone = Router.from_dict(json.loads(json.dumps(r_p2.to_dict())))
    assert abs(r_p2_clone.ad_model.normal_logit_shift - shift) < 1e-9
    assert abs(r_p2_clone.ad_model.prior_alpha - 0.5) < 1e-9
    d_quiet = r_p2_clone.route("norm_quiet", [0.0, 0.0, 0.0, 0.0, 0.0])
    d_border = r_p2_clone.route("norm_border", [1.5, 0.2, 0.2, 0.2, 0.2])
    assert d_quiet.primary == "NORMAL.1", d_quiet
    assert d_border.primary in ("NORMAL.2", "CPU"), d_border
    print("p2.0 prior calibration + p_class level-2 split round trip: ok")

    # Multivariate P1+P2 normal_guard round trip and fail-closed rule check.
    from library.router import fit_multivariate_normal_guard

    mv_guard = fit_multivariate_normal_guard(
        oof.probabilities,
        targets,
        {sid: (gt[sid][0] and gt[sid][1] == "CPU") for sid in sample_ids},
        gt,
        config,
        w_test=7.452174,
        prior_alpha=0.5,
    )
    assert mv_guard.admitted and mv_guard.kind == "p1_multivariate", mv_guard
    r_mv = Router(
        strategy_ids=list(targets),
        ad_model=model,
        guard=mv_guard,
        tau_route=0.0,
        dimension_names=[f"dim{i}" for i in range(5)],
        route_target="hypothesis",
        target_by_strategy=targets,
    )
    r_mv_clone = Router.from_dict(json.loads(json.dumps(r_mv.to_dict())))
    assert r_mv_clone.guard.kind == "p1_multivariate" and r_mv_clone.guard.admitted
    # Quiet normal + no P1 rule fired -> guard branch; rule fired -> stays routed (fail-closed).
    d_guard_hit = r_mv_clone.route("n_quiet", [0.0, 0.0, 0.0, 0.0, 0.0], p1_disc_fired=False)
    d_guard_block = r_mv_clone.route("n_rule", [0.0, 0.0, 0.0, 0.0, 0.0], p1_disc_fired=True)
    d_guard_unknown = r_mv_clone.route("n_unk", [0.0, 0.0, 0.0, 0.0, 0.0], p1_disc_fired=None)
    assert d_guard_hit.branch == "guard", d_guard_hit
    assert d_guard_block.branch == "routed", d_guard_block
    assert d_guard_unknown.branch == "routed", d_guard_unknown
    print("p1+p2 multivariate normal_guard round trip: ok")

    # Hybrid HGB + LogReg Product-of-Experts + temporal_block_folds round trip.
    hybrid_cfg = RouterConfig(
        random_state=7,
        hypothesis_max_iter=300,
        hypothesis_hgb_weight=0.65,
        hypothesis_hgb_max_iter=30,
        hypothesis_hgb_min_leaf=5,
        hypothesis_hgb_seeds=(7, 11),
        temporal_normal_folds=True,
    )
    hybrid_oof = fit_hypothesis_oof(features, gt, list(targets), targets, hybrid_cfg)
    assert min(hybrid_oof.oof_auc.values()) >= 0.75, hybrid_oof.oof_auc
    hybrid_mdl = HypothesisRouterModel(hybrid_cfg, list(targets), target_by_strategy=targets).fit(
        [features[sid] for sid in sample_ids], [gt[sid][1] or "NORMAL" for sid in sample_ids]
    )
    assert len(hybrid_mdl.hgb_models) == 2
    r_hyb = Router(
        strategy_ids=list(targets),
        ad_model=hybrid_mdl,
        guard=None,
        tau_route=0.0,
        dimension_names=[f"dim{i}" for i in range(5)],
        route_target="hypothesis",
        target_by_strategy=targets,
    )
    r_hyb_clone = Router.from_dict(json.loads(json.dumps(r_hyb.to_dict())))
    p_orig = r_hyb.probabilities(features["cpu000"])
    p_rest = r_hyb_clone.probabilities(features["cpu000"])
    assert all(abs(p_orig[k] - p_rest[k]) < 1e-12 for k in p_orig), (p_orig, p_rest)
    assert p_rest["CPU"] > 0.5
    print("hybrid HGB+LogReg + temporal_block_folds round trip: ok")

    # The degraded artifact must also persist and stay single-entry.
    degraded_router = Router(
        strategy_ids=["G"],
        ad_model=model,
        tau_route=None,
        degraded_to_r0=True,
        route_target="hypothesis",
    )
    restored = Router.from_dict(json.loads(json.dumps(degraded_router.to_dict())))
    assert restored.degraded_to_r0 and restored.strategy_ids == ["G"]
    print("degraded router round trip: ok")

    # Feature exclusion + graph_vector_for_dimensions alignment round trip (B8).
    from knowledge.eg_lite import EvidenceGraph, graph_vector_for_dimensions

    mock_graph = EvidenceGraph(
        sample_id="mock0",
        split="test",
        date="2022-05-01",
        window_start="",
        window_end="",
        signature=[1.0, 99.0, 2.0],
        dimension_names=["max_cpu_z", "max_self_time_ratio", "max_mem_z"],
        signals={},
        present=[],
        missing=[],
        gt_is_anomaly=False,
        gt_type=None,
        metric_ids=[],
        log_ids=[],
        span_ids=[],
        p1_features={"p1_topo_edge_dur_ms": 500.0, "p1_max_cpu_fz": 3.5},
    )
    kept_dims = [
        d for d in (list(mock_graph.dimension_names) + sorted(mock_graph.p1_features))
        if d not in UNANCHORED_TRACE_DUR_DIMS
    ]
    aligned = graph_vector_for_dimensions(mock_graph, kept_dims)
    assert kept_dims == ["max_cpu_z", "max_mem_z", "p1_max_cpu_fz"], kept_dims
    assert aligned == [1.0, 2.0, 3.5], aligned
    print("unanchored trace-duration exclusion + alignment: ok")

    print("library.router_fit selftest: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
