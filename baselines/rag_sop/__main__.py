"""CLI self-test for ``python -m baselines.rag_sop --selftest``."""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import numpy as np

from baselines.rag_sop.fusion import decode_rag_sop
from baselines.rag_sop.prompt import (
    audit_prompt_text,
    build_rag_sop_request,
    load_sop_knowledge,
    render_examples_section,
)
from baselines.rag_sop.retriever import TicketEntry, anonymize_case_text, retrieve_examples
from library.entity_rename import restore


class _DummyCfg:
    def metric_stats(self, _name: str):
        return {"med_val": 10.0, "p90_val": 20.0}


def _synth_record(svc: str, host: str, ts: str, err_msg: str) -> dict:
    return {
        "window_start": ts,
        "traces": (
            f"[T00] start_time={ts}, span_id=a1, parent_id=ROOT, service_name=frontend, "
            f"pod_name=frontend-0, node_name=node-1, operation=GET, status_code=0, duration_ms=20.0\n"
            f"[T01] start_time={ts}, span_id=b2, parent_id=a1, service_name={svc}, "
            f"pod_name={svc}-1, node_name={host}, operation=Call, status_code=ERROR, duration_ms=250.0"
        ),
        "logs": (
            f"[L00] timestamp={ts}, pod_name={svc}-1, node_name={host}, "
            f"log_name=app, severity=ERROR, message={err_msg}\n"
            f"[L01] timestamp={ts}, pod_name=adservice-0, node_name=node-1, "
            f"log_name=app, severity=INFO, message=org.jboss.byteman.rule.Rule.execute AdService--gc"
        ),
        "metrics": "",
        "timeseries": {},
        "label": {"has_anomaly": True, "anomaly_type": "NETWORK", "affected_service": svc},
    }


def selftest() -> int:
    # 1. Anonymizer hides all original service and host names consistently across text & label
    sample_text = (
        "frontend-91acc called cartservice-f013e on node-2; CartService latency spiked; "
        "FrontendLatency stayed normal; redis-cart unaffected."
    )
    anon_txt, anon_gold, mapping = anonymize_case_text(
        sample_text,
        ["frontend-91acc", "cartservice-f013e", "node-2", "redis-cart"],
        "cartservice-f013e",
    )
    assert "cartservice" not in anon_txt.lower(), anon_txt
    assert "frontend-91acc" not in anon_txt.lower(), anon_txt
    assert "node-2" not in anon_txt.lower(), anon_txt
    assert "FrontendLatency" in anon_txt, anon_txt
    assert "redis-cart" in anon_txt, anon_txt
    assert anon_gold == mapping["cartservice"], (anon_gold, mapping)
    assert anon_gold.startswith("SVC_"), anon_gold

    # 2. Retrieval strictly excludes query sample_id and query injection_id, distinct injections
    tickets = [
        TicketEntry("q1", "INJ_SELF", "CPU", "cartservice", _synth_record("cartservice", "node-2", "2025-06-06 08:00:00.000", "timeout"), np.array([1.0, 0.0])),
        TicketEntry("q2", "INJ_SELF", "CPU", "cartservice", _synth_record("cartservice", "node-2", "2025-06-06 08:01:00.000", "timeout"), np.array([1.0, 0.0])),
        TicketEntry("t1", "INJ_A", "CPU", "paymentservice", _synth_record("paymentservice", "node-3", "2025-06-06 09:00:00.000", "high cpu"), np.array([0.9, 0.1])),
        TicketEntry("t2", "INJ_A", "CPU", "paymentservice", _synth_record("paymentservice", "node-3", "2025-06-06 09:01:00.000", "high cpu"), np.array([0.89, 0.11])),
        TicketEntry("t3", "INJ_B", "NETWORK", "shippingservice", _synth_record("shippingservice", "node-4", "2025-06-06 10:00:00.000", "conn reset"), np.array([0.7, 0.7])),
        TicketEntry("t4", "INJ_C", "DISK", "node-5", _synth_record("currencyservice", "node-5", "2025-06-06 11:00:00.000", "disk full"), np.array([0.2, 0.98])),
    ]
    picked = retrieve_examples("q1", "INJ_SELF", np.array([1.0, 0.0]), tickets, m=3)
    assert len(picked) == 3
    assert all(e.injection != "INJ_SELF" for e in picked), picked
    assert len({e.injection for e in picked}) == 3, picked
    assert [e.sample_id for e in picked] == ["t1", "t3", "t4"], [e.sample_id for e in picked]

    # 3. Prompt builder + zero-leak audit + prefix-preserving view rename
    cfg = _DummyCfg()
    knowledge = load_sop_knowledge("nezha")
    ex_text = render_examples_section(picked, cfg, "nezha", anonymize=True)
    assert "paymentservice" not in ex_text.lower(), ex_text
    assert "shippingservice" not in ex_text.lower(), ex_text
    assert "byteman" not in ex_text.lower(), ex_text

    target_rec = _synth_record("cartservice", "node-2", "2025-06-06 12:00:00.000", "NullPointerException")
    row_plain, back_plain = build_rag_sop_request(
        target_rec, cfg, "nezha", "2025-06-06 12:00:00.000|demo",
        ("CPU", "NETWORK", "CODE_ERROR"), knowledge, ex_text,
    )
    assert not back_plain
    audit = audit_prompt_text(row_plain["user"])
    assert audit == {"date_hits": 0, "injection_log_hits": 0, "router_leak_hits": 0}, audit
    assert len(row_plain["user"]) < 40000, len(row_plain["user"])

    inv = ["frontend", "cartservice", "paymentservice", "shippingservice", "node-1", "node-2"]
    row_v0, back_v0 = build_rag_sop_request(
        target_rec, cfg, "nezha", "2025-06-06 12:00:00.000|demo",
        ("CPU", "NETWORK", "CODE_ERROR"), knowledge, ex_text,
        salt="v0", view_rename_inventory=inv,
    )
    marker = "### Entities by largest metric deviation"
    assert row_plain["user"].split(marker)[0] == row_v0["user"].split(marker)[0]
    audit_v0 = audit_prompt_text(row_v0["user"])
    assert audit_v0 == {"date_hits": 0, "injection_log_hits": 0, "router_leak_hits": 0}, audit_v0
    # Mapping round-trips cleanly
    for new_stem, old_stem in back_v0.items():
        assert restore(new_stem, back_v0) == old_stem

    # 4. Fusion helper checks
    out = decode_rag_sop(
        ("cartservice", "NETWORK"),
        [("cartservice", "NETWORK")] * 10,
        [("cartservice", "NETWORK")] * 8,
        {"CPU": 0.1, "NETWORK": 0.8, "CODE_ERROR": 0.1},
        {"cartservice": 0.7, "frontend": 0.3},
        {"CPU": 0.05, "NETWORK": 0.9, "CODE_ERROR": 0.05},
    )
    assert out["RAG-SOP greedy"] == (["cartservice"], "NETWORK")
    assert out["RAG-SOP fused"][0][0] == "cartservice" and out["RAG-SOP fused"][1] == "NETWORK"
    assert out["RAG-SOP+stat_type"][1] == "NETWORK"
    print("[baselines.rag_sop] selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG+SOP baseline self-test")
    parser.add_argument("--selftest", action="store_true", required=True)
    parser.parse_args()
    return selftest()


if __name__ == "__main__":
    sys.exit(main())
