"""Baseline 4: Training-free Few-Shot RAG + SOP Agent (RCACopilot / Flow-of-Action paradigm)."""

from baselines.rag_sop.fusion import (
    decode_rag_sop,
    fit_small_models_for_draw,
    load_router_posteriors,
    ticket_meta_for_ids,
)
from baselines.rag_sop.prompt import (
    audit_prompt_text,
    build_rag_sop_request,
    load_sop_knowledge,
    render_example_block,
    render_examples_section,
)
from baselines.rag_sop.retriever import (
    TicketEntry,
    anonymize_case_text,
    build_phys_vectors,
    get_or_encode_embeddings,
    load_dataset_context,
    render_emb_summary,
    retrieve_examples,
)

__all__ = [
    "TicketEntry",
    "anonymize_case_text",
    "audit_prompt_text",
    "build_phys_vectors",
    "build_rag_sop_request",
    "decode_rag_sop",
    "fit_small_models_for_draw",
    "get_or_encode_embeddings",
    "load_dataset_context",
    "load_router_posteriors",
    "load_sop_knowledge",
    "render_emb_summary",
    "render_example_block",
    "render_examples_section",
    "retrieve_examples",
    "ticket_meta_for_ids",
]
