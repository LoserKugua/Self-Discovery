"""Leak-free few-shot retrieval and entity anonymization for Baseline 4 (RAG + SOP).

Supports two retrieval backends over the aligned ``k-shot`` ticket pool:
  - ``phys``: z-score standardized name-free physical window features from
    ``library.type_head.vector(library.component_ranker.features(...))`` (zero GPU).
  - ``emb``: cosine similarity of frozen ``LLMs/Qwen3-Embedding-8B`` vectors over
    entity-anonymized, date-stripped, injection-cleaned compact telemetry summaries,
    cached to ``results/lib/r6/rag_sop/emb_cache/<dataset>_<split>.npz``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.data_adapter import DEFAULT_MANIFESTS  # noqa: E402
from knowledge.eg_lite import (  # noqa: E402
    _default_evidence_path,
    eg_config_from_profile,
    load_records,
    sample_id_for,
    strip_injection_logs,
)
from knowledge.signals import load_metric_norm_stats  # noqa: E402
from library.component_ranker import Baseline, features  # noqa: E402
from library.open_world_attrib import candidate_entities, compact_evidence, service_of, strip_dates  # noqa: E402
from library.profile import load_profile  # noqa: E402
from library.type_head import vector as type_vector  # noqa: E402

STATS_PATHS = {
    "aiops2021": pathlib.Path("results/lib/aiops2021_p2_hybrid/metric_norm_stats.json"),
    "aiops2022": pathlib.Path("results/lib/p2_hybrid_clean/metric_norm_stats.json"),
    "aiops2025": pathlib.Path("results/lib/aiops2025_p2_hybrid_v2_sft/metric_norm_stats.json"),
    "nezha": pathlib.Path("results/lib/nezha_p2_hybrid/metric_norm_stats.json"),
}
FIXED_INFRA_RE = re.compile(r"redis|mysql|mongo|tidb|tikv|servicetest|istio", re.I)
HOST_RE = re.compile(r"^(?:node-|aiops-k8s-)\d", re.I)
POD_HASH_RE = re.compile(r"-(?=[0-9a-f]*\d)[0-9a-f]{5}$", re.I)
CAMEL_TOKEN_RE = re.compile(r"\b(?:[A-Z][a-z]+){2,}\b")


@dataclass(frozen=True)
class TicketEntry:
    sample_id: str
    injection: str
    true_type: str
    gold_entity: str
    record: Mapping[str, Any]
    vec: np.ndarray


def resolve_stats_path(dataset: str) -> pathlib.Path:
    """Prefer Route 4 multi-day ``metric_norm_stats.json`` when present locally."""
    r4_path = pathlib.Path("results/lib/r4/data") / dataset / "metric_norm_stats.json"
    if r4_path.exists():
        return r4_path
    return STATS_PATHS[dataset]


def resolve_manifest_path(dataset: str) -> pathlib.Path:
    r4_path = pathlib.Path("results/lib/r4/data") / dataset / "split_manifest.json"
    if r4_path.exists():
        return r4_path
    return DEFAULT_MANIFESTS[dataset]


def load_dataset_context(dataset: str) -> Tuple[Any, Baseline, str]:
    """Return ``(eg_config, span_baseline, stats_source_path)`` for ``dataset``."""
    import json

    stats_path = resolve_stats_path(dataset)
    manifest_path = resolve_manifest_path(dataset)
    profile = load_profile("2gpu")
    cfg = dataclasses.replace(
        eg_config_from_profile(profile, None, dataset=dataset),
        norm_stats=load_metric_norm_stats(stats_path),
    )
    train_recs = {
        sample_id_for(r): strip_injection_logs(dict(r))
        for r in load_records(_default_evidence_path(dataset, "train"), "train")
    }
    extra_path = manifest_path.parent / "extra_records.jsonl"
    if extra_path.exists():
        with extra_path.open(encoding="utf-8") as handle:
            for line in handle:
                rec = strip_injection_logs(json.loads(line))
                train_recs.setdefault(sample_id_for(rec), rec)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    norm_ids = [
        e["sample_id"]
        for e in manifest["entries"]
        if e["split"] == "train" and not e["label_has_anomaly"]
    ]
    normals = [train_recs[sid] for sid in norm_ids if sid in train_recs]
    if not normals:
        raise RuntimeError(f"[rag_sop] no D_tr normals loaded for {dataset} from {manifest_path}")
    return cfg, Baseline(normals), str(stats_path)


def _alpha_code(idx: int) -> str:
    """Convert 0-based index into ``A, B, ..., Z, AA, AB, ...``."""
    chars: List[str] = []
    n = idx
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _build_anon_map(entity_names: Iterable[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build deterministic ``(stem_map, hash_map)`` mapping hosts to ``HOST_k`` and services to ``SVC_X``."""
    hosts = set()
    services = set()
    pod_hashes = set()
    for raw in entity_names:
        if not raw:
            continue
        for part in str(raw).split(","):
            part = part.strip()
            if not part:
                continue
            for end in part.split("_"):
                found_hash = POD_HASH_RE.search(end)
                if found_hash:
                    pod_hashes.add(found_hash.group(0)[1:].lower())
                stem = service_of(end)
                if not stem or FIXED_INFRA_RE.search(stem):
                    continue
                if HOST_RE.match(stem):
                    hosts.add(stem)
                else:
                    services.add(stem)

    mapping: Dict[str, str] = {}
    for idx, h in enumerate(sorted(hosts), 1):
        mapping[h] = f"HOST_{idx}"
    for idx, s in enumerate(sorted(services)):
        mapping[s] = f"SVC_{_alpha_code(idx)}"
    hash_map = {h: "" for h in sorted(pod_hashes)}
    return mapping, hash_map


def _apply_anon_regex(
    text: str,
    stem_map: Mapping[str, str],
    hash_map: Mapping[str, str],
    raw_names: Iterable[str] = (),
) -> str:
    """Single-pass longest-first case-insensitive boundary-aware anonymization."""
    if not stem_map and not hash_map and not raw_names:
        return text

    # Also match full raw pod names (e.g. cartservice-f013e or cartservice-2-1) collapsing to SVC_X
    full_map: Dict[str, str] = {}
    for raw in raw_names:
        tok = str(raw or "").strip()
        if not tok or "_" in tok:
            continue
        stem = service_of(tok)
        if stem in stem_map:
            full_map[tok.lower()] = stem_map[stem]
    for stem, ph in stem_map.items():
        full_map[stem.lower()] = ph
        if stem.startswith("ts-"):
            full_map[stem[3:].replace("-", "").lower()] = ph

    # Collapse full pod/replica strings before bare stems so no trailing hash/replica survives
    keys = sorted(full_map, key=lambda n: (-len(n), n))
    if not keys:
        return text
    parts = []
    for name in keys:
        tail = r"(?!\d)" if name[-1].isdigit() else r"(?![A-Za-z])"
        parts.append(re.escape(name) + tail)
    pattern = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(parts) + ")", re.I)

    out = pattern.sub(lambda m: full_map[m.group(0).lower()], text)
    # Strip any leftover 5-hex pod hashes linked to mapped entities
    if hash_map:
        h_pat = re.compile(r"-(?:" + "|".join(re.escape(h) for h in sorted(hash_map, key=len, reverse=True)) + r")(?![0-9A-Za-z])", re.I)
        out = h_pat.sub("", out)
    # Also collapse dangling replica suffix directly after a placeholder (e.g. SVC_A-0 -> SVC_A)
    out = re.sub(r"\b((?:SVC_[A-Z]+|HOST_\d+))-(?:2-)?\d+\b", r"\1", out)
    out = re.sub(r"\b((?:SVC_[A-Z]+|HOST_\d+))-[0-9a-f]{5}\b", r"\1", out)
    return out


def anonymize_case_text(
    text: str,
    entity_names: Sequence[str],
    gold_entity: str,
) -> Tuple[str, str, Dict[str, str]]:
    """Anonymize services, pods, and hosts consistently across one example case and its label."""
    all_names = list(entity_names) + [g.strip() for g in str(gold_entity or "").split(",") if g.strip()]
    stem_map, hash_map = _build_anon_map(all_names)
    anon_text = _apply_anon_regex(text, stem_map, hash_map, all_names)
    gold_parts = [g.strip() for g in str(gold_entity or "").split(",") if g.strip()]
    anon_gold_parts = []
    for gp in gold_parts:
        stem = service_of(gp)
        if stem in stem_map:
            anon_gold_parts.append(stem_map[stem])
        else:
            anon_gold_parts.append(stem or gp)
    anon_gold = ", ".join(anon_gold_parts)
    return anon_text, anon_gold, dict(stem_map)


def build_phys_vectors(
    records_by_id: Mapping[str, Mapping[str, Any]],
    sample_ids: Sequence[str],
    cfg: Any,
    dataset: str,
    baseline: Baseline,
    fit_ids: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Compute z-score standardized, L2-normalized name-free physical vectors.

    Standardization stats are computed strictly on ``fit_ids`` (the available ticket pool)
    when supplied so zero test distribution statistics leak into retrieval.
    """
    raw_vecs = {
        sid: type_vector(features(records_by_id[sid], cfg, dataset, baseline)).astype(np.float64)
        for sid in sample_ids
    }
    stat_ids = list(fit_ids) if fit_ids else list(sample_ids)
    mat = np.vstack([raw_vecs[sid] for sid in stat_ids])
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    out: Dict[str, np.ndarray] = {}
    for sid, vec in raw_vecs.items():
        z = (vec - mean) / std
        norm = float(np.linalg.norm(z))
        out[sid] = (z / norm) if norm > 1e-9 else z
    return out


def render_emb_summary(record: Mapping[str, Any], cfg: Any, dataset: str) -> str:
    """Entity-anonymized, date-stripped compact summary for frozen embedding retrieval."""
    clean = strip_injection_logs(dict(record))
    entities = candidate_entities(clean, dataset)
    body = strip_dates(
        compact_evidence(clean, cfg, dataset, max_series=16, per_metric=3, max_logs=8, max_spans=8)
    )
    anon_body, _, _ = anonymize_case_text(body, entities, "")
    return anon_body[:2400]


def get_or_encode_embeddings(
    dataset: str,
    split_tag: str,
    records_by_id: Mapping[str, Mapping[str, Any]],
    sample_ids: Sequence[str],
    cfg: Any,
    cache_dir: pathlib.Path,
    model_path: str = "LLMs/Qwen3-Embedding-8B",
    device: str = "cuda:0",
    batch_size: int = 16,
    max_length: int = 1024,
) -> Dict[str, np.ndarray]:
    """Load cached frozen Qwen3 embeddings or encode missing IDs once on GPU."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{dataset}_{split_tag}.npz"
    cached: Dict[str, np.ndarray] = {}
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        for sid, vec in zip(data["ids"].tolist(), data["vecs"]):
            cached[str(sid)] = vec.astype(np.float64)

    missing = [sid for sid in sample_ids if sid not in cached]
    if missing:
        from library.emb_selector import Qwen3Embedder, format_query

        print(f"[rag_sop.emb] encoding {len(missing)} windows for {dataset}/{split_tag} on {device}...",
              flush=True)
        texts = [format_query(render_emb_summary(records_by_id[sid], cfg, dataset)) for sid in missing]
        embedder = Qwen3Embedder(model_path, device=device)
        vecs = embedder.encode(texts, batch_size=batch_size, max_length=max_length,
                               label=f"{dataset}_{split_tag}")
        del embedder
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        for sid, vec in zip(missing, vecs):
            v = vec.astype(np.float64)
            n = float(np.linalg.norm(v))
            cached[sid] = (v / n) if n > 1e-9 else v
        all_ids = sorted(cached)
        np.savez(
            cache_path,
            ids=np.array(all_ids),
            vecs=np.vstack([cached[s] for s in all_ids]).astype(np.float32),
        )
        print(f"[rag_sop.emb] saved {len(all_ids)} vectors to {cache_path}", flush=True)
    return {sid: cached[sid] for sid in sample_ids}


def retrieve_examples(
    query_id: str,
    query_injection: str,
    query_vec: np.ndarray,
    ticket_entries: Sequence[TicketEntry],
    m: int = 3,
) -> List[TicketEntry]:
    """Retrieve top-``m`` most similar distinct-injection tickets, excluding query injection.

    Deterministic tie-break by ``sample_id`` ascending.
    """
    candidates = [
        entry
        for entry in ticket_entries
        if entry.sample_id != query_id and entry.injection != query_injection
    ]
    if not candidates or m <= 0:
        return []

    ranked = sorted(
        candidates,
        key=lambda e: (-float(np.dot(query_vec, e.vec)), e.sample_id),
    )
    chosen: List[TicketEntry] = []
    seen_inj = set()
    for entry in ranked:
        if entry.injection in seen_inj:
            continue
        chosen.append(entry)
        seen_inj.add(entry.injection)
        if len(chosen) >= m:
            break
    return chosen
