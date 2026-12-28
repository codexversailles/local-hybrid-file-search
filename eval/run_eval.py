from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import statistics
import time
from typing import Any
import urllib.request

import numpy as np
import pymupdf
from rich.console import Console
from rich.table import Table

from file_search.chunker import (
    ChunkingConfig,
    DocumentChunk,
    SanitizedDocument,
    chunk_document,
    sanitize_office_text,
)
from file_search.embedders import (
    Embedder,
    EmbeddingCache,
    FastEmbedAdapter,
    VectorType,
    build_embedder,
    compose_chunk_passage,
    detect_physical_cores,
    postprocess_embeddings,
)
from file_search.index_sqlite import (
    CascadeGateConfig,
    HybridSQLiteIndex,
    LanceDBComparisonIndex,
)
from file_search.rrf import RRFConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE_DIR = REPO_ROOT / ".cache" / "hf_slices"
RAW_EMBEDDING_CACHE_PATH = REPO_ROOT / ".cache" / "raw_embeddings.sqlite"
SIBLING_REPO2_CACHE = (
    REPO_ROOT.parent / "doc-context-tax-debugger" / ".cache" / "hf_slices"
)
DEFAULT_QUERIES_PATH = REPO_ROOT / "eval" / "queries.jsonl"
DEFAULT_CONFIG_PATH = REPO_ROOT / "contracts" / "rrf_config.json"
DEFAULT_RESULTS_DIR = REPO_ROOT / "eval" / "results"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query_type: str
    query: str
    relevant_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class ModeMetrics:
    mode: str
    model_id: str
    dim: int
    vector_type: str
    recall_at_5: float
    hit_rate_at_5: float
    mrr_at_10: float
    ndcg_at_10: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    db_size_kb: float
    fast_path_pct: float
    by_query_type: dict[str, dict[str, float]]


def _fetch_json(url: str, timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(
        url, headers={"User-Agent": "local-hybrid-file-search/0.1"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_enron_slice(
    cache_dir: Path = LOCAL_CACHE_DIR, count: int = 40
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"enron_slice_{count}.json"
    if target.exists():
        return json.loads(target.read_text(encoding="utf-8"))

    sibling_file = SIBLING_REPO2_CACHE / f"enron_slice_{count}.json"
    if sibling_file.exists():
        shutil.copy2(sibling_file, target)
        return json.loads(target.read_text(encoding="utf-8"))

    url = (
        f"{HF_ROWS_API}?dataset=corbt%2Fenron-emails"
        f"&config=default&split=train&offset=0&length={count}"
    )
    payload = _fetch_json(url)
    emails: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = item["row"]
        to_list = row.get("to") or []
        to_str = ", ".join(to_list) if isinstance(to_list, list) else str(to_list)
        raw_message = (
            f"Message-ID: {row.get('message_id', '')}\n"
            f"Mime-Version: 1.0\n"
            f"Content-Type: text/plain; charset=us-ascii\n"
            f"X-From: {row.get('from', '')}\n"
            f"X-To: {to_str}\n"
            f"X-FileName: {row.get('file_name', '')}\n"
            f"Subject: {row.get('subject', '')}\n\n"
            f"{row.get('body', '')}"
        )
        emails.append(
            {
                "id": row.get("message_id", f"enron_{item['row_idx']}"),
                "subject": row.get("subject", ""),
                "raw_message": raw_message,
                "raw_body": row.get("body", ""),
            }
        )
    target.write_text(json.dumps(emails, indent=2), encoding="utf-8")
    return emails


def ensure_doclaynet_slice(
    cache_dir: Path = LOCAL_CACHE_DIR,
    offsets: tuple[int, ...] = (0, 20, 40, 60, 80, 100),
    per_offset: int = 2,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = cache_dir / "doclaynet_pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    total = len(offsets) * per_offset
    target = cache_dir / f"doclaynet_slice_{total}.json"
    if target.exists():
        records = json.loads(target.read_text(encoding="utf-8"))
        if all(Path(r["pdf_path"]).exists() for r in records):
            return records

    sibling_meta = SIBLING_REPO2_CACHE / f"doclaynet_slice_{total}.json"
    if sibling_meta.exists():
        sibling_records = json.loads(sibling_meta.read_text(encoding="utf-8"))
        copied_records: list[dict[str, Any]] = []
        for rec in sibling_records:
            src_pdf = Path(rec["pdf_path"])
            dst_pdf = pdf_dir / src_pdf.name
            if src_pdf.exists() and not dst_pdf.exists():
                shutil.copy2(src_pdf, dst_pdf)
            updated = dict(rec)
            updated["pdf_path"] = str(dst_pdf if dst_pdf.exists() else src_pdf)
            copied_records.append(updated)
        target.write_text(json.dumps(copied_records, indent=2), encoding="utf-8")
        return copied_records

    records = []
    idx = 0
    for offset in offsets:
        url = (
            f"{HF_ROWS_API}?dataset=docling-project%2FDocLayNet-v1.2"
            f"&config=default&split=test&offset={offset}&length={per_offset}"
        )
        payload = _fetch_json(url)
        for item in payload.get("rows", []):
            row = item["row"]
            meta = row.get("metadata", {})
            orig_name = str(meta.get("original_filename", f"doc_{idx}.pdf"))
            safe_name = "".join(
                ch if ch.isalnum() or ch in "._-" else "_" for ch in orig_name
            )
            pdf_path = pdf_dir / f"{idx:02d}_{safe_name}"
            if pdf_path.suffix.lower() != ".pdf":
                pdf_path = pdf_path.with_suffix(".pdf")
            pdf_field = row.get("pdf")
            if isinstance(pdf_field, str) and pdf_field:
                pdf_path.write_bytes(base64.b64decode(pdf_field))
            cell_lines: list[str] = []
            for group in row.get("pdf_cells", []) or []:
                texts = [
                    str(c.get("text", "")).strip()
                    for c in group
                    if isinstance(c, dict) and str(c.get("text", "")).strip()
                ]
                if texts:
                    cell_lines.append(" ".join(texts))
            records.append(
                {
                    "index": idx,
                    "original_filename": orig_name,
                    "doc_category": str(meta.get("doc_category", "unknown")),
                    "page_no": int(meta.get("page_no", 1)),
                    "pdf_cells_text": "\n".join(cell_lines),
                    "pdf_path": str(pdf_path),
                }
            )
            idx += 1
    target.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def _extract_pdf_pages(pdf_path: Path, fallback_text: str) -> list[str]:
    if not pdf_path.exists():
        return [fallback_text]
    pages: list[str] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for page in doc:
            pages.append(page.get_text("text"))
    joined = "\n".join(p.strip() for p in pages if p.strip())
    if len(joined) < 30 and fallback_text.strip():
        return [fallback_text]
    return pages


def load_and_chunk_corpus(
    chunk_cfg: ChunkingConfig,
    cache_dir: Path = LOCAL_CACHE_DIR,
) -> tuple[list[SanitizedDocument], list[DocumentChunk]]:
    emails = ensure_enron_slice(cache_dir=cache_dir)
    pdfs = ensure_doclaynet_slice(cache_dir=cache_dir)

    documents: list[SanitizedDocument] = []
    chunks: list[DocumentChunk] = []

    for idx, item in enumerate(emails):
        doc_id = f"enron_{idx:02d}"
        raw_msg = str(item.get("raw_message", ""))
        subject = str(item.get("subject", "")).strip()
        title = subject if subject else f"Enron Memo {idx:02d}"
        cleaned = sanitize_office_text(raw_msg, truncate_replies=False)
        documents.append(
            SanitizedDocument(
                doc_id=doc_id,
                source="corbt/enron-emails",
                title=title,
                category="email",
                raw_bytes=len(raw_msg.encode("utf-8")),
                clean_bytes=len(cleaned.encode("utf-8")),
                cleaned_text=cleaned,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                cleaned_text=cleaned,
                config=chunk_cfg,
            )
        )

    for rec in pdfs:
        idx = int(rec["index"])
        doc_id = f"doclaynet_{idx:02d}"
        orig_name = str(rec["original_filename"])
        page_no = int(rec.get("page_no", 1))
        title = f"{orig_name} (p.{page_no})"
        fallback = str(rec.get("pdf_cells_text", ""))
        pages = _extract_pdf_pages(Path(rec["pdf_path"]), fallback)
        raw_joined = "\n\n".join(pages)
        cleaned = sanitize_office_text(pages=pages)
        if len(cleaned) < len(fallback) * 0.5 and fallback.strip():
            cleaned = sanitize_office_text(fallback)
        documents.append(
            SanitizedDocument(
                doc_id=doc_id,
                source="docling-project/DocLayNet-v1.2",
                title=title,
                category=str(rec.get("doc_category", "financial_reports")),
                raw_bytes=len(raw_joined.encode("utf-8")),
                clean_bytes=len(cleaned.encode("utf-8")),
                cleaned_text=cleaned,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                cleaned_text=cleaned,
                config=chunk_cfg,
            )
        )

    return documents, chunks


def load_queries(path: Path = DEFAULT_QUERIES_PATH) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        queries.append(
            EvalQuery(
                query_id=str(obj["query_id"]),
                query_type=str(obj["query_type"]),
                query=str(obj["query"]),
                relevant_doc_ids=tuple(str(x) for x in obj["relevant_doc_ids"]),
            )
        )
    return queries


def _unique_doc_order(doc_ids: list[str], limit: int = 10) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for did in doc_ids:
        if did not in seen:
            seen.add(did)
            ordered.append(did)
            if len(ordered) >= limit:
                break
    return ordered


def score_single_ranking(
    ranked_doc_ids: list[str],
    relevant_doc_ids: tuple[str, ...],
) -> tuple[float, float, float, float]:
    rel_set = set(relevant_doc_ids)
    if not rel_set:
        return 0.0, 0.0, 0.0, 0.0

    top5 = ranked_doc_ids[:5]
    top10 = ranked_doc_ids[:10]

    hits_at_5 = len(set(top5) & rel_set)
    denom_5 = min(len(rel_set), 5)
    recall_5 = hits_at_5 / denom_5
    hit_5 = 1.0 if hits_at_5 > 0 else 0.0

    rr = 0.0
    for idx, did in enumerate(top10, start=1):
        if did in rel_set:
            rr = 1.0 / idx
            break

    dcg = 0.0
    for idx, did in enumerate(top10, start=1):
        if did in rel_set:
            dcg += 1.0 / math.log2(idx + 1.0)
    ideal_hits = min(len(rel_set), 10)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_hits + 1))
    ndcg_10 = (dcg / idcg) if idcg > 0.0 else 0.0
    return recall_5, hit_5, rr, ndcg_10


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    weight = pos - lo
    return sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight


def _summarize_mode(
    mode_name: str,
    model_id: str,
    dim: int,
    vector_type: str,
    db_kb: float,
    rows: list[tuple[str, float, float, float, float, float]],
    *,
    fast_path_pct: float = 0.0,
) -> ModeMetrics:
    latencies = sorted(r[5] for r in rows)
    by_type: dict[str, dict[str, float]] = {}
    for qtype in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == qtype]
        by_type[qtype] = {
            "recall_at_5": statistics.mean(r[1] for r in sub),
            "hit_rate_at_5": statistics.mean(r[2] for r in sub),
            "mrr_at_10": statistics.mean(r[3] for r in sub),
            "ndcg_at_10": statistics.mean(r[4] for r in sub),
        }
    return ModeMetrics(
        mode=mode_name,
        model_id=model_id,
        dim=dim,
        vector_type=vector_type,
        recall_at_5=statistics.mean(r[1] for r in rows),
        hit_rate_at_5=statistics.mean(r[2] for r in rows),
        mrr_at_10=statistics.mean(r[3] for r in rows),
        ndcg_at_10=statistics.mean(r[4] for r in rows),
        mean_ms=statistics.mean(latencies),
        p50_ms=_percentile(latencies, 0.50),
        p95_ms=_percentile(latencies, 0.95),
        db_size_kb=db_kb,
        fast_path_pct=fast_path_pct,
        by_query_type=by_type,
    )


def evaluate_index_four_way(
    index: HybridSQLiteIndex,
    embedder: Embedder,
    queries: list[EvalQuery],
    rrf_cfg: RRFConfig,
    gate_cfg: CascadeGateConfig,
    *,
    live_query_embedder: Embedder | None = None,
    precomputed_query_vecs: np.ndarray | None = None,
) -> list[ModeMetrics]:
    db_kb = index.disk_size_bytes(checkpoint=True) / 1024.0
    pool_k = max(rrf_cfg.candidate_pool_k, 20)
    q_vecs = (
        precomputed_query_vecs
        if precomputed_query_vecs is not None
        else embedder.encode_queries([q.query for q in queries])
    )
    active_live_emb = live_query_embedder or embedder

    fts_records: list[tuple[str, float, float, float, float, float]] = []
    dense_records: list[tuple[str, float, float, float, float, float]] = []
    hybrid_records: list[tuple[str, float, float, float, float, float]] = []
    cascaded_records: list[tuple[str, float, float, float, float, float]] = []
    fast_path_hits = 0

    for idx, q in enumerate(queries):
        t0 = time.perf_counter()
        fts_hits = index.search_fts(q.query, top_k=pool_k)
        fts_ms = (time.perf_counter() - t0) * 1000.0
        fts_docs = _unique_doc_order([h.doc_id for h in fts_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(fts_docs, q.relevant_doc_ids)
        fts_records.append((q.query_type, r5, h5, rr, ndcg, fts_ms))

        qv = q_vecs[idx]
        t1 = time.perf_counter()
        dense_hits = index.search_dense(qv, top_k=pool_k)
        dense_db_ms = (time.perf_counter() - t1) * 1000.0
        dense_docs = _unique_doc_order([h.doc_id for h in dense_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(dense_docs, q.relevant_doc_ids)
        dense_records.append((q.query_type, r5, h5, rr, ndcg, dense_db_ms))

        t2 = time.perf_counter()
        hybrid_hits = index.search_hybrid(q.query, qv, rrf_config=rrf_cfg, top_k=10)
        hybrid_db_ms = (time.perf_counter() - t2) * 1000.0
        hybrid_docs = _unique_doc_order([h.doc_id for h in hybrid_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(hybrid_docs, q.relevant_doc_ids)
        hybrid_records.append((q.query_type, r5, h5, rr, ndcg, hybrid_db_ms))

        casc = index.search_hybrid_cascaded(
            q.query,
            active_live_emb,
            rrf_config=rrf_cfg,
            gate_config=gate_cfg,
            top_k=10,
        )
        if casc.fast_path_used:
            fast_path_hits += 1
        casc_docs = _unique_doc_order([h.doc_id for h in casc.hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(casc_docs, q.relevant_doc_ids)
        cascaded_records.append((q.query_type, r5, h5, rr, ndcg, casc.total_ms))

    fast_pct = 100.0 * fast_path_hits / max(len(queries), 1)
    return [
        _summarize_mode(
            "FTS5 BM25 Only",
            embedder.model_id,
            embedder.dim,
            embedder.vector_type,
            db_kb,
            fts_records,
            fast_path_pct=100.0,
        ),
        _summarize_mode(
            "Dense vec0 Only (Cached Query)",
            embedder.model_id,
            embedder.dim,
            embedder.vector_type,
            db_kb,
            dense_records,
        ),
        _summarize_mode(
            "Hybrid RRF (Cached Query)",
            embedder.model_id,
            embedder.dim,
            embedder.vector_type,
            db_kb,
            hybrid_records,
        ),
        _summarize_mode(
            "Cascaded Hybrid RRF (Live Gate)",
            embedder.model_id,
            embedder.dim,
            embedder.vector_type,
            db_kb,
            cascaded_records,
            fast_path_pct=fast_pct,
        ),
    ]


def measure_cold_single_query_latency(
    model_id: str,
    queries: list[EvalQuery],
    cache_dir: Path,
    sample_count: int = 12,
) -> dict[str, float]:
    uncached_emb = FastEmbedAdapter(
        model_id=model_id,
        mrl_dim=256 if "nomic" in model_id or "gemma" in model_id else None,
        vector_type="int8",
        cache_dir=cache_dir,
        embedding_cache=None,
    )
    uncached_emb.encode_queries([queries[0].query])
    latencies: list[float] = []
    for q in queries[:sample_count]:
        t0 = time.perf_counter()
        uncached_emb.encode_queries([q.query])
        latencies.append((time.perf_counter() - t0) * 1000.0)
    latencies.sort()
    return {
        "cold_neural_mean_ms": statistics.mean(latencies),
        "cold_neural_p50_ms": _percentile(latencies, 0.50),
        "cold_neural_p95_ms": _percentile(latencies, 0.95),
    }


def run_nomic_gotcha_ablation(
    model_id: str,
    chunks: list[DocumentChunk],
    queries: list[EvalQuery],
    *,
    cache_dir: Path,
    embedding_cache: EmbeddingCache | None,
) -> dict[str, Any]:
    passages = [
        compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
        for c in chunks
    ]
    titles = [c.title for c in chunks]
    query_strings = [q.query for q in queries]

    pref_emb = FastEmbedAdapter(
        model_id=model_id,
        mrl_dim=768,
        use_prefixes=True,
        normalize=False,
        cache_dir=cache_dir,
        embedding_cache=embedding_cache,
    )
    nopref_emb = FastEmbedAdapter(
        model_id=model_id,
        mrl_dim=768,
        use_prefixes=False,
        normalize=False,
        cache_dir=cache_dir,
        embedding_cache=embedding_cache,
    )

    raw_doc_pref = pref_emb.encode_documents(passages, titles=titles)
    raw_q_pref = pref_emb.encode_queries(query_strings)
    raw_doc_nopref = nopref_emb.encode_documents(passages, titles=titles)
    raw_q_nopref = nopref_emb.encode_queries(query_strings)

    raw_norms = np.linalg.norm(raw_doc_pref[:8], axis=1)

    variants = [
        ("Prefixes + L2-Norm (Contract)", raw_doc_pref, raw_q_pref, True, True, "dot"),
        ("No Prefixes + L2-Norm", raw_doc_nopref, raw_q_nopref, False, True, "dot"),
        (
            "Prefixes + Unnormalized (L2 Dist)",
            raw_doc_pref,
            raw_q_pref,
            True,
            False,
            "l2",
        ),
        (
            "No Prefixes + Unnormalized (L2 Dist)",
            raw_doc_nopref,
            raw_q_nopref,
            False,
            False,
            "l2",
        ),
    ]

    results: list[dict[str, Any]] = []
    for label, raw_d, raw_q, use_pref, do_norm, metric in variants:
        d_vecs = postprocess_embeddings(
            raw_d, target_dim=256, normalize=do_norm, vector_type="float32"
        )
        q_vecs = postprocess_embeddings(
            raw_q, target_dim=256, normalize=do_norm, vector_type="float32"
        )

        r5_list: list[float] = []
        mrr_list: list[float] = []
        ndcg_list: list[float] = []
        vague_r5: list[float] = []

        for q_idx, q in enumerate(queries):
            qv = q_vecs[q_idx]
            if metric == "dot":
                scores = d_vecs @ qv
                top_idx = np.argsort(-scores)
            else:
                dists = np.linalg.norm(d_vecs - qv, axis=1)
                top_idx = np.argsort(dists)

            ranked_docs = _unique_doc_order(
                [chunks[int(i)].doc_id for i in top_idx], limit=10
            )
            r5, _, rr, ndcg = score_single_ranking(ranked_docs, q.relevant_doc_ids)
            r5_list.append(r5)
            mrr_list.append(rr)
            ndcg_list.append(ndcg)
            if q.query_type == "vague_semantic":
                vague_r5.append(r5)

        results.append(
            {
                "variant": label,
                "mrl_dim": 256,
                "use_prefixes": use_pref,
                "l2_normalized": do_norm,
                "metric": metric,
                "doc_norm_mean": float(np.mean(np.linalg.norm(d_vecs, axis=1))),
                "recall_at_5": statistics.mean(r5_list),
                "vague_recall_at_5": statistics.mean(vague_r5),
                "mrr_at_10": statistics.mean(mrr_list),
                "ndcg_at_10": statistics.mean(ndcg_list),
            }
        )

    return {
        "model_id": model_id,
        "raw_fastembed_768_norm_min": float(np.min(raw_norms)),
        "raw_fastembed_768_norm_mean": float(np.mean(raw_norms)),
        "raw_fastembed_768_norm_max": float(np.max(raw_norms)),
        "variants": results,
    }


def _render_tables(
    console: Console,
    four_way: list[ModeMetrics],
    mrl_rows: list[dict[str, Any]],
    ablation: dict[str, Any],
    migration: dict[str, Any],
    cold_neural: dict[str, float],
    wall_s: float,
) -> None:
    t1 = Table(title="4-Way Retrieval Benchmark (FTS5 vs vec0 vs RRF vs Cascaded Gate)")
    t1.add_column("Mode", style="bold")
    t1.add_column("Recall@5", justify="right")
    t1.add_column("MRR@10", justify="right")
    t1.add_column("NDCG@10", justify="right")
    t1.add_column("Vague R@5", justify="right")
    t1.add_column("Exact R@5", justify="right")
    t1.add_column("FastPath%", justify="right")
    t1.add_column("p50 (ms)", justify="right")
    t1.add_column("p95 (ms)", justify="right")
    t1.add_column(".db (KB)", justify="right")

    for m in four_way:
        vague = m.by_query_type.get("vague_semantic", {}).get("recall_at_5", 0.0)
        exact = m.by_query_type.get("exact_lexical", {}).get("recall_at_5", 0.0)
        t1.add_row(
            m.mode,
            f"{m.recall_at_5:.3f}",
            f"{m.mrr_at_10:.3f}",
            f"{m.ndcg_at_10:.3f}",
            f"{vague:.3f}",
            f"{exact:.3f}",
            f"{m.fast_path_pct:.0f}%",
            f"{m.p50_ms:.2f}",
            f"{m.p95_ms:.2f}",
            f"{m.db_size_kb:.1f}",
        )
    console.print(t1)

    t2 = Table(title="Matryoshka (MRL) & int8 Scalar Quantization Sweep (Single .db)")
    t2.add_column("Config", style="bold")
    t2.add_column("Dense R@5", justify="right")
    t2.add_column("Dense MRR", justify="right")
    t2.add_column("Hybrid R@5", justify="right")
    t2.add_column("Hybrid MRR", justify="right")
    t2.add_column("Cascade R@5", justify="right")
    t2.add_column("Cascade p50", justify="right")
    t2.add_column(".db (KB)", justify="right")
    for row in mrl_rows:
        t2.add_row(
            row["label"],
            f"{row['dense_recall_at_5']:.3f}",
            f"{row['dense_mrr_at_10']:.3f}",
            f"{row['hybrid_recall_at_5']:.3f}",
            f"{row['hybrid_mrr_at_10']:.3f}",
            f"{row['cascade_recall_at_5']:.3f}",
            f"{row['cascade_p50_ms']:.2f} ms",
            f"{row['db_size_kb']:.1f}",
        )
    console.print(t2)

    t3 = Table(
        title=(
            f"FastEmbed {ablation['model_id']} Prefix & L2-Norm Ablation "
            f"(Raw 768-d Norm Mean = {ablation['raw_fastembed_768_norm_mean']:.2f})"
        )
    )
    t3.add_column("Variant (MRL-256)", style="bold")
    t3.add_column("Vec Norm", justify="right")
    t3.add_column("Overall R@5", justify="right")
    t3.add_column("Vague R@5", justify="right")
    t3.add_column("MRR@10", justify="right")
    t3.add_column("NDCG@10", justify="right")
    for v in ablation["variants"]:
        t3.add_row(
            v["variant"],
            f"{v['doc_norm_mean']:.2f}",
            f"{v['recall_at_5']:.3f}",
            f"{v['vague_recall_at_5']:.3f}",
            f"{v['mrr_at_10']:.3f}",
            f"{v['ndcg_at_10']:.3f}",
        )
    console.print(t3)

    console.print(
        f"[bold]Cold Single-Query Neural Fallback ({detect_physical_cores()} Physical Cores):[/bold] "
        f"p50 = {cold_neural['cold_neural_p50_ms']:.2f} ms, "
        f"mean = {cold_neural['cold_neural_mean_ms']:.2f} ms, "
        f"p95 = {cold_neural['cold_neural_p95_ms']:.2f} ms"
    )
    console.print(
        f"[bold]Zero-Recompute Model-Swap Migration (768 float32 -> 256 int8):[/bold] "
        f"{migration['bytes_before'] / 1024.0:.1f} KB -> {migration['bytes_after'] / 1024.0:.1f} KB "
        f"({migration['size_reduction_pct']:.1f}% smaller) in [bold]{migration['elapsed_ms']:.1f} ms[/bold] | "
        f"Post-swap Hybrid Recall@5 = {migration['post_hybrid_recall_at_5']:.3f}, "
        f"Cascade Recall@5 = {migration['post_cascade_recall_at_5']:.3f}"
    )
    console.print(f"[bold]Total Benchmark Wall Time:[/bold] {wall_s:.2f} s")


def run_benchmark(
    *,
    model_id: str = "nomic-ai/nomic-embed-text-v1.5-Q",
    extra_models: list[str] | None = None,
    compare_lancedb: bool = False,
    use_cache: bool = True,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    console = Console()
    results_dir.mkdir(parents=True, exist_ok=True)
    chunk_cfg = ChunkingConfig.from_json(DEFAULT_CONFIG_PATH)
    rrf_cfg = RRFConfig.from_json(DEFAULT_CONFIG_PATH)
    gate_cfg = CascadeGateConfig.from_json(DEFAULT_CONFIG_PATH)

    documents, chunks = load_and_chunk_corpus(chunk_cfg)
    queries = load_queries(DEFAULT_QUERIES_PATH)

    phys_cores = detect_physical_cores()
    console.print(
        f"Loaded [bold]{len(documents)}[/bold] office documents -> "
        f"[bold]{len(chunks)}[/bold] heading-aware chunks | "
        f"[bold]{len(queries)}[/bold] queries | "
        f"model=[bold]{model_id}[/bold] | threads=[bold]{phys_cores}[/bold] physical cores | "
        f"cache=[bold]{'on' if use_cache else 'cold'}[/bold]"
    )

    model_cache = LOCAL_CACHE_DIR / "fastembed_models"
    model_cache.mkdir(parents=True, exist_ok=True)

    emb_cache: EmbeddingCache | None = (
        EmbeddingCache(RAW_EMBEDDING_CACHE_PATH)
        if use_cache
        else EmbeddingCache(None)
    )

    primary_emb = build_embedder(
        model_id,
        mrl_dim=768 if "nomic" in model_id or "gemma" in model_id else None,
        vector_type="float32",
        cache_dir=model_cache,
        embedding_cache=emb_cache,
        threads=phys_cores,
    )
    live_uncached_emb = build_embedder(
        model_id,
        mrl_dim=primary_emb.dim,
        vector_type="float32",
        cache_dir=model_cache,
        embedding_cache=None,
        threads=phys_cores,
    )

    console.print("[1/5] Encoding corpus chunks & queries (length-sorted micro-batches)...")
    passages = [
        compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
        for c in chunks
    ]
    titles = [c.title for c in chunks]
    query_strings = [q.query for q in queries]

    t_ingest = time.perf_counter()
    primary_db = results_dir / "bench_primary_768_f32.db"
    if primary_db.exists():
        primary_db.unlink()
    primary_index = HybridSQLiteIndex(
        primary_db,
        dim=primary_emb.dim,
        vector_type="float32",
        model_id=primary_emb.model_id,
    )
    primary_index.add_documents_and_chunks(documents, chunks, primary_emb)
    ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

    primary_q_vecs = primary_emb.encode_queries(query_strings)
    live_uncached_emb.encode_queries([query_strings[0]])

    console.print("[2/5] Running 4-way evaluation (FTS5 vs Dense vs RRF vs Live Cascaded Gate)...")
    four_way = evaluate_index_four_way(
        primary_index,
        primary_emb,
        queries,
        rrf_cfg,
        gate_cfg,
        live_query_embedder=live_uncached_emb,
        precomputed_query_vecs=primary_q_vecs,
    )
    primary_index.close()

    console.print("[3/5] Running zero-recompute MRL & int8 quantization sweep...")
    mrl_specs: list[tuple[str, int, VectorType]] = [
        ("768-d float32 (3,072 B/vec)", 768, "float32"),
        ("512-d float32 (2,048 B/vec)", 512, "float32"),
        ("256-d float32 (1,024 B/vec)", 256, "float32"),
        ("256-d int8 (256 B/vec)", 256, "int8"),
        ("128-d int8 (128 B/vec)", 128, "int8"),
    ]
    mrl_rows: list[dict[str, Any]] = []
    for label, dim, vtype in mrl_specs:
        if dim > primary_emb.dim:
            continue
        db_p = results_dir / f"sweep_{dim}_{vtype}.db"
        if db_p.exists():
            db_p.unlink()
        emb_proj = (
            primary_emb.with_projection(mrl_dim=dim, vector_type=vtype)
            if isinstance(primary_emb, FastEmbedAdapter)
            else build_embedder(
                model_id,
                mrl_dim=dim,
                vector_type=vtype,
                cache_dir=model_cache,
                embedding_cache=emb_cache,
                threads=phys_cores,
            )
        )
        doc_vecs = emb_proj.encode_documents(passages, titles=titles)
        q_vecs = emb_proj.encode_queries(query_strings)

        idx = HybridSQLiteIndex(
            db_p,
            dim=dim,
            vector_type=vtype,
            model_id=emb_proj.model_id,
        )
        idx.add_documents_and_chunks_precomputed(documents, chunks, doc_vecs)
        metrics = evaluate_index_four_way(
            idx,
            emb_proj,
            queries,
            rrf_cfg,
            gate_cfg,
            live_query_embedder=emb_proj,
            precomputed_query_vecs=q_vecs,
        )
        idx.close()
        dense_m, hyb_m, casc_m = metrics[1], metrics[2], metrics[3]
        mrl_rows.append(
            {
                "label": label,
                "dim": dim,
                "vector_type": vtype,
                "dense_recall_at_5": dense_m.recall_at_5,
                "dense_mrr_at_10": dense_m.mrr_at_10,
                "hybrid_recall_at_5": hyb_m.recall_at_5,
                "hybrid_mrr_at_10": hyb_m.mrr_at_10,
                "hybrid_ndcg_at_10": hyb_m.ndcg_at_10,
                "cascade_recall_at_5": casc_m.recall_at_5,
                "cascade_mrr_at_10": casc_m.mrr_at_10,
                "cascade_p50_ms": casc_m.p50_ms,
                "cascade_p95_ms": casc_m.p95_ms,
                "cascade_fast_path_pct": casc_m.fast_path_pct,
                "db_size_kb": hyb_m.db_size_kb,
            }
        )
        if db_p.exists():
            db_p.unlink()

    console.print("[4/5] Running zero-recompute MRL migration (768 float32 -> 256 int8)...")
    mig_db = results_dir / "migration_test.db"
    shutil.copy2(primary_db, mig_db)
    mig_index = HybridSQLiteIndex(mig_db)
    target_mig_emb = (
        primary_emb.with_projection(mrl_dim=256, vector_type="int8")
        if isinstance(primary_emb, FastEmbedAdapter)
        else build_embedder(
            model_id,
            mrl_dim=256,
            vector_type="int8",
            cache_dir=model_cache,
            embedding_cache=emb_cache,
            threads=phys_cores,
        )
    )
    mig_report = mig_index.migrate_embedder(target_mig_emb)
    mig_q_vecs = target_mig_emb.encode_queries(query_strings)
    mig_metrics = evaluate_index_four_way(
        mig_index,
        target_mig_emb,
        queries,
        rrf_cfg,
        gate_cfg,
        live_query_embedder=build_embedder(
            model_id,
            mrl_dim=256,
            vector_type="int8",
            cache_dir=model_cache,
            embedding_cache=None,
            threads=phys_cores,
        ),
        precomputed_query_vecs=mig_q_vecs,
    )
    mig_index.close()
    if mig_db.exists():
        mig_db.unlink()

    reduction_pct = (
        100.0 * (1.0 - (mig_report.bytes_after / mig_report.bytes_before))
        if mig_report.bytes_before > 0
        else 0.0
    )
    migration_summary = {
        **asdict(mig_report),
        "size_reduction_pct": reduction_pct,
        "post_dense_recall_at_5": mig_metrics[1].recall_at_5,
        "post_hybrid_recall_at_5": mig_metrics[2].recall_at_5,
        "post_hybrid_mrr_at_10": mig_metrics[2].mrr_at_10,
        "post_cascade_recall_at_5": mig_metrics[3].recall_at_5,
        "post_cascade_p50_ms": mig_metrics[3].p50_ms,
    }

    console.print("[5/5] Running prefix/L2-norm ablation & cold single-query probe...")
    ablation = run_nomic_gotcha_ablation(
        model_id,
        chunks,
        queries,
        cache_dir=model_cache,
        embedding_cache=emb_cache,
    )
    cold_neural = measure_cold_single_query_latency(
        model_id, queries, cache_dir=model_cache
    )

    extra_model_summaries: list[dict[str, Any]] = []
    for extra_id in extra_models or []:
        extra_db = results_dir / f"extra_{extra_id.replace('/', '_')}.db"
        if extra_db.exists():
            extra_db.unlink()
        extra_emb = build_embedder(
            extra_id,
            cache_dir=model_cache,
            embedding_cache=emb_cache,
            threads=phys_cores,
        )
        extra_idx = HybridSQLiteIndex(
            extra_db,
            dim=extra_emb.dim,
            vector_type=extra_emb.vector_type,
            model_id=extra_emb.model_id,
        )
        extra_idx.add_documents_and_chunks(documents, chunks, extra_emb)
        extra_m = evaluate_index_four_way(
            extra_idx,
            extra_emb,
            queries,
            rrf_cfg,
            gate_cfg,
            live_query_embedder=build_embedder(
                extra_id,
                cache_dir=model_cache,
                embedding_cache=None,
                threads=phys_cores,
            ),
        )
        extra_idx.close()
        extra_model_summaries.append(
            {
                "model_id": extra_id,
                "modes": [asdict(m) for m in extra_m],
            }
        )
        if extra_db.exists():
            extra_db.unlink()

    lancedb_summary: dict[str, Any] | None = None
    if compare_lancedb and LanceDBComparisonIndex.is_available():
        lance_dir = results_dir / "lancedb_compare"
        if lance_dir.exists():
            shutil.rmtree(lance_dir)
        vecs = primary_emb.encode_documents(passages, titles=titles)
        lance_idx = LanceDBComparisonIndex(lance_dir)
        lance_idx.add_chunks(chunks, vecs)
        latencies: list[float] = []
        r5s: list[float] = []
        for q_idx, q in enumerate(queries):
            t0 = time.perf_counter()
            hits = lance_idx.search_dense(primary_q_vecs[q_idx], top_k=10)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            docs_ord = _unique_doc_order([h.doc_id for h in hits], limit=10)
            r5, _, _, _ = score_single_ranking(docs_ord, q.relevant_doc_ids)
            r5s.append(r5)
        lancedb_summary = {
            "recall_at_5": statistics.mean(r5s),
            "p50_ms": _percentile(sorted(latencies), 0.50),
            "disk_size_kb": lance_idx.disk_size_bytes() / 1024.0,
        }
        shutil.rmtree(lance_dir, ignore_errors=True)

    if primary_db.exists():
        primary_db.unlink()

    wall_s = time.perf_counter() - t_wall0
    _render_tables(
        console,
        four_way,
        mrl_rows,
        ablation,
        migration_summary,
        cold_neural,
        wall_s,
    )

    summary_payload = {
        "corpus": {
            "documents": len(documents),
            "enron_emails": 40,
            "doclaynet_pdfs": 12,
            "chunks": len(chunks),
            "queries": len(queries),
            "raw_bytes_total": sum(d.raw_bytes for d in documents),
            "clean_bytes_total": sum(d.clean_bytes for d in documents),
            "ingest_ms": ingest_ms,
        },
        "runtime": {
            "primary_model": model_id,
            "physical_cores": phys_cores,
            "persistent_cache_enabled": use_cache,
            "cache_hits": emb_cache.hits if emb_cache else 0,
            "cache_misses": emb_cache.misses if emb_cache else 0,
            "total_wall_seconds": wall_s,
            **cold_neural,
        },
        "primary_model": model_id,
        "four_way": [asdict(m) for m in four_way],
        "mrl_quantization_sweep": mrl_rows,
        "nomic_gotcha_ablation": ablation,
        "model_swap_migration": migration_summary,
        "extra_models": extra_model_summaries,
        "lancedb_comparison": lancedb_summary,
    }
    if emb_cache is not None:
        emb_cache.close()

    summary_path = results_dir / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    console.print(f"Saved JSON report to [bold]{summary_path}[/bold]")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run optimized local SQLite FTS5 + sqlite-vec + Cascaded RRF benchmark"
    )
    parser.add_argument(
        "--model",
        default="nomic-ai/nomic-embed-text-v1.5-Q",
        help="Primary embedding model ID",
    )
    parser.add_argument(
        "--extra-model",
        action="append",
        default=[],
        help="Additional model IDs to compare",
    )
    parser.add_argument(
        "--compare-lancedb",
        action="store_true",
        help="Run optional LanceDB 0.42.1 dense comparison when installed",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore persistent disk raw embedding cache to measure cold build timing",
    )
    args = parser.parse_args()
    run_benchmark(
        model_id=args.model,
        extra_models=args.extra_model,
        compare_lancedb=args.compare_lancedb,
        use_cache=not args.no_cache,
    )


if __name__ == "__main__":
    main()
