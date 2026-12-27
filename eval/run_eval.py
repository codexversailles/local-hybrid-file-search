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

import fitz
import numpy as np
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
    VectorType,
    build_embedder,
    compose_chunk_passage,
)
from file_search.index_sqlite import HybridSQLiteIndex, LanceDBComparisonIndex
from file_search.rrf import RRFConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE_DIR = REPO_ROOT / ".cache" / "hf_slices"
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
    with fitz.open(str(pdf_path)) as doc:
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


def evaluate_index_three_way(
    index: HybridSQLiteIndex,
    embedder: Embedder,
    queries: list[EvalQuery],
    rrf_cfg: RRFConfig,
) -> list[ModeMetrics]:
    db_kb = index.disk_size_bytes(checkpoint=True) / 1024.0
    pool_k = max(rrf_cfg.candidate_pool_k, 20)

    fts_records: list[tuple[str, float, float, float, float, float]] = []
    dense_records: list[tuple[str, float, float, float, float, float]] = []
    hybrid_records: list[tuple[str, float, float, float, float, float]] = []

    embedder.encode_queries([queries[0].query])

    for q in queries:
        t0 = time.perf_counter()
        fts_hits = index.search_fts(q.query, top_k=pool_k)
        fts_ms = (time.perf_counter() - t0) * 1000.0
        fts_docs = _unique_doc_order([h.doc_id for h in fts_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(fts_docs, q.relevant_doc_ids)
        fts_records.append((q.query_type, r5, h5, rr, ndcg, fts_ms))

        t1 = time.perf_counter()
        q_vec = embedder.encode_queries([q.query])[0]
        dense_hits = index.search_dense(q_vec, top_k=pool_k)
        dense_ms = (time.perf_counter() - t1) * 1000.0
        dense_docs = _unique_doc_order([h.doc_id for h in dense_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(dense_docs, q.relevant_doc_ids)
        dense_records.append((q.query_type, r5, h5, rr, ndcg, dense_ms))

        t2 = time.perf_counter()
        q_vec_h = embedder.encode_queries([q.query])[0]
        hybrid_hits = index.search_hybrid(
            q.query, q_vec_h, rrf_config=rrf_cfg, top_k=10
        )
        hybrid_ms = (time.perf_counter() - t2) * 1000.0
        hybrid_docs = _unique_doc_order([h.doc_id for h in hybrid_hits], limit=10)
        r5, h5, rr, ndcg = score_single_ranking(hybrid_docs, q.relevant_doc_ids)
        hybrid_records.append((q.query_type, r5, h5, rr, ndcg, hybrid_ms))

    def _summarize(
        mode_name: str,
        rows: list[tuple[str, float, float, float, float, float]],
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
            model_id=embedder.model_id,
            dim=embedder.dim,
            vector_type=embedder.vector_type,
            recall_at_5=statistics.mean(r[1] for r in rows),
            hit_rate_at_5=statistics.mean(r[2] for r in rows),
            mrr_at_10=statistics.mean(r[3] for r in rows),
            ndcg_at_10=statistics.mean(r[4] for r in rows),
            mean_ms=statistics.mean(latencies),
            p50_ms=_percentile(latencies, 0.50),
            p95_ms=_percentile(latencies, 0.95),
            db_size_kb=db_kb,
            by_query_type=by_type,
        )

    return [
        _summarize("FTS5 BM25 Only", fts_records),
        _summarize("Dense vec0 Only", dense_records),
        _summarize("Hybrid RRF (FTS5 + vec0)", hybrid_records),
    ]


def run_nomic_gotcha_ablation(
    chunks: list[DocumentChunk],
    queries: list[EvalQuery],
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    passages = [
        compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
        for c in chunks
    ]
    titles = [c.title for c in chunks]
    query_strings = [q.query for q in queries]

    probe_emb = build_embedder(
        "nomic-ai/nomic-embed-text-v1.5",
        mrl_dim=768,
        use_prefixes=True,
        normalize=False,
        cache_dir=cache_dir,
    )
    raw_sample = probe_emb.encode_documents(passages[:8], titles=titles[:8])
    raw_norms = np.linalg.norm(raw_sample, axis=1)

    variants = [
        ("Prefixes + L2-Norm (Contract)", True, True, "dot"),
        ("No Prefixes + L2-Norm", False, True, "dot"),
        ("Prefixes + Unnormalized (L2 Dist)", True, False, "l2"),
        ("No Prefixes + Unnormalized (L2 Dist)", False, False, "l2"),
    ]
    results: list[dict[str, Any]] = []
    for label, use_pref, do_norm, metric in variants:
        emb = build_embedder(
            "nomic-ai/nomic-embed-text-v1.5",
            mrl_dim=256,
            vector_type="float32",
            use_prefixes=use_pref,
            normalize=do_norm,
            cache_dir=cache_dir,
        )
        d_vecs = emb.encode_documents(passages, titles=titles)
        q_vecs = emb.encode_queries(query_strings)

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
                diffs = d_vecs - qv
                dists = np.linalg.norm(diffs, axis=1)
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
        "raw_fastembed_768_norm_min": float(np.min(raw_norms)),
        "raw_fastembed_768_norm_mean": float(np.mean(raw_norms)),
        "raw_fastembed_768_norm_max": float(np.max(raw_norms)),
        "variants": results,
    }


def _render_tables(
    console: Console,
    three_way: list[ModeMetrics],
    mrl_rows: list[dict[str, Any]],
    ablation: dict[str, Any],
    migration: dict[str, Any],
) -> None:
    t1 = Table(title="3-Way Retrieval Benchmark (SQLite FTS5 vs sqlite-vec vs Hybrid RRF)")
    t1.add_column("Mode", style="bold")
    t1.add_column("Recall@5", justify="right")
    t1.add_column("MRR@10", justify="right")
    t1.add_column("NDCG@10", justify="right")
    t1.add_column("Vague R@5", justify="right")
    t1.add_column("Exact R@5", justify="right")
    t1.add_column("Hybrid R@5", justify="right")
    t1.add_column("p50 (ms)", justify="right")
    t1.add_column("p95 (ms)", justify="right")
    t1.add_column(".db (KB)", justify="right")

    for m in three_way:
        vague = m.by_query_type.get("vague_semantic", {}).get("recall_at_5", 0.0)
        exact = m.by_query_type.get("exact_lexical", {}).get("recall_at_5", 0.0)
        hyb = m.by_query_type.get("hybrid_intent", {}).get("recall_at_5", 0.0)
        t1.add_row(
            m.mode,
            f"{m.recall_at_5:.3f}",
            f"{m.mrr_at_10:.3f}",
            f"{m.ndcg_at_10:.3f}",
            f"{vague:.3f}",
            f"{exact:.3f}",
            f"{hyb:.3f}",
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
    t2.add_column("Hybrid NDCG@10", justify="right")
    t2.add_column("p50 (ms)", justify="right")
    t2.add_column(".db (KB)", justify="right")
    for row in mrl_rows:
        t2.add_row(
            row["label"],
            f"{row['dense_recall_at_5']:.3f}",
            f"{row['dense_mrr_at_10']:.3f}",
            f"{row['hybrid_recall_at_5']:.3f}",
            f"{row['hybrid_mrr_at_10']:.3f}",
            f"{row['hybrid_ndcg_at_10']:.3f}",
            f"{row['hybrid_p50_ms']:.2f}",
            f"{row['db_size_kb']:.1f}",
        )
    console.print(t2)

    t3 = Table(
        title=(
            f"FastEmbed Nomic-v1.5 Prefix & L2-Norm Gotcha Ablation "
            f"(Raw 768-d L2 Norm Mean = {ablation['raw_fastembed_768_norm_mean']:.2f})"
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
        f"[bold]Model-Swap Migration (768 float32 -> 256 int8):[/bold] "
        f"{migration['bytes_before'] / 1024.0:.1f} KB -> {migration['bytes_after'] / 1024.0:.1f} KB "
        f"({migration['size_reduction_pct']:.1f}% smaller) in {migration['elapsed_ms']:.1f} ms | "
        f"Post-swap Hybrid Recall@5 = {migration['post_hybrid_recall_at_5']:.3f}, "
        f"MRR@10 = {migration['post_hybrid_mrr_at_10']:.3f}"
    )


def run_benchmark(
    *,
    model_id: str = "nomic-ai/nomic-embed-text-v1.5",
    extra_models: list[str] | None = None,
    compare_lancedb: bool = False,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    console = Console()
    results_dir.mkdir(parents=True, exist_ok=True)
    chunk_cfg = ChunkingConfig.from_json(DEFAULT_CONFIG_PATH)
    rrf_cfg = RRFConfig.from_json(DEFAULT_CONFIG_PATH)

    documents, chunks = load_and_chunk_corpus(chunk_cfg)
    queries = load_queries(DEFAULT_QUERIES_PATH)

    console.print(
        f"Loaded [bold]{len(documents)}[/bold] office documents -> "
        f"[bold]{len(chunks)}[/bold] heading-aware chunks | "
        f"[bold]{len(queries)}[/bold] evaluation queries"
    )

    model_cache = LOCAL_CACHE_DIR / "fastembed_models"
    model_cache.mkdir(parents=True, exist_ok=True)

    primary_db = results_dir / "filewell_nomic_768_f32.db"
    if primary_db.exists():
        primary_db.unlink()

    primary_emb = build_embedder(
        model_id,
        mrl_dim=768 if "nomic" in model_id or "gemma" in model_id else None,
        vector_type="float32",
        cache_dir=model_cache,
    )

    t_ingest = time.perf_counter()
    primary_index = HybridSQLiteIndex(
        primary_db,
        dim=primary_emb.dim,
        vector_type="float32",
        model_id=primary_emb.model_id,
    )
    primary_index.add_documents_and_chunks(documents, chunks, primary_emb)
    ingest_ms = (time.perf_counter() - t_ingest) * 1000.0

    three_way = evaluate_index_three_way(primary_index, primary_emb, queries, rrf_cfg)
    primary_index.close()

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
        emb = build_embedder(
            model_id,
            mrl_dim=dim,
            vector_type=vtype,
            cache_dir=model_cache,
        )
        idx = HybridSQLiteIndex(
            db_p,
            dim=dim,
            vector_type=vtype,
            model_id=emb.model_id,
        )
        idx.add_documents_and_chunks(documents, chunks, emb)
        metrics = evaluate_index_three_way(idx, emb, queries, rrf_cfg)
        idx.close()
        dense_m = metrics[1]
        hyb_m = metrics[2]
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
                "hybrid_p50_ms": hyb_m.p50_ms,
                "db_size_kb": hyb_m.db_size_kb,
            }
        )
        if db_p.exists():
            db_p.unlink()

    mig_db = results_dir / "migration_test.db"
    shutil.copy2(primary_db, mig_db)
    mig_index = HybridSQLiteIndex(mig_db)
    target_mig_emb = build_embedder(
        model_id,
        mrl_dim=256,
        vector_type="int8",
        cache_dir=model_cache,
    )
    mig_report = mig_index.migrate_embedder(target_mig_emb)
    mig_metrics = evaluate_index_three_way(mig_index, target_mig_emb, queries, rrf_cfg)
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
    }

    ablation = run_nomic_gotcha_ablation(chunks, queries, cache_dir=model_cache)

    extra_model_summaries: list[dict[str, Any]] = []
    for extra_id in extra_models or []:
        extra_db = results_dir / f"extra_{extra_id.replace('/', '_')}.db"
        if extra_db.exists():
            extra_db.unlink()
        extra_emb = build_embedder(extra_id, cache_dir=model_cache)
        extra_idx = HybridSQLiteIndex(
            extra_db,
            dim=extra_emb.dim,
            vector_type=extra_emb.vector_type,
            model_id=extra_emb.model_id,
        )
        extra_idx.add_documents_and_chunks(documents, chunks, extra_emb)
        extra_m = evaluate_index_three_way(extra_idx, extra_emb, queries, rrf_cfg)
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
        passages = [
            compose_chunk_passage(c.text, title=c.title, heading_path=c.heading_path)
            for c in chunks
        ]
        vecs = primary_emb.encode_documents(passages, titles=[c.title for c in chunks])
        lance_idx = LanceDBComparisonIndex(lance_dir)
        lance_idx.add_chunks(chunks, vecs)
        latencies: list[float] = []
        r5s: list[float] = []
        for q in queries:
            t0 = time.perf_counter()
            qv = primary_emb.encode_queries([q.query])[0]
            hits = lance_idx.search_dense(qv, top_k=10)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            docs_ord = _unique_doc_order([h.doc_id for h in hits], limit=10)
            r5, _, _, _ = score_single_ranking(docs_ord, q.relevant_doc_ids)
            r5s.append(r5)
        lancedb_summary = {
            "recall_at_5": statistics.mean(r5s),
            "p50_ms": _percentile(sorted(latencies), 0.50),
            "disk_size_kb": lance_idx.disk_size_kb()
            if hasattr(lance_idx, "disk_size_kb")
            else lance_idx.disk_size_bytes() / 1024.0,
        }
        shutil.rmtree(lance_dir, ignore_errors=True)

    if primary_db.exists():
        primary_db.unlink()

    _render_tables(console, three_way, mrl_rows, ablation, migration_summary)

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
        "primary_model": model_id,
        "three_way": [asdict(m) for m in three_way],
        "mrl_quantization_sweep": mrl_rows,
        "nomic_gotcha_ablation": ablation,
        "model_swap_migration": migration_summary,
        "extra_models": extra_model_summaries,
        "lancedb_comparison": lancedb_summary,
    }
    summary_path = results_dir / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    console.print(f"Saved JSON report to [bold]{summary_path}[/bold]")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local SQLite FTS5 + sqlite-vec + RRF benchmark"
    )
    parser.add_argument(
        "--model",
        default="nomic-ai/nomic-embed-text-v1.5",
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
    args = parser.parse_args()
    run_benchmark(
        model_id=args.model,
        extra_models=args.extra_model,
        compare_lancedb=args.compare_lancedb,
    )


if __name__ == "__main__":
    main()
