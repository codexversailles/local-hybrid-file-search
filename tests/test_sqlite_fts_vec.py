from __future__ import annotations

from pathlib import Path

from file_search.chunker import ChunkingConfig, SanitizedDocument, chunk_document
from file_search.embedders import DeterministicHashEmbedder
from file_search.index_sqlite import HybridSQLiteIndex, build_fts5_query


def _seed_sample_corpus() -> tuple[list[SanitizedDocument], list]:
    raw_docs = [
        (
            "doc_shen",
            "NASDAQ_SHEN_2003.pdf",
            "Note 5. Long-Term Debt\nSunTrust Bank $0.5 million revolver funds short-term liquidity "
            "variations due to timing of customer receipts and vendor payments at 30-day LIBOR plus 1.25%.",
        ),
        (
            "doc_enron_ip",
            "Re: High Speed Internet Access",
            "Static IP address configuration: IP 64.216.90.105 subnet 255.255.255.248 "
            "gateway 64.216.90.110 DNS 151.164.1.8 RC 105891.",
        ),
        (
            "doc_nissan",
            "OTC_NSANY_2004.pdf",
            "9. RETIREMENT BENEFIT PLANS\nWelfare pension fund plans exemption approved by MHLW "
            "with substitutional obligation transferred to the Japanese government.",
        ),
    ]
    sanitized: list[SanitizedDocument] = []
    chunks = []
    cfg = ChunkingConfig(max_chars=500, overlap_chars=80)
    for doc_id, title, body in raw_docs:
        sanitized.append(
            SanitizedDocument(
                doc_id=doc_id,
                source="fixture",
                title=title,
                category="test",
                raw_bytes=len(body),
                clean_bytes=len(body),
                cleaned_text=body,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                cleaned_text=body,
                config=cfg,
            )
        )
    return sanitized, chunks


def test_fts5_query_sanitizer_handles_messy_office_punctuation() -> None:
    expr = build_fts5_query("Q4/2003 - vendor payments? (LIBOR + 1.25%) AND/OR NOT!")
    assert '"Q4"' in expr
    assert '"2003"' in expr
    assert '"vendor"' in expr
    assert '"LIBOR"' in expr
    assert "?" not in expr
    assert "(" not in expr


def test_sqlite_single_db_fts_dense_float32_and_hybrid_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "hybrid_f32.db"
    embedder = DeterministicHashEmbedder(native_dim=768, mrl_dim=256, vector_type="float32")
    index = HybridSQLiteIndex(
        db_file,
        dim=embedder.dim,
        vector_type=embedder.vector_type,
        model_id=embedder.model_id,
    )
    docs, chunks = _seed_sample_corpus()
    inserted = index.add_documents_and_chunks(docs, chunks, embedder)
    assert inserted == len(chunks)
    assert index.count_documents() == 3
    assert index.disk_size_bytes() > 0

    fts_hits = index.search_fts("64.216.90.105? static IP / RC: 105891", top_k=3)
    assert len(fts_hits) >= 1
    assert fts_hits[0].doc_id == "doc_enron_ip"

    q_vec = embedder.encode_queries(["SunTrust revolver vendor payments LIBOR"])[0]
    dense_hits = index.search_dense(q_vec, top_k=3)
    assert len(dense_hits) == 3
    assert dense_hits[0].doc_id == "doc_shen"

    hybrid_hits = index.search_hybrid(
        "SunTrust revolver vendor payments LIBOR",
        q_vec,
        top_k=3,
    )
    assert len(hybrid_hits) >= 1
    assert hybrid_hits[0].doc_id == "doc_shen"
    assert hybrid_hits[0].fts_rank == 1
    assert hybrid_hits[0].vec_rank == 1
    index.close()


def test_sqlite_vec0_int8_quantized_storage_and_retrieval(tmp_path: Path) -> None:
    db_file = tmp_path / "hybrid_int8.db"
    embedder = DeterministicHashEmbedder(native_dim=768, mrl_dim=128, vector_type="int8")
    index = HybridSQLiteIndex(
        db_file,
        dim=embedder.dim,
        vector_type="int8",
        model_id=embedder.model_id,
    )
    docs, chunks = _seed_sample_corpus()
    index.add_documents_and_chunks(docs, chunks, embedder)

    q_vec = embedder.encode_queries(["welfare pension fund MHLW Japanese government"])[0]
    hits = index.search_dense(q_vec, top_k=3)
    assert len(hits) == 3
    assert hits[0].doc_id == "doc_nissan"
    index.close()
