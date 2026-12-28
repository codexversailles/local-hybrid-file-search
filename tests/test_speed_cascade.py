from __future__ import annotations

from pathlib import Path
import numpy as np

from file_search.chunker import ChunkingConfig, SanitizedDocument, chunk_document
from file_search.embedders import (
    DeterministicHashEmbedder,
    EmbeddingCache,
    detect_physical_cores,
    length_sorted_batches,
)
from file_search.index_sqlite import CascadeGateConfig, HybridSQLiteIndex


def test_length_sorted_batches_preserve_all_indices_and_group_by_size() -> None:
    texts = [
        "x" * 900,
        "short",
        "y" * 850,
        "tiny",
        "medium length office memo text",
        "a" * 12,
    ]
    batches = length_sorted_batches(texts, max_batch_size=3, max_batch_chars=1200)
    flattened = [idx for batch in batches for idx in batch]
    assert sorted(flattened) == list(range(len(texts)))
    assert len(batches) >= 3
    first_batch_lens = [len(texts[i]) for i in batches[0]]
    last_batch_lens = [len(texts[i]) for i in batches[-1]]
    assert max(first_batch_lens) <= min(last_batch_lens)


def test_embedding_cache_persists_and_accelerates_mrl_migration(tmp_path: Path) -> None:
    cache_file = tmp_path / "raw_cache.sqlite"
    cache = EmbeddingCache(cache_file)
    emb_768 = DeterministicHashEmbedder(
        model_id="deterministic-hash-cached",
        native_dim=768,
        mrl_dim=768,
        vector_type="float32",
        embedding_cache=cache,
    )
    texts = [
        "CoBank quarterly covenant compliance ratio",
        "Nissan retirement benefit pension obligation",
        "CoBank quarterly covenant compliance ratio",
    ]
    vecs_first = emb_768.encode_documents(texts)
    assert cache.misses == 3

    cache.reset_stats()
    vecs_second = emb_768.encode_documents(texts)
    assert cache.hits == 3
    assert cache.misses == 0
    assert np.allclose(vecs_first, vecs_second, atol=1e-7)
    cache.close()

    reopened_cache = EmbeddingCache(cache_file)
    emb_256_int8 = DeterministicHashEmbedder(
        model_id="deterministic-hash-cached",
        native_dim=768,
        mrl_dim=256,
        vector_type="int8",
        embedding_cache=reopened_cache,
    )
    vecs_reopened = emb_256_int8.encode_documents(texts)
    assert vecs_reopened.shape == (3, 256)
    assert vecs_reopened.dtype == np.int8
    assert reopened_cache.hits == 3
    assert reopened_cache.misses == 0
    reopened_cache.close()


def test_cascade_gate_short_circuits_exact_hits_and_falls_back_on_vague_queries(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "cascade.db"
    embedder = DeterministicHashEmbedder(
        native_dim=768,
        mrl_dim=256,
        vector_type="int8",
    )
    index = HybridSQLiteIndex(
        db_file,
        dim=256,
        vector_type="int8",
        model_id=embedder.model_id,
    )
    raw_docs = [
        (
            "enron_08",
            "Re: High Speed Internet Access",
            "Static IP 64.216.90.105 subnet 255.255.255.248 gateway 64.216.90.110 DNS 151.164.1.8 RC 105891.",
        ),
        (
            "enron_12",
            "Consolidated positions: Issues & To Do list",
            "Consolidated physical and financial positions screen layout for Sitara deals and TDS position manager.",
        ),
        (
            "enron_13",
            "Consolidated positions: Issues & To Do list",
            "Consolidated physical and financial positions screen layout for Sitara deals and TDS position manager.",
        ),
        (
            "doclaynet_03",
            "NASDAQ_SHEN_2003.pdf",
            "SunTrust Bank revolver funds short-term liquidity variations due to timing of customer receipts and vendor payments.",
        ),
    ]
    docs: list[SanitizedDocument] = []
    chunks = []
    cfg = ChunkingConfig(max_chars=500, overlap_chars=50)
    for did, title, body in raw_docs:
        docs.append(
            SanitizedDocument(
                doc_id=did,
                source="fixture",
                title=title,
                category="test",
                raw_bytes=len(body),
                clean_bytes=len(body),
                cleaned_text=body,
            )
        )
        chunks.extend(
            chunk_document(doc_id=did, title=title, cleaned_text=body, config=cfg)
        )
    index.add_documents_and_chunks(docs, chunks, embedder)

    gate_cfg = CascadeGateConfig(
        enabled=True,
        min_token_coverage=0.65,
        min_bm25_score=3.0,
        min_distinct_margin=1.25,
        identifier_min_coverage=0.5,
        identifier_min_bm25_score=2.0,
    )

    exact_res = index.search_hybrid_cascaded(
        "64.216.90.105 subnet 255.255.255.248 RC 105891",
        embedder,
        gate_config=gate_cfg,
        top_k=3,
    )
    assert exact_res.fast_path_used is True
    assert exact_res.dense_ms == 0.0
    assert embedder.encode_query_calls == 0
    assert exact_res.hits[0].doc_id == "enron_08"

    dup_sibling_res = index.search_hybrid_cascaded(
        "Sitara TDS consolidated positions layout",
        embedder,
        gate_config=gate_cfg,
        top_k=3,
    )
    assert dup_sibling_res.fast_path_used is True
    assert embedder.encode_query_calls == 0
    assert dup_sibling_res.hits[0].doc_id in {"enron_12", "enron_13"}

    vague_res = index.search_hybrid_cascaded(
        "overdue supplier invoice cashflow gap",
        embedder,
        gate_config=gate_cfg,
        top_k=3,
    )
    assert vague_res.fast_path_used is False
    assert embedder.encode_query_calls == 1
    assert len(vague_res.hits) >= 1
    assert detect_physical_cores() >= 1
    index.close()
