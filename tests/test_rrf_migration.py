from __future__ import annotations

from pathlib import Path
import pytest

from file_search.chunker import ChunkingConfig, SanitizedDocument, chunk_document
from file_search.embedders import DeterministicHashEmbedder
from file_search.index_sqlite import HybridSQLiteIndex
from file_search.rrf import RankedHit, reciprocal_rank_fusion


def test_rrf_boosts_cross_chunk_document_agreement_and_deduplicates() -> None:
    fts_hits = [
        RankedHit(chunk_id=10, doc_id="doc_alpha", score=8.2, rank=1, title="Alpha"),
        RankedHit(chunk_id=20, doc_id="doc_target", score=7.9, rank=2, title="Target Header"),
        RankedHit(chunk_id=21, doc_id="doc_target", score=6.1, rank=3, title="Target Footnote"),
    ]
    vec_hits = [
        RankedHit(chunk_id=99, doc_id="doc_beta", score=0.91, rank=1, title="Beta"),
        RankedHit(chunk_id=22, doc_id="doc_target", score=0.89, rank=2, title="Target Body"),
    ]

    fused = reciprocal_rank_fusion(fts_hits, vec_hits, k=60, top_k=5, deduplicate_by_doc=True)
    assert [h.doc_id for h in fused] == ["doc_target", "doc_alpha", "doc_beta"]
    assert fused[0].fts_rank == 2
    assert fused[0].vec_rank == 2
    expected_score = (1.0 / 62.0) + (1.0 / 62.0)
    assert abs(fused[0].rrf_score - expected_score) < 1e-9


def test_model_swap_migration_same_dim_and_shrunk_mrl_int8(tmp_path: Path) -> None:
    db_file = tmp_path / "migration.db"
    emb_v1 = DeterministicHashEmbedder(
        model_id="deterministic-hash-model-a",
        native_dim=768,
        mrl_dim=768,
        vector_type="float32",
    )
    index = HybridSQLiteIndex(
        db_file,
        dim=768,
        vector_type="float32",
        model_id=emb_v1.model_id,
    )

    docs: list[SanitizedDocument] = []
    chunks = []
    cfg = ChunkingConfig(max_chars=400, overlap_chars=50)
    for idx in range(25):
        body = (
            f"SECTION {idx}\n"
            f"Audit report {idx} covering San Juan gas index trades, Trailblazer Rockies transport, "
            f"and quarterly covenant compliance metrics for facility {idx}."
        )
        doc_id = f"doc_{idx:02d}"
        docs.append(
            SanitizedDocument(
                doc_id=doc_id,
                source="synthetic",
                title=f"Report {idx}",
                category="audit",
                raw_bytes=len(body),
                clean_bytes=len(body),
                cleaned_text=body,
            )
        )
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=f"Report {idx}",
                cleaned_text=body,
                config=cfg,
            )
        )

    index.add_documents_and_chunks(docs, chunks, emb_v1)

    emb_same_dim = DeterministicHashEmbedder(
        model_id="deterministic-hash-model-b",
        native_dim=768,
        mrl_dim=768,
        vector_type="float32",
    )
    report_in_place = index.migrate_embedder(emb_same_dim)
    assert report_in_place.schema_recreated is False
    assert report_in_place.chunks_reembedded == len(chunks)
    assert index.get_meta()["model_id"] == "deterministic-hash-model-b"

    emb_mrl_int8 = DeterministicHashEmbedder(
        model_id="deterministic-hash-model-b-mrl256-int8",
        native_dim=768,
        mrl_dim=256,
        vector_type="int8",
    )
    with pytest.raises(ValueError):
        index.assert_compatible(emb_mrl_int8)

    report_shrunk = index.migrate_embedder(emb_mrl_int8)
    assert report_shrunk.schema_recreated is True
    assert report_shrunk.old_dim == 768
    assert report_shrunk.new_dim == 256
    assert report_shrunk.new_vector_type == "int8"
    assert report_shrunk.bytes_after < report_shrunk.bytes_before

    q_vec = emb_mrl_int8.encode_queries(["facility 17 covenant compliance"])[0]
    hits = index.search_hybrid("facility 17 covenant compliance", q_vec, top_k=3)
    assert hits[0].doc_id == "doc_17"
    index.close()
