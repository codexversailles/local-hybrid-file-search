from __future__ import annotations

import numpy as np
import pytest

from file_search.embedders import (
    DeterministicHashEmbedder,
    SentenceTransformerAdapter,
    format_document_input,
    format_query_input,
    load_model_profiles,
    postprocess_embeddings,
)


def test_model_profiles_enforce_nomic_qwen_and_gemma_prefixes() -> None:
    profiles = load_model_profiles()
    assert "nomic-ai/nomic-embed-text-v1.5" in profiles
    assert "BAAI/bge-m3" in profiles
    assert "Qwen/Qwen3-Embedding-0.6B" in profiles
    assert "google/embeddinggemma-300m" in profiles

    nomic = profiles["nomic-ai/nomic-embed-text-v1.5"]
    assert (
        format_document_input(nomic, "Quarterly audit trail")
        == "search_document: Quarterly audit trail"
    )
    assert (
        format_query_input(nomic, "delayed vendor invoice")
        == "search_query: delayed vendor invoice"
    )
    assert (
        format_query_input(nomic, "delayed vendor invoice", use_prefixes=False)
        == "delayed vendor invoice"
    )

    qwen = profiles["Qwen/Qwen3-Embedding-0.6B"]
    assert format_document_input(qwen, "Balance sheet note") == "Balance sheet note"
    assert format_query_input(qwen, "net debt covenant").startswith("Instruct: ")
    assert format_query_input(qwen, "net debt covenant").endswith(
        "Query: net debt covenant"
    )

    gemma = profiles["google/embeddinggemma-300m"]
    assert (
        format_document_input(gemma, "Cash flow table", title="10-K")
        == "title: 10-K | text: Cash flow table"
    )


def test_mrl_truncation_restores_unit_l2_norm_and_int8_bounds() -> None:
    rng = np.random.default_rng(42)
    unnormalized_raw = rng.normal(loc=0.0, scale=3.5, size=(5, 768)).astype(np.float32)

    full_norm = postprocess_embeddings(
        unnormalized_raw,
        target_dim=768,
        normalize=True,
        vector_type="float32",
    )
    assert full_norm.shape == (5, 768)
    assert np.allclose(np.linalg.norm(full_norm, axis=1), 1.0, atol=1e-6)

    mrl_256 = postprocess_embeddings(
        unnormalized_raw,
        target_dim=256,
        normalize=True,
        vector_type="float32",
    )
    assert mrl_256.shape == (5, 256)
    assert np.allclose(np.linalg.norm(mrl_256, axis=1), 1.0, atol=1e-6)

    mrl_unnorm = postprocess_embeddings(
        unnormalized_raw,
        target_dim=256,
        normalize=False,
        vector_type="float32",
    )
    assert not np.allclose(np.linalg.norm(mrl_unnorm, axis=1), 1.0, atol=1e-2)

    quant_int8 = postprocess_embeddings(
        unnormalized_raw,
        target_dim=256,
        normalize=True,
        vector_type="int8",
    )
    assert quant_int8.shape == (5, 256)
    assert quant_int8.dtype == np.int8
    assert int(quant_int8.min()) >= -127
    assert int(quant_int8.max()) <= 127


def test_deterministic_hash_embedder_ranks_matching_passage_first() -> None:
    emb = DeterministicHashEmbedder(native_dim=768, mrl_dim=256, vector_type="float32")
    docs = [
        "Shenandoah CoBank revolving credit facility and patronage credits",
        "San Diego Parallon 75 microturbine natural gas burnertip pricing",
        "Nissan welfare pension fund transfer to Japanese government",
    ]
    d_vecs = emb.encode_documents(docs)
    q_vec = emb.encode_queries(["microturbine natural gas pricing San Diego"])[0]
    sims = d_vecs @ q_vec
    assert int(np.argmax(sims)) == 1


def test_invalid_mrl_dim_raises_value_error() -> None:
    with pytest.raises(ValueError):
        SentenceTransformerAdapter(
            model_id="Qwen/Qwen3-Embedding-0.6B",
            mrl_dim=2048,
        )
