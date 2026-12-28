# local-hybrid-file-search

A local CPU search benchmark comparing **SQLite FTS5 (BM25)**, **Dense Vector Search (`sqlite-vec` `vec0`)**, **Hybrid Reciprocal Rank Fusion (RRF)**, and **BM25-Gated Cascaded Hybrid Search** on messy real-world office files.

## What This Project Is

Most personal and office files are noisy—emails full of headers and forwarded chains, PDFs with repeated footers and broken line wraps, and tables glued together with spaces or dots. Running cloud LLMs or heavy vector databases just to find a document on your own laptop is slow, expensive, and overkill.

**`local-hybrid-file-search`** explores and proves how far a **single-file, CPU-only local search engine** can go with zero cloud APIs and zero external database servers:

1. **Sanitize & Chunk** — strips email headers/quote noise, repeated PDF headers/footers, line-wrap hyphens, and ASCII table borders, then splits long documents into heading-aware chunks so section context travels with every paragraph.
2. **Store in One `.db` File** — puts document metadata, chunk text, a SQLite **FTS5** keyword index, and a **`sqlite-vec` `vec0`** vector index inside a single portable SQLite database.
3. **Cascaded Hybrid Retrieval (BM25 Gate → INT8 ONNX + RRF)** — runs sub-millisecond SQLite FTS5 BM25 first; clear high-coverage/high-margin lexical hits short-circuit in `~1–2 ms` with zero neural inference, while vague or ambiguous semantic queries fall through to physical-core INT8 ONNX (`nomic-embed-text-v1.5-Q`) + `vec0` + Reciprocal Rank Fusion.
4. **Compact, Cached & Swappable** — uses a persistent `BLAKE2b` content-addressed raw vector cache, length-sorted micro-batching, Matryoshka (MRL) truncation, and `int8` scalar quantization so incremental re-indexing and model/dimension migrations finish in milliseconds instead of minutes.

The SQL schema, RRF/gate configuration, and evaluation queries in [`contracts/`](contracts/) are designed to be reused directly inside any local file-sorting, indexing, or desktop search app (including Rust apps built on `rusqlite`, `sqlite-vec`, and `fastembed-rs`).

## Corpus & Queries

- **`corbt/enron-emails`**: 40 real corporate emails (MIME headers, forwarded chains, memos)
- **`docling-project/DocLayNet-v1.2`**: 12 real digital PDF pages (financial reports, balance sheets, tables, footnotes)
- **Total indexed**: `52` documents (`98,718` raw bytes → `79,965` sanitized bytes) → `154` heading-aware chunks
- **Evaluation queries**: `60` hand-written queries in [`eval/queries.jsonl`](eval/queries.jsonl) (`20` `vague_semantic`, `20` `exact_lexical`, `20` `hybrid_intent`), mirrored at [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl)

## Layout

```text
local-hybrid-file-search/
├── src/file_search/
│   ├── chunker.py        # Text sanitizer + heading-aware chunking
│   ├── embedders.py      # Direct INT8 ONNX, physical-core threading, length-sorted batching, BLAKE2b cache, MRL/int8
│   ├── index_sqlite.py   # Single .db (metadata + FTS5 + vec0), BM25 cascade gate, bulk inserts, migration, optional LanceDB
│   └── rrf.py            # Reciprocal Rank Fusion with deterministic tie-breaking & doc dedup
├── eval/
│   ├── queries.jsonl     # 60 grounded office queries
│   ├── run_eval.py       # 4-way eval, MRL/int8 sweep, Nomic ablation, migration test
│   └── results/benchmark_summary.json
├── contracts/
│   ├── schema.sql        # Canonical SQLite FTS5 + vec0 + index_meta DDL
│   ├── rrf_config.json   # RRF k, BM25 weights, cascade gate thresholds, chunking params, model prefix profiles
│   └── eval_queries.jsonl
└── tests/
```

## Benchmark Results (`nomic-ai/nomic-embed-text-v1.5-Q`, 4 Physical CPU Cores)

Measured on an **Intel Core i5-1155G7** (4 physical cores / 8 logical threads, AVX-512 VNNI):

### Before vs. After Optimization

| Metric | Baseline (`v1.5` FP32, 8T, Uncached) | Optimized (`v1.5-Q` INT8, 4C, Gate + Cache) | Speedup |
| :--- | ---: | ---: | ---: |
| Full `python -m eval.run_eval` (warm cache) | `975.0 s` | **`9.17 s`** | **106× faster** |
| Incremental Corpus Ingestion (`52` docs / `154` chunks) | `217,041 ms` | **`60.1 ms`** | **3,609× faster** |
| MRL Migration (`768 f32` → `256 int8`, `-83.3%` disk) | `60,288.5 ms` | **`25.0 ms`** | **2,412× faster** |
| Live Hybrid Query `p50` (`Cascaded Gate`, `66.7%` fast path) | `115.85 ms` | **`1.88 ms`** | **61.5× faster** |
| Cold Pure-Semantic Query Fallback (`p50` / `p95`) | `115.85 / 272.52 ms` | **`28.84 / 42.48 ms`** | **4.0× / 6.4× faster** |

### 4-Way Retrieval (`768-d float32` Single `.db`)

| Mode | Recall@5 | MRR@10 | NDCG@10 | Vague R@5 | Exact R@5 | FastPath% | p50 (ms) | p95 (ms) | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FTS5 BM25 Only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100% | 1.17 | 3.53 | 3,380.0 |
| Dense `vec0` Only (Cached Query) | 0.983 | 0.961 | 0.967 | 1.000 | 0.950 | 0% | 7.43 | 11.66 | 3,380.0 |
| Hybrid RRF (Cached Query) | 1.000 | 0.992 | 0.994 | 1.000 | 1.000 | 0% | 8.63 | 13.39 | 3,380.0 |
| **Cascaded Hybrid RRF (Live Gate)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **67%** | **1.88** | **51.54** | **3,380.0** |

### Matryoshka (MRL) & `int8` Scalar Quantization Sweep

| Config | Dense R@5 | Dense MRR | Hybrid R@5 | Hybrid MRR | Cascade R@5 | Cascade p50 | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `768-d float32` (3,072 B/vec) | 0.983 | 0.961 | 1.000 | 0.992 | 1.000 | 1.12 ms | 3,380.0 |
| `512-d float32` (2,048 B/vec) | 0.983 | 0.960 | 1.000 | 0.992 | 1.000 | 1.48 ms | 2,356.0 |
| `256-d float32` (1,024 B/vec) | 0.983 | 0.952 | 1.000 | 0.992 | 1.000 | 1.30 ms | 1,332.0 |
| `256-d int8` (256 B/vec) | 0.950 | 0.949 | 1.000 | 0.983 | 1.000 | 1.44 ms | 564.0 |
| `128-d int8` (128 B/vec) | 0.950 | 0.920 | 1.000 | 0.975 | 1.000 | 1.15 ms | 436.0 |

### Gotcha: `fastembed` + `nomic-embed-text-v1.5(-Q)` Returns Unnormalized Vectors

In Python `fastembed`, raw 768-d vectors from `nomic-ai/nomic-embed-text-v1.5` and `nomic-ai/nomic-embed-text-v1.5-Q` are **not unit-length** (measured L2 norm mean `20.56` on `v1.5-Q` and `20.81` on `v1.5`). Slicing for MRL also breaks unit length. `embedders.py` enforces model-specific task prefixes (`search_document: ` / `search_query: `) and post-MRL L2 normalization.

| Variant (`MRL-256` Dense, `v1.5-Q`) | Vec Norm Mean | Overall R@5 | Vague R@5 | MRR@10 | NDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prefixes + L2-Norm (Contract) | 1.00 | 0.983 | 1.000 | 0.952 | 0.963 |
| No Prefixes + L2-Norm | 1.00 | 0.967 | 0.950 | 0.926 | 0.940 |
| Prefixes + Unnormalized (L2 Dist) | 12.16 | 0.983 | 1.000 | 0.938 | 0.953 |
| No Prefixes + Unnormalized (L2 Dist) | 11.56 | 0.983 | 1.000 | 0.948 | 0.956 |

### Model-Swap Migration (`768 float32` → `256 int8`)

`HybridSQLiteIndex.migrate_embedder()` tracks `model_id`, `embedding_dim`, and `vector_type` in `index_meta`. Dimension-matched swaps re-populate `chunks_vec` in place; dimension/quantization changes rebuild `chunks_vec` and run `VACUUM`. Backed by `EmbeddingCache`, projecting cached 768-d vectors down to `256-d int8` finishes in **25.0 ms**.

- Disk size: `3,380.0 KB` → `564.0 KB` (**83.3% smaller**)
- Post-swap accuracy: Hybrid Recall@5 = `1.000`, Cascaded Hybrid Recall@5 = `1.000`

## Quick Start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Offline unit & contract tests (~0.6s)
python -m pytest -v

# Live benchmark (downloads nomic-embed-text-v1.5-Q ~131 MB once into .cache/)
python -m eval.run_eval

# Cold timing without persistent raw-embedding cache
python -m eval.run_eval --no-cache
```

Optional extras:

```powershell
# PyTorch / Qwen3-Embedding-0.6B / EmbeddingGemma-300M
pip install -e ".[torch]"
python -m eval.run_eval --model Qwen/Qwen3-Embedding-0.6B

# LanceDB 0.42.1 dense backend comparison
pip install -e ".[lancedb]"
python -m eval.run_eval --compare-lancedb
```

## Reusable Contracts

- [`contracts/schema.sql`](contracts/schema.sql) — `index_meta`, `documents`, `chunks`, `chunks_fts` (FTS5 `unicode61 remove_diacritics 2` + triggers), and `chunks_vec` (`vec0` DDL)
- [`contracts/rrf_config.json`](contracts/rrf_config.json) — RRF `k=60`, BM25 column weights, cascade gate thresholds, chunking bounds, sanitizer rules, and model prefix profiles
- [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl) — 60 golden queries for parity testing across implementations

For a Rust port, pair `rusqlite` + `sqlite-vec` with `fastembed-rs v8.0.0` (ONNX Runtime CPU, optional Windows DirectML GPU acceleration, and `qwen3`/`bert-text` Candle backends).

## Sister Repos

- [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab) — Zero-LLM duplicate, edited-draft, and template-sibling detection with MinHash/LSH and containment queries
- [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger) — From-scratch byte-level BPE + deterministic document cleaners to measure PDF/OCR/email token waste
- [`bpe-fertility-debugger`](https://github.com/codexversailles/bpe-fertility-debugger) — Companion BPE fertility and token-fragmentation debugger
