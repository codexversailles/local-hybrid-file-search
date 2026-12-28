# local-hybrid-file-search

A local, CPU-only hybrid search engine and benchmark combining **SQLite FTS5 (BM25)**, **Dense Vector Search (`sqlite-vec` `vec0`)**, **Reciprocal Rank Fusion (RRF)**, and a **BM25-Gated Cascade** inside a single `.db` file—built for messy real-world office files with zero cloud APIs and zero external database servers.

## Architecture & Cascade Flow

![Local hybrid file search architecture](docs/charts/pipeline_v1.svg)

## What This Project Is

Personal and office folders are full of extraction noise: emails buried under MIME headers and forwarded quote chains, PDFs with repeated headers/footers and line-wrap hyphens, and tables glued together with spaces or dot leaders. Running cloud LLMs or separate vector database daemons just to search local files on a laptop is slow, private-data-hostile, and overkill.

**`local-hybrid-file-search`** benchmarks and proves how far a **single-file, offline CPU search engine** can go under tight RAM and CPU limits:

1. **Sanitize & Heading-Aware Chunking (`chunker.py`)** — strips MIME headers, repeated page headers/footers, line-wrap hyphens, and ASCII table borders (while preserving pure forwarded email bodies), then splits long PDFs into heading-aware chunks so section hierarchy travels with every passage.
2. **One Portable `.db` File (`index_sqlite.py`)** — stores document metadata, sanitized chunks, a SQLite **FTS5** keyword index (`unicode61 remove_diacritics 2`), and a **`sqlite-vec` `vec0`** cosine vector index inside one WAL-mode SQLite file.
3. **BM25-Gated Cascaded Hybrid Search (`index_sqlite.py` + `rrf.py`)** — executes sub-millisecond SQLite FTS5 BM25 first. When top-1 lexical coverage, score, and top-1/top-2 distinct-document margin clear calibrated thresholds (with near-duplicate sibling deduplication), it returns in **~1–2 ms with zero neural inference**. Vague, synonym-heavy, or ambiguous queries automatically fall through to physical-core INT8 ONNX (`nomic-embed-text-v1.5-Q`) + `vec0` + document-deduplicated RRF (`k=60`).
4. **Fast CPU Inference, Caching & Zero-Recompute Migrations (`embedders.py`)** — runs direct pooled INT8 ONNX pinned to physical CPU cores (avoiding hyperthread contention, with auto-DirectML detection when available), length-sorted micro-batching, a persistent `BLAKE2b` content-addressed raw vector cache, Matryoshka (MRL) dimension truncation, and `int8` scalar quantization.

The SQL schema, RRF/gate parameters, and evaluation queries in [`contracts/`](contracts/) are portable contracts designed to drop directly into a native local desktop search or file-management app.

## Benchmark Results

Measured on an **Intel Core i5-1155G7** (4 physical cores / 8 logical threads, AVX-512 VNNI) using `nomic-ai/nomic-embed-text-v1.5-Q` (~131 MB INT8 ONNX) across `52` office documents (`154` chunks) and `60` evaluation queries ([`eval/results/benchmark_summary.json`](eval/results/benchmark_summary.json)).

![CPU query latency and optimization speedup](docs/charts/speedup_v1.svg)

### 1. Before vs. After Optimization

| Metric | Baseline (`v1.5` FP32, 8T, Uncached) | Optimized (`v1.5-Q` INT8, 4C, Gate + Cache) | Speedup |
| :--- | ---: | ---: | ---: |
| Full `python -m eval.run_eval` (warm cache) | `975.0 s` | **`7.89 s`** | **123.6× faster** |
| Incremental Corpus Ingestion (`52` docs / `154` chunks) | `217,041 ms` | **`55.1 ms`** | **3,940× faster** |
| MRL Migration (`768 f32` → `256 int8`, `-83.3%` disk) | `60,288.5 ms` | **`19.9 ms`** | **3,027× faster** |
| Live Hybrid Query `p50` (`Cascaded Gate`, `66.7%` fast path) | `115.85 ms` | **`1.86 ms`** | **62.3× faster** |
| Cold Pure-Semantic Query Fallback (`p50` / `p95`) | `115.85 / 272.52 ms` | **`26.64 / 30.78 ms`** | **4.3× / 8.9× faster** |

*Cold full-suite timing with `--no-cache` runs in ~`77 s` (`12.6×` faster than the `975 s` baseline).*

### 2. 4-Way Retrieval Comparison (`768-d float32` Single `.db`)

| Mode | Recall@5 | MRR@10 | NDCG@10 | Vague R@5 | Exact R@5 | FastPath% | p50 (ms) | p95 (ms) | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FTS5 BM25 Only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 100.0% | 0.97 | 1.97 | 3,380.0 |
| Dense `vec0` Only (Cached Query) | 0.983 | 0.961 | 0.967 | 1.000 | 0.950 | 0.0% | 6.19 | 8.78 | 3,380.0 |
| Hybrid RRF (Cached Query) | 1.000 | 0.992 | 0.994 | 1.000 | 1.000 | 0.0% | 7.45 | 12.01 | 3,380.0 |
| **Cascaded Hybrid RRF (Live Gate)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **66.7%** | **1.86** | **43.61** | **3,380.0** |

### 3. Matryoshka (MRL) & `int8` Scalar Quantization Sweep

![SQLite index size vs retrieval accuracy across MRL and int8 tiers](docs/charts/mrl_storage_v1.svg)

| Config | Dense R@5 | Dense MRR | Hybrid R@5 | Hybrid MRR | Cascade R@5 | Cascade p50 | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `768-d float32` (`3,072 B/vec`) | 0.983 | 0.961 | 1.000 | 0.992 | 1.000 | 1.21 ms | 3,380.0 |
| `512-d float32` (`2,048 B/vec`) | 0.983 | 0.960 | 1.000 | 0.992 | 1.000 | 1.30 ms | 2,356.0 |
| `256-d float32` (`1,024 B/vec`) | 0.983 | 0.952 | 1.000 | 0.992 | 1.000 | 0.87 ms | 1,332.0 |
| **`256-d int8` (`256 B/vec`)** | **0.950** | **0.949** | **1.000** | **0.983** | **1.000** | **0.87 ms** | **564.0** |
| `128-d int8` (`128 B/vec`) | 0.950 | 0.920 | 1.000 | 0.975 | 1.000 | 0.83 ms | 436.0 |

### 4. Critical Gotcha: `fastembed` + `nomic-embed-text-v1.5(-Q)` Returns Unnormalized Vectors

In Python `fastembed`, raw 768-d embeddings from `nomic-ai/nomic-embed-text-v1.5` and `nomic-ai/nomic-embed-text-v1.5-Q` are **not unit-length** (measured raw L2 norm mean `20.56` on `v1.5-Q` and `20.81` on `v1.5`). Truncating dimensions for MRL also breaks unit length, and omitting the asymmetric task prefixes (`search_document: ` / `search_query: `) degrades dense retrieval quality—especially on vague semantic queries.

`embedders.py` enforces model-specific prefixes and post-MRL L2 normalization before storage or `int8` scaling (`* 127.0`):

| Variant (`MRL-256` Dense, `v1.5-Q`) | Vec Norm Mean | Overall R@5 | Vague R@5 | MRR@10 | NDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Prefixes + L2-Norm (Contract)** | **1.00** | **0.983** | **1.000** | **0.952** | **0.963** |
| No Prefixes + L2-Norm | 1.00 | 0.967 | 0.950 | 0.926 | 0.940 |
| Prefixes + Unnormalized (L2 Dist) | 12.16 | 0.983 | 1.000 | 0.938 | 0.953 |
| No Prefixes + Unnormalized (L2 Dist) | 11.56 | 0.983 | 1.000 | 0.948 | 0.956 |

### 5. Model-Swap Migration (`768 float32` → `256 int8`)

`HybridSQLiteIndex.migrate_embedder()` tracks `model_id`, `embedding_dim`, and `vector_type` inside `index_meta`. Dimension-matched model swaps re-populate `chunks_vec` in place; dimension or quantization changes drop/recreate `chunks_vec` and run `VACUUM`. Backed by `EmbeddingCache`, projecting cached 768-d vectors down to `256-d int8` finishes in **19.9 ms**:

- **Disk size**: `3,380.0 KB` → `564.0 KB` (**83.3% smaller**)
- **Post-swap accuracy**: Hybrid Recall@5 = `1.000` (`MRR@10 = 0.983`), Cascaded Hybrid Recall@5 = `1.000` (`p50 = 1.25 ms`)

## Corpus & Evaluation Scope

- **`corbt/enron-emails`**: `40` real corporate emails (MIME headers, forwarded chains, internal memos)
- **`docling-project/DocLayNet-v1.2`**: `12` real digital PDF pages (financial reports, balance sheets, tables, footnotes)
- **Indexed footprint**: `52` documents (`98,718` raw bytes → `79,965` sanitized bytes) → `154` heading-aware chunks
- **Evaluation queries**: `60` hand-written queries in [`eval/queries.jsonl`](eval/queries.jsonl) (`20` `vague_semantic`, `20` `exact_lexical`, `20` `hybrid_intent`), mirrored at [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl)

*Scope note:* On a 52-document corpus, sanitized FTS5 BM25 is already strong when queries share distinctive domain stems. On larger personal archives (10k–100k+ files) with zero-overlap synonyms or cross-lingual phrasing, dense fallback and RRF carry far more of the retrieval load—which is why the benchmark tracks dense-only, hybrid, and cascaded paths separately.

## Quick Start

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. Run offline unit & contract tests (~0.5s, zero downloads)
python -m pytest -v

# 2. Run the live benchmark (downloads nomic-embed-text-v1.5-Q ~131 MB once into .cache/)
python -m eval.run_eval

# 3. Measure cold build latency without the persistent BLAKE2b vector cache
python -m eval.run_eval --no-cache
```

### Optional Extras

```powershell
# Compare additional models (e.g. Qwen3-Embedding-0.6B or EmbeddingGemma-300M via PyTorch)
pip install -e ".[torch]"
python -m eval.run_eval --model Qwen/Qwen3-Embedding-0.6B

# Compare dense retrieval against LanceDB 0.42.1
pip install -e ".[lancedb]"
python -m eval.run_eval --compare-lancedb
```

## Reusable Contracts & Rust Desktop App Integration

The files in [`contracts/`](contracts/) are designed as language-agnostic contracts so the exact same index format and ranking math can be compiled into a native local desktop app (for example, **Rust + Tauri**, **Iced**, or **egui**):

- [`contracts/schema.sql`](contracts/schema.sql) — `index_meta`, `documents`, `chunks`, `chunks_fts` (FTS5 `unicode61 remove_diacritics 2` + triggers), and `chunks_vec` (`vec0` DDL)
- [`contracts/rrf_config.json`](contracts/rrf_config.json) — RRF `k=60`, BM25 column weights, cascade gate thresholds, chunking bounds, sanitizer regex rules, and model prefix profiles
- [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl) — 60 golden queries for cross-language parity testing

| Layer | Python Prototype (This Suite) | Native Rust Equivalent (`Tauri` / `Iced` / `egui`) |
| :--- | :--- | :--- |
| Single-file DB + FTS5 + `vec0` | `sqlite3` + `sqlite-vec` | `rusqlite` + `sqlite-vec` (same `contracts/schema.sql`) |
| Local Embeddings | `fastembed` (`nomic-v1.5-Q` INT8 ONNX) | `fastembed` (`v8.x` — ONNX CPU, Windows DirectML GPU, Candle `qwen3`/`bert-text`) |
| Document Sanitizer | `chunker.py` / Repo 2 cleaners | `regex` crate (linear-time, zero lookarounds/backreferences) |
| Deduplication & Template Guard | Repo 1 (`dedup_rules.json`) | Pure Rust SHA-256 + MinHash/LSH + fact-anchor check |
| Live Folder Watching & Hashing | Batch script | `notify` + `walkdir` + `blake3` |
| PDF Text Extraction | `PyMuPDF` (`pymupdf`) | `pdfium-render` (or `pdf-extract`) on a background worker pool |

## Project Layout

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
├── docs/charts/          # Monochrome editorial architecture & benchmark SVGs
└── tests/                # 15 offline unit, contract, migration & cascade tests
```

## Sister Repos

Built as part of a three-stage local document intelligence pipeline (**Clean → Prep → Find**):

- **Clean — [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab)**: Zero-LLM duplicate, edited-draft, partial-overlap, and template-sibling detection using MinHash/LSH, containment queries, and fact-anchor guards
- **Prep — [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger)**: From-scratch pure-Python byte-level BPE + deterministic document cleaners to quantify and remove PDF/OCR/email token waste
- **Companion — [`bpe-fertility-debugger`](https://github.com/codexversailles/bpe-fertility-debugger)**: Foundational BPE merge-tree visualizer, LLM character-level failure probes, and multilingual fertility tax debugger
