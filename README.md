# local-hybrid-file-search

Local CPU benchmark comparing **SQLite FTS5 (BM25)**, **Dense Vector Search (`sqlite-vec` `vec0`)**, and **Hybrid Reciprocal Rank Fusion (RRF)** on messy real-world office files, producing drop-in SQL, RRF, and evaluation contracts for **Filewell**.

## Corpus & Queries

- **`corbt/enron-emails`**: 40 real corporate emails (MIME headers, forwarded chains, memos)
- **`docling-project/DocLayNet-v1.2`**: 12 real digital PDF pages (financial reports, balance sheets, tables, footnotes)
- **Total indexed**: `52` documents (`98,718` raw bytes → `79,472` sanitized bytes) → `152` heading-aware chunks
- **Evaluation queries**: `60` hand-written queries in [`eval/queries.jsonl`](eval/queries.jsonl) (`20` `vague_semantic`, `20` `exact_lexical`, `20` `hybrid_intent`), mirrored at [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl)

## Layout

```text
local-hybrid-file-search/
├── src/file_search/
│   ├── chunker.py        # Repo 2 Filewell sanitizer + heading-aware chunking
│   ├── embedders.py      # FastEmbed ONNX, SentenceTransformers 6.3.0, MRL, L2-norm, int8
│   ├── index_sqlite.py   # Single .db (metadata + FTS5 + sqlite-vec vec0), migration, optional LanceDB
│   └── rrf.py            # Reciprocal Rank Fusion with deterministic tie-breaking & doc dedup
├── eval/
│   ├── queries.jsonl     # 60 grounded office queries
│   ├── run_eval.py       # 3-way eval, MRL/int8 sweep, Nomic ablation, migration test
│   └── results/benchmark_summary.json
├── contracts/
│   ├── schema.sql        # Canonical SQLite FTS5 + vec0 + index_meta DDL for Filewell
│   ├── rrf_config.json   # RRF k, BM25 weights, chunking params, model prefix profiles
│   └── eval_queries.jsonl
└── tests/
```

## Benchmark Results (`nomic-ai/nomic-embed-text-v1.5`, CPU ONNX)

### 3-Way Retrieval

| Mode | Recall@5 | MRR@10 | NDCG@10 | Vague R@5 | Exact R@5 | Hybrid R@5 | p50 (ms) | p95 (ms) | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FTS5 BM25 Only | 1.000 | 0.989 | 0.992 | 1.000 | 1.000 | 1.000 | 2.01 | 9.64 | 3,384.0 |
| Dense `vec0` Only (`768-d f32`) | 0.967 | 0.950 | 0.958 | 0.950 | 0.950 | 1.000 | 111.00 | 292.87 | 3,384.0 |
| Hybrid RRF (`FTS5 + vec0`) | 1.000 | 0.978 | 0.984 | 1.000 | 1.000 | 1.000 | 115.85 | 272.52 | 3,384.0 |

### Matryoshka (MRL) & `int8` Scalar Quantization Sweep

| Config | Dense R@5 | Dense MRR | Hybrid R@5 | Hybrid MRR | Hybrid NDCG@10 | p50 (ms) | `.db` (KB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `768-d float32` (3,072 B/vec) | 0.967 | 0.950 | 1.000 | 0.978 | 0.984 | 108.17 | 3,384.0 |
| `512-d float32` (2,048 B/vec) | 0.967 | 0.939 | 0.983 | 0.986 | 0.989 | 89.60 | 2,360.0 |
| `256-d float32` (1,024 B/vec) | 0.983 | 0.939 | 0.983 | 0.986 | 0.989 | 82.03 | 1,336.0 |
| `256-d int8` (256 B/vec) | 0.983 | 0.938 | 0.983 | 0.977 | 0.983 | 83.34 | 568.0 |
| `128-d int8` (128 B/vec) | 0.950 | 0.904 | 0.983 | 0.946 | 0.955 | 82.61 | 440.0 |

### Gotcha: `fastembed` + `nomic-embed-text-v1.5` Returns Unnormalized Vectors

In Python `fastembed`, raw 768-d vectors from `nomic-ai/nomic-embed-text-v1.5` are **not unit-length** (measured L2 norm min `19.89`, mean `20.81`, max `21.60`). Slicing for MRL also breaks unit length. `embedders.py` enforces model-specific task prefixes (`search_document: ` / `search_query: `) and post-MRL L2 normalization.

| Variant (`MRL-256` Dense) | Vec Norm Mean | Overall R@5 | Vague R@5 | MRR@10 | NDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Prefixes + L2-Norm (Contract) | 1.00 | 0.983 | 0.950 | 0.939 | 0.950 |
| No Prefixes + L2-Norm | 1.00 | 0.950 | 0.900 | 0.931 | 0.947 |
| Prefixes + Unnormalized (L2 Dist) | 12.40 | 0.967 | 0.950 | 0.935 | 0.943 |
| No Prefixes + Unnormalized (L2 Dist) | 11.82 | 0.950 | 0.900 | 0.919 | 0.931 |

### Model-Swap Migration (`768 float32` → `256 int8`)

`HybridSQLiteIndex.migrate_embedder()` tracks `model_id`, `embedding_dim`, and `vector_type` in `index_meta`. Dimension-matched swaps re-embed `chunks_vec` in place; dimension/quantization changes rebuild `chunks_vec` and run `VACUUM`.

- Disk size: `3,384.0 KB` → `564.0 KB` (**83.3% smaller**)
- Post-swap accuracy: Dense R@5 = `0.983`, Hybrid R@5 = `0.983`, Hybrid MRR@10 = `0.977`
- Re-embedding time (baseline FP32 ONNX): `60,288.5 ms` for `152` chunks

## Quick Start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Offline unit & contract tests (~1s)
python -m pytest -v

# Live benchmark (downloads nomic-embed-text-v1.5 once into .cache/)
python -m eval.run_eval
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

## Filewell Rust Handoff

Port these three contract files directly into Filewell:

- [`contracts/schema.sql`](contracts/schema.sql) — `index_meta`, `documents`, `chunks`, `chunks_fts` (FTS5 `unicode61 remove_diacritics 2` + triggers), and `chunks_vec` (`vec0` DDL)
- [`contracts/rrf_config.json`](contracts/rrf_config.json) — RRF `k=60`, branch weights, BM25 column weights, chunking bounds, sanitizer rules, and model prefix profiles
- [`contracts/eval_queries.jsonl`](contracts/eval_queries.jsonl) — 60 golden queries for Rust parity testing

Recommended Rust pairing: `rusqlite` + `sqlite-vec` with `fastembed-rs v8.0.0` (ONNX Runtime CPU, optional Windows DirectML GPU acceleration, and `qwen3`/`bert-text` Candle backends).

## Related Repos

- Repo 1 (Clean): [`file-dedup-minhash-lab`](https://github.com/codexversailles/file-dedup-minhash-lab)
- Repo 2 (Prep): [`doc-context-tax-debugger`](https://github.com/codexversailles/doc-context-tax-debugger)
