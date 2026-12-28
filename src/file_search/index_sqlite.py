from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import time

import numpy as np
import sqlite_vec

from file_search.chunker import DocumentChunk, SanitizedDocument
from file_search.embedders import Embedder, VectorType, compose_chunk_passage
from file_search.rrf import FusedHit, RankedHit, RRFConfig, reciprocal_rank_fusion

DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "schema.sql"
)
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)

FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
FTS_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "did",
        "do",
        "does",
        "during",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "much",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "would",
    }
)


@dataclass(frozen=True)
class CascadeGateConfig:
    enabled: bool = True
    min_token_coverage: float = 0.65
    min_bm25_score: float = 14.0
    min_distinct_margin: float = 1.35
    dominant_min_coverage: float = 0.45
    dominant_min_bm25_score: float = 14.0
    dominant_min_margin: float = 2.25
    identifier_min_coverage: float = 0.50
    identifier_min_bm25_score: float = 10.0
    duplicate_prefix_chars: int = 160
    duplicate_jaccard_threshold: float = 0.70

    @classmethod
    def from_json(
        cls, path: Path | str = DEFAULT_CONFIG_PATH
    ) -> CascadeGateConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        gate = payload.get("cascade_gate", {})
        return cls(
            enabled=bool(gate.get("enabled", True)),
            min_token_coverage=float(gate.get("min_token_coverage", 0.65)),
            min_bm25_score=float(gate.get("min_bm25_score", 14.0)),
            min_distinct_margin=float(gate.get("min_distinct_margin", 1.35)),
            dominant_min_coverage=float(gate.get("dominant_min_coverage", 0.45)),
            dominant_min_bm25_score=float(
                gate.get("dominant_min_bm25_score", 14.0)
            ),
            dominant_min_margin=float(gate.get("dominant_min_margin", 2.25)),
            identifier_min_coverage=float(
                gate.get("identifier_min_coverage", 0.50)
            ),
            identifier_min_bm25_score=float(
                gate.get("identifier_min_bm25_score", 10.0)
            ),
            duplicate_prefix_chars=int(gate.get("duplicate_prefix_chars", 160)),
            duplicate_jaccard_threshold=float(
                gate.get("duplicate_jaccard_threshold", 0.70)
            ),
        )


@dataclass(frozen=True)
class CascadedSearchResult:
    hits: list[FusedHit]
    fast_path_used: bool
    fts_ms: float
    dense_ms: float
    total_ms: float
    gate_coverage: float
    gate_margin: float


@dataclass(frozen=True)
class MigrationReport:
    old_model_id: str
    new_model_id: str
    old_dim: int
    new_dim: int
    old_vector_type: str
    new_vector_type: str
    chunks_reembedded: int
    schema_recreated: bool
    bytes_before: int
    bytes_after: int
    elapsed_ms: float


def extract_query_tokens(raw_query: str) -> list[str]:
    raw_tokens = FTS_TOKEN_RE.findall(raw_query)
    if not raw_tokens:
        return []
    filtered = [
        tok
        for tok in raw_tokens
        if tok.casefold() not in FTS_STOPWORDS
        and (len(tok) >= 2 or tok.isdigit())
    ]
    chosen = filtered if filtered else raw_tokens
    seen: set[str] = set()
    unique_tokens: list[str] = []
    for tok in chosen:
        key = tok.casefold()
        if key not in seen:
            seen.add(key)
            unique_tokens.append(tok)
    return unique_tokens


def build_fts5_query(raw_query: str) -> str:
    tokens = extract_query_tokens(raw_query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def vec0_column_ddl(vector_type: VectorType, dim: int) -> str:
    if dim <= 0:
        raise ValueError(f"Vector dimension must be positive, got {dim}")
    sql_type = "int8" if vector_type == "int8" else "float"
    return f"embedding {sql_type}[{dim}] distance_metric=cosine"


def _serialize_vector(vector: np.ndarray, vector_type: VectorType) -> bytes:
    if vector_type == "int8":
        return np.ascontiguousarray(vector, dtype=np.int8).tobytes()
    return np.ascontiguousarray(vector, dtype=np.float32).tobytes()


def _dedupe_hits_by_doc(hits: list[RankedHit]) -> list[RankedHit]:
    seen: set[str] = set()
    out: list[RankedHit] = []
    for hit in hits:
        if hit.doc_id in seen:
            continue
        seen.add(hit.doc_id)
        out.append(hit)
    return out


def _evaluate_bm25_gate(
    query: str,
    fts_doc_hits: list[RankedHit],
    gate_cfg: CascadeGateConfig,
) -> tuple[bool, float, float]:
    if not gate_cfg.enabled or not fts_doc_hits:
        return False, 0.0, 0.0

    query_tokens = extract_query_tokens(query)
    if not query_tokens:
        return False, 0.0, 0.0

    top1 = fts_doc_hits[0]
    haystack = f"{top1.title} {top1.heading_path} {top1.text}"
    hay_tokens = {tok.casefold() for tok in FTS_TOKEN_RE.findall(haystack)}

    matched = [tok for tok in query_tokens if tok.casefold() in hay_tokens]
    coverage = len(matched) / len(query_tokens)
    has_identifier = any(
        any(ch.isdigit() for ch in tok) or (len(tok) >= 3 and tok.isupper())
        for tok in matched
    )

    prefix_n = gate_cfg.duplicate_prefix_chars
    top1_sig = " ".join(top1.text.split())[:prefix_n].casefold()
    top1_words = {tok.casefold() for tok in FTS_TOKEN_RE.findall(top1.text)}
    top2_distinct: RankedHit | None = None
    for candidate in fts_doc_hits[1:]:
        cand_sig = " ".join(candidate.text.split())[:prefix_n].casefold()
        if cand_sig == top1_sig:
            continue
        cand_words = {tok.casefold() for tok in FTS_TOKEN_RE.findall(candidate.text)}
        union_size = len(top1_words | cand_words)
        jaccard = (len(top1_words & cand_words) / union_size) if union_size > 0 else 0.0
        if jaccard >= gate_cfg.duplicate_jaccard_threshold:
            continue
        top2_distinct = candidate
        break

    margin = (
        top1.score / max(top2_distinct.score, 1e-6)
        if top2_distinct is not None
        else 999.0
    )

    exact_all_tokens_ok = (
        len(query_tokens) >= 2
        and coverage >= 0.999
        and margin >= gate_cfg.min_distinct_margin
    )
    standard_ok = (
        coverage >= gate_cfg.min_token_coverage
        and top1.score >= gate_cfg.min_bm25_score
        and margin >= gate_cfg.min_distinct_margin
    )
    dominant_margin_ok = (
        coverage >= gate_cfg.dominant_min_coverage
        and top1.score >= gate_cfg.dominant_min_bm25_score
        and margin >= gate_cfg.dominant_min_margin
    )
    identifier_ok = (
        has_identifier
        and coverage >= gate_cfg.identifier_min_coverage
        and top1.score >= gate_cfg.identifier_min_bm25_score
        and margin >= gate_cfg.min_distinct_margin
    )
    return (
        exact_all_tokens_ok or standard_ok or dominant_margin_ok or identifier_ok
    ), coverage, margin


class HybridSQLiteIndex:
    def __init__(
        self,
        db_path: Path | str,
        *,
        dim: int = 768,
        vector_type: VectorType = "float32",
        model_id: str = "nomic-ai/nomic-embed-text-v1.5-Q",
        l2_normalized: bool = True,
        schema_path: Path | str = DEFAULT_SCHEMA_PATH,
    ) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)

        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self.conn.execute("PRAGMA temp_store=MEMORY;")

        self._schema_path = Path(schema_path)
        self._dim = int(dim)
        self._vector_type: VectorType = vector_type
        self._model_id = model_id
        self._l2_normalized = bool(l2_normalized)
        self._init_or_load_schema()

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def model_id(self) -> str:
        return self._model_id

    def _init_or_load_schema(self) -> None:
        existing = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='index_meta'"
        ).fetchone()
        if existing is not None:
            meta = self.get_meta()
            if "embedding_dim" in meta:
                self._dim = int(meta["embedding_dim"])
            if "vector_type" in meta:
                v_type = meta["vector_type"]
                self._vector_type = "int8" if v_type == "int8" else "float32"
            if "model_id" in meta:
                self._model_id = meta["model_id"]
            if "l2_normalized" in meta:
                self._l2_normalized = meta["l2_normalized"].lower() == "true"
            return

        raw_sql = self._schema_path.read_text(encoding="utf-8")
        target_ddl = vec0_column_ddl(self._vector_type, self._dim)
        adapted_sql = raw_sql.replace(
            "embedding float[768] distance_metric=cosine",
            target_ddl,
        )
        self.conn.executescript(adapted_sql)
        self._write_meta(
            model_id=self._model_id,
            dim=self._dim,
            vector_type=self._vector_type,
            l2_normalized=self._l2_normalized,
        )
        self.conn.commit()

    def _write_meta(
        self,
        *,
        model_id: str,
        dim: int,
        vector_type: VectorType,
        l2_normalized: bool,
    ) -> None:
        entries = [
            ("model_id", model_id),
            ("embedding_dim", str(dim)),
            ("vector_type", vector_type),
            ("l2_normalized", "true" if l2_normalized else "false"),
            ("sanitizer_version", "1.1.0"),
        ]
        self.conn.executemany(
            "INSERT INTO index_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            entries,
        )

    def get_meta(self) -> dict[str, str]:
        rows = self.conn.execute("SELECT key, value FROM index_meta").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def assert_compatible(self, embedder: Embedder) -> None:
        if embedder.dim != self._dim or embedder.vector_type != self._vector_type:
            raise ValueError(
                f"Index expects ({self._model_id}, dim={self._dim}, type={self._vector_type}) "
                f"but embedder provides ({embedder.model_id}, dim={embedder.dim}, type={embedder.vector_type}). "
                f"Run migrate_embedder() first."
            )

    def _vec_sql_fn(self) -> str:
        return "vec_int8" if self._vector_type == "int8" else "vec_f32"

    def add_documents_and_chunks_precomputed(
        self,
        documents: list[SanitizedDocument],
        chunks: list[DocumentChunk],
        vectors: np.ndarray,
    ) -> int:
        if not documents and not chunks:
            return 0
        if len(chunks) != vectors.shape[0]:
            raise RuntimeError("Mismatch between chunk count and encoded vector rows")
        if vectors.shape[1] != self._dim:
            raise ValueError(
                f"Precomputed vector dim {vectors.shape[1]} != index dim {self._dim}"
            )

        vec_fn = self._vec_sql_fn()
        with self.conn:
            if documents:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO documents("
                    "doc_id, source, title, category, raw_bytes, clean_bytes"
                    ") VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            d.doc_id,
                            d.source,
                            d.title,
                            d.category,
                            d.raw_bytes,
                            d.clean_bytes,
                        )
                        for d in documents
                    ],
                )
            if chunks:
                max_row = self.conn.execute(
                    "SELECT COALESCE(MAX(chunk_id), 0) AS max_id FROM chunks"
                ).fetchone()
                start_id = int(max_row["max_id"]) + 1 if max_row is not None else 1
                chunk_rows = [
                    (
                        start_id + idx,
                        chunk.doc_id,
                        chunk.chunk_index,
                        chunk.title,
                        chunk.heading_path,
                        chunk.text,
                        chunk.token_estimate,
                    )
                    for idx, chunk in enumerate(chunks)
                ]
                vec_rows = [
                    (
                        start_id + idx,
                        _serialize_vector(vectors[idx], self._vector_type),
                    )
                    for idx in range(len(chunks))
                ]
                self.conn.executemany(
                    "INSERT INTO chunks("
                    "chunk_id, doc_id, chunk_index, title, heading_path, text, token_estimate"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    chunk_rows,
                )
                self.conn.executemany(
                    f"INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, {vec_fn}(?))",
                    vec_rows,
                )
        return len(chunks)

    def add_documents_and_chunks(
        self,
        documents: list[SanitizedDocument],
        chunks: list[DocumentChunk],
        embedder: Embedder,
    ) -> int:
        self.assert_compatible(embedder)
        if not documents and not chunks:
            return 0
        passages = [
            compose_chunk_passage(
                c.text,
                title=c.title,
                heading_path=c.heading_path,
            )
            for c in chunks
        ]
        titles = [c.title for c in chunks]
        vectors = embedder.encode_documents(passages, titles=titles)
        return self.add_documents_and_chunks_precomputed(documents, chunks, vectors)

    def count_documents(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def count_chunks(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def disk_size_bytes(self, checkpoint: bool = True) -> int:
        if str(self.db_path) == ":memory:":
            return 0
        if checkpoint:
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        total = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{self.db_path}{suffix}")
            if candidate.exists():
                total += candidate.stat().st_size
        return total

    def search_fts(
        self,
        query: str,
        *,
        top_k: int = 10,
        bm25_weights: tuple[float, float, float] = (2.5, 1.75, 1.0),
    ) -> list[RankedHit]:
        fts_expr = build_fts5_query(query)
        if not fts_expr:
            return []
        w_title, w_heading, w_text = bm25_weights
        rows = self.conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.title, c.heading_path, c.text, "
            "bm25(chunks_fts, ?, ?, ?) AS raw_bm25 "
            "FROM chunks_fts "
            "JOIN chunks c ON c.chunk_id = chunks_fts.rowid "
            "WHERE chunks_fts MATCH ? "
            "ORDER BY raw_bm25 ASC, c.chunk_id ASC "
            "LIMIT ?",
            (w_title, w_heading, w_text, fts_expr, int(top_k)),
        ).fetchall()

        hits: list[RankedHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            hits.append(
                RankedHit(
                    chunk_id=int(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    score=float(-row["raw_bm25"]),
                    rank=rank_idx,
                    title=str(row["title"]),
                    heading_path=str(row["heading_path"]),
                    text=str(row["text"]),
                )
            )
        return hits

    def search_dense(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 10,
    ) -> list[RankedHit]:
        vec_1d = np.asarray(query_vector).reshape(-1)
        if vec_1d.shape[0] != self._dim:
            raise ValueError(
                f"Query vector dim {vec_1d.shape[0]} != index dim {self._dim}"
            )
        blob = _serialize_vector(vec_1d, self._vector_type)
        vec_fn = self._vec_sql_fn()
        rows = self.conn.execute(
            "SELECT v.chunk_id, v.distance, c.doc_id, c.title, c.heading_path, c.text "
            "FROM chunks_vec v "
            "JOIN chunks c ON c.chunk_id = v.chunk_id "
            f"WHERE v.embedding MATCH {vec_fn}(?) AND k = ? "
            "ORDER BY v.distance",
            (blob, int(top_k)),
        ).fetchall()

        hits: list[RankedHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            cosine_distance = float(row["distance"])
            hits.append(
                RankedHit(
                    chunk_id=int(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    score=1.0 - cosine_distance,
                    rank=rank_idx,
                    title=str(row["title"]),
                    heading_path=str(row["heading_path"]),
                    text=str(row["text"]),
                )
            )
        return hits

    def search_hybrid(
        self,
        query: str,
        query_vector: np.ndarray,
        *,
        rrf_config: RRFConfig | None = None,
        top_k: int | None = None,
    ) -> list[FusedHit]:
        cfg = rrf_config or RRFConfig()
        pool_k = max(cfg.candidate_pool_k, top_k or cfg.top_k)
        fts_hits = self.search_fts(query, top_k=pool_k)
        vec_hits = self.search_dense(query_vector, top_k=pool_k)
        return reciprocal_rank_fusion(
            fts_hits,
            vec_hits,
            config=cfg,
            top_k=top_k if top_k is not None else cfg.top_k,
        )

    def search_hybrid_cascaded(
        self,
        query: str,
        embedder: Embedder,
        *,
        rrf_config: RRFConfig | None = None,
        gate_config: CascadeGateConfig | None = None,
        top_k: int | None = None,
    ) -> CascadedSearchResult:
        t_start = time.perf_counter()
        cfg = rrf_config or RRFConfig()
        gate_cfg = gate_config or CascadeGateConfig()
        limit = top_k if top_k is not None else cfg.top_k
        pool_k = max(cfg.candidate_pool_k, limit)

        t_fts0 = time.perf_counter()
        fts_hits = self.search_fts(query, top_k=pool_k)
        fts_ms = (time.perf_counter() - t_fts0) * 1000.0

        fts_docs = _dedupe_hits_by_doc(fts_hits)
        fast_ok, coverage, margin = _evaluate_bm25_gate(query, fts_docs, gate_cfg)
        if fast_ok:
            short_hits = [
                FusedHit(
                    chunk_id=hit.chunk_id,
                    doc_id=hit.doc_id,
                    rrf_score=cfg.fts_weight / (cfg.k + rank_idx),
                    rank=rank_idx,
                    fts_rank=rank_idx,
                    vec_rank=None,
                    fts_score=hit.score,
                    vec_score=None,
                    title=hit.title,
                    heading_path=hit.heading_path,
                    text=hit.text,
                )
                for rank_idx, hit in enumerate(fts_docs[:limit], start=1)
            ]
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return CascadedSearchResult(
                hits=short_hits,
                fast_path_used=True,
                fts_ms=fts_ms,
                dense_ms=0.0,
                total_ms=total_ms,
                gate_coverage=coverage,
                gate_margin=margin,
            )

        t_dense0 = time.perf_counter()
        q_vec = embedder.encode_queries([query])[0]
        vec_hits = self.search_dense(q_vec, top_k=pool_k)
        dense_ms = (time.perf_counter() - t_dense0) * 1000.0

        fused = reciprocal_rank_fusion(
            fts_hits,
            vec_hits,
            config=cfg,
            top_k=limit,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return CascadedSearchResult(
            hits=fused,
            fast_path_used=False,
            fts_ms=fts_ms,
            dense_ms=dense_ms,
            total_ms=total_ms,
            gate_coverage=coverage,
            gate_margin=margin,
        )

    def migrate_embedder(self, new_embedder: Embedder) -> MigrationReport:
        t0 = time.perf_counter()
        bytes_before = self.disk_size_bytes(checkpoint=True)
        old_model = self._model_id
        old_dim = self._dim
        old_vtype = self._vector_type

        stored_rows = self.conn.execute(
            "SELECT chunk_id, title, heading_path, text FROM chunks ORDER BY chunk_id ASC"
        ).fetchall()

        chunk_ids = [int(r["chunk_id"]) for r in stored_rows]
        titles = [str(r["title"]) for r in stored_rows]
        passages = [
            compose_chunk_passage(
                str(r["text"]),
                title=str(r["title"]),
                heading_path=str(r["heading_path"]),
            )
            for r in stored_rows
        ]
        new_vectors = new_embedder.encode_documents(passages, titles=titles)

        schema_recreated = (
            new_embedder.dim != old_dim or new_embedder.vector_type != old_vtype
        )
        self._dim = new_embedder.dim
        self._vector_type = new_embedder.vector_type
        self._model_id = new_embedder.model_id
        self._l2_normalized = new_embedder.is_normalized
        vec_fn = self._vec_sql_fn()

        with self.conn:
            if schema_recreated:
                self.conn.execute("DROP TABLE IF EXISTS chunks_vec;")
                col_ddl = vec0_column_ddl(self._vector_type, self._dim)
                self.conn.execute(
                    f"CREATE VIRTUAL TABLE chunks_vec USING vec0("
                    f"chunk_id INTEGER PRIMARY KEY, {col_ddl});"
                )
            else:
                self.conn.execute("DELETE FROM chunks_vec;")

            self.conn.executemany(
                f"INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, {vec_fn}(?))",
                [
                    (cid, _serialize_vector(vec, self._vector_type))
                    for cid, vec in zip(chunk_ids, new_vectors)
                ],
            )
            self._write_meta(
                model_id=self._model_id,
                dim=self._dim,
                vector_type=self._vector_type,
                l2_normalized=self._l2_normalized,
            )

        if schema_recreated and str(self.db_path) != ":memory:":
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            self.conn.execute("VACUUM;")

        bytes_after = self.disk_size_bytes(checkpoint=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return MigrationReport(
            old_model_id=old_model,
            new_model_id=self._model_id,
            old_dim=old_dim,
            new_dim=self._dim,
            old_vector_type=old_vtype,
            new_vector_type=self._vector_type,
            chunks_reembedded=len(chunk_ids),
            schema_recreated=schema_recreated,
            bytes_before=bytes_before,
            bytes_after=bytes_after,
            elapsed_ms=elapsed_ms,
        )

    def close(self) -> None:
        self.conn.close()


class LanceDBComparisonIndex:
    def __init__(self, uri: Path | str, table_name: str = "chunks_lance") -> None:
        try:
            import lancedb
        except ImportError as exc:
            raise RuntimeError(
                "lancedb is not installed. Install with: pip install -e '.[lancedb]'"
            ) from exc
        self.uri = Path(uri)
        self.uri.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.uri))
        self.table_name = table_name
        self.table = None

    @staticmethod
    def is_available() -> bool:
        import importlib.util

        return importlib.util.find_spec("lancedb") is not None

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        vectors: np.ndarray,
    ) -> int:
        float_vecs = np.asarray(vectors, dtype=np.float32)
        records = [
            {
                "chunk_id": idx + 1,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "heading_path": chunk.heading_path,
                "text": chunk.text,
                "vector": float_vecs[idx].tolist(),
            }
            for idx, chunk in enumerate(chunks)
        ]
        self.table = self.db.create_table(
            self.table_name, data=records, mode="overwrite"
        )
        return len(records)

    def search_dense(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 10,
    ) -> list[RankedHit]:
        if self.table is None:
            return []
        q_list = np.asarray(query_vector, dtype=np.float32).reshape(-1).tolist()
        rows = (
            self.table.search(q_list)
            .metric("cosine")
            .limit(int(top_k))
            .to_list()
        )
        hits: list[RankedHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            dist = float(row.get("_distance", 0.0))
            hits.append(
                RankedHit(
                    chunk_id=int(row["chunk_id"]),
                    doc_id=str(row["doc_id"]),
                    score=1.0 - dist,
                    rank=rank_idx,
                    title=str(row.get("title", "")),
                    heading_path=str(row.get("heading_path", "")),
                    text=str(row.get("text", "")),
                )
            )
        return hits

    def disk_size_bytes(self) -> int:
        if not self.uri.exists():
            return 0
        return sum(
            p.stat().st_size for p in self.uri.rglob("*") if p.is_file()
        )
