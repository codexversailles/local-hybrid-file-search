from __future__ import annotations

from dataclasses import dataclass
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


def build_fts5_query(raw_query: str) -> str:
    raw_tokens = FTS_TOKEN_RE.findall(raw_query)
    if not raw_tokens:
        return ""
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
            unique_tokens.append(f'"{tok}"')
    return " OR ".join(unique_tokens)


def vec0_column_ddl(vector_type: VectorType, dim: int) -> str:
    if dim <= 0:
        raise ValueError(f"Vector dimension must be positive, got {dim}")
    sql_type = "int8" if vector_type == "int8" else "float"
    return f"embedding {sql_type}[{dim}] distance_metric=cosine"


def _serialize_vector(vector: np.ndarray, vector_type: VectorType) -> bytes:
    if vector_type == "int8":
        return np.ascontiguousarray(vector, dtype=np.int8).tobytes()
    return np.ascontiguousarray(vector, dtype=np.float32).tobytes()


class HybridSQLiteIndex:
    def __init__(
        self,
        db_path: Path | str,
        *,
        dim: int = 768,
        vector_type: VectorType = "float32",
        model_id: str = "nomic-ai/nomic-embed-text-v1.5",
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
        if len(chunks) != vectors.shape[0]:
            raise RuntimeError("Mismatch between chunk count and encoded vector rows")

        vec_fn = self._vec_sql_fn()
        with self.conn:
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
            for chunk, vec in zip(chunks, vectors):
                cur = self.conn.execute(
                    "INSERT INTO chunks("
                    "doc_id, chunk_index, title, heading_path, text, token_estimate"
                    ") VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        chunk.doc_id,
                        chunk.chunk_index,
                        chunk.title,
                        chunk.heading_path,
                        chunk.text,
                        chunk.token_estimate,
                    ),
                )
                chunk_id = int(cur.lastrowid)
                blob = _serialize_vector(vec, self._vector_type)
                self.conn.execute(
                    f"INSERT INTO chunks_vec(chunk_id, embedding) VALUES (?, {vec_fn}(?))",
                    (chunk_id, blob),
                )
        return len(chunks)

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
