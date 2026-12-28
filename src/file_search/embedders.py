from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Literal, Protocol

import numpy as np

VectorType = Literal["float32", "int8"]

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)


def detect_physical_cores() -> int:
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
        if cores and cores > 0:
            return int(cores)
    except Exception:
        pass
    logical = os.cpu_count() or 2
    return max(1, logical // 2)


def detect_ort_providers() -> list[str]:
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        preferred = [
            p
            for p in ("DmlExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        if preferred:
            return preferred
    except Exception:
        pass
    return ["CPUExecutionProvider"]


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    runner: str
    doc_prefix: str
    query_prefix: str
    native_dim: int
    mrl_dims: tuple[int, ...]
    max_context_tokens: int
    fastembed_returns_unnormalized: bool = False
    force_l2_norm: bool = True
    optional: bool = False
    quantized_onnx: bool = False


def load_model_profiles(
    path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, ModelProfile]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles: dict[str, ModelProfile] = {}
    for model_id, raw in payload.get("models", {}).items():
        native = int(raw["native_dim"])
        dims = tuple(int(d) for d in raw.get("mrl_dims", [native]))
        profiles[model_id] = ModelProfile(
            model_id=model_id,
            runner=str(raw.get("runner", "fastembed")),
            doc_prefix=str(raw.get("doc_prefix", "")),
            query_prefix=str(raw.get("query_prefix", "")),
            native_dim=native,
            mrl_dims=dims,
            max_context_tokens=int(raw.get("max_context_tokens", 8192)),
            fastembed_returns_unnormalized=bool(
                raw.get("fastembed_returns_unnormalized", False)
            ),
            force_l2_norm=bool(raw.get("force_l2_norm", True)),
            optional=bool(raw.get("optional", False)),
            quantized_onnx=bool(raw.get("quantized_onnx", False)),
        )
    return profiles


class EmbeddingCache:
    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        max_memory_entries: int = 4096,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self._max_memory_entries = int(max_memory_entries)
        self._mem: OrderedDict[str, np.ndarray] = OrderedDict()
        self._conn: sqlite3.Connection | None = None
        self.hits = 0
        self.misses = 0

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS raw_embeddings ("
                "cache_key TEXT PRIMARY KEY, "
                "model_id TEXT NOT NULL, "
                "dim INTEGER NOT NULL, "
                "vector BLOB NOT NULL"
                ")"
            )
            self._conn.commit()

    @staticmethod
    def make_key(model_id: str, formatted_text: str) -> str:
        payload = f"{model_id}\0{formatted_text}".encode("utf-8")
        return hashlib.blake2b(payload, digest_size=16).hexdigest()

    def _remember(self, key: str, vec: np.ndarray) -> None:
        self._mem[key] = vec
        self._mem.move_to_end(key)
        while len(self._mem) > self._max_memory_entries:
            self._mem.popitem(last=False)

    def get_many(
        self,
        model_id: str,
        formatted_texts: list[str],
    ) -> tuple[list[str], dict[int, np.ndarray]]:
        keys = [self.make_key(model_id, txt) for txt in formatted_texts]
        found: dict[int, np.ndarray] = {}
        disk_lookup: dict[str, list[int]] = {}

        for idx, key in enumerate(keys):
            cached = self._mem.get(key)
            if cached is not None:
                self._mem.move_to_end(key)
                found[idx] = cached
                self.hits += 1
            else:
                disk_lookup.setdefault(key, []).append(idx)

        if disk_lookup and self._conn is not None:
            pending_keys = list(disk_lookup.keys())
            chunk_size = 500
            for start in range(0, len(pending_keys), chunk_size):
                batch_keys = pending_keys[start : start + chunk_size]
                placeholders = ",".join("?" for _ in batch_keys)
                rows = self._conn.execute(
                    f"SELECT cache_key, dim, vector FROM raw_embeddings "
                    f"WHERE cache_key IN ({placeholders})",
                    batch_keys,
                ).fetchall()
                for cache_key, dim, blob in rows:
                    vec = np.frombuffer(blob, dtype=np.float32, count=int(dim)).copy()
                    self._remember(str(cache_key), vec)
                    for orig_idx in disk_lookup[str(cache_key)]:
                        found[orig_idx] = vec
                        self.hits += 1

        self.misses += len(formatted_texts) - len(found)
        return keys, found

    def put_many(
        self,
        model_id: str,
        keys: list[str],
        vectors: np.ndarray,
    ) -> None:
        if not keys:
            return
        rows_to_write: list[tuple[str, str, int, bytes]] = []
        for key, vec in zip(keys, vectors):
            arr = np.ascontiguousarray(vec, dtype=np.float32)
            self._remember(key, arr)
            if self._conn is not None:
                rows_to_write.append((key, model_id, int(arr.shape[0]), arr.tobytes()))
        if rows_to_write and self._conn is not None:
            with self._conn:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO raw_embeddings("
                    "cache_key, model_id, dim, vector"
                    ") VALUES (?, ?, ?, ?)",
                    rows_to_write,
                )

    def clear_memory(self) -> None:
        self._mem.clear()

    def reset_stats(self) -> None:
        self.hits = 0
        self.misses = 0

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def length_sorted_batches(
    texts: list[str],
    *,
    max_batch_size: int = 32,
    max_batch_chars: int = 8192,
) -> list[list[int]]:
    if not texts:
        return []
    ordered = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches: list[list[int]] = []
    current: list[int] = []
    for idx in ordered:
        text_len = max(1, len(texts[idx]))
        projected_cost = (len(current) + 1) * text_len
        if current and (
            len(current) >= max_batch_size or projected_cost > max_batch_chars
        ):
            batches.append(current)
            current = [idx]
        else:
            current.append(idx)
    if current:
        batches.append(current)
    return batches


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return np.ascontiguousarray(arr / safe_norms, dtype=np.float32)


def quantize_int8_unit(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    scaled = np.clip(np.round(arr * 127.0), -127.0, 127.0)
    return np.ascontiguousarray(scaled, dtype=np.int8)


def postprocess_embeddings(
    raw_vectors: np.ndarray,
    *,
    target_dim: int,
    normalize: bool = True,
    vector_type: VectorType = "float32",
) -> np.ndarray:
    arr = np.asarray(raw_vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if target_dim <= 0 or target_dim > arr.shape[1]:
        raise ValueError(
            f"Requested target_dim={target_dim} outside native width {arr.shape[1]}"
        )
    if target_dim < arr.shape[1]:
        arr = arr[:, :target_dim]
    if normalize:
        arr = l2_normalize(arr)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    if vector_type == "int8":
        unit_source = arr if normalize else l2_normalize(arr)
        return quantize_int8_unit(unit_source)
    return arr


def compose_chunk_passage(
    text: str,
    *,
    title: str = "",
    heading_path: str = "",
) -> str:
    header_parts = [p.strip() for p in (title, heading_path) if p and p.strip()]
    if not header_parts:
        return text.strip()
    prefix_header = " | ".join(header_parts)
    return f"{prefix_header}\n{text.strip()}"


def format_document_input(
    profile: ModelProfile,
    text: str,
    *,
    title: str = "",
    use_prefixes: bool = True,
) -> str:
    if not use_prefixes or not profile.doc_prefix:
        return text
    if "{title}" in profile.doc_prefix:
        clean_title = title.strip() or "none"
        return f"{profile.doc_prefix.format(title=clean_title)}{text}"
    return f"{profile.doc_prefix}{text}"


def format_query_input(
    profile: ModelProfile,
    query: str,
    *,
    use_prefixes: bool = True,
) -> str:
    if not use_prefixes or not profile.query_prefix:
        return query
    return f"{profile.query_prefix}{query}"


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    @property
    def vector_type(self) -> VectorType: ...

    @property
    def is_normalized(self) -> bool: ...

    def encode_documents(
        self,
        texts: list[str],
        *,
        titles: list[str] | None = None,
    ) -> np.ndarray: ...

    def encode_queries(self, queries: list[str]) -> np.ndarray: ...


class FastEmbedAdapter:
    _MODEL_CACHE: dict[tuple[str, str | None, int], object] = {}

    def __init__(
        self,
        model_id: str = "nomic-ai/nomic-embed-text-v1.5-Q",
        *,
        mrl_dim: int | None = None,
        vector_type: VectorType = "float32",
        use_prefixes: bool = True,
        normalize: bool | None = None,
        batch_size: int = 32,
        max_batch_chars: int = 8192,
        use_length_sorting: bool = True,
        cache_dir: Path | str | None = None,
        embedding_cache: EmbeddingCache | None = None,
        threads: int | None = None,
        profiles: dict[str, ModelProfile] | None = None,
    ) -> None:
        catalog = profiles or load_model_profiles()
        if model_id in catalog:
            self.profile = catalog[model_id]
        else:
            self.profile = ModelProfile(
                model_id=model_id,
                runner="fastembed",
                doc_prefix="",
                query_prefix="",
                native_dim=mrl_dim or 768,
                mrl_dims=(mrl_dim or 768,),
                max_context_tokens=8192,
                force_l2_norm=True,
            )

        target_dim = self.profile.native_dim if mrl_dim is None else int(mrl_dim)
        if target_dim <= 0 or target_dim > self.profile.native_dim:
            raise ValueError(
                f"Invalid mrl_dim={target_dim} for {model_id} (native={self.profile.native_dim})"
            )

        self._model_id = model_id
        self._dim = target_dim
        self._vector_type: VectorType = vector_type
        self.use_prefixes = use_prefixes
        self._normalize = (
            self.profile.force_l2_norm if normalize is None else bool(normalize)
        )
        self.batch_size = int(batch_size)
        self.max_batch_chars = int(max_batch_chars)
        self.use_length_sorting = bool(use_length_sorting)
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self.embedding_cache = embedding_cache
        self._threads = int(threads) if threads is not None else detect_physical_cores()
        self.onnx_forward_calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return self._normalize

    @property
    def threads(self) -> int:
        return self._threads

    def with_projection(
        self,
        *,
        mrl_dim: int | None = None,
        vector_type: VectorType | None = None,
        use_prefixes: bool | None = None,
        normalize: bool | None = None,
    ) -> FastEmbedAdapter:
        return FastEmbedAdapter(
            model_id=self._model_id,
            mrl_dim=self._dim if mrl_dim is None else mrl_dim,
            vector_type=self._vector_type if vector_type is None else vector_type,
            use_prefixes=self.use_prefixes if use_prefixes is None else use_prefixes,
            normalize=self._normalize if normalize is None else normalize,
            batch_size=self.batch_size,
            max_batch_chars=self.max_batch_chars,
            use_length_sorting=self.use_length_sorting,
            cache_dir=self._cache_dir,
            embedding_cache=self.embedding_cache,
            threads=self._threads,
            profiles={self._model_id: self.profile},
        )

    def _get_engine(self):
        key = (self._model_id, self._cache_dir, self._threads)
        cached = self._MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        from fastembed import TextEmbedding

        kwargs: dict[str, object] = {
            "model_name": self._model_id,
            "threads": self._threads,
            "providers": detect_ort_providers(),
        }
        if self._cache_dir is not None:
            kwargs["cache_dir"] = self._cache_dir
        engine = TextEmbedding(**kwargs)
        self._MODEL_CACHE[key] = engine
        return engine

    def _run_direct_pooled_onnx(
        self, engine, batch_texts: list[str]
    ) -> np.ndarray | None:
        inner = getattr(engine, "model", None)
        session = getattr(inner, "model", None)
        tokenizer = getattr(inner, "tokenizer", None)
        if session is None or tokenizer is None:
            return None
        if type(inner).__name__ != "PooledEmbedding":
            return None

        encoded = tokenizer.encode_batch(batch_texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        input_names = {inp.name for inp in session.get_inputs()}
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.array(
                [e.type_ids for e in encoded], dtype=np.int64
            )
        token_embeddings = session.run(None, feeds)[0]
        mask = attention_mask[:, :, None].astype(np.float32)
        summed = np.sum(token_embeddings * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), 1e-9, None)
        return np.ascontiguousarray(summed / counts, dtype=np.float32)

    def _encode_uncached_raw(self, formatted_texts: list[str]) -> np.ndarray:
        if not formatted_texts:
            return np.zeros((0, self.profile.native_dim), dtype=np.float32)

        engine = self._get_engine()
        if len(formatted_texts) == 1:
            self.onnx_forward_calls += 1
            direct = self._run_direct_pooled_onnx(engine, formatted_texts)
            if direct is not None:
                return direct
            rows = list(engine.embed(formatted_texts, batch_size=1))
            return np.ascontiguousarray(np.vstack(rows), dtype=np.float32)

        out = np.empty(
            (len(formatted_texts), self.profile.native_dim), dtype=np.float32
        )
        if self.use_length_sorting:
            batch_groups = length_sorted_batches(
                formatted_texts,
                max_batch_size=self.batch_size,
                max_batch_chars=self.max_batch_chars,
            )
        else:
            batch_groups = [
                list(range(start, min(start + self.batch_size, len(formatted_texts))))
                for start in range(0, len(formatted_texts), self.batch_size)
            ]

        for indices in batch_groups:
            sub_texts = [formatted_texts[i] for i in indices]
            self.onnx_forward_calls += 1
            direct = self._run_direct_pooled_onnx(engine, sub_texts)
            if direct is not None:
                batch_arr = direct
            else:
                rows = list(engine.embed(sub_texts, batch_size=len(sub_texts)))
                batch_arr = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)
            for local_pos, orig_idx in enumerate(indices):
                out[orig_idx] = batch_arr[local_pos]
        return out

    def encode_raw(self, formatted_texts: list[str]) -> np.ndarray:
        if not formatted_texts:
            return np.zeros((0, self.profile.native_dim), dtype=np.float32)

        if self.embedding_cache is None:
            return self._encode_uncached_raw(formatted_texts)

        keys, found = self.embedding_cache.get_many(self._model_id, formatted_texts)
        if len(found) == len(formatted_texts):
            out = np.empty(
                (len(formatted_texts), self.profile.native_dim), dtype=np.float32
            )
            for idx, vec in found.items():
                out[idx] = vec
            return out

        missing_indices = [
            idx for idx in range(len(formatted_texts)) if idx not in found
        ]
        unique_missing_keys: dict[str, int] = {}
        unique_texts: list[str] = []
        unique_keys: list[str] = []
        for idx in missing_indices:
            key = keys[idx]
            if key not in unique_missing_keys:
                unique_missing_keys[key] = len(unique_texts)
                unique_texts.append(formatted_texts[idx])
                unique_keys.append(key)

        computed = self._encode_uncached_raw(unique_texts)
        self.embedding_cache.put_many(self._model_id, unique_keys, computed)

        out = np.empty(
            (len(formatted_texts), self.profile.native_dim), dtype=np.float32
        )
        for idx, vec in found.items():
            out[idx] = vec
        for idx in missing_indices:
            out[idx] = computed[unique_missing_keys[keys[idx]]]
        return out

    def project(self, raw_vectors: np.ndarray) -> np.ndarray:
        return postprocess_embeddings(
            raw_vectors,
            target_dim=self._dim,
            normalize=self._normalize,
            vector_type=self._vector_type,
        )

    def encode_documents(
        self,
        texts: list[str],
        *,
        titles: list[str] | None = None,
    ) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        resolved_titles = titles if titles is not None else [""] * len(texts)
        formatted = [
            format_document_input(
                self.profile,
                txt,
                title=ttl,
                use_prefixes=self.use_prefixes,
            )
            for txt, ttl in zip(texts, resolved_titles)
        ]
        raw = self.encode_raw(formatted)
        return self.project(raw)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if not queries:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        formatted = [
            format_query_input(
                self.profile,
                q,
                use_prefixes=self.use_prefixes,
            )
            for q in queries
        ]
        raw = self.encode_raw(formatted)
        return self.project(raw)


class SentenceTransformerAdapter:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Embedding-0.6B",
        *,
        mrl_dim: int | None = None,
        vector_type: VectorType = "float32",
        use_prefixes: bool = True,
        normalize: bool | None = None,
        batch_size: int = 16,
        device: str = "cpu",
        embedding_cache: EmbeddingCache | None = None,
        profiles: dict[str, ModelProfile] | None = None,
    ) -> None:
        catalog = profiles or load_model_profiles()
        if model_id in catalog:
            self.profile = catalog[model_id]
        else:
            self.profile = ModelProfile(
                model_id=model_id,
                runner="sentence-transformers",
                doc_prefix="",
                query_prefix="",
                native_dim=mrl_dim or 1024,
                mrl_dims=(mrl_dim or 1024,),
                max_context_tokens=8192,
                force_l2_norm=True,
            )

        target_dim = self.profile.native_dim if mrl_dim is None else int(mrl_dim)
        if target_dim <= 0 or target_dim > self.profile.native_dim:
            raise ValueError(
                f"Invalid mrl_dim={target_dim} for {model_id} (native={self.profile.native_dim})"
            )

        self._model_id = model_id
        self._dim = target_dim
        self._vector_type: VectorType = vector_type
        self.use_prefixes = use_prefixes
        self._normalize = (
            self.profile.force_l2_norm if normalize is None else bool(normalize)
        )
        self.batch_size = batch_size
        self.device = device
        self.embedding_cache = embedding_cache
        self._engine = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return self._normalize

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install with: pip install -e '.[torch]'"
            ) from exc
        self._engine = SentenceTransformer(self._model_id, device=self.device)
        return self._engine

    def encode_raw(self, formatted_texts: list[str]) -> np.ndarray:
        if not formatted_texts:
            return np.zeros((0, self.profile.native_dim), dtype=np.float32)
        if self.embedding_cache is not None:
            keys, found = self.embedding_cache.get_many(self._model_id, formatted_texts)
            if len(found) == len(formatted_texts):
                return np.vstack([found[i] for i in range(len(formatted_texts))])
        engine = self._get_engine()
        raw = np.ascontiguousarray(
            engine.encode(
                formatted_texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if self.embedding_cache is not None:
            keys = [
                self.embedding_cache.make_key(self._model_id, txt)
                for txt in formatted_texts
            ]
            self.embedding_cache.put_many(self._model_id, keys, raw)
        return raw

    def encode_documents(
        self,
        texts: list[str],
        *,
        titles: list[str] | None = None,
    ) -> np.ndarray:
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        resolved_titles = titles if titles is not None else [""] * len(texts)
        formatted = [
            format_document_input(
                self.profile,
                txt,
                title=ttl,
                use_prefixes=self.use_prefixes,
            )
            for txt, ttl in zip(texts, resolved_titles)
        ]
        raw = self.encode_raw(formatted)
        return postprocess_embeddings(
            raw,
            target_dim=self._dim,
            normalize=self._normalize,
            vector_type=self._vector_type,
        )

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if not queries:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        formatted = [
            format_query_input(
                self.profile,
                q,
                use_prefixes=self.use_prefixes,
            )
            for q in queries
        ]
        raw = self.encode_raw(formatted)
        return postprocess_embeddings(
            raw,
            target_dim=self._dim,
            normalize=self._normalize,
            vector_type=self._vector_type,
        )


class DeterministicHashEmbedder:
    _TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

    def __init__(
        self,
        model_id: str = "deterministic-hash-v1",
        *,
        native_dim: int = 768,
        mrl_dim: int | None = None,
        vector_type: VectorType = "float32",
        use_prefixes: bool = True,
        normalize: bool = True,
        doc_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
        raw_scale: float = 24.0,
        embedding_cache: EmbeddingCache | None = None,
    ) -> None:
        self.profile = ModelProfile(
            model_id=model_id,
            runner="deterministic-hash",
            doc_prefix=doc_prefix,
            query_prefix=query_prefix,
            native_dim=native_dim,
            mrl_dims=(native_dim, 512, 256, 128, 64, 32),
            max_context_tokens=8192,
            fastembed_returns_unnormalized=True,
            force_l2_norm=True,
        )
        target_dim = native_dim if mrl_dim is None else int(mrl_dim)
        if target_dim <= 0 or target_dim > native_dim:
            raise ValueError(
                f"Invalid mrl_dim={target_dim} outside native_dim={native_dim}"
            )
        self._model_id = model_id
        self._native_dim = native_dim
        self._dim = target_dim
        self._vector_type: VectorType = vector_type
        self.use_prefixes = use_prefixes
        self._normalize = normalize
        self._raw_scale = raw_scale
        self.embedding_cache = embedding_cache
        self.encode_doc_calls = 0
        self.encode_query_calls = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vector_type(self) -> VectorType:
        return self._vector_type

    @property
    def is_normalized(self) -> bool:
        return self._normalize

    def _strip_known_prefix(self, text: str) -> str:
        for pref in (self.profile.doc_prefix, self.profile.query_prefix):
            if pref and text.startswith(pref):
                return text[len(pref) :]
        return text

    def _compute_raw(self, formatted_texts: list[str]) -> np.ndarray:
        out = np.zeros((len(formatted_texts), self._native_dim), dtype=np.float32)
        for row_idx, raw_text in enumerate(formatted_texts):
            core_text = (
                self._strip_known_prefix(raw_text)
                if self.use_prefixes
                else raw_text
            )
            lowered = core_text.casefold()
            tokens = self._TOKEN_RE.findall(lowered)
            features: list[tuple[str, float]] = [(tok, 2.0) for tok in tokens]
            for tok in tokens:
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        features.append((f"3g:{tok[i : i + 3]}", 0.5))
            if not features:
                features.append(("__empty__", 1.0))

            vec = out[row_idx]
            for feat, weight in features:
                digest = hashlib.blake2b(
                    f"{self._model_id}:{feat}".encode("utf-8"), digest_size=8
                ).digest()
                h_val = int.from_bytes(digest, "little")
                bucket = h_val % self._native_dim
                sign = 1.0 if ((h_val >> 63) & 1) == 0 else -1.0
                vec[bucket] += sign * weight

            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec *= self._raw_scale / norm
        return out

    def encode_raw(self, formatted_texts: list[str]) -> np.ndarray:
        if not formatted_texts:
            return np.zeros((0, self._native_dim), dtype=np.float32)
        if self.embedding_cache is None:
            return self._compute_raw(formatted_texts)
        keys, found = self.embedding_cache.get_many(self._model_id, formatted_texts)
        if len(found) == len(formatted_texts):
            return np.vstack([found[i] for i in range(len(formatted_texts))])
        missing = [i for i in range(len(formatted_texts)) if i not in found]
        miss_texts = [formatted_texts[i] for i in missing]
        miss_keys = [keys[i] for i in missing]
        computed = self._compute_raw(miss_texts)
        self.embedding_cache.put_many(self._model_id, miss_keys, computed)
        out = np.empty((len(formatted_texts), self._native_dim), dtype=np.float32)
        for i, vec in found.items():
            out[i] = vec
        for local_i, orig_i in enumerate(missing):
            out[orig_i] = computed[local_i]
        return out

    def encode_documents(
        self,
        texts: list[str],
        *,
        titles: list[str] | None = None,
    ) -> np.ndarray:
        self.encode_doc_calls += 1
        if not texts:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        resolved_titles = titles if titles is not None else [""] * len(texts)
        formatted = [
            format_document_input(
                self.profile,
                txt,
                title=ttl,
                use_prefixes=self.use_prefixes,
            )
            for txt, ttl in zip(texts, resolved_titles)
        ]
        raw = self.encode_raw(formatted)
        return postprocess_embeddings(
            raw,
            target_dim=self._dim,
            normalize=self._normalize,
            vector_type=self._vector_type,
        )

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        self.encode_query_calls += 1
        if not queries:
            dtype = np.int8 if self._vector_type == "int8" else np.float32
            return np.zeros((0, self._dim), dtype=dtype)
        formatted = [
            format_query_input(
                self.profile,
                q,
                use_prefixes=self.use_prefixes,
            )
            for q in queries
        ]
        raw = self.encode_raw(formatted)
        return postprocess_embeddings(
            raw,
            target_dim=self._dim,
            normalize=self._normalize,
            vector_type=self._vector_type,
        )


def build_embedder(
    model_id: str = "nomic-ai/nomic-embed-text-v1.5-Q",
    *,
    mrl_dim: int | None = None,
    vector_type: VectorType = "float32",
    use_prefixes: bool = True,
    normalize: bool | None = None,
    runner: str | None = None,
    cache_dir: Path | str | None = None,
    embedding_cache: EmbeddingCache | None = None,
    threads: int | None = None,
) -> Embedder:
    profiles = load_model_profiles()
    if model_id.startswith("deterministic-hash"):
        return DeterministicHashEmbedder(
            model_id=model_id,
            mrl_dim=mrl_dim,
            vector_type=vector_type,
            use_prefixes=use_prefixes,
            normalize=True if normalize is None else normalize,
            embedding_cache=embedding_cache,
        )
    chosen_runner = runner or (
        profiles[model_id].runner if model_id in profiles else "fastembed"
    )
    if chosen_runner == "sentence-transformers":
        return SentenceTransformerAdapter(
            model_id=model_id,
            mrl_dim=mrl_dim,
            vector_type=vector_type,
            use_prefixes=use_prefixes,
            normalize=normalize,
            embedding_cache=embedding_cache,
            profiles=profiles,
        )
    return FastEmbedAdapter(
        model_id=model_id,
        mrl_dim=mrl_dim,
        vector_type=vector_type,
        use_prefixes=use_prefixes,
        normalize=normalize,
        cache_dir=cache_dir,
        embedding_cache=embedding_cache,
        threads=threads,
        profiles=profiles,
    )
