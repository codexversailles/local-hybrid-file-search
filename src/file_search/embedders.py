from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Literal, Protocol

import numpy as np

VectorType = Literal["float32", "int8"]

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)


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
        )
    return profiles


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
    _MODEL_CACHE: dict[tuple[str, str | None], object] = {}

    def __init__(
        self,
        model_id: str = "nomic-ai/nomic-embed-text-v1.5",
        *,
        mrl_dim: int | None = None,
        vector_type: VectorType = "float32",
        use_prefixes: bool = True,
        normalize: bool | None = None,
        batch_size: int = 32,
        cache_dir: Path | str | None = None,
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
        self.batch_size = batch_size
        self._cache_dir = str(cache_dir) if cache_dir is not None else None
        self._threads = threads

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
        key = (self._model_id, self._cache_dir)
        cached = self._MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        from fastembed import TextEmbedding

        kwargs: dict[str, object] = {"model_name": self._model_id}
        if self._cache_dir is not None:
            kwargs["cache_dir"] = self._cache_dir
        if self._threads is not None:
            kwargs["threads"] = self._threads
        engine = TextEmbedding(**kwargs)
        self._MODEL_CACHE[key] = engine
        return engine

    def encode_raw(self, formatted_texts: list[str]) -> np.ndarray:
        if not formatted_texts:
            return np.zeros((0, self.profile.native_dim), dtype=np.float32)
        engine = self._get_engine()
        rows = list(engine.embed(formatted_texts, batch_size=self.batch_size))
        return np.ascontiguousarray(np.vstack(rows), dtype=np.float32)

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
        engine = self._get_engine()
        raw = engine.encode(
            formatted,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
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
        engine = self._get_engine()
        raw = engine.encode(
            formatted,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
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

    def encode_raw(self, formatted_texts: list[str]) -> np.ndarray:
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


def build_embedder(
    model_id: str = "nomic-ai/nomic-embed-text-v1.5",
    *,
    mrl_dim: int | None = None,
    vector_type: VectorType = "float32",
    use_prefixes: bool = True,
    normalize: bool | None = None,
    runner: str | None = None,
    cache_dir: Path | str | None = None,
) -> Embedder:
    profiles = load_model_profiles()
    if model_id.startswith("deterministic-hash"):
        return DeterministicHashEmbedder(
            model_id=model_id,
            mrl_dim=mrl_dim,
            vector_type=vector_type,
            use_prefixes=use_prefixes,
            normalize=True if normalize is None else normalize,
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
            profiles=profiles,
        )
    return FastEmbedAdapter(
        model_id=model_id,
        mrl_dim=mrl_dim,
        vector_type=vector_type,
        use_prefixes=use_prefixes,
        normalize=normalize,
        cache_dir=cache_dir,
        profiles=profiles,
    )
