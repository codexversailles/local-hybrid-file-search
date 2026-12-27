from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "rrf_config.json"
)


@dataclass(frozen=True)
class RRFConfig:
    k: int = 60
    fts_weight: float = 1.0
    vec_weight: float = 1.0
    candidate_pool_k: int = 30
    top_k: int = 10
    deduplicate_by_doc: bool = True

    @classmethod
    def from_json(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> RRFConfig:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rrf = payload.get("rrf", {})
        return cls(
            k=int(rrf.get("k", 60)),
            fts_weight=float(rrf.get("fts_weight", 1.0)),
            vec_weight=float(rrf.get("vec_weight", 1.0)),
            candidate_pool_k=int(rrf.get("candidate_pool_k", 30)),
            top_k=int(rrf.get("top_k", 10)),
            deduplicate_by_doc=bool(rrf.get("deduplicate_by_doc", True)),
        )


@dataclass(frozen=True)
class RankedHit:
    chunk_id: int
    doc_id: str
    score: float
    rank: int
    title: str = ""
    heading_path: str = ""
    text: str = ""


@dataclass(frozen=True)
class FusedHit:
    chunk_id: int
    doc_id: str
    rrf_score: float
    rank: int
    fts_rank: int | None
    vec_rank: int | None
    fts_score: float | None
    vec_score: float | None
    title: str
    heading_path: str
    text: str


def _deduplicate_branch_by_doc(hits: list[RankedHit]) -> list[RankedHit]:
    seen_docs: set[str] = set()
    deduped: list[RankedHit] = []
    for hit in sorted(hits, key=lambda h: (h.rank, h.chunk_id)):
        if hit.doc_id in seen_docs:
            continue
        seen_docs.add(hit.doc_id)
        deduped.append(
            RankedHit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                score=hit.score,
                rank=len(deduped) + 1,
                title=hit.title,
                heading_path=hit.heading_path,
                text=hit.text,
            )
        )
    return deduped


def reciprocal_rank_fusion(
    fts_hits: list[RankedHit],
    vec_hits: list[RankedHit],
    *,
    config: RRFConfig | None = None,
    k: int | None = None,
    fts_weight: float | None = None,
    vec_weight: float | None = None,
    top_k: int | None = None,
    deduplicate_by_doc: bool | None = None,
) -> list[FusedHit]:
    cfg = config or RRFConfig()
    rrf_k = cfg.k if k is None else k
    w_fts = cfg.fts_weight if fts_weight is None else fts_weight
    w_vec = cfg.vec_weight if vec_weight is None else vec_weight
    limit = cfg.top_k if top_k is None else top_k
    dedup_docs = (
        cfg.deduplicate_by_doc
        if deduplicate_by_doc is None
        else deduplicate_by_doc
    )

    if rrf_k < 0:
        raise ValueError("RRF k must be non-negative")

    active_fts = _deduplicate_branch_by_doc(fts_hits) if dedup_docs else sorted(
        fts_hits, key=lambda h: (h.rank, h.chunk_id)
    )
    active_vec = _deduplicate_branch_by_doc(vec_hits) if dedup_docs else sorted(
        vec_hits, key=lambda h: (h.rank, h.chunk_id)
    )

    fts_by_key: dict[str | int, RankedHit] = {}
    for idx, hit in enumerate(active_fts, start=1):
        key: str | int = hit.doc_id if dedup_docs else hit.chunk_id
        if key not in fts_by_key:
            fts_by_key[key] = RankedHit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                score=hit.score,
                rank=idx,
                title=hit.title,
                heading_path=hit.heading_path,
                text=hit.text,
            )

    vec_by_key: dict[str | int, RankedHit] = {}
    for idx, hit in enumerate(active_vec, start=1):
        key = hit.doc_id if dedup_docs else hit.chunk_id
        if key not in vec_by_key:
            vec_by_key[key] = RankedHit(
                chunk_id=hit.chunk_id,
                doc_id=hit.doc_id,
                score=hit.score,
                rank=idx,
                title=hit.title,
                heading_path=hit.heading_path,
                text=hit.text,
            )

    all_keys = set(fts_by_key.keys()) | set(vec_by_key.keys())
    scored: list[tuple[float, int, str, int, FusedHit]] = []

    for key in all_keys:
        f_hit = fts_by_key.get(key)
        v_hit = vec_by_key.get(key)
        score = 0.0
        best_rank = 10**9

        if f_hit is not None and w_fts > 0.0:
            score += w_fts / (rrf_k + f_hit.rank)
            best_rank = min(best_rank, f_hit.rank)
        if v_hit is not None and w_vec > 0.0:
            score += w_vec / (rrf_k + v_hit.rank)
            best_rank = min(best_rank, v_hit.rank)

        if score <= 0.0:
            continue

        if f_hit is not None and v_hit is not None:
            chosen = f_hit if f_hit.rank <= v_hit.rank else v_hit
        else:
            chosen = f_hit if f_hit is not None else v_hit
        assert chosen is not None

        candidate = FusedHit(
            chunk_id=chosen.chunk_id,
            doc_id=chosen.doc_id,
            rrf_score=score,
            rank=0,
            fts_rank=f_hit.rank if f_hit is not None else None,
            vec_rank=v_hit.rank if v_hit is not None else None,
            fts_score=f_hit.score if f_hit is not None else None,
            vec_score=v_hit.score if v_hit is not None else None,
            title=chosen.title,
            heading_path=chosen.heading_path,
            text=chosen.text,
        )
        scored.append(
            (-score, best_rank, chosen.doc_id, chosen.chunk_id, candidate)
        )

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    results: list[FusedHit] = []
    for out_rank, (_, _, _, _, item) in enumerate(scored[:limit], start=1):
        results.append(
            FusedHit(
                chunk_id=item.chunk_id,
                doc_id=item.doc_id,
                rrf_score=item.rrf_score,
                rank=out_rank,
                fts_rank=item.fts_rank,
                vec_rank=item.vec_rank,
                fts_score=item.fts_score,
                vec_score=item.vec_score,
                title=item.title,
                heading_path=item.heading_path,
                text=item.text,
            )
        )
    return results
