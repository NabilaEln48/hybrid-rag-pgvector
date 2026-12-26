"""Hybrid search: BM25 + cosine similarity fused with Reciprocal Rank Fusion.

RRF (Cormack et al., 2009) combines ranked lists without needing score
normalization — important here because BM25 scores are unbounded while
cosine similarity lives in [-1, 1]::

    fused(chunk) = sum over rankers r of  weight_r / (rrf_k + rank_r(chunk))

Ranks are 1-based; a chunk absent from a ranker's list contributes 0 from
that ranker. ``rrf_k`` (default 60, as in the paper) dampens the influence
of top ranks so agreement between rankers matters more than one ranker's
single favourite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.bm25 import BM25Index
from app.config import Settings
from app.db import DocumentStore, StoredChunk
from app.embeddings import Embedder, cosine_similarity
from app.tokenize import tokenize


def reciprocal_rank_fusion(
    rankings: list[tuple[list[int], float]], rrf_k: int = 60
) -> dict[int, float]:
    """Fuse ``[(ranked_ids, weight), ...]`` into {id: fused_score}."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    fused: dict[int, float] = {}
    for ranked_ids, weight in rankings:
        if weight < 0:
            raise ValueError("weights must be non-negative")
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (rrf_k + rank)
    return fused


def make_snippet(text: str, query: str, width: int = 220) -> str:
    """Extract a window around the first query-term hit, **highlighting** hits."""
    terms = sorted(set(tokenize(query, drop_stopwords=True)), key=len, reverse=True)
    lower = text.lower()
    hit = -1
    for term in terms:
        idx = lower.find(term)
        if idx != -1 and (hit == -1 or idx < hit):
            hit = idx
    if hit == -1:
        snippet = text[:width].strip()
        return snippet + ("…" if len(text) > width else "")
    start = max(0, hit - width // 3)
    end = min(len(text), start + width)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    for term in terms:
        snippet = re.sub(
            rf"\b({re.escape(term)})\b", r"**\1**", snippet, flags=re.IGNORECASE
        )
    return snippet


@dataclass
class SearchResult:
    chunk: StoredChunk
    fused_score: float
    bm25_score: float | None
    bm25_rank: int | None
    vector_score: float | None
    vector_rank: int | None
    snippet: str


class HybridSearcher:
    def __init__(self, store: DocumentStore, embedder: Embedder, settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def _candidates(
        self, tags: list[str], source: str | None
    ) -> list[StoredChunk]:
        chunks = self.store.list_chunks()
        if tags:
            chunks = [c for c in chunks if set(tags).issubset(set(c.tags))]
        if source is not None:
            chunks = [c for c in chunks if c.source == source]
        return chunks

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        tags: list[str] | None = None,
        source: str | None = None,
        rrf_k: int | None = None,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> list[SearchResult]:
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"unknown mode: {mode}")
        candidates = self._candidates(tags or [], source)
        if not candidates:
            return []
        by_id = {c.id: c for c in candidates}

        bm25_ranked: list[tuple[int, float]] = []
        vector_ranked: list[tuple[int, float]] = []
        if mode in {"hybrid", "bm25"}:
            index = BM25Index(
                [(c.id, f"{c.document_title}. {c.text}") for c in candidates],
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
            )
            bm25_ranked = index.rank(query)
        if mode in {"hybrid", "vector"}:
            query_vector = self.embedder.embed(query)
            scored = [
                (c.id, cosine_similarity(query_vector, c.embedding))
                for c in candidates
            ]
            # Only genuinely similar chunks enter the vector ranking; a
            # zero/negative cosine is noise, not a weak match.
            vector_ranked = sorted(
                [(cid, s) for cid, s in scored if s > 0.0],
                key=lambda item: (-item[1], item[0]),
            )

        bm25_scores = dict(bm25_ranked)
        vector_scores = dict(vector_ranked)
        bm25_ranks = {cid: rank for rank, (cid, _) in enumerate(bm25_ranked, 1)}
        vector_ranks = {cid: rank for rank, (cid, _) in enumerate(vector_ranked, 1)}

        if mode == "bm25":
            fused = {cid: score for cid, score in bm25_ranked}
        elif mode == "vector":
            fused = {cid: score for cid, score in vector_ranked}
        else:
            fused = reciprocal_rank_fusion(
                [
                    ([cid for cid, _ in bm25_ranked],
                     self.settings.bm25_weight if bm25_weight is None else bm25_weight),
                    ([cid for cid, _ in vector_ranked],
                     self.settings.vector_weight if vector_weight is None else vector_weight),
                ],
                rrf_k=self.settings.rrf_k if rrf_k is None else rrf_k,
            )

        ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            SearchResult(
                chunk=by_id[chunk_id],
                fused_score=score,
                bm25_score=bm25_scores.get(chunk_id),
                bm25_rank=bm25_ranks.get(chunk_id),
                vector_score=vector_scores.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
                snippet=make_snippet(by_id[chunk_id].text, query),
            )
            for chunk_id, score in ordered
        ]
