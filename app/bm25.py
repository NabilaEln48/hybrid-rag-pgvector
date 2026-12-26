"""BM25 keyword ranking, implemented from scratch.

For a query term ``t`` in document ``d``::

    idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score    = sum over t of idf(t) * tf * (k1 + 1)
               / (tf + k1 * (1 - b + b * |d| / avgdl))

``k1`` controls term-frequency saturation, ``b`` length normalization.
The index is built over chunks (the retrieval unit), matching how the
pgvector deployment uses ``ts_rank`` over the same chunk rows.
"""

from __future__ import annotations

import math
from collections import Counter

from app.tokenize import tokenize


class BM25Index:
    """In-memory BM25 over a fixed list of (chunk_id, text) pairs."""

    def __init__(
        self,
        documents: list[tuple[int, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self._ids: list[int] = []
        self._term_freqs: list[Counter[str]] = []
        self._lengths: list[int] = []
        doc_freq: Counter[str] = Counter()
        for chunk_id, text in documents:
            tokens = tokenize(text, drop_stopwords=True)
            freqs = Counter(tokens)
            self._ids.append(chunk_id)
            self._term_freqs.append(freqs)
            self._lengths.append(len(tokens))
            doc_freq.update(freqs.keys())
        self._n = len(documents)
        self._avgdl = (sum(self._lengths) / self._n) if self._n else 0.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def idf(self, term: str) -> float:
        return self._idf.get(term, 0.0)

    def score(self, query: str) -> dict[int, float]:
        """Return {chunk_id: bm25_score} for chunks matching the query."""
        if self._n == 0 or self._avgdl == 0:
            return {}
        query_terms = set(tokenize(query, drop_stopwords=True))
        scores: dict[int, float] = {}
        for chunk_id, freqs, length in zip(self._ids, self._term_freqs, self._lengths):
            total = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * length / self._avgdl)
                total += self._idf[term] * tf * (self.k1 + 1.0) / denom
            if total > 0:
                scores[chunk_id] = total
        return scores

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Chunks sorted by descending BM25 score (ties: lower id first)."""
        return sorted(self.score(query).items(), key=lambda item: (-item[1], item[0]))
