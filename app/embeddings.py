"""Pluggable embedding interface with a deterministic local baseline.

``HashingEmbedder`` is a real, offline embedder — not a stub. It projects
text into a fixed-dimension dense vector by signed feature hashing of:

* canonicalized tokens (light stemming + a small curated synonym table, so
  "bike"/"bicycle" and "repair"/"repairing" land near each other),
* token bigrams (word order signal), and
* character trigrams (robustness to typos and morphological variants),

with sublinear term-frequency weighting and L2 normalization, so cosine
similarity is a plain dot product.

Honest limitation: this is a lexical baseline. It captures vocabulary and
morphology overlap, not deep semantics the way a trained model
(e.g. a sentence-transformer or a hosted embedding API) would. The
``Embedder`` protocol is the seam: implement ``embed``/``embed_batch`` with
a real model provider and nothing else in the service changes — the same
vectors can then be stored in the pgvector column (see ``sql/schema.sql``).
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, runtime_checkable

from app.tokenize import tokenize

# Small curated synonym table for the local baseline. Keys map to a canonical
# form so equivalent words share features in vector space (BM25 stays exact).
SYNONYMS: dict[str, str] = {
    "bike": "bicycle",
    "bikes": "bicycle",
    "bicycles": "bicycle",
    "cycle": "bicycle",
    "cycling": "bicycle",
    "cyclist": "bicycle",
    "cyclists": "bicycle",
    "fare": "ticket",
    "fares": "ticket",
    "pass": "ticket",
    "passes": "ticket",
    "repairing": "repair",
    "repairs": "repair",
    "fix": "repair",
    "fixing": "repair",
    "puncture": "flat",
    "punctures": "flat",
    "storage": "parking",
    "store": "parking",
    "theft": "stolen",
    "steal": "stolen",
    "route": "path",
    "routes": "path",
    "trail": "path",
    "trails": "path",
    "commute": "commuter",
    "commuting": "commuter",
    "commuters": "commuter",
    "ebike": "electric bicycle",
    "e-bike": "electric bicycle",
}


def _stem(token: str) -> str:
    """Very light suffix stripping; enough to merge common variants."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def canonical_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in tokenize(text, drop_stopwords=True):
        canonical = SYNONYMS.get(token, token)
        tokens.extend(_stem(part) for part in canonical.split())
    return tokens


@runtime_checkable
class Embedder(Protocol):
    """Interface a real model provider would implement."""

    dim: int

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic signed-hashing embedder (see module docstring)."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _features(self, text: str) -> Counter[str]:
        tokens = canonical_tokens(text)
        features: Counter[str] = Counter()
        for token in tokens:
            features[f"tok:{token}"] += 1.0
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                features[f"tri:{padded[i:i + 3]}"] += 0.35
        for first, second in zip(tokens, tokens[1:]):
            features[f"big:{first} {second}"] += 0.6
        return features

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for feature, count in self._features(text).items():
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; inputs from ``HashingEmbedder`` are unit-norm."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
