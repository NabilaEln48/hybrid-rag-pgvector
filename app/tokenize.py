"""Shared tokenization used by BM25, the embedder, and snippet highlighting."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset(
    """
    a an and are as at be by for from how i in into is it of on or that the
    this to was what when where which who why will with you your
    """.split()
)


def tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    """Lowercase alphanumeric tokens. Deterministic and dependency-free."""
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens
