"""Runtime configuration, read from environment variables with sane defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All tunables for the service in one place.

    The local store is SQLite (stdlib). ``database_url`` is only used by the
    documented pgvector deployment path (see ``sql/schema.sql`` and
    ``docker-compose.yml``); the Python service itself runs on SQLite so it
    works anywhere with no external services.
    """

    database_path: str = "data/hybrid_rag.db"
    database_url: str = "postgresql://rag:rag@localhost:5432/hybrid_rag"
    chunk_size: int = 800
    chunk_overlap: int = 120
    embedding_dim: int = 256
    rrf_k: int = 60
    bm25_weight: float = 1.0
    vector_weight: float = 1.0
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    seed_on_startup: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_path=os.getenv("DATABASE_PATH", cls.database_path),
            database_url=os.getenv("DATABASE_URL", cls.database_url),
            chunk_size=int(os.getenv("CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", cls.chunk_overlap)),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", cls.embedding_dim)),
            rrf_k=int(os.getenv("RRF_K", cls.rrf_k)),
            bm25_weight=float(os.getenv("BM25_WEIGHT", cls.bm25_weight)),
            vector_weight=float(os.getenv("VECTOR_WEIGHT", cls.vector_weight)),
            bm25_k1=float(os.getenv("BM25_K1", cls.bm25_k1)),
            bm25_b=float(os.getenv("BM25_B", cls.bm25_b)),
            seed_on_startup=_env_bool("SEED_ON_STARTUP", cls.seed_on_startup),
        )

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        if self.bm25_weight < 0 or self.vector_weight < 0:
            raise ValueError("fusion weights must be non-negative")
