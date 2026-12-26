"""FastAPI application factory.

Run locally:  uvicorn app.main:app --reload
Set SEED_ON_STARTUP=true to load the sample corpus on boot.
"""

from __future__ import annotations

from fastapi import FastAPI, Request

from app import __version__
from app.config import Settings
from app.db import DocumentStore
from app.embeddings import HashingEmbedder
from app.routes_documents import router as documents_router
from app.routes_search import router as search_router
from app.search import HybridSearcher
from app.seed import load_seed
from app.services import IngestionService


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    settings.validate()

    store = DocumentStore(settings.database_path)
    embedder = HashingEmbedder(settings.embedding_dim)
    ingestion = IngestionService(store, embedder, settings)
    searcher = HybridSearcher(store, embedder, settings)
    if settings.seed_on_startup:
        load_seed(ingestion)

    app = FastAPI(
        title="Hybrid RAG Search",
        description="BM25 + vector search fused with Reciprocal Rank Fusion. "
                    "Local SQLite store; pgvector deployment path in sql/schema.sql.",
        version=__version__,
    )
    app.state.settings = settings
    app.state.store = store
    app.state.embedder = embedder
    app.state.ingestion = ingestion
    app.state.searcher = searcher

    @app.get("/health", tags=["meta"])
    def health(request: Request) -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "documents": request.app.state.store.count_documents(),
            "chunks": request.app.state.store.count_chunks(),
            "embedding_dim": settings.embedding_dim,
            "embedder": "hashing-baseline",
        }

    app.include_router(documents_router)
    app.include_router(search_router)
    return app


app = create_app()
