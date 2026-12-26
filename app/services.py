"""Ingestion service: dedupe, chunk, embed, store."""

from __future__ import annotations

import hashlib
from typing import Any

from app.chunking import chunk_text
from app.config import Settings
from app.db import Document, DocumentStore
from app.embeddings import Embedder


def content_hash(title: str, body: str) -> str:
    """Stable hash of normalized content, used for dedupe."""
    normalized = " ".join(title.lower().split()) + "\n" + " ".join(body.lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class DuplicateContentError(Exception):
    """Raised when an update would collide with another document's content."""

    def __init__(self, existing_id: int) -> None:
        super().__init__(f"content already exists as document {existing_id}")
        self.existing_id = existing_id


class IngestionService:
    def __init__(self, store: DocumentStore, embedder: Embedder, settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def _index(self, document: Document) -> Document:
        chunks = chunk_text(
            document.body,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_batch(
            [f"{document.title}. {chunk.text}" for chunk in chunks]
        )
        self.store.replace_chunks(
            document.id,
            [
                (chunk.position, chunk.text, chunk.char_start, chunk.char_end, embedding)
                for chunk, embedding in zip(chunks, embeddings)
            ],
        )
        refreshed = self.store.get_document(document.id)
        assert refreshed is not None
        return refreshed

    def ingest(
        self, *, title: str, body: str, source: str = "",
        tags: list[str] | None = None, metadata: dict[str, Any] | None = None,
    ) -> tuple[Document, bool]:
        """Create a document, or return the existing one flagged duplicate.

        Returns ``(document, is_duplicate)``.
        """
        digest = content_hash(title, body)
        existing = self.store.get_by_hash(digest)
        if existing is not None:
            return existing, True
        document = self.store.create_document(
            title=title, body=body, source=source, tags=tags or [],
            metadata=metadata or {}, content_hash=digest,
        )
        return self._index(document), False

    def update(
        self, doc_id: int, *, title: str, body: str, source: str = "",
        tags: list[str] | None = None, metadata: dict[str, Any] | None = None,
    ) -> Document | None:
        if self.store.get_document(doc_id) is None:
            return None
        digest = content_hash(title, body)
        clash = self.store.get_by_hash(digest)
        if clash is not None and clash.id != doc_id:
            raise DuplicateContentError(clash.id)
        updated = self.store.update_document(
            doc_id, title=title, body=body, source=source, tags=tags or [],
            metadata=metadata or {}, content_hash=digest,
        )
        assert updated is not None
        return self._index(updated)
