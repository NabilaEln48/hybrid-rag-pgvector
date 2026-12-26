"""SQLite document/chunk store (stdlib only).

This is the local default so the service runs anywhere. It mirrors the
pgvector schema in ``sql/schema.sql`` table-for-table: ``documents`` and
``chunks`` (with the embedding stored as JSON here, ``vector(N)`` there).
Ranking math is identical in both paths; only the storage engine differs.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    content_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    embedding TEXT NOT NULL,
    UNIQUE(document_id, position)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Document:
    id: int
    title: str
    body: str
    source: str
    tags: list[str]
    metadata: dict[str, Any]
    content_hash: str
    created_at: str
    updated_at: str
    chunk_count: int = 0


@dataclass
class StoredChunk:
    id: int
    document_id: int
    position: int
    text: str
    char_start: int
    char_end: int
    embedding: list[float] = field(default_factory=list)
    # Joined document fields, filled by list_chunks().
    document_title: str = ""
    source: str = ""
    tags: list[str] = field(default_factory=list)


class DocumentStore:
    """Thread-safe wrapper around one SQLite connection."""

    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            directory = os.path.dirname(os.path.abspath(path))
            os.makedirs(directory, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- documents ------------------------------------------------------
    def _row_to_document(self, row: sqlite3.Row) -> Document:
        return Document(
            id=row["id"],
            title=row["title"],
            body=row["body"],
            source=row["source"],
            tags=json.loads(row["tags"]),
            metadata=json.loads(row["metadata"]),
            content_hash=row["content_hash"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            chunk_count=row["chunk_count"] if "chunk_count" in row.keys() else 0,
        )

    _DOC_SELECT = """
        SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id)
               AS chunk_count
        FROM documents d
    """

    def create_document(
        self, *, title: str, body: str, source: str, tags: list[str],
        metadata: dict[str, Any], content_hash: str,
    ) -> Document:
        now = _now()
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO documents (title, body, source, tags, metadata,"
                " content_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (title, body, source, json.dumps(tags), json.dumps(metadata),
                 content_hash, now, now),
            )
            self._conn.commit()
            doc_id = cursor.lastrowid
        return self.get_document(doc_id)  # type: ignore[return-value]

    def get_document(self, doc_id: int) -> Document | None:
        with self._lock:
            row = self._conn.execute(
                self._DOC_SELECT + " WHERE d.id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_by_hash(self, content_hash: str) -> Document | None:
        with self._lock:
            row = self._conn.execute(
                self._DOC_SELECT + " WHERE d.content_hash = ?", (content_hash,)
            ).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(
        self, *, limit: int = 20, offset: int = 0,
        tag: str | None = None, source: str | None = None,
    ) -> tuple[list[Document], int]:
        with self._lock:
            rows = self._conn.execute(
                self._DOC_SELECT + " ORDER BY d.id"
            ).fetchall()
        docs = [self._row_to_document(row) for row in rows]
        if tag is not None:
            docs = [d for d in docs if tag in d.tags]
        if source is not None:
            docs = [d for d in docs if d.source == source]
        return docs[offset : offset + limit], len(docs)

    def update_document(
        self, doc_id: int, *, title: str, body: str, source: str,
        tags: list[str], metadata: dict[str, Any], content_hash: str,
    ) -> Document | None:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE documents SET title = ?, body = ?, source = ?, tags = ?,"
                " metadata = ?, content_hash = ?, updated_at = ? WHERE id = ?",
                (title, body, source, json.dumps(tags), json.dumps(metadata),
                 content_hash, _now(), doc_id),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                return None
        return self.get_document(doc_id)

    def delete_document(self, doc_id: int) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM documents WHERE id = ?", (doc_id,)
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def count_documents(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM documents").fetchone()
        return int(row["n"])

    # -- chunks ----------------------------------------------------------
    def replace_chunks(
        self, document_id: int,
        chunks: list[tuple[int, str, int, int, list[float]]],
    ) -> None:
        """Replace all chunks of a document (position, text, start, end, embedding)."""
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            self._conn.executemany(
                "INSERT INTO chunks (document_id, position, text, char_start,"
                " char_end, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (document_id, position, text, start, end, json.dumps(embedding))
                    for position, text, start, end, embedding in chunks
                ],
            )
            self._conn.commit()

    def list_chunks(self, document_id: int | None = None) -> list[StoredChunk]:
        query = """
            SELECT c.*, d.title AS document_title, d.source AS source,
                   d.tags AS tags
            FROM chunks c JOIN documents d ON d.id = c.document_id
        """
        params: tuple[Any, ...] = ()
        if document_id is not None:
            query += " WHERE c.document_id = ?"
            params = (document_id,)
        query += " ORDER BY c.document_id, c.position"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [
            StoredChunk(
                id=row["id"],
                document_id=row["document_id"],
                position=row["position"],
                text=row["text"],
                char_start=row["char_start"],
                char_end=row["char_end"],
                embedding=json.loads(row["embedding"]),
                document_title=row["document_title"],
                source=row["source"],
                tags=json.loads(row["tags"]),
            )
            for row in rows
        ]

    def count_chunks(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

    def close(self) -> None:
        with self._lock:
            self._conn.close()
