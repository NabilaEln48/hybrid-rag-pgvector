"""Pydantic request/response schemas for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1)
    source: str = ""
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentUpdate(DocumentCreate):
    """Full replacement of a document; chunks are rebuilt."""


class DocumentOut(BaseModel):
    id: int
    title: str
    body: str
    source: str
    tags: list[str]
    metadata: dict[str, Any]
    content_hash: str
    chunk_count: int
    created_at: str
    updated_at: str
    duplicate: bool = False


class DocumentListOut(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class ChunkOut(BaseModel):
    id: int
    document_id: int
    position: int
    text: str
    char_start: int
    char_end: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    rrf_k: int | None = Field(default=None, ge=1)
    bm25_weight: float | None = Field(default=None, ge=0)
    vector_weight: float | None = Field(default=None, ge=0)


class SearchResultOut(BaseModel):
    chunk_id: int
    document_id: int
    document_title: str
    source: str
    tags: list[str]
    position: int
    snippet: str
    fused_score: float
    bm25_score: float | None
    bm25_rank: int | None
    vector_score: float | None
    vector_rank: int | None


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchResultOut]


class AskRequest(SearchRequest):
    pass


class CitationOut(BaseModel):
    marker: int
    document_id: int
    document_title: str
    chunk_id: int
    snippet: str


class AskResponse(BaseModel):
    query: str
    # Retrieval only: no LLM is called. The context block is prompt-ready
    # cited context; the extractive answer is copied from the top chunk.
    answer_type: Literal["extractive"] = "extractive"
    extractive_answer: str
    context: str
    citations: list[CitationOut]
    results: list[SearchResultOut]


class SeedResponse(BaseModel):
    created: int
    duplicates: int
    total_documents: int


class ModeMetrics(BaseModel):
    mode: str
    recall_at_k: float
    precision_at_k: float
    mrr: float


class EvaluationResponse(BaseModel):
    k: int
    queries: int
    documents: int
    metrics: list[ModeMetrics]
