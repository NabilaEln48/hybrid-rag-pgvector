"""Document CRUD + ingestion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse

from app.db import Document
from app.schemas import (
    ChunkOut,
    DocumentCreate,
    DocumentListOut,
    DocumentOut,
    DocumentUpdate,
)
from app.services import DuplicateContentError

router = APIRouter(tags=["documents"])


def _to_out(document: Document, duplicate: bool = False) -> DocumentOut:
    return DocumentOut(
        id=document.id,
        title=document.title,
        body=document.body,
        source=document.source,
        tags=document.tags,
        metadata=document.metadata,
        content_hash=document.content_hash,
        chunk_count=document.chunk_count,
        created_at=document.created_at,
        updated_at=document.updated_at,
        duplicate=duplicate,
    )


@router.post("/documents", response_model=DocumentOut)
def create_document(payload: DocumentCreate, request: Request) -> JSONResponse:
    """Ingest a document. Re-ingesting identical content returns the
    existing document with ``duplicate=true`` (200 instead of 201)."""
    document, duplicate = request.app.state.ingestion.ingest(
        title=payload.title, body=payload.body, source=payload.source,
        tags=payload.tags, metadata=payload.metadata,
    )
    return JSONResponse(
        status_code=200 if duplicate else 201,
        content=_to_out(document, duplicate).model_dump(),
    )


@router.get("/documents", response_model=DocumentListOut)
def list_documents(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    tag: str | None = None,
    source: str | None = None,
) -> DocumentListOut:
    items, total = request.app.state.store.list_documents(
        limit=limit, offset=offset, tag=tag, source=source
    )
    return DocumentListOut(
        items=[_to_out(d) for d in items], total=total, limit=limit, offset=offset
    )


@router.get("/documents/{document_id}", response_model=DocumentOut)
def get_document(document_id: int, request: Request) -> DocumentOut:
    document = request.app.state.store.get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return _to_out(document)


@router.put("/documents/{document_id}", response_model=DocumentOut)
def update_document(
    document_id: int, payload: DocumentUpdate, request: Request
) -> DocumentOut:
    try:
        document = request.app.state.ingestion.update(
            document_id, title=payload.title, body=payload.body,
            source=payload.source, tags=payload.tags, metadata=payload.metadata,
        )
    except DuplicateContentError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"content already exists as document {exc.existing_id}",
        ) from exc
    if document is None:
        raise HTTPException(status_code=404, detail="document not found")
    return _to_out(document)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: int, request: Request) -> Response:
    if not request.app.state.store.delete_document(document_id):
        raise HTTPException(status_code=404, detail="document not found")
    return Response(status_code=204)


@router.get("/documents/{document_id}/chunks", response_model=list[ChunkOut])
def list_chunks(document_id: int, request: Request) -> list[ChunkOut]:
    if request.app.state.store.get_document(document_id) is None:
        raise HTTPException(status_code=404, detail="document not found")
    return [
        ChunkOut(
            id=c.id, document_id=c.document_id, position=c.position,
            text=c.text, char_start=c.char_start, char_end=c.char_end,
        )
        for c in request.app.state.store.list_chunks(document_id)
    ]
