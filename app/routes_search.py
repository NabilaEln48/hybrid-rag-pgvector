"""Search, ask (cited context), seed, and evaluation endpoints."""

from __future__ import annotations

import re

from fastapi import APIRouter, Query, Request

from app.evaluation import EVAL_QUERIES, run_evaluation
from app.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    EvaluationResponse,
    ModeMetrics,
    SearchRequest,
    SearchResponse,
    SearchResultOut,
    SeedResponse,
)
from app.search import SearchResult
from app.seed import SEED_DOCUMENTS, load_seed

router = APIRouter(tags=["search"])


def _result_out(result: SearchResult) -> SearchResultOut:
    chunk = result.chunk
    return SearchResultOut(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        source=chunk.source,
        tags=chunk.tags,
        position=chunk.position,
        snippet=result.snippet,
        fused_score=result.fused_score,
        bm25_score=result.bm25_score,
        bm25_rank=result.bm25_rank,
        vector_score=result.vector_score,
        vector_rank=result.vector_rank,
    )


def _run_search(request: Request, payload: SearchRequest) -> list[SearchResult]:
    return request.app.state.searcher.search(
        payload.query,
        top_k=payload.top_k,
        mode=payload.mode,
        tags=payload.tags,
        source=payload.source,
        rrf_k=payload.rrf_k,
        bm25_weight=payload.bm25_weight,
        vector_weight=payload.vector_weight,
    )


@router.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    """Hybrid (default), BM25-only, or vector-only search with score breakdown."""
    results = _run_search(request, payload)
    return SearchResponse(
        query=payload.query, mode=payload.mode,
        results=[_result_out(r) for r in results],
    )


def _first_sentence(text: str) -> str:
    match = re.search(r".+?[.!?](?=\s|$)", text.strip(), flags=re.DOTALL)
    return match.group(0).strip() if match else text.strip()


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    """Retrieval-only Q&A context assembly.

    No LLM is called. Returns the retrieved chunks as a prompt-ready,
    cited context block (ready to hand to any LLM), plus an extractive
    answer copied verbatim from the top chunk's first sentence.
    """
    results = _run_search(request, payload)
    citations = [
        CitationOut(
            marker=i,
            document_id=r.chunk.document_id,
            document_title=r.chunk.document_title,
            chunk_id=r.chunk.id,
            snippet=r.snippet,
        )
        for i, r in enumerate(results, start=1)
    ]
    context = "\n\n".join(
        f"[{i}] {r.chunk.document_title} (chunk {r.chunk.id})\n{r.chunk.text}"
        for i, r in enumerate(results, start=1)
    )
    extractive = _first_sentence(results[0].chunk.text) if results else ""
    return AskResponse(
        query=payload.query,
        extractive_answer=extractive,
        context=context,
        citations=citations,
        results=[_result_out(r) for r in results],
    )


@router.post("/seed", response_model=SeedResponse)
def seed(request: Request) -> SeedResponse:
    """Load the labelled sample corpus (idempotent)."""
    created, duplicates = load_seed(request.app.state.ingestion)
    return SeedResponse(
        created=created,
        duplicates=duplicates,
        total_documents=request.app.state.store.count_documents(),
    )


@router.get("/evaluation", response_model=EvaluationResponse)
def evaluation(k: int = Query(default=5, ge=1, le=20)) -> EvaluationResponse:
    """Recall@k / Precision@k / MRR per mode on the labelled seed set.

    Runs on an isolated in-memory store, so results are deterministic and
    independent of whatever documents the live store currently holds.
    """
    metrics = run_evaluation(k=k)
    return EvaluationResponse(
        k=k,
        queries=len(EVAL_QUERIES),
        documents=len(SEED_DOCUMENTS),
        metrics=[
            ModeMetrics(
                mode=m.mode, recall_at_k=m.recall_at_k,
                precision_at_k=m.precision_at_k, mrr=m.mrr,
            )
            for m in metrics
        ],
    )
