import pytest

from app.config import Settings
from app.db import DocumentStore
from app.embeddings import HashingEmbedder
from app.search import HybridSearcher, make_snippet, reciprocal_rank_fusion
from app.services import IngestionService


@pytest.fixture()
def searcher():
    settings = Settings(embedding_dim=256)
    store = DocumentStore(":memory:")
    embedder = HashingEmbedder(256)
    ingestion = IngestionService(store, embedder, settings)
    ingestion.ingest(
        title="Fixing a Flat Tire",
        body="A flat tire usually means a puncture in the inner tube. "
             "Remove the wheel, lever the tire off the rim, patch the tube, "
             "and inflate it with a pump before riding again.",
        source="guide", tags=["bicycle", "repair"],
    )
    ingestion.ingest(
        title="Bus Fares and Passes",
        body="A single bus ticket includes one transfer. Monthly passes "
             "give unlimited rides and are cheaper for daily commuters.",
        source="guide", tags=["transit", "fares"],
    )
    ingestion.ingest(
        title="Secure Bicycle Parking",
        body="Lock your bicycle frame to a fixed rack with a U-lock. "
             "Secure parking and storage reduce theft downtown.",
        source="guide", tags=["bicycle", "parking"],
    )
    return HybridSearcher(store, embedder, settings)


# -- RRF math ------------------------------------------------------------

def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion([([1, 2, 3], 1.0), ([2, 1, 4], 1.0)], rrf_k=60)
    # 1 and 2 appear near the top of both lists; 3 and 4 in only one.
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] > fused[3] > 0
    assert fused[4] == pytest.approx(1 / 63)


def test_rrf_weights_and_validation():
    fused = reciprocal_rank_fusion([([1], 2.0), ([1], 0.5)], rrf_k=10)
    assert fused[1] == pytest.approx(2.5 / 11)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([([1], 1.0)], rrf_k=0)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([([1], -1.0)])


# -- snippets --------------------------------------------------------------

def test_snippet_highlights_query_terms():
    text = "word " * 40 + "the helmet strap must fit snugly " + "word " * 40
    snippet = make_snippet(text, "helmet strap")
    assert "**helmet**" in snippet and "**strap**" in snippet
    assert len(snippet) < len(text)


def test_snippet_without_exact_hit_returns_leading_text():
    snippet = make_snippet("Bicycles are efficient city transport.", "bike")
    assert snippet.startswith("Bicycles")


# -- hybrid search -----------------------------------------------------------

def test_hybrid_search_finds_relevant_chunk_with_breakdown(searcher):
    results = searcher.search("patch a punctured inner tube", top_k=3)
    assert results[0].chunk.document_title == "Fixing a Flat Tire"
    top = results[0]
    assert top.bm25_rank == 1 and top.vector_rank == 1
    assert top.bm25_score > 0 and top.vector_score > 0
    assert top.fused_score == pytest.approx(2 / 61)
    assert "**" in top.snippet


def test_single_modes_use_their_own_scores(searcher):
    bm25 = searcher.search("monthly pass transfer", mode="bm25")
    assert bm25[0].chunk.document_title == "Bus Fares and Passes"
    assert bm25[0].fused_score == bm25[0].bm25_score
    assert bm25[0].vector_rank is None
    vector = searcher.search("bike lock rack theft", mode="vector")
    assert vector[0].chunk.document_title == "Secure Bicycle Parking"
    assert vector[0].bm25_rank is None


def test_tag_and_source_filters(searcher):
    results = searcher.search("bicycle", tags=["parking"])
    assert [r.chunk.document_title for r in results] == ["Secure Bicycle Parking"]
    assert searcher.search("bicycle", source="nonexistent") == []
    assert len(searcher.search("bicycle", source="guide")) >= 2


def test_top_k_and_unknown_mode(searcher):
    assert len(searcher.search("bicycle", top_k=1)) == 1
    with pytest.raises(ValueError):
        searcher.search("bicycle", mode="magic")


def test_search_on_empty_store_returns_nothing():
    settings = Settings()
    empty = HybridSearcher(DocumentStore(":memory:"), HashingEmbedder(256), settings)
    assert empty.search("anything") == []
