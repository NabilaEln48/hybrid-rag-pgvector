def test_seed_is_idempotent(client):
    first = client.post("/seed").json()
    assert first["created"] >= 12 and first["duplicates"] == 0
    second = client.post("/seed").json()
    assert second["created"] == 0
    assert second["duplicates"] == first["created"]
    assert second["total_documents"] == first["total_documents"]
    health = client.get("/health").json()
    assert health["documents"] == first["total_documents"]
    assert health["chunks"] >= health["documents"]


def test_hybrid_search_with_score_breakdown(seeded_client):
    response = seeded_client.post(
        "/search", json={"query": "patch a punctured inner tube", "top_k": 3}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    top = body["results"][0]
    assert top["document_title"] == "Fixing a Flat Tire"
    assert top["bm25_rank"] == 1 and top["vector_rank"] == 1
    assert top["bm25_score"] > 0 and 0 < top["vector_score"] <= 1
    assert top["fused_score"] > 0
    assert "**" in top["snippet"]


def test_search_modes_and_filters(seeded_client):
    bm25 = seeded_client.post(
        "/search", json={"query": "monthly pass transfer", "mode": "bm25"}
    ).json()
    assert bm25["results"][0]["document_title"] == "Bus Fares and Passes"
    assert bm25["results"][0]["vector_rank"] is None

    vector = seeded_client.post(
        "/search", json={"query": "bike lock rack", "mode": "vector"}
    ).json()
    assert vector["results"][0]["document_title"] in {
        "Secure Bicycle Parking", "Bicycle Locks Compared",
    }
    assert vector["results"][0]["bm25_rank"] is None

    filtered = seeded_client.post(
        "/search", json={"query": "bicycle", "tags": ["winter"]}
    ).json()
    assert filtered["results"]
    assert all("winter" in r["tags"] for r in filtered["results"])

    by_source = seeded_client.post(
        "/search", json={"query": "bicycle", "source": "seed"}
    ).json()
    assert by_source["results"]
    assert seeded_client.post(
        "/search", json={"query": "bicycle", "source": "nope"}
    ).json()["results"] == []


def test_search_weights_are_configurable(seeded_client):
    # Zero vector weight: hybrid ranking follows BM25 order exactly.
    hybrid = seeded_client.post(
        "/search",
        json={"query": "bicycle repair", "vector_weight": 0, "top_k": 5},
    ).json()
    bm25 = seeded_client.post(
        "/search", json={"query": "bicycle repair", "mode": "bm25", "top_k": 5}
    ).json()
    assert [r["chunk_id"] for r in hybrid["results"]] == [
        r["chunk_id"] for r in bm25["results"]
    ]


def test_ask_returns_cited_context_and_extractive_answer(seeded_client):
    response = seeded_client.post(
        "/ask", json={"query": "how do I fix a flat tire", "top_k": 3}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer_type"] == "extractive"
    assert body["citations"][0]["document_title"] == "Fixing a Flat Tire"
    assert body["citations"][0]["marker"] == 1
    assert "[1] Fixing a Flat Tire" in body["context"]
    # Extractive answer is copied from the top chunk, not generated.
    assert body["extractive_answer"] in body["context"]


def test_ask_with_no_documents(client):
    body = client.post("/ask", json={"query": "anything"}).json()
    assert body["results"] == [] and body["citations"] == []
    assert body["extractive_answer"] == "" and body["context"] == ""


def test_evaluation_endpoint(client):
    body = client.get("/evaluation", params={"k": 5}).json()
    assert body["k"] == 5 and body["queries"] >= 10 and body["documents"] >= 12
    metrics = {m["mode"]: m for m in body["metrics"]}
    assert metrics["hybrid"]["recall_at_k"] >= metrics["bm25"]["recall_at_k"]
    assert metrics["hybrid"]["recall_at_k"] >= metrics["vector"]["recall_at_k"]
    assert 0 <= metrics["hybrid"]["mrr"] <= 1


def test_search_validation(seeded_client):
    assert seeded_client.post("/search", json={"query": ""}).status_code == 422
    assert seeded_client.post(
        "/search", json={"query": "x", "mode": "magic"}
    ).status_code == 422
    assert seeded_client.post(
        "/search", json={"query": "x", "top_k": 0}
    ).status_code == 422
