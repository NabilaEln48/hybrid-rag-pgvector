DOC = {
    "title": "Fixing a Flat Tire",
    "body": "A flat tire usually means a puncture in the inner tube. "
            "Patch the tube, inflate it with a pump, and ride again.",
    "source": "guide",
    "tags": ["bicycle", "repair"],
    "metadata": {"author": "sample"},
}


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] == 0 and body["chunks"] == 0


def test_create_get_list_update_delete_document(client):
    created = client.post("/documents", json=DOC)
    assert created.status_code == 201
    doc = created.json()
    assert doc["duplicate"] is False
    assert doc["chunk_count"] == 1
    assert doc["metadata"] == {"author": "sample"}

    fetched = client.get(f"/documents/{doc['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == DOC["title"]

    listing = client.get("/documents", params={"tag": "repair"})
    assert listing.json()["total"] == 1
    assert client.get("/documents", params={"tag": "nope"}).json()["total"] == 0

    updated = client.put(
        f"/documents/{doc['id']}",
        json={**DOC, "body": "Updated body about bus tickets and transfers."},
    )
    assert updated.status_code == 200
    assert updated.json()["body"].startswith("Updated")

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.get(f"/documents/{doc['id']}").status_code == 404
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_duplicate_ingest_returns_existing_with_200(client):
    first = client.post("/documents", json=DOC)
    second = client.post("/documents", json=DOC)
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["id"] == first.json()["id"]
    assert client.get("/documents").json()["total"] == 1


def test_update_to_existing_content_conflicts(client):
    client.post("/documents", json=DOC)
    other = client.post(
        "/documents", json={**DOC, "title": "Other", "body": "different body"}
    ).json()
    conflict = client.put(f"/documents/{other['id']}", json=DOC)
    assert conflict.status_code == 409


def test_chunks_endpoint_offsets(client):
    long_doc = {**DOC, "body": " ".join(["Sentence about bicycle repair."] * 60)}
    doc = client.post("/documents", json=long_doc).json()
    assert doc["chunk_count"] > 1
    chunks = client.get(f"/documents/{doc['id']}/chunks").json()
    assert len(chunks) == doc["chunk_count"]
    for chunk in chunks:
        assert long_doc["body"][chunk["char_start"] : chunk["char_end"]] == chunk["text"]
    assert client.get("/documents/9999/chunks").status_code == 404


def test_validation_errors(client):
    assert client.post("/documents", json={"title": "", "body": "x"}).status_code == 422
    assert client.post("/documents", json={"title": "x"}).status_code == 422
    assert client.get("/documents", params={"limit": 0}).status_code == 422
