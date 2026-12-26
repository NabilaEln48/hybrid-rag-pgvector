import pytest

from app.config import Settings
from app.db import DocumentStore
from app.embeddings import HashingEmbedder
from app.services import DuplicateContentError, IngestionService, content_hash


@pytest.fixture()
def service():
    settings = Settings(chunk_size=120, chunk_overlap=20, embedding_dim=64)
    return IngestionService(DocumentStore(":memory:"), HashingEmbedder(64), settings)


def test_content_hash_ignores_case_and_whitespace():
    assert content_hash("Title", "a  b\n c") == content_hash("title", "a b c")
    assert content_hash("Title", "a b") != content_hash("Title", "a c")


def test_ingest_creates_chunks_with_embeddings(service):
    body = " ".join(["Bicycle repair takes practice and patience."] * 12)
    doc, duplicate = service.ingest(title="Repair", body=body, tags=["bike"])
    assert duplicate is False
    assert doc.chunk_count > 1
    chunks = service.store.list_chunks(doc.id)
    assert all(len(c.embedding) == 64 for c in chunks)
    assert all(body[c.char_start : c.char_end] == c.text for c in chunks)


def test_reingesting_same_content_returns_existing_flagged_duplicate(service):
    first, _ = service.ingest(title="Doc", body="same body text")
    second, duplicate = service.ingest(title="doc", body="same  body   text")
    assert duplicate is True
    assert second.id == first.id
    assert service.store.count_documents() == 1


def test_update_rechunks_and_rejects_content_clash(service):
    doc, _ = service.ingest(title="One", body="original body")
    other, _ = service.ingest(title="Two", body="other body")
    updated = service.update(doc.id, title="One", body="brand new body about buses")
    assert updated.body.startswith("brand new")
    assert service.store.list_chunks(doc.id)[0].text.startswith("brand new")
    with pytest.raises(DuplicateContentError):
        service.update(doc.id, title="Two", body="other body")
    assert service.update(9999, title="x", body="y") is None
    assert other.id != doc.id
