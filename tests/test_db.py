import pytest

from app.db import DocumentStore


@pytest.fixture()
def store():
    return DocumentStore(":memory:")


def _create(store, title="Doc", body="body text", content_hash="hash-1", **kwargs):
    return store.create_document(
        title=title, body=body, source=kwargs.get("source", "test"),
        tags=kwargs.get("tags", ["a"]), metadata=kwargs.get("metadata", {}),
        content_hash=content_hash,
    )


def test_create_and_get_document(store):
    doc = _create(store)
    fetched = store.get_document(doc.id)
    assert fetched is not None
    assert fetched.title == "Doc"
    assert fetched.tags == ["a"]
    assert fetched.chunk_count == 0
    assert store.get_document(9999) is None


def test_get_by_hash_and_duplicate_hash_rejected(store):
    doc = _create(store)
    assert store.get_by_hash("hash-1").id == doc.id
    assert store.get_by_hash("missing") is None
    with pytest.raises(Exception):  # UNIQUE constraint on content_hash
        _create(store, title="Other", content_hash="hash-1")


def test_list_documents_pagination_and_filters(store):
    for i in range(5):
        _create(store, title=f"Doc {i}", content_hash=f"h{i}",
                tags=["even" if i % 2 == 0 else "odd"],
                source="seed" if i < 2 else "api")
    page, total = store.list_documents(limit=2, offset=2)
    assert total == 5 and len(page) == 2 and page[0].title == "Doc 2"
    evens, total = store.list_documents(tag="even")
    assert total == 3 and all("even" in d.tags for d in evens)
    seeded, total = store.list_documents(source="seed")
    assert total == 2


def test_replace_chunks_and_cascade_delete(store):
    doc = _create(store)
    store.replace_chunks(doc.id, [(0, "first", 0, 5, [0.1, 0.2]),
                                  (1, "second", 6, 12, [0.3, 0.4])])
    chunks = store.list_chunks(doc.id)
    assert [c.text for c in chunks] == ["first", "second"]
    assert chunks[0].document_title == "Doc"
    assert chunks[0].embedding == [0.1, 0.2]
    assert store.get_document(doc.id).chunk_count == 2
    # Replacing swaps the whole set.
    store.replace_chunks(doc.id, [(0, "only", 0, 4, [1.0])])
    assert [c.text for c in store.list_chunks(doc.id)] == ["only"]
    # Deleting the document cascades to chunks.
    assert store.delete_document(doc.id) is True
    assert store.list_chunks(doc.id) == []
    assert store.delete_document(doc.id) is False


def test_update_document(store):
    doc = _create(store)
    updated = store.update_document(
        doc.id, title="New", body="new body", source="api", tags=["b"],
        metadata={"k": 1}, content_hash="hash-2",
    )
    assert updated.title == "New" and updated.metadata == {"k": 1}
    assert store.update_document(
        9999, title="x", body="y", source="", tags=[], metadata={},
        content_hash="h",
    ) is None
