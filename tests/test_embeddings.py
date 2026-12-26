import math

import pytest

from app.embeddings import Embedder, HashingEmbedder, canonical_tokens, cosine_similarity


def test_embedding_has_fixed_dimension_and_unit_norm():
    embedder = HashingEmbedder(dim=128)
    vector = embedder.embed("bicycle repair and maintenance")
    assert len(vector) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_embedding_is_deterministic():
    embedder = HashingEmbedder(dim=256)
    assert embedder.embed("winter cycling safety") == embedder.embed("winter cycling safety")
    # A fresh instance (e.g. another process) produces identical vectors:
    # hashing is sha256-based, not Python's salted hash().
    assert HashingEmbedder(dim=256).embed("winter cycling safety") == embedder.embed(
        "winter cycling safety"
    )


def test_empty_text_embeds_to_zero_vector():
    assert HashingEmbedder(dim=16).embed("") == [0.0] * 16
    assert HashingEmbedder(dim=16).embed("the and of") == [0.0] * 16


def test_similar_text_scores_higher_than_unrelated():
    embedder = HashingEmbedder(dim=256)
    query = embedder.embed("how to repair a bicycle flat tire")
    related = embedder.embed("repairing a flat bicycle tire with a patch kit")
    unrelated = embedder.embed("monthly bus ticket fares and transfers")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)
    assert cosine_similarity(query, related) > 0.3


def test_synonyms_and_stemming_share_features():
    assert "bicycle" in canonical_tokens("my bike")
    assert canonical_tokens("repairing") == canonical_tokens("repair")
    embedder = HashingEmbedder(dim=256)
    bike = embedder.embed("bike parking rack")
    bicycle = embedder.embed("bicycle parking rack")
    assert cosine_similarity(bike, bicycle) > 0.8


def test_cosine_similarity_bounds_and_dimension_check():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_embed_batch_and_protocol():
    embedder = HashingEmbedder(dim=32)
    batch = embedder.embed_batch(["one", "two words"])
    assert len(batch) == 2 and all(len(v) == 32 for v in batch)
    assert isinstance(embedder, Embedder)
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)
