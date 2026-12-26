import pytest

from app.bm25 import BM25Index

CORPUS = [
    (1, "bicycle repair guide for flat tires and broken chains"),
    (2, "bus fares tickets and monthly transit passes"),
    (3, "bicycle parking racks and secure storage downtown"),
    (4, "winter cycling with studded tires on snow and ice"),
]


def test_exact_term_match_ranks_first():
    index = BM25Index(CORPUS)
    ranked = index.rank("flat tires repair")
    assert ranked[0][0] == 1
    assert all(score > 0 for _, score in ranked)


def test_rare_term_beats_common_term():
    index = BM25Index(CORPUS)
    # "bicycle" appears in 2 docs, "studded" in 1: rare terms get higher idf.
    assert index.idf("studded") > index.idf("bicycle") > 0
    assert index.idf("nonexistent") == 0.0


def test_no_match_and_empty_index_return_nothing():
    assert BM25Index(CORPUS).rank("quantum entanglement") == []
    assert BM25Index([]).rank("bicycle") == []
    assert BM25Index(CORPUS).rank("the and of") == []  # stopwords only


def test_term_frequency_saturates():
    index = BM25Index([(1, "tire tire tire tire tire"), (2, "tire wheel brake chain frame")])
    scores = index.score("tire")
    # Five occurrences score more than one, but far less than 5x (k1 saturation).
    assert scores[1] > scores[2]
    assert scores[1] < 3 * scores[2]


def test_length_normalization_prefers_shorter_match():
    index = BM25Index(
        [
            (1, "helmet"),
            (2, "helmet " + " ".join(["filler"] * 40)),
        ]
    )
    scores = index.score("helmet")
    assert scores[1] > scores[2]


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        BM25Index(CORPUS, k1=0)
    with pytest.raises(ValueError):
        BM25Index(CORPUS, b=1.5)
