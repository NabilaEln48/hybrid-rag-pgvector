import pytest

from app.evaluation import EVAL_QUERIES, compute_metrics, run_evaluation
from app.seed import SEED_DOCUMENTS


def test_compute_metrics_known_rankings():
    rankings = [["a", "b", "c"], ["x", "a", "b"]]
    relevant = [{"a", "c"}, {"a"}]
    recall, precision, mrr = compute_metrics(rankings, relevant, k=2)
    # Query 1: 1 of 2 relevant in top2, first relevant at rank 1.
    # Query 2: 1 of 1 relevant in top2, first relevant at rank 2.
    assert recall == pytest.approx((0.5 + 1.0) / 2)
    assert precision == pytest.approx((0.5 + 0.5) / 2)
    assert mrr == pytest.approx((1.0 + 0.5) / 2)


def test_compute_metrics_no_hits():
    recall, precision, mrr = compute_metrics([["x", "y"]], [{"a"}], k=2)
    assert (recall, precision, mrr) == (0.0, 0.0, 0.0)
    assert compute_metrics([], [], k=5) == (0.0, 0.0, 0.0)


def test_eval_labels_reference_real_seed_documents():
    titles = {doc["title"] for doc in SEED_DOCUMENTS}
    assert len(SEED_DOCUMENTS) >= 12
    for _, relevant in EVAL_QUERIES:
        assert relevant and set(relevant).issubset(titles)


def test_hybrid_matches_or_beats_single_modes_on_seed_set():
    # Verified against the real computed numbers on the seed corpus
    # (see `python -m app.evaluation`); not hardcoded expectations.
    for k in (3, 5):
        metrics = {m.mode: m for m in run_evaluation(k=k)}
        assert set(metrics) == {"bm25", "vector", "hybrid"}
        for mode in ("bm25", "vector"):
            assert metrics["hybrid"].recall_at_k >= metrics[mode].recall_at_k
            assert metrics["hybrid"].precision_at_k >= metrics[mode].precision_at_k
            assert metrics["hybrid"].mrr >= metrics[mode].mrr
        assert metrics["hybrid"].recall_at_k > 0.9
