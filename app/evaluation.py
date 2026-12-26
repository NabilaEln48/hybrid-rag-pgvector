"""Retrieval evaluation on the labelled seed corpus.

Runs BM25-only, vector-only, and hybrid search over a fresh in-memory
store seeded with ``app.seed.SEED_DOCUMENTS``, against hand-labelled
queries (relevant document titles). Metrics are document-level: chunk
results are deduplicated to documents, keeping each document's best rank.

    Recall@k    = |relevant in top k| / |relevant|
    Precision@k = |relevant in top k| / k
    MRR         = mean over queries of 1 / rank of first relevant document

Run as a CLI: ``python -m app.evaluation [--k 5]``
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from app.config import Settings
from app.db import DocumentStore
from app.embeddings import HashingEmbedder
from app.search import HybridSearcher
from app.seed import SEED_DOCUMENTS, load_seed
from app.services import IngestionService

# Hand-labelled queries: (query, relevant document titles).
EVAL_QUERIES: list[tuple[str, list[str]]] = [
    ("how to patch a punctured inner tube",
     ["Fixing a Flat Tire"]),
    ("bike lock theft prevention at a rack",
     ["Secure Bicycle Parking", "Bicycle Locks Compared"]),
    ("monthly pass fare and transfer ticket",
     ["Bus Fares and Passes"]),
    ("wheelchair ramp priority seating elevator",
     ["Accessibility on Public Transit"]),
    ("electric bike battery range and charging",
     ["Electric Bikes Explained"]),
    ("snow ice studded tires winter riding",
     ["Winter Cycling Safety"]),
    ("helmet fit straps safety standard",
     ["Choosing a Helmet"]),
    ("folding bicycle for commuting by train",
     ["Folding Bikes for Commuters"]),
    ("reflective clothing lights darkness visibility",
     ["Night Riding Visibility"]),
    ("chain brakes regular maintenance checks",
     ["Bicycle Maintenance Basics", "Community Bike Workshops"]),
    ("cycle path trail map route planning",
     ["Cycling Routes and Maps"]),
    ("signalling at intersections riding in traffic",
     ["Riding in Traffic"]),
    ("plan a transit trip schedule transfers arrival",
     ["Transit Trip Planning"]),
    ("train platform departures tickets bicycles rush hour",
     ["Train Station Guide"]),
]


@dataclass
class ModeMetrics:
    mode: str
    recall_at_k: float
    precision_at_k: float
    mrr: float


def _document_ranking(searcher: HybridSearcher, query: str, mode: str, depth: int) -> list[str]:
    """Ranked unique document titles for a query in one mode."""
    results = searcher.search(query, top_k=depth, mode=mode)
    titles: list[str] = []
    for result in results:
        title = result.chunk.document_title
        if title not in titles:
            titles.append(title)
    return titles


def compute_metrics(
    rankings: list[list[str]], relevant_sets: list[set[str]], k: int
) -> tuple[float, float, float]:
    """(Recall@k, Precision@k, MRR) averaged over queries."""
    if not rankings:
        return 0.0, 0.0, 0.0
    recalls, precisions, reciprocal_ranks = [], [], []
    for ranked, relevant in zip(rankings, relevant_sets):
        top_k = ranked[:k]
        hits = sum(1 for title in top_k if title in relevant)
        recalls.append(hits / len(relevant) if relevant else 0.0)
        precisions.append(hits / k)
        rr = 0.0
        for rank, title in enumerate(ranked, start=1):
            if title in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)
    n = len(rankings)
    return sum(recalls) / n, sum(precisions) / n, sum(reciprocal_ranks) / n


def run_evaluation(k: int = 5, settings: Settings | None = None) -> list[ModeMetrics]:
    """Evaluate all three modes on an isolated seeded store."""
    settings = settings or Settings()
    store = DocumentStore(":memory:")
    embedder = HashingEmbedder(settings.embedding_dim)
    load_seed(IngestionService(store, embedder, settings))
    searcher = HybridSearcher(store, embedder, settings)

    relevant_sets = [set(titles) for _, titles in EVAL_QUERIES]
    metrics: list[ModeMetrics] = []
    for mode in ("bm25", "vector", "hybrid"):
        rankings = [
            _document_ranking(searcher, query, mode, depth=max(k * 3, 15))
            for query, _ in EVAL_QUERIES
        ]
        recall, precision, mrr = compute_metrics(rankings, relevant_sets, k)
        metrics.append(ModeMetrics(mode, recall, precision, mrr))
    store.close()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    print(f"Seed corpus: {len(SEED_DOCUMENTS)} documents, "
          f"{len(EVAL_QUERIES)} labelled queries, k={args.k}")
    print(f"{'mode':<10} {'Recall@k':>9} {'Precision@k':>12} {'MRR':>7}")
    for m in run_evaluation(k=args.k):
        print(f"{m.mode:<10} {m.recall_at_k:>9.3f} {m.precision_at_k:>12.3f} {m.mrr:>7.3f}")


if __name__ == "__main__":
    main()
