# Hybrid RAG Search (BM25 + Vectors + RRF, pgvector-ready)

A hybrid retrieval service for RAG: documents are chunked, embedded, and
indexed for **both** keyword search (BM25, implemented from scratch) and
vector search (cosine similarity), then the two rankings are fused with
**Reciprocal Rank Fusion**. Every result carries its full score breakdown,
and an `/ask` endpoint assembles retrieved chunks into a cited,
prompt-ready context block.

It runs anywhere with zero external services (FastAPI + stdlib SQLite),
and ships a real **PostgreSQL + pgvector** deployment path
(`sql/schema.sql`, `docker-compose.yml`) with the same ranking math in SQL.

## Architecture

```
                ┌─────────────────────────── ingestion ───────────────────────────┐
  POST /documents ─► dedupe (content hash) ─► chunker (sentence-aware, overlap,
                                               char offsets) ─► embedder ─► store
                                                                            │  │
                ┌─────────────────────────── retrieval ────────────────────┐  │  │
  POST /search ──►  BM25 over chunks ──────────┐                           ▼  ▼
                └►  cosine over embeddings ────┴─► RRF fusion ─► ranked chunks
                                                     + score breakdown + snippets
  POST /ask ─────►  hybrid search ─► cited context block + extractive answer
  GET /evaluation ►  labelled seed set ─► Recall@k / Precision@k / MRR per mode

  store: SQLite locally (default)  ·  PostgreSQL + pgvector via sql/schema.sql
```

Layered layout: `app/config.py` (settings) → `app/db.py` (store) →
`app/chunking.py`, `app/embeddings.py`, `app/bm25.py` (retrieval primitives)
→ `app/services.py` (ingestion), `app/search.py` (fusion) →
`app/routes_*.py` (HTTP) → `app/main.py` (app factory).

## How hybrid ranking works

**BM25** (keyword side, `app/bm25.py`) scores a chunk for query term `t`:

```
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score  = Σ_t idf(t) · tf·(k1+1) / (tf + k1·(1 - b + b·|d|/avgdl))     k1=1.5, b=0.75
```

**Vector side** embeds query and chunks into 256-dim unit vectors and ranks
by cosine similarity.

**Reciprocal Rank Fusion** combines the two ranked lists. RRF needs no
score normalization — important because BM25 scores are unbounded while
cosine lives in [-1, 1]:

```
fused(chunk) = bm25_weight / (rrf_k + bm25_rank) + vector_weight / (rrf_k + vector_rank)
```

Ranks are 1-based, `rrf_k = 60` by default (as in Cormack et al., 2009),
and a chunk missing from one list gets no contribution from that side.
Weights and `rrf_k` are configurable per request and via environment.

## Honest stack notes

- **Embedder:** the default `HashingEmbedder` is a deterministic, offline
  baseline — signed feature hashing of canonicalized tokens (light
  stemming + a small synonym table, so *bike*/*bicycle* match), token
  bigrams, and character trigrams, L2-normalized. It genuinely captures
  vocabulary/morphology overlap, but it is **not** a trained semantic model
  and no hosted embedding API is called. The `Embedder` protocol in
  `app/embeddings.py` is the seam: implement it with a real model
  (sentence-transformers, a hosted API, …) and nothing else changes.
- **`/ask` is retrieval-only.** No LLM is called. It returns cited context
  ready to hand to any LLM, plus an extractive answer copied verbatim from
  the top chunk, labelled `answer_type: "extractive"`.
- **Local store vs pgvector:** local mode stores embeddings as JSON in
  SQLite and ranks in Python, mirroring the same math. The pgvector path
  stores them in a `vector(256)` column with an HNSW cosine index, a
  `tsvector` + GIN index for keyword search, and a `hybrid_search()` SQL
  function doing RRF in the database. One difference: Postgres keyword
  ranking uses `ts_rank_cd` (TF-IDF-style), while local mode implements
  textbook BM25.
- **Seed corpus** (`app/seed.py`) is 16 short sample guides about city
  cycling and transit, labelled `source="seed"`, used for demos and
  evaluation. It is sample data, not a production corpus.

## Evaluation

`python -m app.evaluation` (or `GET /evaluation`) runs all three modes
against 14 hand-labelled queries over the seed corpus and computes
document-level Recall@k, Precision@k, and MRR. Actual output on the seed
set (small and topically tidy — treat as a sanity check, not a benchmark):

```
$ python -m app.evaluation --k 3
mode        Recall@k  Precision@k     MRR
bm25           0.964        0.357   1.000
vector         1.000        0.381   1.000
hybrid         1.000        0.381   1.000

$ python -m app.evaluation --k 5
mode        Recall@k  Precision@k     MRR
bm25           1.000        0.229   1.000
vector         1.000        0.229   1.000
hybrid         1.000        0.229   1.000
```

Hybrid matches or beats each single mode on this labelled set; the test
suite asserts exactly that against the computed numbers.

## Run it

Local (Python 3.12):

```bash
pip install -r requirements-dev.txt
SEED_ON_STARTUP=true uvicorn app.main:app --reload
# open http://127.0.0.1:8000/docs
```

Docker (app + pgvector Postgres; schema auto-applied on first boot):

```bash
docker compose up --build
```

Tests and evaluation:

```bash
pytest -q
python -m app.evaluation --k 5
```

Configuration via environment: `DATABASE_PATH`, `DATABASE_URL`,
`CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_DIM`, `RRF_K`, `BM25_WEIGHT`,
`VECTOR_WEIGHT`, `BM25_K1`, `BM25_B`, `SEED_ON_STARTUP`.

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status, document/chunk counts |
| POST | `/documents` | Ingest (201; 200 + `duplicate: true` if content already exists) |
| GET | `/documents?limit&offset&tag&source` | List with pagination/filters |
| GET | `/documents/{id}` | Fetch one document |
| PUT | `/documents/{id}` | Replace + re-chunk/re-embed (409 on content clash) |
| DELETE | `/documents/{id}` | Delete document and its chunks |
| GET | `/documents/{id}/chunks` | Chunks with positions and char offsets |
| POST | `/search` | Hybrid/BM25/vector search with score breakdown |
| POST | `/ask` | Cited context block + extractive answer (retrieval only) |
| POST | `/seed` | Load the sample corpus (idempotent) |
| GET | `/evaluation?k=5` | Recall@k / Precision@k / MRR per mode |

```bash
# Ingest a document
curl -X POST localhost:8000/documents -H 'Content-Type: application/json' -d '{
  "title": "Fixing a Flat Tire",
  "body": "A flat tire usually means a puncture in the inner tube. Patch the tube and inflate it with a pump.",
  "source": "guide",
  "tags": ["bicycle", "repair"]
}'

# Hybrid search with filters (mode: hybrid | bm25 | vector)
curl -X POST localhost:8000/search -H 'Content-Type: application/json' -d '{
  "query": "patch a punctured inner tube",
  "top_k": 3,
  "tags": ["bicycle"]
}'

# Ask: cited context for an LLM prompt
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{
  "query": "how do I fix a flat tire?",
  "top_k": 3
}'

# Load sample corpus, then evaluate retrieval quality
curl -X POST localhost:8000/seed
curl 'localhost:8000/evaluation?k=5'
```

A search result looks like:

```json
{
  "chunk_id": 2,
  "document_id": 2,
  "document_title": "Fixing a Flat Tire",
  "source": "seed",
  "tags": ["bicycle", "repair"],
  "position": 0,
  "snippet": "A flat tire usually means a puncture in the **inner** **tube**. Remove the wheel…",
  "fused_score": 0.0328,
  "bm25_score": 9.38,
  "bm25_rank": 1,
  "vector_score": 0.30,
  "vector_rank": 1
}
```

## pgvector path

`docker compose up` starts `pgvector/pgvector:pg16` and applies
`sql/schema.sql`: `documents`/`chunks` tables, `vector(256)` embeddings,
HNSW cosine index, generated `tsvector` + GIN index, and a
`hybrid_search(query_text, query_embedding, …)` function that fuses
`ts_rank_cd` keyword ranking with cosine-distance ranking via RRF, with
optional tag/source filters. To use it, write embeddings into
`chunks.embedding` (same embedder as ingestion) and call the function
instead of the in-Python rankers. If you swap in a real embedding model,
change `vector(256)` to that model's dimension and re-embed.

## Project layout

```
app/
  main.py            FastAPI app factory, /health
  config.py          environment-driven settings
  db.py              SQLite document/chunk store
  schemas.py         pydantic request/response models
  chunking.py        sentence-aware chunker (overlap, char offsets)
  embeddings.py      Embedder protocol + deterministic hashing baseline
  bm25.py            BM25 from scratch
  search.py          RRF fusion, hybrid search, snippets
  services.py        ingestion: dedupe, chunk, embed, store
  seed.py            labelled sample corpus
  evaluation.py      Recall@k / Precision@k / MRR (+ CLI)
  routes_documents.py, routes_search.py
sql/schema.sql       pgvector schema + hybrid_search() SQL function
tests/               pytest suite (chunker, embedder, BM25, fusion, API, eval)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Limitations

- Local ranking loads all chunks into memory per query — fine for demos
  and small corpora; use the pgvector path (HNSW + GIN) at scale.
- The hashing embedder is a lexical baseline, not a semantic model.
- No auth, rate limiting, or multi-tenancy — add before exposing publicly.

---

Made by ELN
