-- Hybrid RAG schema for PostgreSQL + pgvector.
--
-- This is the production deployment path. The Python service defaults to a
-- local SQLite store (app/db.py) that mirrors these tables so it runs
-- anywhere; point it at Postgres by storing the same embeddings in the
-- vector(256) column below and running hybrid_search() instead of the
-- in-Python rankers. The ranking math is the same: keyword ranking +
-- cosine distance, fused with Reciprocal Rank Fusion.
--
-- Note on the keyword side: Postgres full-text search ranks with
-- ts_rank_cd, which is a TF-IDF-style cover-density rank, not textbook
-- BM25. The local path implements true BM25 (app/bm25.py). Both produce a
-- keyword ranked list that RRF fuses with the vector ranked list the
-- same way.
--
-- Embedding dimension 256 matches EMBEDDING_DIM / HashingEmbedder default.
-- If you swap in a real embedding model, change vector(256) to that
-- model's dimension and re-embed.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           BIGSERIAL PRIMARY KEY,
    title        TEXT NOT NULL,
    body         TEXT NOT NULL,
    source       TEXT NOT NULL DEFAULT '',
    tags         TEXT[] NOT NULL DEFAULT '{}',
    metadata     JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash TEXT NOT NULL UNIQUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position     INT NOT NULL,
    text         TEXT NOT NULL,
    char_start   INT NOT NULL,
    char_end     INT NOT NULL,
    embedding    vector(256) NOT NULL,
    -- Full-text index column, maintained by Postgres from the chunk text.
    tsv          TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    UNIQUE (document_id, position)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document
    ON chunks (document_id);

-- Approximate nearest-neighbour index for cosine distance (<=>).
-- HNSW: better recall/latency than IVFFlat at this scale, no training step.
-- (IVFFlat alternative: USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100))
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Keyword search index.
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_documents_tags_gin
    ON documents USING gin (tags);

-- Hybrid search: keyword ranking + vector ranking fused with RRF.
--
--   fused = bm25_weight / (rrf_k + keyword_rank)
--         + vector_weight / (rrf_k + vector_rank)
--
-- Each side contributes its top `candidate_pool` chunks; a chunk missing
-- from one side simply gets no contribution from that side.
CREATE OR REPLACE FUNCTION hybrid_search(
    query_text      TEXT,
    query_embedding vector(256),
    match_count     INT DEFAULT 5,
    rrf_k           INT DEFAULT 60,
    bm25_weight     DOUBLE PRECISION DEFAULT 1.0,
    vector_weight   DOUBLE PRECISION DEFAULT 1.0,
    candidate_pool  INT DEFAULT 50,
    filter_tags     TEXT[] DEFAULT NULL,
    filter_source   TEXT DEFAULT NULL
)
RETURNS TABLE (
    chunk_id       BIGINT,
    document_id    BIGINT,
    document_title TEXT,
    chunk_text     TEXT,
    fused_score    DOUBLE PRECISION,
    keyword_score  DOUBLE PRECISION,
    keyword_rank   BIGINT,
    vector_score   DOUBLE PRECISION,
    vector_rank    BIGINT
)
LANGUAGE sql STABLE
AS $$
    WITH keyword_ranked AS (
        SELECT
            c.id AS chunk_id,
            ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text))
                AS score,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text)) DESC,
                         c.id
            ) AS rank
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.tsv @@ websearch_to_tsquery('english', query_text)
          AND (filter_tags IS NULL OR d.tags @> filter_tags)
          AND (filter_source IS NULL OR d.source = filter_source)
        ORDER BY score DESC, c.id
        LIMIT candidate_pool
    ),
    vector_ranked AS (
        SELECT
            c.id AS chunk_id,
            1 - (c.embedding <=> query_embedding) AS score,  -- cosine similarity
            ROW_NUMBER() OVER (
                ORDER BY c.embedding <=> query_embedding, c.id
            ) AS rank
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE (filter_tags IS NULL OR d.tags @> filter_tags)
          AND (filter_source IS NULL OR d.source = filter_source)
        ORDER BY c.embedding <=> query_embedding, c.id
        LIMIT candidate_pool
    ),
    fused AS (
        SELECT
            COALESCE(k.chunk_id, v.chunk_id) AS chunk_id,
            COALESCE(bm25_weight / (rrf_k + k.rank), 0)
                + COALESCE(vector_weight / (rrf_k + v.rank), 0) AS fused_score,
            k.score AS keyword_score,
            k.rank  AS keyword_rank,
            v.score AS vector_score,
            v.rank  AS vector_rank
        FROM keyword_ranked k
        FULL OUTER JOIN vector_ranked v ON v.chunk_id = k.chunk_id
    )
    SELECT
        f.chunk_id,
        c.document_id,
        d.title AS document_title,
        c.text  AS chunk_text,
        f.fused_score,
        f.keyword_score,
        f.keyword_rank,
        f.vector_score,
        f.vector_rank
    FROM fused f
    JOIN chunks c    ON c.id = f.chunk_id
    JOIN documents d ON d.id = c.document_id
    ORDER BY f.fused_score DESC, f.chunk_id
    LIMIT match_count;
$$;

-- Example (embedding literal abbreviated; generate the real one with the
-- same embedder used at ingestion time):
--
--   SELECT * FROM hybrid_search(
--       'patch a punctured inner tube',
--       '[0.012, -0.034, ...]'::vector,
--       match_count := 5,
--       filter_tags := ARRAY['bicycle']
--   );
