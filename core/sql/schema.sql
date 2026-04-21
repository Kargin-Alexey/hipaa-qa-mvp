-- HIPAA QA database schema.
--
-- Idempotent: safe to run multiple times via POST /api/v1/admin/init-db.
-- The `__EMBEDDING_DIM__` placeholder is substituted with the configured
-- EMBEDDING_DIM value before this file is executed.

CREATE EXTENSION IF NOT EXISTS vector;


CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    ord           INT  NOT NULL UNIQUE,
    section_code  TEXT NOT NULL,
    section_title TEXT,
    path          TEXT NOT NULL,
    page          INT,
    text          TEXT NOT NULL,
    embedding     halfvec(__EMBEDDING_DIM__),
    tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

-- No ANN index: `qwen3-embedding-8b` returns 4096 dims, which exceeds
-- pgvector's HNSW/IVFFlat limit (4000 for halfvec). At MVP scale (hundreds
-- of chunks) a sequential cosine scan is fine; swap to a truncated MRL
-- embedding if a vector index becomes necessary.

CREATE INDEX IF NOT EXISTS chunks_tsv_gin
    ON chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS chunks_path
    ON chunks (path);

CREATE INDEX IF NOT EXISTS chunks_section_code
    ON chunks (section_code);
