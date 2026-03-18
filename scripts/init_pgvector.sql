-- scripts/init_pgvector.sql
-- Initialise pgvector extension and schema for Enterprise RAG

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Document registry
CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    content_hash VARCHAR(64) UNIQUE NOT NULL,
    title        TEXT,
    domain       VARCHAR(50) NOT NULL,
    doc_type     VARCHAR(20),
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    metadata     JSONB
);

-- Chunk storage with vector embeddings
CREATE TABLE IF NOT EXISTS chunks (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    chunk_id        VARCHAR(64) UNIQUE NOT NULL,
    document_id     UUID REFERENCES documents(id) ON DELETE CASCADE,
    domain          VARCHAR(50) NOT NULL,
    text            TEXT NOT NULL,
    title           TEXT,
    section         TEXT,
    chunk_strategy  VARCHAR(50),
    level           VARCHAR(20),         -- parent | child | chunk
    parent_chunk_id VARCHAR(64),
    access_level    VARCHAR(20) DEFAULT 'general',
    embedding       vector(3072),        -- text-embedding-3-large dimensions
    token_count     INT,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_chunks_domain ON chunks(domain);
CREATE INDEX IF NOT EXISTS idx_chunks_access_level ON chunks(access_level);
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);

-- IVFFlat vector index (good for <1M vectors; use HNSW for larger datasets)
-- Lists = sqrt(num_vectors); probe at query time = lists/10
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);

-- Query audit log (append-only for compliance)
CREATE TABLE IF NOT EXISTS query_audit_log (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    request_id      VARCHAR(64),
    user_role       VARCHAR(50),
    domain          VARCHAR(50),
    query_text      TEXT,
    retrieved_chunks INT,
    confidence      FLOAT,
    latency_ms      FLOAT,
    tokens_used     INT,
    error           TEXT,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Prevent deletion of audit records (compliance)
-- In production, enable row-level security and remove DELETE privilege
REVOKE DELETE ON query_audit_log FROM PUBLIC;
