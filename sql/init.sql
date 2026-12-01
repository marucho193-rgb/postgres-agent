CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    document_name TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    section_title TEXT,
    chunk_index INTEGER NOT NULL,
    has_code BOOLEAN NOT NULL DEFAULT FALSE,
    content TEXT NOT NULL,
    -- Dimensión 768: coincide con output_dimensionality=768 de gemini-embedding-001
    embedding vector(768) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    -- Evita duplicados y permite reanudar una ingesta interrumpida
    UNIQUE (document_name, page_number, chunk_index)
);

-- Índice HNSW con distancia coseno (vector_cosine_ops)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_page
    ON document_chunks (document_name, page_number);
