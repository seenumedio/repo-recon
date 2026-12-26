\set ON_ERROR_STOP on

CREATE INDEX IF NOT EXISTS hybrid_lab_chunks_embedding_hnsw_idx
ON hybrid_lab.chunks USING hnsw (embedding vector_cosine_ops);
