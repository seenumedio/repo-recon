\set ON_ERROR_STOP on
CREATE OR REPLACE FUNCTION hybrid_lab.vector_search(
    query_embedding vector,
    result_limit integer DEFAULT 5
) RETURNS TABLE (
    chunk_id text,
    file_path text,
    distance double precision,
    vector_rank bigint
)
LANGUAGE sql
STABLE
AS $$
    WITH candidates AS (
        SELECT
            c.chunk_id,
            c.file_path,
            c.embedding <=> query_embedding AS distance
        FROM hybrid_lab.chunks AS c
        ORDER BY c.embedding <=> query_embedding
        LIMIT result_limit
    )
    SELECT
        candidates.chunk_id,
        candidates.file_path,
        candidates.distance,
        row_number() OVER (ORDER BY candidates.distance) AS vector_rank
    FROM candidates
    ORDER BY candidates.distance;
$$;
