\set ON_ERROR_STOP on

CREATE INDEX IF NOT EXISTS hybrid_lab_chunks_lexical_idx
ON hybrid_lab.chunks USING GIN (search_vector);

CREATE OR REPLACE FUNCTION hybrid_lab.lexical_search(
    query_text text,
    result_limit integer DEFAULT 5
) RETURNS TABLE (
    chunk_id text,
    file_path text,
    lexical_score real,
    lexical_rank bigint
)
LANGUAGE sql
STABLE
AS $$
    WITH query_value AS (
        SELECT plainto_tsquery('simple', replace(query_text, '_', ' ')) AS tsq
    ),
    candidates AS (
        SELECT
            c.chunk_id,
            c.file_path,
            ts_rank_cd(c.search_vector, query_value.tsq) AS lexical_score
        FROM hybrid_lab.chunks AS c
        CROSS JOIN query_value
        WHERE c.search_vector @@ query_value.tsq
        ORDER BY lexical_score DESC, c.chunk_id
        LIMIT result_limit
    )
    SELECT
        candidates.chunk_id,
        candidates.file_path,
        candidates.lexical_score,
        row_number() OVER (
            ORDER BY candidates.lexical_score DESC, candidates.chunk_id
        ) AS lexical_rank
    FROM candidates
    ORDER BY candidates.lexical_score DESC, candidates.chunk_id;
$$;

CREATE OR REPLACE FUNCTION hybrid_lab.hybrid_search(
    query_text text,
    query_embedding vector,
    candidate_limit integer DEFAULT 50,
    result_limit integer DEFAULT 5,
    rank_constant integer DEFAULT 60
) RETURNS TABLE (
    chunk_id text,
    file_path text,
    vector_rank bigint,
    lexical_rank bigint,
    rrf_score double precision,
    hybrid_rank bigint
)
LANGUAGE sql
STABLE
AS $$
    WITH vector_candidates AS (
        SELECT c.chunk_id, c.embedding <=> query_embedding AS distance
        FROM hybrid_lab.chunks AS c
        ORDER BY c.embedding <=> query_embedding
        LIMIT candidate_limit
    ),
    vector_ranked AS (
        SELECT vector_candidates.chunk_id, row_number() OVER (ORDER BY vector_candidates.distance) AS vector_rank
        FROM vector_candidates
    ),
    query_value AS (
        SELECT plainto_tsquery('simple', replace(query_text, '_', ' ')) AS tsq
    ),
    lexical_candidates AS (
        SELECT c.chunk_id, ts_rank_cd(c.search_vector, query_value.tsq) AS lexical_score
        FROM hybrid_lab.chunks AS c CROSS JOIN query_value
        WHERE c.search_vector @@ query_value.tsq
        ORDER BY lexical_score DESC, c.chunk_id
        LIMIT candidate_limit
    ),
    lexical_ranked AS (
        SELECT lexical_candidates.chunk_id, row_number() OVER (ORDER BY lexical_candidates.lexical_score DESC, lexical_candidates.chunk_id) AS lexical_rank
        FROM lexical_candidates
    ),
    fused AS (
        SELECT COALESCE(vector_ranked.chunk_id, lexical_ranked.chunk_id) AS chunk_id, vector_ranked.vector_rank, lexical_ranked.lexical_rank
        FROM vector_ranked FULL OUTER JOIN lexical_ranked ON lexical_ranked.chunk_id = vector_ranked.chunk_id
    ),
    scored AS (
        SELECT fused.chunk_id, fused.vector_rank, fused.lexical_rank,
        COALESCE(1.0::double precision / (rank_constant + fused.vector_rank), 0.0) + COALESCE(1.0::double precision / (rank_constant + fused.lexical_rank), 0.0) AS rrf_score
        FROM fused
    ),
    ranked AS (
        SELECT scored.chunk_id, c.file_path, scored.vector_rank, scored.lexical_rank, scored.rrf_score,
        row_number() OVER (ORDER BY scored.rrf_score DESC, scored.chunk_id) AS hybrid_rank
        FROM scored JOIN hybrid_lab.chunks AS c USING (chunk_id)
    )
    SELECT ranked.chunk_id, ranked.file_path, ranked.vector_rank, ranked.lexical_rank, ranked.rrf_score, ranked.hybrid_rank
    FROM ranked ORDER BY ranked.hybrid_rank LIMIT result_limit;
$$;