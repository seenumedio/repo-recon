\set ON_ERROR_STOP on
\prompt 'Benchmark query text: ' query_text
\prompt 'Query embedding vector: ' query_embedding

SELECT 'default' AS run, results.*
FROM hybrid_lab.hybrid_search(
    :'query_text',
    :'query_embedding'::vector,
    50,
    5,
    60
) AS results;

BEGIN;
SET LOCAL hnsw.ef_search = 100;

SELECT 'ef_search_100' AS run, results.*
FROM hybrid_lab.hybrid_search(
    :'query_text',
    :'query_embedding'::vector,
    50,
    5,
    60
) AS results;

COMMIT;