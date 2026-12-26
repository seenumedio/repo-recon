\set ON_ERROR_STOP on
\prompt 'Source table (schema.table): ' source_table
\prompt 'Chunk ID column: ' id_column
\prompt 'File path column: ' path_column
\prompt 'Chunk content column: ' content_column
\prompt 'Embedding column: ' embedding_column

SELECT hybrid_lab.build_chunks(
    :'source_table'::regclass,
    :'id_column'::name,
    :'path_column'::name,
    :'content_column'::name,
    :'embedding_column'::name
);

SELECT
    COUNT(*) AS chunk_count,
    MIN(vector_dims(embedding)) AS embedding_dimensions,
    MAX(vector_dims(embedding)) AS maximum_embedding_dimensions
FROM hybrid_lab.chunks;