\set ON_ERROR_STOP on

CREATE SCHEMA IF NOT EXISTS hybrid_lab;

CREATE OR REPLACE FUNCTION hybrid_lab.build_chunks(
    source_table regclass,
    id_column name,
    path_column name,
    content_column name,
    embedding_column name
) RETURNS void
LANGUAGE plpgsql
AS $$
DECLARE
    embedding_dimensions integer;
    embedding_type text;
BEGIN
    EXECUTE format(
        'SELECT vector_dims(%1$I) FROM %2$s WHERE %1$I IS NOT NULL LIMIT 1',
        embedding_column,
        source_table
    ) INTO embedding_dimensions;

    IF embedding_dimensions IS NULL THEN
        RAISE EXCEPTION 'No non-null embedding found in %', source_table;
    END IF;

    embedding_type := format('vector(%s)', embedding_dimensions);

    EXECUTE 'DROP MATERIALIZED VIEW IF EXISTS hybrid_lab.chunks CASCADE';

    EXECUTE format(
        $create_view$
        CREATE MATERIALIZED VIEW hybrid_lab.chunks AS
        SELECT
            %1$I::text AS chunk_id,
            COALESCE(%2$I::text, '') AS file_path,
            COALESCE(%3$I::text, '') AS content,
            %4$I::%5$s AS embedding,
            setweight(
                to_tsvector('simple', replace(COALESCE(%2$I::text, ''), '_', ' ')),
                'A'
            ) ||
            setweight(
                to_tsvector('simple', replace(COALESCE(%3$I::text, ''), '_', ' ')),
                'B'
            ) AS search_vector,
        start_line,
        end_line
        FROM %6$s
        WHERE %4$I IS NOT NULL
        $create_view$,
        id_column,
        path_column,
        content_column,
        embedding_column,
        embedding_type,
        source_table
    );

    EXECUTE 'CREATE UNIQUE INDEX hybrid_lab_chunks_id_idx ON hybrid_lab.chunks (chunk_id)';
END;
$$;

