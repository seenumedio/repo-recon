
import argparse
import csv
import importlib
import os
from pathlib import Path
from time import perf_counter

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

# Keep every benchmark input and output in the existing CSV file.
RESULTS_PATH = Path("benchmark/results.csv")
VECTOR_SQL = "SELECT * FROM hybrid_lab.vector_search(%s, 5)"
LEXICAL_SQL = "SELECT * FROM hybrid_lab.lexical_search(%s, 5)"
HYBRID_SQL = """
SELECT *
FROM hybrid_lab.hybrid_search(%s, %s, 50, 5, 60)
"""

def load_embedder():
    module_name, function_name = os.environ["HYBRID_EMBEDDER"].split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, function_name)

def timed_search(connection, sql, params):
    started = perf_counter()
    rows = connection.execute(sql, params).fetchall()
    latency_ms = (perf_counter() - started) * 1000
    return rows, latency_ms

def extract_file_path(chunk_id: str) -> str:
    # Splits "repo_id:file_path:line_range" to isolate "file_path"
    parts = chunk_id.split(":")
    return parts[1] if len(parts) >= 2 else chunk_id

def expected_path_rank(rows, expected_chunk_id, rank_field):
    # Evaluates whether the correct file was found, ignoring strict line ranges
    expected_path = extract_file_path(expected_chunk_id)
    for result in rows:
        if extract_file_path(result["chunk_id"]) == expected_path:
            return str(result[rank_field])
    return "not-in-top-5"

def ordered_ids(rows):
    return "|".join(result["chunk_id"] for result in rows)

def load_benchmark():
    with RESULTS_PATH.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        return list(reader), reader.fieldnames
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hnsw", action="store_true")
    args = parser.parse_args()

    rows, fieldnames = load_benchmark()
    embed_query = load_embedder()
    database_url = os.environ["HYBRID_DATABASE_URL"]

    path_hits = 0
    total_queries = len(rows)

    with psycopg.connect(database_url, row_factory=dict_row) as connection:
        register_vector(connection)
        
        if args.hnsw:
            connection.execute("SET enable_seqscan = off")

        for row in rows:
            embedding = Vector(embed_query(row["query_text"]))
            hybrid, hybrid_ms = timed_search(
                connection, HYBRID_SQL, (row["query_text"], embedding)
            )

            # Calculate path-based ranks
            p_rank = expected_path_rank(hybrid, row["expected_chunk_id"], "hybrid_rank")
            if p_rank != "not-in-top-5":
                path_hits += 1

            if args.hnsw:
                row["hnsw_rank"] = p_rank
                row["hnsw_top_5"] = ordered_ids(hybrid)
                row["hnsw_latency_ms"] = f"{hybrid_ms:.3f}"
                continue

            vector, vector_ms = timed_search(connection, VECTOR_SQL, (embedding,))
            lexical, _ = timed_search(connection, LEXICAL_SQL, (row["query_text"],))
            
            # Write file-path matching ranks to all columns in the CSV
            row["baseline_vector_rank"] = expected_path_rank(vector, row["expected_chunk_id"], "vector_rank")
            row["baseline_top_5"] = ordered_ids(vector)
            row["baseline_latency_ms"] = f"{vector_ms:.3f}"
            row["lexical_rank"] = expected_path_rank(lexical, row["expected_chunk_id"], "lexical_rank")
            row["lexical_top_5"] = ordered_ids(lexical)
            row["hybrid_rank"] = p_rank
            row["hybrid_top_5"] = ordered_ids(hybrid)

    # Replace the CSV atomically
    temporary_path = RESULTS_PATH.with_suffix(".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(RESULTS_PATH)
    print(f"Wrote {len(rows)} benchmark rows to {RESULTS_PATH}.")

if __name__ == "__main__":
    main()
