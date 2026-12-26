import os
import sys
import psycopg
from pgvector.psycopg import register_vector
from scanner import embed_query

def run_recall_test(query_text: str):
    # 1. Automatically generate the query embedding
    vector = embed_query(query_text)
    
    db_url = os.environ["HYBRID_DATABASE_URL"]
    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        
        # 2. Run with default database settings
        print(f"\n--- [Default Settings] Results for: {query_text} ---")
        default_rows = conn.execute("""
            SELECT chunk_id, hybrid_rank, rrf_score
            FROM hybrid_lab.hybrid_search(%s, %s::vector, 50, 5, 60)
        """, (query_text, vector)).fetchall()
        for r in default_rows:
            print(f"ID: {r[0]} | Rank: {r[1]} | Score: {float(r[2]):.4f}")
            
        # 3. Open a transaction and force wider graph search breadth
        print("\n--- [HNSW ef_search = 100] Results ---")
        with conn.transaction():
            conn.execute("SET LOCAL hnsw.ef_search = 100")
            ef_rows = conn.execute("""
                SELECT chunk_id, hybrid_rank, rrf_score
                FROM hybrid_lab.hybrid_search(%s, %s::vector, 50, 5, 60)
            """, (query_text, vector)).fetchall()
            for r in ef_rows:
                print(f"ID: {r[0]} | Rank: {r[1]} | Score: {float(r[2]):.4f}")

if __name__ == "__main__":
    # Fallback to default query if none is provided
    query = sys.argv[1] if len(sys.argv) > 1 else "IGNORED_DIRS"
    run_recall_test(query)
    