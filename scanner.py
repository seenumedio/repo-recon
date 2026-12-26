import os #operating sys
from pathlib import Path

import ollama
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

# Use one embedding model for indexing and retrieval.
EMBEDDING_MODEL = "embeddinggemma"

# Skip generated folders and keep readable project files.
IGNORED_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".cache"}
SOURCE_EXTENSIONS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".md", ".json", ".yaml", ".yml", ".toml", ".sql"}


def iter_source_files(root: Path):
    # Yield files that pass both repository safety checks.
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in SOURCE_EXTENSIONS:
            yield path #generator=>streams paths! instead of returning as a whole;

def chunk_file(path: Path, root: Path) -> list[dict]:
    # Build 40-line chunks with a 10-line overlap.
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chunks = []
    for start in range(0, len(lines), 30):
        end = min(start + 40, len(lines))
        content = "\n".join(lines[start:end]).strip()
        if not content:
            continue
        chunks.append({
            "path": str(path.relative_to(root)),
            "start_line": start + 1,
            "end_line": end,
            "content": content,
        })
    return chunks

def ensure_schema(conn) -> None:
    # Create the extension and table shared by indexing and retrieval.
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS repo_chunks (
            chunk_id text PRIMARY KEY,
            repo_id text NOT NULL,
            path text NOT NULL,
            start_line integer NOT NULL,
            end_line integer NOT NULL,
            content text NOT NULL,
            embedding vector(768) NOT NULL
        )
    """)


def embed_query(question: str) -> list[float]:
    response = ollama.embed(model=EMBEDDING_MODEL, input=question)
    return response.embeddings[0]


def index_repository() -> int:
    # Read and embed every chunk from the configured repository.
    load_dotenv()
    root = Path(os.getenv("REPO_ROOT", ".")).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("REPO_ROOT must point to a directory")
    repo_id = root.name
    chunks = [chunk for path in iter_source_files(root) for chunk in chunk_file(path, root)]
    if not chunks:
        return 0
        
    # Generate embeddings in safe, small batches to prevent Ollama crashes
    embeddings = []
    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        batch_texts = [c["content"] for c in batch]
        batch_embeddings = ollama.embed(
            model=EMBEDDING_MODEL,
            input=batch_texts,
        ).embeddings
        embeddings.extend(batch_embeddings)

    rows = [
        (f"{repo_id}:{c['path']}:{c['start_line']}-{c['end_line']}", repo_id, c["path"], c["start_line"], c["end_line"], c["content"], embedding)
        for c, embedding in zip(chunks, embeddings)
    ]

    # Replace this repository atomically so stale chunks disappear.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        ensure_schema(conn)
        register_vector(conn)
        conn.execute("DELETE FROM repo_chunks WHERE repo_id = %s", (repo_id,))
        
        # Use a cursor for batch operations
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO repo_chunks VALUES (%s, %s, %s, %s, %s, %s, %s)", rows)
    return len(chunks)

def retrieve_chunks(question: str, limit: int = 5) -> list[dict]:
    load_dotenv()
    root = Path(os.getenv("REPO_ROOT", ".")).expanduser().resolve()
    repo_id = root.name
    query_embedding = embed_query(question)
    
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        rows = conn.execute("""
            SELECT 
                c.file_path, 
                c.start_line, 
                c.end_line, 
                c.content,
                h.vector_rank,
                h.lexical_rank,
                h.rrf_score,
                h.hybrid_rank,
                h.chunk_id
            FROM hybrid_lab.hybrid_search(%s, %s::vector, 50, %s, 60) AS h
            JOIN hybrid_lab.chunks AS c ON h.chunk_id = c.chunk_id
            ORDER BY h.hybrid_rank, h.chunk_id
        """, (question, query_embedding, limit)).fetchall()
    return [
        {
            "path": row[0],          # c.file_path
            "start_line": row[1],    # c.start_line
            "end_line": row[2],      # c.end_line
            "content": row[3],       # c.content
            "vector_rank": row[4],   # h.vector_rank
            "lexical_rank": row[5],  # h.lexical_rank
            "rrf_score": float(row[6]) if row[6] is not None else None,
            "hybrid_rank": row[7],   # h.hybrid_rank
            "chunk_id": row[8]       # h.chunk_id
        }
        for row in rows
    ]

