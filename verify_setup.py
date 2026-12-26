import os

import ollama
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

# Load the native database connection from .env.
load_dotenv()
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    conn.execute("CREATE TABLE IF NOT EXISTS setup_check (id text PRIMARY KEY, embedding vector(768))")
    embedding = ollama.embed(model="embeddinggemma", input="Repo-Recon setup").embeddings[0]
    conn.execute(
        "INSERT INTO setup_check VALUES (%s, %s) ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding",
        ("ready", embedding),
    )
    count = conn.execute("SELECT count(*) FROM setup_check").fetchone()[0]

# Prove the generation model reads a prompt and writes a reply.
reply = ollama.chat(
    model="gemma3:1b",
    messages=[{"role": "user", "content": "Reply with exactly: model ready"}],
)
print(f"Database records: {count}")
print(f"Model reply: {reply.message.content}")