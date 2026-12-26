import os
import ollama
from fastapi import FastAPI
from pydantic import BaseModel
from scanner import index_repository, retrieve_chunks

# Keep the generation model ID in one place.
CHAT_MODEL = "gemma3:1b"

app = FastAPI(title="Repo-Recon (Codebase RAG API)")


class Question(BaseModel):
    # Let callers narrow evidence to one folder or file.
    question: str


@app.get("/health")
def health() -> dict:
    # Return a fixed signal without calling either model.
    return {"status": "healthy", "service": "Repo-Recon Codebase RAG API"}


def build_prompt(question: str, chunks: list[dict]) -> str:
    # Label each evidence block with its exact source location.
    context = "\n\n".join(
        f"{chunk['path']} lines {chunk['start_line']}-{chunk['end_line']}\n"
        f"{chunk['content']}"
        for chunk in chunks
    )
    return (
        "Answer only from the repository context. "
        "State when the evidence is insufficient.\n\n"
        f"Repository context:\n{context}\n\n"
        f"Question: {question}"
    )


@app.post("/ask")
def ask(request: Question) -> dict:
    # Retrieve repository evidence before generating the answer.
    chunks = retrieve_chunks(request.question)
    
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{
            "role": "user",
            "content": build_prompt(request.question, chunks),
        }],
        options={"temperature": 0.0},
    )
    
    # Keeps original fields for safety, and appends the new ranking metrics
    sources = [
        {
            "chunk_id": chunk.get("chunk_id"),
            "vector_rank": chunk.get("vector_rank"),
            "lexical_rank": chunk.get("lexical_rank"),
            "rrf_score": chunk.get("rrf_score"),
            "hybrid_rank": chunk.get("hybrid_rank")
        }
        for chunk in chunks
    ]
    
    return {
        "answer": response.message.content,
        "context_used": bool(chunks),
        "sources": sources,
    }


@app.post("/index")
def index() -> dict:
    # Rebuild the configured repository's persistent chunk set.
    count = index_repository()
    return {"repo_root": ".", "indexed_chunks": count}
