"""
rag/retriever.py
────────────────
Thin retrieval layer: given a user query, returns the best
matching chunks from ChromaDB, sorted by relevance.
"""

from typing import List, Dict, Any
from rag.embeddings import query_collection
from config import TOP_K_RESULTS


def retrieve(query: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """
    Retrieve the most relevant chunks for *query*.

    Returns chunks sorted by ascending cosine distance
    (lower = more similar).
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    chunks = query_collection(query, top_k=top_k)

    # Sort by similarity (closest first)
    chunks.sort(key=lambda c: c["distance"])
    return chunks


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Convert retrieved chunks into a numbered context string
    suitable for injecting into the LLM prompt.
    """
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(
            f"[Source {i}] {chunk['source']} — Page {chunk['page']}\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)
