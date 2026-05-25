"""
rag/embeddings.py
─────────────────
Manages the ChromaDB vector store:
  - Creating / loading a persistent collection
  - Upserting chunk embeddings
  - Listing indexed documents
Uses sentence-transformers locally so NO extra API key is needed.
"""

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

from typing import List, Dict, Any

import chromadb
from chromadb.utils import embedding_functions

from config import VECTORSTORE_PATH, EMBEDDING_MODEL

# ── Singleton helpers ─────────────────────────────────────────

_client = None
_collection = None
_ef = None


def _get_embedding_function():
    global _ef
    if _ef is None:
        _ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
            device="cpu"
        )
    return _ef


def get_collection():
    """Return (and lazily create) the persistent Chroma collection."""
    global _client, _collection
    if _collection is None:
        os.makedirs(VECTORSTORE_PATH, exist_ok=True)
        _client = chromadb.PersistentClient(path=VECTORSTORE_PATH)
        _collection = _client.get_or_create_collection(
            name="smartstudy",
            embedding_function=_get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ── Upsert ───────────────────────────────────────────────────

def upsert_chunks(chunks: List[Dict[str, Any]]) -> int:
    """
    Add or update chunks in ChromaDB.

    Returns the number of chunks upserted.
    """
    collection = get_collection()

    documents, metadatas, ids = [], [], []
    for i, chunk in enumerate(chunks):
        # Build a deterministic ID so re-uploading the same PDF is idempotent
        doc_id = (
            f"{chunk['metadata']['source']}"
            f"_p{chunk['metadata']['page']}"
            f"_c{chunk['metadata']['chunk_index']}"
        ).replace(" ", "_")

        documents.append(chunk["page_content"])
        metadatas.append({
            "source": chunk["metadata"]["source"],
            "page":   str(chunk["metadata"]["page"]),   # Chroma wants strings
            "chunk_index": str(chunk["metadata"]["chunk_index"]),
        })
        ids.append(doc_id)

    # Chroma handles upsert (add-or-replace) natively
    collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    return len(documents)


# ── Query ────────────────────────────────────────────────────

def query_collection(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieve the top-k most similar chunks for *query*.

    Returns a list of dicts:
        { "text": str, "source": str, "page": int, "chunk_index": int,
          "distance": float }
    """
    collection = get_collection()

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
    )

    chunks = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text":        text,
            "source":      meta.get("source", "unknown"),
            "page":        int(meta.get("page", 0)),
            "chunk_index": int(meta.get("chunk_index", 0)),
            "distance":    dist,
        })
    return chunks


# ── Metadata helpers ─────────────────────────────────────────

def list_indexed_documents() -> List[str]:
    """Return a sorted list of unique document names in the store."""
    collection = get_collection()
    if collection.count() == 0:
        return []

    all_meta = collection.get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in all_meta if "source" in m})


def get_document_count() -> int:
    return get_collection().count()


def clear_collection() -> None:
    """Wipe all vectors (useful for testing / reset)."""
    global _collection
    collection = get_collection()
    collection.delete(where={"source": {"$ne": ""}})
    _collection = None   # force re-create on next call
