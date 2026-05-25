"""
rag/chunker.py
──────────────
Splits page-level documents into smaller, overlapping chunks
suitable for embedding and retrieval.
"""

from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Split a list of page dicts into smaller chunks.

    Each output chunk keeps the original page metadata plus an
    additional 'chunk_index' key so we can trace it back precisely.

    Parameters
    ----------
    pages : list of dicts with keys 'page_content' and 'metadata'

    Returns
    -------
    List of chunk dicts with the same schema.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: List[Dict[str, Any]] = []
    for page in pages:
        raw_chunks = splitter.split_text(page["page_content"])
        for idx, chunk_text in enumerate(raw_chunks):
            chunks.append({
                "page_content": chunk_text.strip(),
                "metadata": {
                    **page["metadata"],
                    "chunk_index": idx,
                },
            })

    return chunks
