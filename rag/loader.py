"""
rag/loader.py
─────────────
Loads PDF files using PyMuPDF and returns a list of page-level
documents with metadata (source filename + page number).
"""

import os
from typing import List, Dict, Any

import fitz  # PyMuPDF


def load_pdf(file_path: str) -> List[Dict[str, Any]]:
    """
    Extract text from every page of a PDF.

    Returns
    -------
    List of dicts, each containing:
        - page_content : str   — raw text of the page
        - metadata     : dict  — {"source": filename, "page": page_num}
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    doc = fitz.open(file_path)
    pages = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()

        if not text:          # skip blank / image-only pages
            continue

        pages.append({
            "page_content": text,
            "metadata": {
                "source": os.path.basename(file_path),
                "page": page_num + 1,         # 1-indexed for humans
            },
        })

    doc.close()

    if not pages:
        raise ValueError(f"No extractable text found in '{file_path}'. "
                         "The PDF may be scanned / image-based.")

    return pages


def load_pdfs_from_dir(directory: str) -> List[Dict[str, Any]]:
    """Load every PDF found in *directory*."""
    all_pages: List[Dict[str, Any]] = []
    for fname in os.listdir(directory):
        if fname.lower().endswith(".pdf"):
            all_pages.extend(load_pdf(os.path.join(directory, fname)))
    return all_pages
