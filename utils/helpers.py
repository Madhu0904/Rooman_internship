"""
utils/helpers.py
────────────────
Shared utility functions used across the app.
"""

import os
import hashlib
import time
from typing import List, Dict, Any

import streamlit as st

from config import UPLOAD_DIR


# ── File I/O ──────────────────────────────────────────────────

def ensure_dirs() -> None:
    """Create required directories if they don't exist."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs("data/vectorstore", exist_ok=True)


def save_uploaded_file(uploaded_file) -> str:
    """
    Save a Streamlit UploadedFile to disk.
    Returns the full path of the saved file.
    """
    ensure_dirs()
    dest = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


def file_hash(path: str) -> str:
    """Return an MD5 hash of the file at *path* (for caching checks)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ── Formatting ────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 300) -> str:
    """Truncate long text with an ellipsis."""
    return text if len(text) <= max_chars else text[:max_chars] + "…"


def format_sources(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a human-readable source block."""
    lines = []
    seen = set()
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        if key not in seen:
            seen.add(key)
            lines.append(f"📄 **{chunk['source']}** — Page {chunk['page']}")
    return "\n".join(lines) if lines else "No sources."


def grade_emoji(grade: str) -> str:
    return {
        "A": "🏆", "B": "🥈", "C": "🥉", "D": "😐", "F": "📚"
    }.get(grade, "")


# ── Session state helpers ─────────────────────────────────────

def init_session_state() -> None:
    """Initialise all Streamlit session state keys."""
    defaults = {
        "chat_history":         [],   # list of {role, content}
        "indexed_files":        [],   # list of filenames already indexed
        "current_quiz":         None, # active quiz question list
        "quiz_type":            None, # "mcq" or "saq"
        "quiz_answers":         {},   # {q_index: answer}
        "quiz_results":         None, # evaluation results dict
        "quiz_submitted":       False,
        "processing_file":      False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Validation ────────────────────────────────────────────────

def validate_api_key(key: str) -> bool:
    return bool(key and key != "PASTE_YOUR_GROQ_API_KEY_HERE" and len(key) > 10)


def validate_question(q: str) -> bool:
    return bool(q and q.strip() and len(q.strip()) >= 3)
