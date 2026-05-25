"""
quiz/quiz_generator.py
──────────────────────
Generates MCQ and short-answer quizzes from retrieved document chunks.
All output is JSON so the UI can render it dynamically.
"""

import json
import re
from typing import List, Dict, Any

from rag.retriever import retrieve, format_context
from rag.generator import raw_completion


# ── Prompts ───────────────────────────────────────────────────

MCQ_SYSTEM = """You are an expert educational quiz creator.
Generate multiple-choice questions strictly from the provided context.
Return ONLY valid JSON — no markdown fences, no extra text."""

MCQ_PROMPT = """Based on the following study material, generate {n} multiple-choice questions.

STUDY MATERIAL:
{context}

Return a JSON array (no markdown) in this exact format:
[
  {{
    "question": "...",
    "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
    "correct": "A",
    "explanation": "Brief explanation of why the answer is correct."
  }},
  ...
]

Rules:
- Base every question strictly on the material above.
- Make distractors plausible but clearly wrong upon reflection.
- The correct key must be exactly one of: A, B, C, D.
- Do NOT include questions whose answers are not in the context."""

SAQ_SYSTEM = """You are an expert educational quiz creator.
Generate short-answer questions strictly from the provided context.
Return ONLY valid JSON — no markdown fences, no extra text."""

SAQ_PROMPT = """Based on the following study material, generate {n} short-answer questions.

STUDY MATERIAL:
{context}

Return a JSON array (no markdown) in this exact format:
[
  {{
    "question": "...",
    "ideal_answer": "A concise model answer (1–3 sentences).",
    "key_points": ["point 1", "point 2"]
  }},
  ...
]

Rules:
- Questions should require understanding, not just recall.
- ideal_answer must be derivable from the material above."""


# ── Helpers ───────────────────────────────────────────────────

def _parse_json_safely(raw: str) -> Any:
    """Strip markdown fences then parse JSON."""
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    return json.loads(cleaned)


def _get_context_for_topic(topic: str, top_k: int = 8) -> str:
    chunks = retrieve(topic, top_k=top_k)
    if not chunks:
        raise ValueError(
            "No relevant content found for the given topic. "
            "Please upload documents first."
        )
    return format_context(chunks)


# ── Public API ────────────────────────────────────────────────

def generate_mcq(topic: str, n: int = 5) -> List[Dict[str, Any]]:
    """
    Generate *n* MCQs about *topic* from uploaded documents.

    Returns a list of question dicts.
    """
    context = _get_context_for_topic(topic)
    prompt = MCQ_PROMPT.format(n=n, context=context)
    raw = raw_completion(prompt, system=MCQ_SYSTEM, max_tokens=2000)

    questions = _parse_json_safely(raw)
    if not isinstance(questions, list):
        raise ValueError("LLM returned unexpected format for MCQ questions.")

    # Validate structure
    validated = []
    for q in questions:
        if all(k in q for k in ("question", "options", "correct", "explanation")):
            validated.append(q)

    if not validated:
        raise ValueError("No valid MCQ questions were generated. Try a different topic.")

    return validated[:n]


def generate_short_answer(topic: str, n: int = 3) -> List[Dict[str, Any]]:
    """
    Generate *n* short-answer questions about *topic*.

    Returns a list of question dicts.
    """
    context = _get_context_for_topic(topic)
    prompt = SAQ_PROMPT.format(n=n, context=context)
    raw = raw_completion(prompt, system=SAQ_SYSTEM, max_tokens=1500)

    questions = _parse_json_safely(raw)
    if not isinstance(questions, list):
        raise ValueError("LLM returned unexpected format for short-answer questions.")

    validated = []
    for q in questions:
        if all(k in q for k in ("question", "ideal_answer", "key_points")):
            validated.append(q)

    if not validated:
        raise ValueError("No valid questions were generated. Try a different topic.")

    return validated[:n]
