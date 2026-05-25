"""
rag/generator.py
────────────────
Sends the retrieved context + user query to the Groq LLM
and returns the answer together with the source citations.
"""

from typing import List, Dict, Any, Tuple
from groq import Client
from config import GROQ_API_KEY, GROQ_MODEL, GROQ_TEMPERATURE, GROQ_MAX_TOKENS
from rag.retriever import retrieve, format_context


# ── Groq client (lazily initialised) ─────────────────────────

_client = None


def _get_client() -> Client:
    global _client
    if _client is None:
        if not GROQ_API_KEY or GROQ_API_KEY == "PASTE_YOUR_GROQ_API_KEY_HERE":
            raise ValueError(
                "Groq API key is not set. Open config.py and paste your key."
            )
        _client = Client(api_key=GROQ_API_KEY)
    return _client


# ── Prompts ───────────────────────────────────────────────────

SYSTEM_PROMPT = """You are SmartStudy AI, an expert educational assistant.
Answer the user's question ONLY using the provided context passages.
If the answer is not in the context, say: "I couldn't find relevant information in the uploaded documents."

Rules:
- Be concise, clear, and accurate.
- Reference the source passage when relevant (e.g. "According to [Source 1]…").
- Never fabricate information beyond what is given.
"""

RAG_TEMPLATE = """Context passages retrieved from the uploaded documents:

{context}

────────────────────────────────────────────
User question: {question}

Answer (based solely on the context above):"""


# ── Main answer function ──────────────────────────────────────

def generate_answer(
    question: str,
    chat_history: List[Dict[str, str]] | None = None,
    top_k: int = 5,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Full RAG pipeline: retrieve → prompt → generate.

    Parameters
    ----------
    question     : user's natural-language question
    chat_history : list of {"role": "user"|"assistant", "content": str}
    top_k        : number of chunks to retrieve

    Returns
    -------
    (answer_text, retrieved_chunks)
    """
    # 1. Retrieve
    chunks = retrieve(question, top_k=top_k)
    if not chunks:
        return (
            "No documents have been uploaded yet, or none are relevant. "
            "Please upload a PDF first.",
            [],
        )

    # 2. Build prompt
    context = format_context(chunks)
    user_message = RAG_TEMPLATE.format(context=context, question=question)

    # 3. Build messages list (with optional history)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        # Include last 6 exchanges to stay within context limits
        for turn in chat_history[-6:]:
            messages.append(turn)
    messages.append({"role": "user", "content": user_message})

    # 4. Call Groq
    client = _get_client()
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=GROQ_TEMPERATURE,
        max_tokens=GROQ_MAX_TOKENS,
    )

    answer = response.choices[0].message.content.strip()
    return answer, chunks


# ── Low-level raw completion (used by quiz modules) ──────────

def raw_completion(prompt: str, system: str = "", max_tokens: int = 1500) -> str:
    """
    Direct Groq completion without RAG retrieval.
    Used for quiz generation and evaluation.
    """
    client = _get_client()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.4,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()
