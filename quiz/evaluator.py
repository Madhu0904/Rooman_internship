"""
quiz/evaluator.py
─────────────────
Evaluates user answers to both MCQ and short-answer questions
using the Groq LLM. Returns scores, correct answers, and explanations.
"""

import json
import re
from typing import List, Dict, Any

from rag.generator import raw_completion


# ── Prompts ───────────────────────────────────────────────────

MCQ_EVAL_SYSTEM = "You are a strict but fair exam evaluator. Return ONLY valid JSON."

MCQ_EVAL_PROMPT = """Evaluate this MCQ response.

Question: {question}
Options: {options}
Correct answer: {correct}
Student's answer: {student_answer}
Explanation: {explanation}

Return a JSON object (no markdown) exactly like:
{{
  "is_correct": true or false,
  "correct_option": "A",
  "correct_text": "...",
  "student_option": "B",
  "feedback": "Short, encouraging feedback explaining why the answer is right or wrong."
}}"""

SAQ_EVAL_SYSTEM = "You are a knowledgeable, fair exam evaluator. Return ONLY valid JSON."

SAQ_EVAL_PROMPT = """Evaluate this short-answer response.

Question: {question}
Ideal answer: {ideal_answer}
Key points expected: {key_points}
Student's answer: {student_answer}

Score the answer from 0–10 based on accuracy and coverage of key points.

Return a JSON object (no markdown) exactly like:
{{
  "score": 7,
  "max_score": 10,
  "ideal_answer": "...",
  "feedback": "Constructive feedback explaining what was correct, missing, or incorrect.",
  "key_points_covered": ["point 1"],
  "key_points_missed": ["point 2"]
}}"""


# ── Helpers ───────────────────────────────────────────────────

def _parse_json(raw: str) -> Any:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    return json.loads(cleaned)


# ── Public API ────────────────────────────────────────────────

def evaluate_mcq_answer(
    question: Dict[str, Any],
    student_answer: str,
) -> Dict[str, Any]:
    """
    Evaluate a single MCQ answer.

    Parameters
    ----------
    question       : question dict from quiz_generator.generate_mcq()
    student_answer : the option letter chosen by the student ("A"/"B"/"C"/"D")

    Returns
    -------
    Evaluation dict with is_correct, correct_option, feedback, etc.
    """
    options_str = "\n".join(
        f"{k}: {v}" for k, v in question["options"].items()
    )
    prompt = MCQ_EVAL_PROMPT.format(
        question=question["question"],
        options=options_str,
        correct=question["correct"],
        student_answer=student_answer.upper() if student_answer else "—",
        explanation=question.get("explanation", ""),
    )
    raw = raw_completion(prompt, system=MCQ_EVAL_SYSTEM, max_tokens=400)
    result = _parse_json(raw)
    result["question"] = question["question"]
    return result


def evaluate_short_answer(
    question: Dict[str, Any],
    student_answer: str,
) -> Dict[str, Any]:
    """
    Evaluate a single short-answer response.

    Parameters
    ----------
    question       : question dict from quiz_generator.generate_short_answer()
    student_answer : free-text answer from the student

    Returns
    -------
    Evaluation dict with score, max_score, feedback, key_points analysis.
    """
    prompt = SAQ_EVAL_PROMPT.format(
        question=question["question"],
        ideal_answer=question["ideal_answer"],
        key_points=", ".join(question.get("key_points", [])),
        student_answer=student_answer or "(no answer provided)",
    )
    raw = raw_completion(prompt, system=SAQ_EVAL_SYSTEM, max_tokens=600)
    result = _parse_json(raw)
    result["question"] = question["question"]
    return result


def evaluate_mcq_batch(
    questions: List[Dict[str, Any]],
    student_answers: Dict[int, str],
) -> Dict[str, Any]:
    """
    Evaluate a full MCQ quiz.

    Parameters
    ----------
    questions       : list of MCQ question dicts
    student_answers : {question_index: chosen_option_letter}

    Returns
    -------
    {
        "results": [evaluation_dict, ...],
        "total_score": int,
        "max_score": int,
        "percentage": float,
        "grade": str,
    }
    """
    results = []
    correct_count = 0

    for i, q in enumerate(questions):
        chosen = student_answers.get(i, "")
        eval_result = evaluate_mcq_answer(q, chosen)
        results.append(eval_result)
        if eval_result.get("is_correct"):
            correct_count += 1

    total = len(questions)
    pct = (correct_count / total * 100) if total else 0
    grade = _letter_grade(pct)

    return {
        "results":     results,
        "total_score": correct_count,
        "max_score":   total,
        "percentage":  round(pct, 1),
        "grade":       grade,
    }


def evaluate_saq_batch(
    questions: List[Dict[str, Any]],
    student_answers: Dict[int, str],
) -> Dict[str, Any]:
    """Evaluate a full short-answer quiz."""
    results = []
    total_score = 0
    max_total = 0

    for i, q in enumerate(questions):
        answer = student_answers.get(i, "")
        eval_result = evaluate_short_answer(q, answer)
        results.append(eval_result)
        total_score += eval_result.get("score", 0)
        max_total += eval_result.get("max_score", 10)

    pct = (total_score / max_total * 100) if max_total else 0
    return {
        "results":     results,
        "total_score": total_score,
        "max_score":   max_total,
        "percentage":  round(pct, 1),
        "grade":       _letter_grade(pct),
    }


def _letter_grade(pct: float) -> str:
    if pct >= 90: return "A"
    if pct >= 80: return "B"
    if pct >= 70: return "C"
    if pct >= 60: return "D"
    return "F"
