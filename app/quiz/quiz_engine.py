"""
Quiz Engine — generates MCQ-style questions from the document, evaluates
user answers, tracks performance per topic, and exposes weak-topic analysis.

Session state is persisted to JSON so it survives across Streamlit reruns.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import QUIZ_SESSION_FILE, WEAK_TOPICS_FILE
from app.generation.question_generator import generate
from app.vectorstore.faiss_store import get_store

logger = logging.getLogger(__name__)


# ── MCQ parsing ───────────────────────────────────────────────────────────────

_OPTION_RE  = re.compile(r"^[A-D][.)]\s*(.+)$", re.IGNORECASE)
_ANSWER_RE  = re.compile(r"(?:correct answer|answer)\s*[:\-–]?\s*([A-D])", re.IGNORECASE)
_QUESTION_RE = re.compile(r"^\d+[.)]\s*(.+)$")


def _parse_mcqs(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse MCQ output into structured question dicts with options and answer keys.
    Supports markdown lists (- **A)** text), standard lines (A. text or A) text),
    inline Options blocks, and Question: prefixes.
    """
    questions: List[Dict[str, Any]] = []

    # Split into question blocks if multiple exist (split by Q1., Q2., or Question:)
    blocks = re.split(r"(?:\n\s*|\A)(?:\*\*Q\d+\.\*\*|Q\d+\.|\d+\.)\s*", raw_text.strip())
    if len(blocks) <= 1:
        blocks = [raw_text.strip()]

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Extract Question text
        q_text = ""
        options: Dict[str, str] = {}
        answer = "A"

        # Check for Question: prefix or first line
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue

        q_line_idx = 0
        for idx, line in enumerate(lines):
            # If line starts with option marker, stop reading question text
            if re.match(r"^(?:-\s*)?(?:\*\*)?[A-D][\)\.:]", line):
                break
            clean_l = re.sub(r"^\*\*Question:\*\*\s*|^Question:\s*", "", line).strip()
            if clean_l and not clean_l.startswith("Options:"):
                q_text += (" " + clean_l if q_text else clean_l)
            q_line_idx = idx

        # Extract answer from block if present
        ans_m = re.search(r"(?:Correct Answer|Answer)\s*[:\-–]?\s*(?:\*\*)?([A-D])", block, re.IGNORECASE)
        if ans_m:
            detected_ans = ans_m.group(1).upper()
            if detected_ans in options:
                answer = detected_ans
            elif options:
                answer = list(options.keys())[0]

        # Extract options using line matches or inline regex
        for line in lines:
            m_opt = re.match(r"^(?:-\s*)?(?:\*\*)?([A-D])[\)\.:](?:\*\*)?\s*(.+)$", line)
            if m_opt:
                k = m_opt.group(1).upper()
                v = m_opt.group(2).strip().rstrip(".*")
                if not v.lower().startswith("correct answer"):
                    options[k] = v

        # If options not found line-by-line, parse inline format
        if len(options) < 2:
            opt_matches = re.findall(r"(?:^|\b|\.)([A-D])[\s\.:\)]+([^A-D\n]+?)(?=(?:[A-D][\s\.:\)])|Answer:|$)", block, re.IGNORECASE)
            for k, v in opt_matches:
                k_clean = k.upper()
                v_clean = v.strip().rstrip(". ")
                if v_clean and not v_clean.lower().startswith("answer"):
                    options[k_clean] = v_clean

        if q_text and len(options) >= 2:
            questions.append({
                "question": q_text,
                "options": options,
                "answer": answer if answer in options else list(options.keys())[0],
                "source_chunk": None,
            })

    return questions


# ── Session management ────────────────────────────────────────────────────────

def _save_session(session: Dict[str, Any]) -> None:
    with open(QUIZ_SESSION_FILE, "w") as f:
        json.dump(session, f, indent=2)


def _load_session() -> Dict[str, Any]:
    if QUIZ_SESSION_FILE.exists():
        with open(QUIZ_SESSION_FILE) as f:
            return json.load(f)
    return _empty_session()


def _empty_session() -> Dict[str, Any]:
    return {
        "questions": [],
        "current_index": 0,
        "score": 0,
        "total": 0,
        "responses": [],   # list of {question, chosen, correct, is_correct}
    }


# ── Public API ────────────────────────────────────────────────────────────────

def start_quiz(topic: str = "main topics", num_questions: int = 5) -> Dict[str, Any]:
    """
    Generate a fresh MCQ quiz on *topic* and persist the session.
    Returns the session dict.
    """
    store = get_store()
    if not store.is_ready:
        return {"error": "No document loaded."}

    result = generate("mcq", topic=topic, top_k=8)
    raw_mcqs = result.get("content", "")

    questions = _parse_mcqs(raw_mcqs)

    # If LLM didn't produce parseable MCQs, keep raw text as single item
    if not questions:
        questions = [
            {
                "question": raw_mcqs,
                "options": {"A": "(See text above)"},
                "answer": "A",
                "source_chunk": None,
            }
        ]

    questions = questions[:num_questions]

    session = _empty_session()
    session["questions"] = questions
    session["total"]     = len(questions)
    _save_session(session)
    return session


def get_current_question(session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    idx = session.get("current_index", 0)
    qs  = session.get("questions", [])
    return qs[idx] if idx < len(qs) else None


def submit_answer(
    session: Dict[str, Any], chosen: str
) -> Dict[str, Any]:
    """
    Record the user's answer and advance the session.

    Returns:
        {
            "is_correct": bool,
            "correct_answer": str,
            "explanation": str,
        }
    """
    q   = get_current_question(session)
    if q is None:
        return {"is_correct": False, "correct_answer": "", "explanation": "Quiz complete."}

    correct    = q["answer"]
    is_correct = chosen.upper() == correct.upper()

    session["responses"].append(
        {
            "question":    q["question"],
            "chosen":      chosen,
            "correct":     correct,
            "is_correct":  is_correct,
        }
    )
    if is_correct:
        session["score"] += 1

    session["current_index"] += 1
    _save_session(session)

    return {
        "is_correct":     is_correct,
        "correct_answer": correct,
        "explanation":    f"The correct answer was **{correct}**.",
    }


def is_quiz_complete(session: Dict[str, Any]) -> bool:
    return session.get("current_index", 0) >= session.get("total", 0)


def get_results_summary(session: Dict[str, Any]) -> Dict[str, Any]:
    score = session.get("score", 0)
    total = session.get("total", 0)
    pct   = round(score / total * 100, 1) if total else 0
    return {
        "score":   score,
        "total":   total,
        "percent": pct,
        "grade":   "Excellent" if pct >= 80 else "Good" if pct >= 60 else "Needs Revision",
        "responses": session.get("responses", []),
    }


# ── Weak-topic tracker ────────────────────────────────────────────────────────

def update_weak_topics(session: Dict[str, Any]) -> None:
    """
    After a quiz session, record which questions were answered incorrectly
    and save topic-level performance to WEAK_TOPICS_FILE.
    """
    data: Dict[str, Any] = {}
    if WEAK_TOPICS_FILE.exists():
        with open(WEAK_TOPICS_FILE) as f:
            data = json.load(f)

    for resp in session.get("responses", []):
        topic = resp["question"][:80]  # use question snippet as topic key
        if topic not in data:
            data[topic] = {"attempts": 0, "wrong": 0}
        data[topic]["attempts"] += 1
        if not resp["is_correct"]:
            data[topic]["wrong"] += 1

    with open(WEAK_TOPICS_FILE, "w") as f:
        json.dump(data, f, indent=2)


def get_weak_topics(threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    Return topics where wrong / attempts >= threshold, sorted by weakness.
    """
    if not WEAK_TOPICS_FILE.exists():
        return []
    with open(WEAK_TOPICS_FILE) as f:
        data = json.load(f)

    weak = []
    for topic, stats in data.items():
        if stats["attempts"] == 0:
            continue
        ratio = stats["wrong"] / stats["attempts"]
        if ratio >= threshold:
            weak.append(
                {
                    "topic":    topic,
                    "attempts": stats["attempts"],
                    "wrong":    stats["wrong"],
                    "ratio":    round(ratio, 2),
                }
            )
    return sorted(weak, key=lambda x: x["ratio"], reverse=True)


def generate_revision_notes(weak_topics: List[Dict[str, Any]]) -> str:
    """
    Generate targeted revision notes/questions for weak topics using the LLM.
    """
    if not weak_topics:
        return "✅ No weak topics detected. Keep it up!"

    store = get_store()
    if not store.is_ready:
        return "⚠️ No document loaded."

    combined = []
    for t in weak_topics[:5]:  # limit to top 5 weak topics
        topic_query = t["topic"]
        result = generate("two_mark", topic=topic_query, top_k=4)
        combined.append(
            f"### Revision: {topic_query[:60]}…\n\n"
            f"{result.get('content', '')}"
        )

    return "\n\n---\n\n".join(combined)
