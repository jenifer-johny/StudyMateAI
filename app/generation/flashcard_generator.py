"""
Flashcard Generator — creates flip-card style Q&A flashcards from
retrieved document chunks.

Supported card types:
  • definition  — term → definition
  • concept     — concept → explanation
  • formula     — formula name → formula + explanation
  • difference  — two terms → key differences
  • terminology — term → meaning in context
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from app.vectorstore.faiss_store import get_store
from app.llm.local_llm import get_llm

logger = logging.getLogger(__name__)

_CHUNK_LIMIT = 450  # chars fed per prompt so flan-t5 can handle it


def _call_llm(prompt: str) -> str:
    llm = get_llm()
    try:
        out = llm.invoke(prompt)
        return out.strip() if isinstance(out, str) else str(out).strip()
    except Exception as exc:
        logger.error("LLM call failed: %s", exc)
        return ""


def _build_sources(chunks: List[Dict[str, Any]]) -> List[str]:
    seen: set = set()
    sources: List[str] = []
    for c in chunks:
        label = f"📄 {c['source']} — Page {c['page_number']}"
        if c.get("chapter"):
            label += f" | {c['chapter']}"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


# ── Per-card-type prompts ─────────────────────────────────────────────────────

_FRONT_PROMPTS = {
    "definition":  "Text:\n{chunk}\n\nWrite a short term or concept name from this text that could appear on a flashcard front.\n\nTerm:",
    "concept":     "Text:\n{chunk}\n\nWrite one key concept or idea from this text as a flashcard question.\n\nQuestion:",
    "formula":     "Text:\n{chunk}\n\nWrite the name of one formula or equation mentioned in this text.\n\nFormula name:",
    "difference":  "Text:\n{chunk}\n\nWrite a 'difference between X and Y' flashcard question based on this text.\n\nQuestion:",
    "terminology": "Text:\n{chunk}\n\nWrite one important technical term from this text.\n\nTerm:",
}

_BACK_PROMPTS = {
    "definition":  "Text:\n{chunk}\n\nTerm: {front}\n\nWrite the definition of this term from the text.\n\nDefinition:",
    "concept":     "Text:\n{chunk}\n\nQuestion: {front}\n\nWrite a concise answer to this question using the text.\n\nAnswer:",
    "formula":     "Text:\n{chunk}\n\nFormula: {front}\n\nWrite the formula and a brief explanation from the text.\n\nAnswer:",
    "difference":  "Text:\n{chunk}\n\nQuestion: {front}\n\nWrite the key differences in 2-3 bullet points.\n\nDifferences:",
    "terminology": "Text:\n{chunk}\n\nTerm: {front}\n\nExplain what this term means in context.\n\nMeaning:",
}


def generate_flashcards(
    topic: str = "main topics",
    card_type: str = "concept",
    num_cards: int = 10,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Generate flashcards from retrieved document chunks.

    Returns:
        {
            "cards":   List[{"front": str, "back": str, "source": str, "page": int}],
            "sources": List[str],
            "type":    str,
        }
    """
    store = get_store()
    if not store.is_ready:
        return {
            "cards":   [],
            "sources": [],
            "type":    card_type,
            "error":   "No document loaded. Please upload and process a PDF first.",
        }

    chunks = store.search(topic, top_k=top_k)
    if not chunks:
        return {
            "cards":   [],
            "sources": [],
            "type":    card_type,
            "error":   f"No relevant content found for '{topic}'.",
        }

    front_tpl = _FRONT_PROMPTS.get(card_type, _FRONT_PROMPTS["concept"])
    back_tpl  = _BACK_PROMPTS.get(card_type, _BACK_PROMPTS["concept"])

    cards: List[Dict[str, Any]] = []
    for i in range(min(num_cards, len(chunks))):
        chunk = chunks[i % len(chunks)]
        chunk_text = chunk["text"][:_CHUNK_LIMIT]

        front_prompt = front_tpl.format(chunk=chunk_text)
        front = _call_llm(front_prompt)
        if not front:
            continue

        back_prompt = back_tpl.format(chunk=chunk_text, front=front)
        back = _call_llm(back_prompt)
        if not back:
            back = "(See source text)"

        cards.append({
            "front":  front,
            "back":   back,
            "source": chunk.get("source", ""),
            "page":   chunk.get("page_number", 0),
            "chapter": chunk.get("chapter", ""),
        })

    return {
        "cards":   cards,
        "sources": _build_sources(chunks),
        "type":    card_type,
    }
