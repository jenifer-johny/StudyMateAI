"""
RAG chain — ties together retrieval from FAISS and generation from the
local LLM, returning an answer with source citations.

Now supports:
  • answer_style:  'short' | 'medium' | 'long' | 'exam'
  • marks:         int (for exam-style answers, e.g. 2, 5, 10, 15)
  • conversation_history: list of {role, content} dicts for follow-up context
  • Natural-language instruction detection (mark requests, word limits, etc.)
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from langchain_core.prompts import PromptTemplate

from app.vectorstore.faiss_store import get_store
from app.llm.local_llm import get_llm
from app.config import TOP_K_DOCS

logger = logging.getLogger(__name__)


# ── Natural-language instruction parser ───────────────────────────────────────

_MARK_RE  = re.compile(r"\b(\d+)\s*[-–]?\s*mark\b", re.IGNORECASE)
_WORD_RE  = re.compile(r"\bin\s+(\d+)\s+words?\b", re.IGNORECASE)
_LINE_RE  = re.compile(r"\bin\s+(\d+)\s+lines?\b", re.IGNORECASE)
_SENT_RE  = re.compile(r"\bin\s+(\d+)\s+sentences?\b", re.IGNORECASE)
_SHORT_RE = re.compile(r"\b(brief|short|concise|one.?line|one.?sentence|tldr|tl;dr)\b", re.IGNORECASE)
_LONG_RE  = re.compile(r"\b(detail|elaborate|comprehensive|explain.?fully|in.?depth)\b", re.IGNORECASE)
_EXAM_RE  = re.compile(r"\b(exam|examination|descriptive|essay.?type)\b", re.IGNORECASE)
_BEGINNER_RE = re.compile(r"\b(beginner|basics?|simple|simply|eli5|layman|easy)\b", re.IGNORECASE)


def _parse_instructions(question: str) -> Dict[str, Any]:
    """
    Scan the user question for explicit length/style instructions.
    Returns a dict of detected overrides.
    """
    overrides: Dict[str, Any] = {}

    m = _MARK_RE.search(question)
    if m:
        overrides["marks"] = int(m.group(1))
        overrides["answer_style"] = "exam"

    m = _WORD_RE.search(question)
    if m:
        overrides["word_limit"] = int(m.group(1))

    m = _LINE_RE.search(question)
    if m:
        overrides["line_limit"] = int(m.group(1))

    m = _SENT_RE.search(question)
    if m:
        overrides["sentence_limit"] = int(m.group(1))

    if _SHORT_RE.search(question) and "answer_style" not in overrides:
        overrides["answer_style"] = "short"

    if _LONG_RE.search(question) and "answer_style" not in overrides:
        overrides["answer_style"] = "long"

    if _EXAM_RE.search(question) and "answer_style" not in overrides:
        overrides["answer_style"] = "exam"

    if _BEGINNER_RE.search(question):
        overrides["level"] = "beginner"

    return overrides


# ── Prompt templates per style ─────────────────────────────────────────────────

_STYLE_INSTRUCTIONS = {
    "short": (
        "Answer in 1–3 sentences. Be direct and concise. "
        "State only the essential fact or definition. Do not elaborate."
    ),
    "medium": (
        "Write a clear explanation in 2–4 paragraphs. "
        "Include the key definition, important details, and one example if relevant."
    ),
    "long": (
        "Write a detailed, well-structured answer. "
        "Use headings or bullet points where appropriate. "
        "Cover the definition, mechanism, advantages, disadvantages, applications, "
        "and relevant examples supported by the source."
    ),
    "exam": (
        "Write an examination-style answer. "
        "Include: Introduction/definition, detailed explanation of key concepts, "
        "supporting examples, advantages/disadvantages if applicable, and a conclusion. "
        "Structure your answer clearly."
    ),
}

_RAG_TEMPLATE = """You are an expert study assistant. Answer the student's question using ONLY the context provided below.
If the answer is not in the context, say "I don't have enough information in the uploaded document to answer this."
Never fabricate facts, page numbers, or quotes.

{style_instruction}
{extra_constraints}

Context from uploaded document:
{context}

{history_section}Question: {question}

Answer:"""

_RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question", "style_instruction",
                     "extra_constraints", "history_section"],
    template=_RAG_TEMPLATE,
)


# ── Context helpers ────────────────────────────────────────────────────────────

_MAX_CONTEXT_CHARS = 1_800


def _format_context(chunks: List[Dict[str, Any]]) -> str:
    parts = []
    for c in chunks:
        header = f"[Page {c['page_number']}"
        if c.get("chapter"):
            header += f" | {c['chapter']}"
        if c.get("section"):
            header += f" | {c['section']}"
        header += "]"
        parts.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _trim_context(context: str) -> str:
    return context[:_MAX_CONTEXT_CHARS]


def _build_sources(chunks: List[Dict[str, Any]]) -> List[str]:
    seen: set = set()
    sources: List[str] = []
    for c in chunks:
        label = f"📄 **{c['source']}** — Page {c['page_number']}"
        if c.get("chapter"):
            label += f"  |  {c['chapter']}"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def _build_history_section(history: List[Dict[str, str]]) -> str:
    """Format the last few exchanges as conversation context."""
    if not history:
        return ""
    lines = ["Previous conversation:"]
    for msg in history[-4:]:  # last 2 exchanges (4 messages)
        role = "Student" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content'][:300]}")
    lines.append("")
    return "\n".join(lines)


# ── Main RAG function ──────────────────────────────────────────────────────────

def rag_answer(
    question: str,
    top_k: int = TOP_K_DOCS,
    answer_style: str = "medium",
    marks: Optional[int] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Perform RAG for *question* and return:
        {
            "answer":  str,
            "sources": List[str],
            "chunks":  List[dict],
            "style":   str,
        }
    """
    # Parse natural-language instructions embedded in the question
    overrides = _parse_instructions(question)
    effective_style = overrides.get("answer_style", answer_style)
    effective_marks = overrides.get("marks", marks)

    store = get_store()
    if not store.is_ready:
        return {
            "answer":  "⚠️ No document loaded. Please upload and process a PDF first.",
            "sources": [],
            "chunks":  [],
            "style":   effective_style,
        }

    chunks = store.search(question, top_k=top_k)
    context = _trim_context(_format_context(chunks))

    # Build style instruction
    style_instruction = _STYLE_INSTRUCTIONS.get(effective_style, _STYLE_INSTRUCTIONS["medium"])

    # Build extra constraints from detected instructions
    constraints: List[str] = []
    if effective_marks:
        constraints.append(f"This is a {effective_marks}-mark question. Adjust the depth and length accordingly.")
    if "word_limit" in overrides:
        constraints.append(f"Limit your answer to approximately {overrides['word_limit']} words.")
    if "line_limit" in overrides:
        constraints.append(f"Keep the answer to {overrides['line_limit']} lines.")
    if "sentence_limit" in overrides:
        constraints.append(f"Use no more than {overrides['sentence_limit']} sentences.")
    if overrides.get("level") == "beginner":
        constraints.append("Explain as if to a complete beginner. Use simple language and relatable analogies.")

    extra_constraints = "\n".join(constraints)

    # Build conversation history section
    history_section = _build_history_section(conversation_history or [])

    llm = get_llm()
    prompt_text = _RAG_PROMPT.format(
        context=context,
        question=question,
        style_instruction=style_instruction,
        extra_constraints=extra_constraints,
        history_section=history_section,
    )

    try:
        answer = llm.invoke(prompt_text)
    except Exception as exc:
        logger.error("LLM inference failed: %s", exc, exc_info=True)
        answer = f"⚠️ Generation error: {exc}"

    return {
        "answer":  answer.strip() if isinstance(answer, str) else str(answer),
        "sources": _build_sources(chunks),
        "chunks":  chunks,
        "style":   effective_style,
    }
