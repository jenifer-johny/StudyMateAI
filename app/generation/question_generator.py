"""
Question Generator — produces high quality study material from retrieved document chunks.
Uses dedicated, type-specific prompt templates engineered for accurate instruction-following,
clean formatting, and comprehensive answers.

Supported question types:
  • two_mark     - Direct concise conceptual exam questions with 2-3 sentence answers
  • long_answer  - In-depth, analytical 10/16 mark questions with structured explanations
  • mcq          - 4-option multiple choice questions with explicit correct key and rationale
  • easy         - Foundational definition and recall questions for beginners
  • medium       - Conceptual understanding and application questions
  • hard         - Critical thinking, architectural, or edge-case reasoning questions
  • important    - High-frequency core exam topics and principles
  • summary      - Structured executive summary with bullet points
  • custom       - User-directed prompts grounded in context
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

from app.vectorstore.faiss_store import get_store
from app.llm.local_llm import get_llm

logger = logging.getLogger(__name__)

# ── Dedicated Prompt Templates for Each Type ───────────────────────────────────

# STEP 1: Generate type-specific question
_STEP1_PROMPTS: Dict[str, str] = {
    "two_mark": (
        "Based on the following context, write one specific 2-mark exam question "
        "asking to define or state a fundamental concept.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "long_answer": (
        "Based on the following context, write one comprehensive 10-mark descriptive question "
        "asking to explain the architecture, stages, or core mechanisms in detail.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "mcq": (
        "Based on the following context, formulate a single clear multiple choice question testing a core fact.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "easy": (
        "Based on the following context, write one simple beginner recall question.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "medium": (
        "Based on the following context, write one intermediate question explaining how or why something functions.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "hard": (
        "Based on the following context, write one analytical question evaluating principles, trade-offs, or techniques.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
    "important": (
        "Based on the following context, write one high-yield core exam question.\n\n"
        "Context:\n{chunk}\n\n"
        "Question:"
    ),
}

# STEP 2: Generate type-specific answer
_STEP2_PROMPTS: Dict[str, str] = {
    "two_mark": (
        "Context:\n{chunk}\n\n"
        "Question: {question}\n\n"
        "Provide a concise, direct 2-mark answer (2 to 3 sentences) defining the key terms accurately based strictly on the context.\n\n"
        "Answer:"
    ),
    "easy": (
        "Context:\n{chunk}\n\n"
        "Question: {question}\n\n"
        "Provide a clear, simple answer in 1 or 2 plain sentences based on the text.\n\n"
        "Answer:"
    ),
    "medium": (
        "Context:\n{chunk}\n\n"
        "Question: {question}\n\n"
        "Provide a clear explanation explaining the concept and its key characteristics from the text.\n\n"
        "Answer:"
    ),
    "hard": (
        "Context:\n{chunk}\n\n"
        "Question: {question}\n\n"
        "Provide an analytical answer explaining the underlying principles and technical considerations from the text.\n\n"
        "Answer:"
    ),
    "important": (
        "Context:\n{chunk}\n\n"
        "Question: {question}\n\n"
        "Provide a complete, high-scoring exam answer covering the vital points from the text.\n\n"
        "Answer:"
    ),
}

_CHUNK_LIMIT = 700


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_chunks(topic: str, top_k: int = 5) -> List[Dict[str, Any]]:
    store = get_store()
    if not store.is_ready:
        return []
    return store.search(topic, top_k=top_k)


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


def _call_llm(prompt: str) -> str:
    """Call the LLM and return a clean string."""
    llm = get_llm()
    try:
        out = llm.invoke(prompt)
        text = out.strip() if isinstance(out, str) else str(out).strip()
        for prefix in ["Question:", "Exam Question:", "Answer:", "Detailed Answer:", "Options:"]:
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text
    except Exception as exc:
        logger.error("LLM call failed: %s", exc)
        return ""


# ── MCQ Generation & Parser ───────────────────────────────────────────────────

def _generate_single_mcq(chunk_text: str, question_num: int) -> Optional[str]:
    """
    Generate an accurate, well-formatted multiple choice question with 4 distinct options.
    Uses multi-step extraction so flan-t5 produces high-quality, grounded distractors.
    """
    # Step 1: Generate question
    q_prompt = (
        f"Context:\n{chunk_text}\n\n"
        f"Formulate a direct exam question based on a specific fact or term in the text:\n\n"
        f"Question:"
    )
    question = _call_llm(q_prompt)
    if not question:
        question = "What primary concept is discussed in this text?"

    # Step 2: Extract correct answer
    ans_prompt = (
        f"Context:\n{chunk_text}\n\n"
        f"Question: {question}\n\n"
        f"Provide the exact correct answer strictly according to the context:\n\n"
        f"Answer:"
    )
    correct_ans = _call_llm(ans_prompt)
    if not correct_ans:
        correct_ans = "Core definition from document"

    # Step 3: Extract distinct concepts from the same text as distractors
    d1_prompt = (
        f"Context:\n{chunk_text}\n\n"
        f"Name another concept, technique, or stage mentioned in this text different from '{correct_ans}':\n\n"
        f"Alternative:"
    )
    d1 = _call_llm(d1_prompt)

    d2_prompt = (
        f"Context:\n{chunk_text}\n\n"
        f"Name another distinct term or detail from this text:\n\n"
        f"Alternative:"
    )
    d2 = _call_llm(d2_prompt)

    # Clean and filter duplicates
    distractors: List[str] = []
    seen = {correct_ans.lower()}
    for d in [d1, d2]:
        if d and d.lower() not in seen and len(d) > 1 and not d.startswith("Question"):
            distractors.append(d)
            seen.add(d.lower())

    fallback_distractors = [
        "Unrelated concept not supported by text",
        "Alternative secondary principle",
        "External non-applicable method",
    ]
    for fb in fallback_distractors:
        if len(distractors) < 3:
            distractors.append(fb)

    # Distribute options with correct answer placed systematically
    # rotate correct answer position: Q1->A, Q2->B, Q3->C, Q4->D
    pos_idx = (question_num - 1) % 4
    letters = ["A", "B", "C", "D"]
    correct_letter = letters[pos_idx]

    all_opts = list(distractors[:3])
    all_opts.insert(pos_idx, correct_ans)

    formatted = f"**Q{question_num}.** {question}\n\n"
    for idx, opt_text in enumerate(all_opts):
        formatted += f"- **{letters[idx]})** {opt_text}\n"
    formatted += f"\n**Correct Answer:** {correct_letter}"

    return formatted


# ── Long Answer Structured Generator ──────────────────────────────────────────

def _generate_long_answer(chunk_text: str, question_num: int) -> str:
    """Generate a multi-section comprehensive 10-mark response."""
    # Step 1: Formulate question
    q_prompt = (
        f"Context:\n{chunk_text}\n\n"
        f"Formulate a detailed 10-mark exam question about the primary topic or system described:\n\n"
        f"Exam Question:"
    )
    question = _call_llm(q_prompt) or "Explain the primary principles and working mechanisms in detail."

    # Sub-step A: Definition & Overview
    p_def = f"Context:\n{chunk_text}\n\nQuestion: {question}\n\nExplain the concept definition and background overview from the text:\n\nOverview:"
    overview = _call_llm(p_def)

    # Sub-step B: Key Points & Working Principle
    p_points = f"Context:\n{chunk_text}\n\nQuestion: {question}\n\nList the key components, stages, or core points mentioned:\n\nKey Points:"
    points = _call_llm(p_points)

    # Sub-step C: Significance / Application
    p_app = f"Context:\n{chunk_text}\n\nQuestion: {question}\n\nExplain the importance, practical applications, or implications discussed in the text:\n\nSignificance:"
    significance = _call_llm(p_app)

    parts = [f"**Q{question_num}.** {question}\n"]
    if overview:
        parts.append(f"**1. Overview & Definition:**\n{overview}")
    if points:
        parts.append(f"**2. Core Concepts & Stages:**\n{points}")
    if significance:
        parts.append(f"**3. Application & Significance:**\n{significance}")

    return "\n\n".join(parts)


# ── Core: Q&A Dispatcher ──────────────────────────────────────────────────────

def _generate_qa_pairs(
    chunks: List[Dict[str, Any]],
    question_type: str,
    num: int,
) -> str:
    if not chunks:
        return "⚠️ No content found. Try re-processing the document."

    results: List[str] = []
    for i in range(num):
        chunk_text = chunks[i % len(chunks)]["text"][:_CHUNK_LIMIT]

        if question_type == "mcq":
            mcq_res = _generate_single_mcq(chunk_text, i + 1)
            if mcq_res:
                results.append(mcq_res)
        elif question_type == "long_answer":
            long_res = _generate_long_answer(chunk_text, i + 1)
            results.append(long_res)
        else:
            step1 = _STEP1_PROMPTS.get(question_type, _STEP1_PROMPTS["two_mark"])
            step2 = _STEP2_PROMPTS.get(question_type, _STEP2_PROMPTS["two_mark"])

            # Step 1 — generate the question
            q_prompt = step1.format(chunk=chunk_text)
            question = _call_llm(q_prompt)

            if not question:
                logger.warning("Step-1 returned empty for Q%d", i + 1)
                continue

            # Step 2 — answer the question
            a_prompt = step2.format(chunk=chunk_text, question=question)
            answer = _call_llm(a_prompt)

            if not answer:
                answer = "(Refer to source text)"

            results.append(
                f"**Q{i + 1}.** {question}\n\n"
                f"**Answer:** {answer}"
            )

    if not results:
        return "⚠️ The model could not generate content. Try re-processing the document or choose a different topic."

    return "\n\n" + ("\n\n" + "─" * 50 + "\n\n").join(results)


# ── Public API ────────────────────────────────────────────────────────────────

def generate(
    question_type: str,
    topic: str = "main topics",
    custom_prompt: Optional[str] = None,
    top_k: int = 5,
    num_questions: int = 3,
) -> Dict[str, Any]:
    """
    Generate study material using dedicated per-type prompt templates.

    Returns:  {"content": str, "sources": List[str], "type": str}
    """
    store = get_store()
    if not store.is_ready:
        return {
            "content": "⚠️ No document loaded. Please upload and process a PDF first.",
            "sources": [],
            "type": question_type,
        }

    chunks = _get_chunks(topic, top_k=top_k)
    if not chunks:
        return {
            "content": f"⚠️ No relevant content found for: '{topic}'.",
            "sources": [],
            "type": question_type,
        }

    # ── Summary — structured multi-chunk synthesis ───────────────────────────
    if question_type == "summary":
        summary_points = []
        for i, c in enumerate(chunks[:4]):
            chunk_slice = c["text"][:500]
            p = f"Context:\n{chunk_slice}\n\nWrite a concise summary of the key concept in 1-2 sentences:\n\nSummary:"
            pt = _call_llm(p)
            if pt:
                ch_label = c.get("chapter") or f"Section {i+1} (Page {c.get('page_number')})"
                summary_points.append(f"• **{ch_label}:** {pt}")

        if summary_points:
            content = "### 📋 Executive Document Summary\n\n" + "\n\n".join(summary_points)
        else:
            combined = "\n\n".join(c["text"][:400] for c in chunks[:3])
            content = _call_llm(f"Summarize this text concisely in 3 bullet points:\n\n{combined}\n\nSummary:") or "⚠️ Summary generation failed."

        return {"content": content, "sources": _build_sources(chunks), "type": question_type}

    # ── Custom prompt — user instruction applied to retrieved context ────────
    if question_type == "custom" and custom_prompt:
        combined = "\n\n".join(c["text"][:500] for c in chunks)[:2_000]
        prompt = (
            f"Instruction: {custom_prompt}\n\n"
            f"Context from document:\n{combined}\n\n"
            f"Response:"
        )
        content = _call_llm(prompt) or "⚠️ Generation failed."
        return {"content": content, "sources": _build_sources(chunks), "type": question_type}

    # ── All other types — dedicated prompt pipeline ───────────────────────────
    content = _generate_qa_pairs(chunks, question_type, num_questions)
    return {"content": content, "sources": _build_sources(chunks), "type": question_type}


# ── Chapter-wise generation ───────────────────────────────────────────────────

def generate_chapter_wise(
    question_type: str = "two_mark",
    num_per_chapter: int = 2,
    top_k_per_chapter: int = 4,
) -> List[Dict[str, Any]]:
    store = get_store()
    if not store.is_ready:
        return []

    chapters: List[str] = []
    seen: set = set()
    for meta in store._metadata:
        ch = meta.get("chapter", "").strip()
        if ch and ch not in seen:
            seen.add(ch)
            chapters.append(ch)

    if not chapters:
        r = generate(question_type, topic="all topics",
                     top_k=8, num_questions=num_per_chapter)
        r["chapter"] = "Full Document"
        return [r]

    results = []
    for chapter in chapters:
        r = generate(question_type, topic=chapter,
                     top_k=top_k_per_chapter, num_questions=num_per_chapter)
        r["chapter"] = chapter
        results.append(r)
    return results
