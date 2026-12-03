"""
Notes & Revision Sheet Generator — creates structured study notes from
retrieved document chunks.

Modes:
  • quick_notes     — bullet-point key facts
  • detailed_notes  — topic headings + explanations
  • key_definitions — list of terms and their definitions
  • formulas        — important formulas and equations
  • comparison      — comparison table between topics
  • revision_sheet  — comprehensive revision sheet
  • mind_map_text   — text-based mind map outline
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.vectorstore.faiss_store import get_store
from app.llm.local_llm import get_llm

logger = logging.getLogger(__name__)

_CHUNK_LIMIT = 500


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
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


_PROMPTS: Dict[str, str] = {
    "quick_notes": (
        "Text:\n{chunk}\n\n"
        "Write 3-5 key bullet points summarising the most important facts from this text.\n\n"
        "Key Points:\n•"
    ),
    "detailed_notes": (
        "Text:\n{chunk}\n\n"
        "Write detailed study notes for this section. Include the main topic, explanation, "
        "key terms, and any important details.\n\n"
        "Notes:"
    ),
    "key_definitions": (
        "Text:\n{chunk}\n\n"
        "List the key terms and their definitions from this text.\n\n"
        "Definitions:"
    ),
    "formulas": (
        "Text:\n{chunk}\n\n"
        "List all formulas, equations, or mathematical expressions from this text "
        "with brief explanations.\n\n"
        "Formulas:"
    ),
    "comparison": (
        "Text:\n{chunk}\n\n"
        "Create a comparison between the key concepts in this text. "
        "Show differences and similarities.\n\n"
        "Comparison:"
    ),
    "revision_sheet": (
        "Text:\n{chunk}\n\n"
        "Create a revision sheet section for this content. Include: topic heading, "
        "key points, definitions, important facts to remember.\n\n"
        "Revision Sheet Section:"
    ),
    "mind_map_text": (
        "Text:\n{chunk}\n\n"
        "Create a text-based outline/mind map of the key concepts in this text. "
        "Use indentation to show hierarchy.\n\n"
        "Outline:"
    ),
}


def generate_notes(
    topic: str = "main topics",
    note_type: str = "quick_notes",
    top_k: int = 8,
) -> Dict[str, Any]:
    """
    Generate structured notes from the document.

    Returns:
        {
            "content":  str,   # full notes as text
            "sections": List[{"heading": str, "body": str}],
            "sources":  List[str],
            "type":     str,
        }
    """
    store = get_store()
    if not store.is_ready:
        return {
            "content":  "⚠️ No document loaded.",
            "sections": [],
            "sources":  [],
            "type":     note_type,
        }

    chunks = store.search(topic, top_k=top_k)
    if not chunks:
        return {
            "content":  f"⚠️ No content found for '{topic}'.",
            "sections": [],
            "sources":  [],
            "type":     note_type,
        }

    prompt_tpl = _PROMPTS.get(note_type, _PROMPTS["quick_notes"])
    sections: List[Dict[str, str]] = []
    all_parts: List[str] = []

    for i, chunk in enumerate(chunks):
        chunk_text = chunk["text"][:_CHUNK_LIMIT]
        prompt = prompt_tpl.format(chunk=chunk_text)
        output = _call_llm(prompt)
        if not output:
            continue

        # Create a section heading from chapter/page info
        heading = chunk.get("chapter", "") or f"Page {chunk['page_number']}"

        # Prefix bullet point if quick_notes (LLM starts after "•")
        if note_type == "quick_notes" and not output.startswith("•"):
            output = "• " + output

        sections.append({"heading": heading, "body": output})
        all_parts.append(f"**{heading}**\n\n{output}")

    content = "\n\n" + ("\n\n---\n\n").join(all_parts) if all_parts else "⚠️ Generation failed."

    return {
        "content":  content,
        "sections": sections,
        "sources":  _build_sources(chunks),
        "type":     note_type,
    }


def compare_topics(
    topic_a: str,
    topic_b: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Compare two topics using retrieved chunks from the document.
    Returns a markdown table when possible.
    """
    store = get_store()
    if not store.is_ready:
        return {"content": "⚠️ No document loaded.", "sources": []}

    # Retrieve chunks for each topic
    query = f"difference between {topic_a} and {topic_b}"
    chunks = store.search(query, top_k=top_k)

    if not chunks:
        return {
            "content": f"⚠️ No content found comparing {topic_a} and {topic_b}.",
            "sources": [],
        }

    combined = "\n\n".join(c["text"][:400] for c in chunks[:4])[:1_200]

    prompt = (
        f"Text:\n{combined}\n\n"
        f"Create a comparison between '{topic_a}' and '{topic_b}' "
        f"based on the text above. Present as a clear comparison with key differences.\n\n"
        f"Comparison:"
    )
    output = _call_llm(prompt)

    return {
        "content": output or f"⚠️ Could not generate comparison for {topic_a} vs {topic_b}.",
        "sources": _build_sources(chunks),
    }


def explain_simply(
    topic: str,
    level: str = "beginner",
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Explain a concept at a specified complexity level.

    level: 'beginner' | 'intermediate' | 'advanced'
    """
    level_instructions = {
        "beginner": (
            "Explain this as if to a complete beginner with no prior knowledge. "
            "Use very simple language, everyday analogies, and relatable examples."
        ),
        "intermediate": (
            "Explain this for someone with basic background knowledge. "
            "Include the key mechanisms and moderate technical detail."
        ),
        "advanced": (
            "Provide a technical, in-depth explanation suitable for an advanced student "
            "or professional. Include precise terminology, underlying principles, and nuance."
        ),
    }

    store = get_store()
    if not store.is_ready:
        return {"content": "⚠️ No document loaded.", "sources": []}

    chunks = store.search(topic, top_k=top_k)
    if not chunks:
        return {
            "content": f"⚠️ No content found for '{topic}'.",
            "sources": [],
        }

    combined = "\n\n".join(c["text"][:400] for c in chunks[:4])[:1_200]
    instruction = level_instructions.get(level, level_instructions["beginner"])

    prompt = (
        f"Text:\n{combined}\n\n"
        f"{instruction}\n\n"
        f"Explain '{topic}' based on the text above.\n\n"
        f"Explanation:"
    )
    output = _call_llm(prompt)

    return {
        "content": output or f"⚠️ Could not generate explanation for '{topic}'.",
        "sources": _build_sources(chunks),
        "level":   level,
    }
