"""
PDF Loader — extracts text with page number, chapter, and section metadata
using PyMuPDF (fitz). Falls back to pypdf if fitz is unavailable.
"""
from __future__ import annotations

import re
import logging
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ── Metadata helpers ──────────────────────────────────────────────────────────

_CHAPTER_RE  = re.compile(
    r"^(chapter\s+\d+|unit\s+\d+|section\s+\d+[\.\d]*)", re.IGNORECASE
)
_HEADING_RE  = re.compile(r"^([A-Z][A-Z\s\d]{4,})\s*$")   # ALL-CAPS headings


def _detect_chapter_section(text_block: str) -> Dict[str, str]:
    """
    Scan the first few lines of a block for chapter / section markers.
    Returns a dict with 'chapter' and 'section' keys (may be empty strings).
    """
    chapter = section = ""
    for line in text_block.splitlines()[:10]:
        line = line.strip()
        if not line:
            continue
        m = _CHAPTER_RE.match(line)
        if m:
            chapter = line
            continue
        if _HEADING_RE.match(line) and len(line) < 80:
            section = line
    return {"chapter": chapter, "section": section}


# ── Main loader ───────────────────────────────────────────────────────────────

def load_pdf(file_path: str | Path) -> List[Dict[str, Any]]:
    """
    Load a PDF and return a list of page dicts:
        {
            "page_number": int,
            "text":        str,
            "chapter":     str,
            "section":     str,
            "source":      str,   # file name
        }

    Uses PyMuPDF (fitz) when available for better text extraction;
    falls back to pypdf otherwise.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    logger.info("Loading PDF: %s", file_path.name)

    try:
        return _load_with_fitz(file_path)
    except ImportError:
        logger.warning("PyMuPDF not found — falling back to pypdf")
        return _load_with_pypdf(file_path)


def _load_with_fitz(file_path: Path) -> List[Dict[str, Any]]:
    import pymupdf as fitz  # PyMuPDF 1.24+ preferred API

    pages: List[Dict[str, Any]] = []
    doc = fitz.open(str(file_path))

    current_chapter = ""
    current_section = ""

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        if not raw_text.strip():
            continue

        meta = _detect_chapter_section(raw_text)
        if meta["chapter"]:
            current_chapter = meta["chapter"]
        if meta["section"]:
            current_section = meta["section"]

        pages.append(
            {
                "page_number": page_num,
                "text": raw_text,
                "chapter": current_chapter,
                "section": current_section,
                "source": file_path.name,
            }
        )

    doc.close()
    logger.info("Extracted %d pages (fitz)", len(pages))
    return pages


def _load_with_pypdf(file_path: Path) -> List[Dict[str, Any]]:
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    pages: List[Dict[str, Any]] = []

    current_chapter = ""
    current_section = ""

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        if not raw_text.strip():
            continue

        meta = _detect_chapter_section(raw_text)
        if meta["chapter"]:
            current_chapter = meta["chapter"]
        if meta["section"]:
            current_section = meta["section"]

        pages.append(
            {
                "page_number": page_num,
                "text": raw_text,
                "chapter": current_chapter,
                "section": current_section,
                "source": file_path.name,
            }
        )

    logger.info("Extracted %d pages (pypdf)", len(pages))
    return pages
