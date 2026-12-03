"""
Document ingestion pipeline — single entry-point called by the Streamlit UI.
Orchestrates: load → chunk → embed → FAISS build → persist.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Dict, Any, Optional

from app.ingestion.pdf_loader import load_pdf
from app.chunking.chunker import chunk_pages
from app.vectorstore.faiss_store import get_store

logger = logging.getLogger(__name__)


def ingest_pdf(
    file_path: str | Path,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """
    Full ingestion pipeline for a single PDF.

    Args:
        file_path:         Path to the PDF file.
        progress_callback: Optional fn(message, fraction) for progress updates.

    Returns a summary dict:
        {
            "pages":   int,
            "chunks":  int,
            "source":  str,
            "elapsed": float,   # seconds
        }
    """
    def _progress(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)
        logger.info("[%.0f%%] %s", pct * 100, msg)

    start = time.time()

    _progress("📖 Loading PDF …", 0.1)
    pages = load_pdf(file_path)

    _progress(f"✂️  Chunking {len(pages)} pages …", 0.4)
    chunks = chunk_pages(pages)

    _progress(f"🔢 Building embeddings for {len(chunks)} chunks …", 0.6)
    store = get_store()
    store.build(chunks)

    _progress("💾 Saving vector store …", 0.9)
    store.save()

    elapsed = round(time.time() - start, 1)
    _progress("✅ Ingestion complete!", 1.0)

    return {
        "pages":   len(pages),
        "chunks":  len(chunks),
        "source":  Path(file_path).name,
        "elapsed": elapsed,
    }
