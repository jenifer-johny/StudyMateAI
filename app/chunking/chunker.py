"""
Document chunker — splits cleaned page text into overlapping chunks
while preserving page / chapter / section metadata.
"""
from __future__ import annotations

import logging
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.ingestion.text_cleaner import clean_text

logger = logging.getLogger(__name__)


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Accept the list of page dicts produced by the PDF loader and return
    a flat list of chunk dicts:
        {
            "text":        str,
            "page_number": int,
            "chapter":     str,
            "section":     str,
            "source":      str,
            "chunk_id":    int,   # sequential index across the document
        }
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    for page in pages:
        cleaned = clean_text(page["text"])
        if not cleaned:
            continue

        sub_chunks = splitter.split_text(cleaned)
        for sub in sub_chunks:
            if not sub.strip():
                continue
            chunks.append(
                {
                    "text":        sub.strip(),
                    "page_number": page["page_number"],
                    "chapter":     page.get("chapter", ""),
                    "section":     page.get("section", ""),
                    "source":      page.get("source", ""),
                    "chunk_id":    chunk_id,
                }
            )
            chunk_id += 1

    logger.info("Created %d chunks from %d pages", len(chunks), len(pages))
    return chunks
