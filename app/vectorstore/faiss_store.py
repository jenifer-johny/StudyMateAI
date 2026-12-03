"""
FAISS vector-store wrapper.

Supports:
  • Building a new index from chunks
  • Persisting / loading an index to / from disk
  • Similarity search with metadata
"""
from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.config import VECTORSTORE_DIR, TOP_K_DOCS
from app.embeddings.embedder import get_embedder

logger = logging.getLogger(__name__)

# ── File names inside VECTORSTORE_DIR ────────────────────────────────────────
_INDEX_FILE    = "faiss.index"
_METADATA_FILE = "metadata.json"


class FAISSStore:
    """
    Thin wrapper around a flat FAISS index with a parallel metadata list.
    """

    def __init__(self) -> None:
        self._index: Optional[faiss.IndexFlatIP] = None  # inner-product (cosine on normalised vecs)
        self._metadata: List[Dict[str, Any]] = []
        self._embedder = get_embedder()

    # ── Build ─────────────────────────────────────────────────────────────────

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Embed all chunk texts and build a new FAISS index.
        ``chunks`` must be the list produced by ``chunker.chunk_pages``.
        """
        texts = [c["text"] for c in chunks]
        logger.info("Embedding %d chunks …", len(texts))
        vectors = np.array(self._embedder.embed_documents(texts), dtype="float32")

        dim = vectors.shape[1]
        self._index = faiss.IndexFlatIP(dim)  # cosine (vectors are normalised)
        self._index.add(vectors)
        self._metadata = chunks
        logger.info("FAISS index built with %d vectors (dim=%d)", len(texts), dim)

    # ── Persist / Load ────────────────────────────────────────────────────────

    def save(self, directory: Path = VECTORSTORE_DIR) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / _INDEX_FILE))
        with open(directory / _METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)
        logger.info("Vector store saved to %s", directory)

    def load(self, directory: Path = VECTORSTORE_DIR) -> bool:
        """
        Load a previously saved index.  Returns True on success.
        """
        directory = Path(directory)
        idx_path  = directory / _INDEX_FILE
        meta_path = directory / _METADATA_FILE
        if not idx_path.exists() or not meta_path.exists():
            return False
        self._index = faiss.read_index(str(idx_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            self._metadata = json.load(f)
        logger.info(
            "Vector store loaded: %d vectors from %s",
            self._index.ntotal,
            directory,
        )
        return True

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self, query: str, top_k: int = TOP_K_DOCS
    ) -> List[Dict[str, Any]]:
        """
        Return the top-k most relevant chunks for *query*.
        Each result dict is a copy of the original chunk dict with an
        extra 'score' key (cosine similarity, 0–1).
        """
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError("Vector store is empty — build or load it first.")

        vec = np.array(
            [self._embedder.embed_query(query)], dtype="float32"
        )
        scores, indices = self._index.search(vec, top_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = dict(self._metadata[idx])
            chunk["score"] = float(score)
            results.append(chunk)

        return results

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        return self._index is not None and self._index.ntotal > 0

    @property
    def num_chunks(self) -> int:
        return self._index.ntotal if self._index else 0


# ── Module-level singleton (used by Streamlit pages) ─────────────────────────
_store: Optional[FAISSStore] = None


def get_store() -> FAISSStore:
    global _store
    if _store is None:
        _store = FAISSStore()
    return _store
