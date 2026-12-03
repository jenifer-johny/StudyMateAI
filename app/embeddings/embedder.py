"""
Embedder — wraps a Hugging Face sentence-transformer model via
LangChain's HuggingFaceEmbeddings so it can be used with FAISS.
"""
from __future__ import annotations

import logging
from typing import List

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

from app.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

_embedder: HuggingFaceEmbeddings | None = None


def get_embedder() -> HuggingFaceEmbeddings:
    """
    Return a singleton HuggingFaceEmbeddings instance.
    The model is downloaded on first call and cached locally by
    sentence-transformers.
    """
    global _embedder
    if _embedder is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("Embedding model loaded.")
    return _embedder


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Convenience wrapper — embed a list of raw strings."""
    return get_embedder().embed_documents(texts)
