"""
Local LLM provider — supports:
  1. HuggingFace pipeline (default, no API key required)
  2. Ollama local server (set USE_OLLAMA=true in .env)
  3. HuggingFace Inference API (set USE_HF_API=true in .env)

The pipeline is cached in-process; first call loads the model weights.
"""
from __future__ import annotations

import logging
from typing import Optional, Any

from app.config import (
    LLM_MODEL_NAME,
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_DO_SAMPLE,
    USE_OLLAMA,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    USE_HF_API,
    HF_API_TOKEN,
    HF_API_MODEL,
)

logger = logging.getLogger(__name__)

_llm: Optional[Any] = None


def get_llm() -> Any:
    """
    Return a singleton LangChain-compatible LLM.
    Priority: Ollama → HF API → Local HF pipeline
    """
    global _llm
    if _llm is not None:
        return _llm

    if USE_OLLAMA:
        _llm = _load_ollama()
    elif USE_HF_API:
        _llm = _load_hf_api()
    else:
        _llm = _load_local_hf()

    return _llm


def _load_ollama() -> Any:
    """
    Load an Ollama-hosted LLM.
    Requires Ollama running locally: https://ollama.com
    Pull the model first: ollama pull mistral
    """
    try:
        from langchain_community.llms import Ollama
        logger.info("Loading Ollama LLM: %s at %s", OLLAMA_MODEL, OLLAMA_BASE_URL)
        llm = Ollama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=LLM_TEMPERATURE,
        )
        # Quick connectivity test
        llm.invoke("Say OK")
        logger.info("Ollama LLM ready.")
        return llm
    except Exception as exc:
        logger.error(
            "Ollama unavailable (%s). Falling back to local HuggingFace pipeline.", exc
        )
        return _load_local_hf()


def _load_hf_api() -> Any:
    """
    Load a HuggingFace Inference API endpoint.
    Requires HF_API_TOKEN in .env.
    Free tier has rate limits — see https://huggingface.co/pricing
    """
    if not HF_API_TOKEN:
        logger.warning("HF_API_TOKEN not set. Falling back to local HF pipeline.")
        return _load_local_hf()

    try:
        from langchain_huggingface import HuggingFaceEndpoint
        logger.info("Loading HuggingFace API model: %s", HF_API_MODEL)
        llm = HuggingFaceEndpoint(
            repo_id=HF_API_MODEL,
            huggingfacehub_api_token=HF_API_TOKEN,
            task="text2text-generation",
            max_new_tokens=LLM_MAX_NEW_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
        logger.info("HuggingFace API LLM ready.")
        return llm
    except Exception as exc:
        logger.error(
            "HuggingFace API failed (%s). Falling back to local pipeline.", exc
        )
        return _load_local_hf()


def _load_local_hf() -> Any:
    """
    Load a local HuggingFace model via the transformers pipeline.
    Downloads model weights on first call (~250 MB for flan-t5-base).
    """
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

    try:
        from langchain_huggingface import HuggingFacePipeline
    except ImportError:
        from langchain_community.llms import HuggingFacePipeline  # type: ignore

    logger.info("Loading local LLM: %s", LLM_MODEL_NAME)
    device = 0 if torch.cuda.is_available() else -1
    logger.info("Inference device: %s", "GPU" if device == 0 else "CPU")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    tokenizer.model_max_length = 1024  # accommodate larger contexts for flan-t5-large

    model = AutoModelForSeq2SeqLM.from_pretrained(
        LLM_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )

    pipe = pipeline(
        task="text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=LLM_MAX_NEW_TOKENS,
        temperature=LLM_TEMPERATURE,
        do_sample=LLM_DO_SAMPLE,
        device=device,
        truncation=True,
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    logger.info("Local LLM ready.")
    return llm


def reset_llm() -> None:
    """Force the LLM singleton to reload on next call (picks up config changes)."""
    global _llm
    _llm = None
    logger.info("LLM singleton cleared — will reload on next call.")


def get_llm_info() -> dict:
    """Return a human-readable description of the active LLM configuration."""
    if USE_OLLAMA:
        return {"provider": "Ollama", "model": OLLAMA_MODEL, "url": OLLAMA_BASE_URL}
    elif USE_HF_API:
        return {"provider": "HuggingFace API", "model": HF_API_MODEL}
    else:
        return {"provider": "Local HuggingFace", "model": LLM_MODEL_NAME}
