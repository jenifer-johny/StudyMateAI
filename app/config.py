"""
Central configuration for StudyMate AI.
All model names, paths, and hyperparameters are defined here.
Values can be overridden via environment variables (copy .env.example to .env).
"""
import os
from pathlib import Path

# ── Load .env file if present ─────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv is optional

# ── Project Root ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ── Data Directories ──────────────────────────────────────────────────────────
DATA_DIR        = BASE_DIR / "data"
UPLOADS_DIR     = DATA_DIR / "uploads"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
QUIZ_DATA_DIR   = DATA_DIR / "quiz"

for _d in [UPLOADS_DIR, VECTORSTORE_DIR, QUIZ_DATA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Embedding Model ───────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# ── Local LLM ─────────────────────────────────────────────────────────────────
# Options (ordered by size / quality):
#   "google/flan-t5-base"   (~250 MB)  – fast, decent quality
#   "google/flan-t5-large"  (~800 MB)  – better quality
#   "google/flan-t5-xl"     (~3 GB)    – high quality, needs ≥8 GB RAM
#   "declare-lab/flan-alpaca-base"     – instruction-tuned on Alpaca
LLM_MODEL_NAME     = os.getenv("LLM_MODEL_NAME", "google/flan-t5-large")
LLM_MAX_NEW_TOKENS = int(os.getenv("LLM_MAX_NEW_TOKENS", "512"))
LLM_TEMPERATURE    = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_DO_SAMPLE      = LLM_TEMPERATURE > 0

# ── Ollama (optional) ─────────────────────────────────────────────────────────
USE_OLLAMA     = os.getenv("USE_OLLAMA", "false").lower() == "true"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL", "mistral")

# ── HuggingFace Inference API (optional) ──────────────────────────────────────
USE_HF_API   = os.getenv("USE_HF_API", "false").lower() == "true"
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
HF_API_MODEL = os.getenv("HF_API_MODEL", "google/flan-t5-large")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", "800"))    # characters
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_DOCS = int(os.getenv("TOP_K_DOCS", "5"))

# ── Upload limits ─────────────────────────────────────────────────────────────
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

# ── Quiz / Analytics ──────────────────────────────────────────────────────────
QUIZ_SESSION_FILE = QUIZ_DATA_DIR / "session.json"
WEAK_TOPICS_FILE  = QUIZ_DATA_DIR / "weak_topics.json"

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
