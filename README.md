# StudyMate AI — Your Personal AI Study Assistant

> Upload any PDF · Ask questions · Generate study material · Take quizzes — 100% local, no API keys required

---

## 📋 Table of Contents
1. [Features](#features)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Setup (Windows)](#setup-windows)
5. [Running the Application](#running-the-application)
6. [Environment Configuration](#environment-configuration)
7. [Switching LLM Providers](#switching-llm-providers)
8. [API Sample Requests](#api-sample-requests)
9. [Running Tests](#running-tests)
10. [Troubleshooting](#troubleshooting)
11. [Limitations](#limitations)

---

## Features

| Feature | Description |
|---------|-------------|
| 💬 **Ask Anything** | RAG-powered Q&A grounded in your uploaded PDF with page citations |
| ⚡ **Answer Styles** | Short / Medium / Long / Exam (with marks: 2, 5, 10, 15) |
| 📝 **Question Generator** | 2-mark, 10-mark, MCQ, easy/medium/hard, important, custom |
| 🧠 **Quiz Mode** | Interactive MCQ quiz with scoring and weak-topic tracking |
| 🃏 **Flashcards** | Flip-card study with Know/Review tracking and shuffle |
| 📓 **Notes & Tools** | 7 note types, Compare Topics, Explain Simply (3 levels) |
| 📊 **Revision** | Weak topic analytics and targeted revision notes |
| 📄 **Multi-document** | Upload and manage multiple PDFs, each persistently indexed |
| 🔒 **Fully Local** | No OpenAI key needed; runs on your machine |

---

## Architecture

```
User Browser (Streamlit UI)
        │
        ▼
┌─────────────────────────────┐
│  Streamlit Pages / Sidebar  │
│  main.py + pages/*.py       │
└──────────┬──────────────────┘
           │
    ┌──────▼───────────────────────────────────────┐
    │              Application Layer               │
    │                                              │
    │  app/pipeline.py   ← ingestion orchestrator  │
    │  app/rag/rag_chain.py  ← RAG + answer styles │
    │  app/generation/   ← questions / notes /     │
    │                       flashcards / summary   │
    │  app/quiz/         ← quiz engine             │
    └───────┬───────────────────────────┬──────────┘
            │                           │
   ┌────────▼────────┐         ┌────────▼────────────┐
   │   Vector Store  │         │    Language Model    │
   │  FAISS (local)  │         │  flan-t5-base (HF)  │
   │  data/vectorstore│        │  or Ollama / HF API │
   └─────────────────┘         └─────────────────────┘
            │
   ┌────────▼────────┐
   │   PDF Pipeline  │
   │  PyMuPDF → text │
   │  → clean        │
   │  → chunk        │
   │  → embed        │
   │  → FAISS index  │
   └─────────────────┘
```

### RAG Flow
1. User question → embed with `all-MiniLM-L6-v2`
2. FAISS similarity search → top-k relevant chunks
3. Chunks formatted with page/chapter metadata
4. Prompt built with style instruction (short/medium/long/exam)
5. LLM generates answer → returned with source citations

---

## Project Structure

```
rag project/
├── main.py                          # Dashboard (Streamlit entry point)
├── requirements.txt
├── .env.example                     # Copy to .env and configure
├── README.md
│
├── pages/
│   ├── 1_💬_Chat.py                 # Q&A with answer-style selector
│   ├── 2_📝_Question_Generator.py   # Study question generator
│   ├── 3_🧠_Quiz_Mode.py            # Interactive MCQ quiz
│   ├── 4_📊_Revision.py             # Weak topics & revision notes
│   ├── 5_🃏_Flashcards.py           # Flip-card flashcard study
│   └── 6_📓_Notes_and_Tools.py      # Notes, compare, explain simply
│
├── app/
│   ├── config.py                    # All config (env-var aware)
│   ├── pipeline.py                  # Ingestion orchestrator
│   │
│   ├── ingestion/
│   │   ├── pdf_loader.py            # PyMuPDF + pypdf fallback
│   │   └── text_cleaner.py          # PDF artefact removal
│   │
│   ├── chunking/
│   │   └── chunker.py               # RecursiveCharacterTextSplitter
│   │
│   ├── embeddings/
│   │   └── embedder.py              # HuggingFaceEmbeddings singleton
│   │
│   ├── vectorstore/
│   │   └── faiss_store.py           # FAISS wrapper + persistence
│   │
│   ├── llm/
│   │   └── local_llm.py             # HF pipeline / Ollama / HF API
│   │
│   ├── rag/
│   │   └── rag_chain.py             # RAG + style control + citations
│   │
│   ├── generation/
│   │   ├── question_generator.py    # 2-mark, 10-mark, MCQ, summary…
│   │   ├── flashcard_generator.py   # Flashcard Q&A pairs
│   │   └── notes_generator.py       # Notes, compare, explain simply
│   │
│   └── quiz/
│       └── quiz_engine.py           # MCQ quiz session + weak topics
│
├── ui/
│   └── components/
│       └── sidebar.py               # Shared sidebar + doc registry
│
├── tests/
│   ├── conftest.py
│   └── test_studymate.py            # Full test suite (80+ tests)
│
└── data/                            # Auto-created — gitignore this
    ├── uploads/                     # Uploaded PDF files
    ├── vectorstore/                 # FAISS index + metadata
    └── quiz/                        # Quiz sessions + weak topics
```

---

## Setup (Windows)

### Prerequisites
- Python 3.10 or later
- pip
- Git (optional)
- At least 2 GB free RAM (4 GB recommended for flan-t5-base)

### Step 1: Create and activate a virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 2: Install dependencies
```powershell
pip install -r requirements.txt
```

> **Note:** PyTorch CPU install is about 900 MB. The first run also downloads:
> - `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) — embedding model
> - `google/flan-t5-base` (~250 MB) — language model

### Step 3: Configure environment (optional)
```powershell
copy .env.example .env
# Edit .env with Notepad or VS Code to change models or enable Ollama
```

---

## Running the Application

```powershell
# Activate virtual environment first
venv\Scripts\activate

# Start the app
streamlit run main.py
```

The app opens at **http://localhost:8501**

**First-time startup:** Model weights download automatically on the first question. This takes 1–5 minutes depending on internet speed. Subsequent starts use cached weights.

---

## Environment Configuration

All settings in `.env.example` can be overridden. Key options:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODEL_NAME` | `google/flan-t5-base` | Local HuggingFace model |
| `LLM_MAX_NEW_TOKENS` | `256` | Max tokens generated |
| `LLM_TEMPERATURE` | `0.7` | Generation randomness (0 = deterministic) |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlapping characters between chunks |
| `TOP_K_DOCS` | `5` | Chunks retrieved per query |
| `USE_OLLAMA` | `false` | Enable Ollama integration |
| `USE_HF_API` | `false` | Enable HuggingFace Inference API |

---

## Switching LLM Providers

### Option A: Larger local model (better quality)
In `.env`:
```
LLM_MODEL_NAME=google/flan-t5-large
LLM_MAX_NEW_TOKENS=512
```
Requires ~800 MB RAM additional.

### Option B: Ollama (best quality, more RAM)
1. Install Ollama from https://ollama.com
2. Pull a model: `ollama pull mistral`
3. In `.env`:
```
USE_OLLAMA=true
OLLAMA_MODEL=mistral
OLLAMA_BASE_URL=http://localhost:11434
```
Requires ~4–8 GB RAM for Mistral 7B.

### Option C: HuggingFace Inference API (cloud, free tier)
1. Create account at https://huggingface.co
2. Get token at https://huggingface.co/settings/tokens
3. In `.env`:
```
USE_HF_API=true
HF_API_TOKEN=hf_your_token_here
HF_API_MODEL=google/flan-t5-large
```
> Free tier has rate limits. See https://huggingface.co/pricing for details.

---

## API Sample Requests

The application uses Streamlit (not a REST API), but here are equivalent requests showing the internal function signatures:

### Upload and ingest a PDF
```python
from app.pipeline import ingest_pdf
summary = ingest_pdf("path/to/notes.pdf")
# Returns: {"pages": 45, "chunks": 312, "source": "notes.pdf", "elapsed": 18.3}
```

### Ask a question (RAG)
```python
from app.rag.rag_chain import rag_answer
result = rag_answer(
    question="What is backpropagation?",
    answer_style="long",      # short | medium | long | exam
    marks=10,                 # for exam style
)
# Returns: {"answer": "...", "sources": ["📄 notes.pdf — Page 18"], "chunks": [...]}
```

### Generate questions
```python
from app.generation.question_generator import generate
result = generate(
    question_type="mcq",      # two_mark | long_answer | mcq | summary | ...
    topic="neural networks",
    num_questions=5,
)
```

### Generate flashcards
```python
from app.generation.flashcard_generator import generate_flashcards
result = generate_flashcards(topic="deep learning", card_type="concept", num_cards=10)
# Returns: {"cards": [{"front": "...", "back": "...", "source": "...", "page": 5}], ...}
```

### Generate notes
```python
from app.generation.notes_generator import generate_notes, compare_topics, explain_simply
notes   = generate_notes(topic="CNN", note_type="revision_sheet")
compare = compare_topics("CNN", "RNN")
explain = explain_simply("gradient descent", level="beginner")
```

---

## Running Tests

```powershell
# Run all tests
pytest tests/ -v

# Run a specific test class
pytest tests/test_studymate.py::TestRAGChain -v

# Run with short tracebacks
pytest tests/ -v --tb=short

# Run without network (skip tests needing actual PDF creation)
pytest tests/ -v -k "not TestPDFLoader"
```

Tests use mocked LLM responses so **no model download is needed** to run the test suite.

---

## Troubleshooting

### "No module named 'fitz'"
```powershell
pip install pymupdf
```

### "No module named 'faiss'"
```powershell
pip install faiss-cpu
```

### Model download fails / slow
- Ensure internet connection during first run
- Models cache to `~/.cache/huggingface/hub/`
- To pre-download: `python -c "from app.embeddings.embedder import get_embedder; get_embedder()"`

### Out of memory during model load
1. Use a smaller model: set `LLM_MODEL_NAME=google/flan-t5-base` in `.env`
2. Close other applications
3. Use Ollama with a quantized model instead

### "Vector store is empty" after restart
- The FAISS index persists in `data/vectorstore/`
- If the folder was deleted, re-upload and reprocess your PDF

### Quiz questions look malformed
- The small flan-t5-base model sometimes produces imperfect MCQ format
- Upgrade to `google/flan-t5-large` or enable Ollama for better quality

### Streamlit shows blank page
```powershell
streamlit cache clear
streamlit run main.py
```

---

## Limitations

| Limitation | Workaround |
|-----------|------------|
| **flan-t5-base max 512 tokens** | Context is trimmed; use a larger model for longer answers |
| **No scanned PDF OCR** | PyMuPDF handles text PDFs; install Tesseract + pytesseract for OCR |
| **Single FAISS index** | All docs share one index; rebuild index when switching primary docs |
| **No streaming responses** | flan-t5 doesn't stream; Ollama integration enables streaming |
| **English-only** | Models work best with English text |
| **Quiz parsing depends on LLM format** | Small models may produce imperfect MCQ format; upgrade model for reliability |
| **Answer quality proportional to model size** | flan-t5-base is fast but limited; use flan-t5-xl or Ollama Mistral for better answers |
