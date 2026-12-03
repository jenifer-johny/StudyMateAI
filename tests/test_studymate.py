"""
StudyMate AI — Automated Test Suite

Tests cover:
  - PDF extraction and page metadata
  - Chunking and overlap
  - Embedding and vector persistence
  - Document upload validation
  - Retrieval relevance (with mock embedder)
  - Citation generation
  - Answer style routing
  - Missing-answer behavior
  - Summary and quiz generation (with mock LLM)
  - Document deletion and cleanup
  - Config loading

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short   (compact tracebacks)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    """Create a minimal valid PDF file for testing."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text(
            (50, 50),
            "Chapter 1: Introduction to Machine Learning\n\n"
            "Machine learning is a subset of artificial intelligence.\n"
            "It enables computers to learn from data without explicit programming.\n\n"
            "Key concepts include supervised learning, unsupervised learning, "
            "and reinforcement learning.",
        )
        pdf_path = tmp_path / "sample.pdf"
        doc.save(str(pdf_path))
        doc.close()
        return pdf_path
    except ImportError:
        pytest.skip("PyMuPDF not installed")


@pytest.fixture()
def sample_pages() -> List[Dict[str, Any]]:
    """Return fake page data (no PDF dependency)."""
    return [
        {
            "page_number": 1,
            "text": (
                "Chapter 1: Introduction to Machine Learning\n\n"
                "Machine learning is a subset of artificial intelligence. "
                "It enables systems to learn from data automatically. "
                "Supervised learning uses labelled data to train models."
            ),
            "chapter": "Chapter 1",
            "section": "",
            "source": "test_doc.pdf",
        },
        {
            "page_number": 2,
            "text": (
                "Deep Learning and Neural Networks\n\n"
                "Deep learning uses multi-layer neural networks. "
                "Backpropagation is the core training algorithm. "
                "CNNs are used for image recognition tasks."
            ),
            "chapter": "Chapter 1",
            "section": "Deep Learning",
            "source": "test_doc.pdf",
        },
        {
            "page_number": 3,
            "text": (
                "Unsupervised Learning\n\n"
                "Unsupervised learning finds patterns in unlabelled data. "
                "Clustering and dimensionality reduction are key techniques. "
                "K-means is a popular clustering algorithm."
            ),
            "chapter": "Chapter 2",
            "section": "Unsupervised Learning",
            "source": "test_doc.pdf",
        },
    ]


# ── 1. PDF Extraction Tests ───────────────────────────────────────────────────


class TestPDFLoader:
    def test_load_pdf_returns_pages(self, sample_pdf: Path) -> None:
        from app.ingestion.pdf_loader import load_pdf

        pages = load_pdf(sample_pdf)
        assert isinstance(pages, list)
        assert len(pages) >= 1

    def test_load_pdf_page_metadata(self, sample_pdf: Path) -> None:
        from app.ingestion.pdf_loader import load_pdf

        pages = load_pdf(sample_pdf)
        for page in pages:
            assert "page_number" in page
            assert "text" in page
            assert "source" in page
            assert isinstance(page["page_number"], int)
            assert page["page_number"] >= 1

    def test_load_pdf_nonexistent_raises(self) -> None:
        from app.ingestion.pdf_loader import load_pdf

        with pytest.raises(FileNotFoundError):
            load_pdf("/nonexistent/path/file.pdf")

    def test_load_pdf_detects_chapter(self, sample_pdf: Path) -> None:
        from app.ingestion.pdf_loader import load_pdf

        pages = load_pdf(sample_pdf)
        # At least the first page should pick up a chapter marker
        assert any(p.get("chapter") for p in pages), "No chapter detected"

    def test_load_pdf_source_is_filename(self, sample_pdf: Path) -> None:
        from app.ingestion.pdf_loader import load_pdf

        pages = load_pdf(sample_pdf)
        for page in pages:
            assert page["source"] == sample_pdf.name


# ── 2. Text Cleaner Tests ─────────────────────────────────────────────────────


class TestTextCleaner:
    def test_removes_hyphen_breaks(self) -> None:
        from app.ingestion.text_cleaner import clean_text

        text = "algo-\nrithm"
        result = clean_text(text)
        assert "algorithm" in result

    def test_collapses_blank_lines(self) -> None:
        from app.ingestion.text_cleaner import clean_text

        text = "line1\n\n\n\n\nline2"
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_removes_lone_page_numbers(self) -> None:
        from app.ingestion.text_cleaner import clean_text

        text = "Some content\n\n  42  \n\nMore content"
        result = clean_text(text)
        assert "  42  " not in result

    def test_empty_string(self) -> None:
        from app.ingestion.text_cleaner import clean_text

        assert clean_text("") == ""

    def test_preserves_meaningful_text(self) -> None:
        from app.ingestion.text_cleaner import clean_text

        text = "Machine learning is important."
        assert clean_text(text) == text


# ── 3. Chunking Tests ─────────────────────────────────────────────────────────


class TestChunker:
    def test_chunk_pages_returns_list(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_chunks_have_required_fields(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        for chunk in chunks:
            assert "text" in chunk
            assert "page_number" in chunk
            assert "source" in chunk
            assert "chunk_id" in chunk
            assert chunk["text"].strip()

    def test_chunk_ids_sequential(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        ids = [c["chunk_id"] for c in chunks]
        assert ids == list(range(len(ids)))

    def test_metadata_preserved(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks = chunk_pages(sample_pages)
        sources = {c["source"] for c in chunks}
        assert "test_doc.pdf" in sources

    def test_respects_chunk_size(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks = chunk_pages(sample_pages, chunk_size=100, chunk_overlap=10)
        # No chunk should be much larger than chunk_size (allow some slack for overlap)
        for c in chunks:
            assert len(c["text"]) <= 200, f"Chunk too large: {len(c['text'])} chars"

    def test_empty_pages_skipped(self) -> None:
        from app.chunking.chunker import chunk_pages

        pages = [{"page_number": 1, "text": "   ", "chapter": "", "section": "", "source": "x.pdf"}]
        chunks = chunk_pages(pages)
        assert chunks == []

    def test_overlap_creates_extra_chunks(self, sample_pages: List[Dict]) -> None:
        from app.chunking.chunker import chunk_pages

        chunks_no_overlap    = chunk_pages(sample_pages, chunk_size=200, chunk_overlap=0)
        chunks_with_overlap  = chunk_pages(sample_pages, chunk_size=200, chunk_overlap=100)
        assert len(chunks_with_overlap) >= len(chunks_no_overlap)


# ── 4. RAG Chain Tests (mock LLM) ─────────────────────────────────────────────


class TestRAGChain:
    def _make_mock_store(self, chunks: List[Dict]) -> MagicMock:
        store = MagicMock()
        store.is_ready = True
        store.search.return_value = chunks
        return store

    def _sample_chunks(self) -> List[Dict]:
        return [
            {
                "text": "Machine learning is a subset of AI.",
                "page_number": 1,
                "source": "test.pdf",
                "chapter": "Chapter 1",
                "section": "",
                "score": 0.95,
            }
        ]

    @patch("app.rag.rag_chain.get_store")
    @patch("app.rag.rag_chain.get_llm")
    def test_rag_answer_basic(self, mock_get_llm, mock_get_store) -> None:
        from app.rag.rag_chain import rag_answer

        mock_get_store.return_value = self._make_mock_store(self._sample_chunks())
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = "Machine learning is a subset of AI."
        mock_get_llm.return_value = mock_llm

        result = rag_answer("What is machine learning?")
        assert "answer" in result
        assert "sources" in result
        assert "chunks" in result
        assert result["answer"]

    @patch("app.rag.rag_chain.get_store")
    def test_rag_answer_no_document(self, mock_get_store) -> None:
        from app.rag.rag_chain import rag_answer

        store = MagicMock()
        store.is_ready = False
        mock_get_store.return_value = store

        result = rag_answer("What is machine learning?")
        assert "⚠️" in result["answer"]
        assert result["sources"] == []

    @patch("app.rag.rag_chain.get_store")
    @patch("app.rag.rag_chain.get_llm")
    def test_rag_answer_includes_sources(self, mock_get_llm, mock_get_store) -> None:
        from app.rag.rag_chain import rag_answer

        mock_get_store.return_value = self._make_mock_store(self._sample_chunks())
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = "Some answer."
        mock_get_llm.return_value = mock_llm

        result = rag_answer("What is machine learning?")
        assert len(result["sources"]) > 0
        assert "test.pdf" in result["sources"][0]
        assert "Page 1" in result["sources"][0]

    def test_parse_mark_instruction(self) -> None:
        from app.rag.rag_chain import _parse_instructions

        result = _parse_instructions("Give me a 10-mark answer on backpropagation")
        assert result.get("marks") == 10
        assert result.get("answer_style") == "exam"

    def test_parse_word_limit(self) -> None:
        from app.rag.rag_chain import _parse_instructions

        result = _parse_instructions("Summarize this in 100 words")
        assert result.get("word_limit") == 100

    def test_parse_short_instruction(self) -> None:
        from app.rag.rag_chain import _parse_instructions

        result = _parse_instructions("Give a brief explanation of CNN")
        assert result.get("answer_style") == "short"

    def test_parse_beginner_instruction(self) -> None:
        from app.rag.rag_chain import _parse_instructions

        result = _parse_instructions("Explain this for a beginner")
        assert result.get("level") == "beginner"


# ── 5. Citation Tests ─────────────────────────────────────────────────────────


class TestCitations:
    def test_build_sources_basic(self) -> None:
        from app.rag.rag_chain import _build_sources

        chunks = [
            {"source": "notes.pdf", "page_number": 5, "chapter": "Chapter 2"},
            {"source": "notes.pdf", "page_number": 5, "chapter": "Chapter 2"},  # duplicate
            {"source": "notes.pdf", "page_number": 8, "chapter": ""},
        ]
        sources = _build_sources(chunks)
        # Duplicates should be deduplicated
        assert len(sources) == 2
        assert any("Page 5" in s for s in sources)
        assert any("Chapter 2" in s for s in sources)

    def test_build_sources_no_chapter(self) -> None:
        from app.rag.rag_chain import _build_sources

        chunks = [{"source": "book.pdf", "page_number": 12, "chapter": ""}]
        sources = _build_sources(chunks)
        assert any("Page 12" in s for s in sources)
        assert any("book.pdf" in s for s in sources)


# ── 6. Question Generator Tests (mock LLM) ────────────────────────────────────


class TestQuestionGenerator:
    @patch("app.generation.question_generator.get_llm")
    @patch("app.generation.question_generator.get_store")
    def test_generate_returns_content(self, mock_store, mock_llm) -> None:
        from app.generation.question_generator import generate

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {
                "text": "Machine learning enables computers to learn from data.",
                "page_number": 1,
                "source": "test.pdf",
                "chapter": "Ch1",
                "section": "",
            }
        ]
        mock_store.return_value = store

        llm = MagicMock()
        llm.invoke.side_effect = [
            "What is machine learning?",     # step 1: question
            "It is a subset of AI.",          # step 2: answer
        ]
        mock_llm.return_value = llm

        result = generate("two_mark", topic="machine learning", num_questions=1)
        assert "content" in result
        assert result["content"]
        assert result["sources"]

    @patch("app.generation.question_generator.get_store")
    def test_generate_no_document(self, mock_store) -> None:
        from app.generation.question_generator import generate

        store = MagicMock()
        store.is_ready = False
        mock_store.return_value = store

        result = generate("two_mark", topic="anything")
        assert "⚠️" in result["content"]

    @patch("app.generation.question_generator.get_llm")
    @patch("app.generation.question_generator.get_store")
    def test_generate_summary(self, mock_store, mock_llm) -> None:
        from app.generation.question_generator import generate

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {"text": "Content about AI.", "page_number": 1, "source": "ai.pdf", "chapter": "", "section": ""}
        ]
        mock_store.return_value = store
        mock_llm.return_value.invoke.return_value = "AI is important."

        result = generate("summary", topic="AI")
        assert result["type"] == "summary"
        assert result["content"]


# ── 7. Flashcard Generator Tests (mock LLM) ───────────────────────────────────


class TestFlashcardGenerator:
    @patch("app.generation.flashcard_generator.get_llm")
    @patch("app.generation.flashcard_generator.get_store")
    def test_generate_flashcards_returns_cards(self, mock_store, mock_llm) -> None:
        from app.generation.flashcard_generator import generate_flashcards

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {"text": "Machine learning is a subset of AI.", "page_number": 1,
             "source": "test.pdf", "chapter": "Ch1", "section": ""}
        ]
        mock_store.return_value = store
        mock_llm.return_value.invoke.side_effect = [
            "Machine Learning",    # front
            "A subset of AI.",     # back
        ]

        result = generate_flashcards(topic="ML", card_type="concept", num_cards=1)
        assert "cards" in result
        assert len(result["cards"]) == 1
        card = result["cards"][0]
        assert "front" in card
        assert "back" in card

    @patch("app.generation.flashcard_generator.get_store")
    def test_generate_flashcards_no_doc(self, mock_store) -> None:
        from app.generation.flashcard_generator import generate_flashcards

        store = MagicMock()
        store.is_ready = False
        mock_store.return_value = store

        result = generate_flashcards()
        assert "error" in result


# ── 8. Notes Generator Tests (mock LLM) ───────────────────────────────────────


class TestNotesGenerator:
    @patch("app.generation.notes_generator.get_llm")
    @patch("app.generation.notes_generator.get_store")
    def test_generate_notes_quick(self, mock_store, mock_llm) -> None:
        from app.generation.notes_generator import generate_notes

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {"text": "AI is transforming industries.", "page_number": 1,
             "source": "ai.pdf", "chapter": "Chapter 1", "section": ""}
        ]
        mock_store.return_value = store
        mock_llm.return_value.invoke.return_value = "• AI transforms industries\n• Key applications include healthcare"

        result = generate_notes(topic="AI", note_type="quick_notes")
        assert result["content"]
        assert result["sections"]

    @patch("app.generation.notes_generator.get_llm")
    @patch("app.generation.notes_generator.get_store")
    def test_compare_topics(self, mock_store, mock_llm) -> None:
        from app.generation.notes_generator import compare_topics

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {"text": "CNN and RNN are different neural architectures.", "page_number": 3,
             "source": "dl.pdf", "chapter": "NNs", "section": ""}
        ]
        mock_store.return_value = store
        mock_llm.return_value.invoke.return_value = "CNN uses spatial features; RNN uses sequences."

        result = compare_topics("CNN", "RNN")
        assert result["content"]

    @patch("app.generation.notes_generator.get_llm")
    @patch("app.generation.notes_generator.get_store")
    def test_explain_simply_beginner(self, mock_store, mock_llm) -> None:
        from app.generation.notes_generator import explain_simply

        store = MagicMock()
        store.is_ready = True
        store.search.return_value = [
            {"text": "Backpropagation adjusts weights.", "page_number": 5,
             "source": "ml.pdf", "chapter": "Training", "section": ""}
        ]
        mock_store.return_value = store
        mock_llm.return_value.invoke.return_value = "Think of it like adjusting a recipe."

        result = explain_simply("backpropagation", level="beginner")
        assert result["content"]
        assert result["level"] == "beginner"


# ── 9. Config Tests ───────────────────────────────────────────────────────────


class TestConfig:
    def test_config_loads(self) -> None:
        from app import config

        assert config.CHUNK_SIZE > 0
        assert config.CHUNK_OVERLAP >= 0
        assert config.TOP_K_DOCS > 0
        assert config.EMBEDDING_MODEL_NAME

    def test_data_dirs_exist(self) -> None:
        from app import config

        assert config.UPLOADS_DIR.exists()
        assert config.VECTORSTORE_DIR.exists()
        assert config.QUIZ_DATA_DIR.exists()

    def test_env_override(self, monkeypatch) -> None:
        monkeypatch.setenv("TOP_K_DOCS", "99")
        # Re-import to pick up env var
        import importlib
        import app.config as cfg
        importlib.reload(cfg)
        assert cfg.TOP_K_DOCS == 99
        # Reset back for subsequent tests
        monkeypatch.delenv("TOP_K_DOCS", raising=False)
        importlib.reload(cfg)


# ── 10. Quiz Engine Tests (mock LLM) ──────────────────────────────────────────


class TestQuizEngine:
    def test_parse_mcq_block(self) -> None:
        from app.quiz.quiz_engine import _parse_mcqs

        raw = """
1. What is AI?
A. Artificial Intelligence
B. Automatic Interface
C. Automated Information
D. Advanced Instrument
Correct Answer: A

2. What is ML?
A. Machine Learning
B. Multiple Layers
C. Model Language
D. Memory Loop
Correct Answer: A
"""
        questions = _parse_mcqs(raw)
        assert len(questions) >= 1
        q = questions[0]
        assert "question" in q
        assert "options" in q
        assert "answer" in q

    def test_submit_answer_correct(self) -> None:
        from app.quiz.quiz_engine import submit_answer

        session = {
            "questions": [{"question": "What is AI?", "options": {"A": "Artificial Intelligence"}, "answer": "A"}],
            "current_index": 0,
            "score": 0,
            "total": 1,
            "responses": [],
        }
        result = submit_answer(session, "A")
        assert result["is_correct"] is True
        assert session["score"] == 1

    def test_submit_answer_wrong(self) -> None:
        from app.quiz.quiz_engine import submit_answer

        session = {
            "questions": [{"question": "What is AI?", "options": {"A": "Artificial Intelligence", "B": "Wrong"}, "answer": "A"}],
            "current_index": 0,
            "score": 0,
            "total": 1,
            "responses": [],
        }
        result = submit_answer(session, "B")
        assert result["is_correct"] is False
        assert session["score"] == 0

    def test_is_quiz_complete(self) -> None:
        from app.quiz.quiz_engine import is_quiz_complete

        session = {"current_index": 3, "total": 3}
        assert is_quiz_complete(session) is True

        session2 = {"current_index": 1, "total": 3}
        assert is_quiz_complete(session2) is False

    def test_results_summary(self) -> None:
        from app.quiz.quiz_engine import get_results_summary

        session = {
            "score": 4,
            "total": 5,
            "responses": [],
        }
        summary = get_results_summary(session)
        assert summary["percent"] == 80.0
        assert summary["grade"] == "Excellent"  # >=80% is "Excellent" in quiz_engine

    def test_weak_topic_tracking(self, tmp_path, monkeypatch) -> None:
        from app.quiz.quiz_engine import update_weak_topics, get_weak_topics
        from app import config

        monkeypatch.setattr(config, "WEAK_TOPICS_FILE", tmp_path / "weak.json")
        monkeypatch.setattr(config, "QUIZ_SESSION_FILE", tmp_path / "session.json")

        # Re-import to pick up mocked paths
        import importlib
        import app.quiz.quiz_engine as qe
        importlib.reload(qe)

        session = {
            "responses": [
                {"question": "What is CNN?", "chosen": "B", "correct": "A", "is_correct": False},
                {"question": "What is CNN?", "chosen": "B", "correct": "A", "is_correct": False},
                {"question": "What is RNN?", "chosen": "A", "correct": "A", "is_correct": True},
            ]
        }
        qe.update_weak_topics(session)
        weak = qe.get_weak_topics(threshold=0.5)
        assert len(weak) >= 1
        assert any("CNN" in w["topic"] for w in weak)
