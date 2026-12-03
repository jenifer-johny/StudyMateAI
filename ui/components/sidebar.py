"""
Shared sidebar component for all Streamlit pages.
Handles multi-document upload, document listing, ingestion status,
and model info.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, Any, List

import streamlit as st

from app.config import UPLOADS_DIR, LLM_MODEL_NAME, EMBEDDING_MODEL_NAME, DATA_DIR
from app.pipeline import ingest_pdf
from app.vectorstore.faiss_store import get_store

# ── Document registry file ────────────────────────────────────────────────────
_REGISTRY_FILE = DATA_DIR / "doc_registry.json"


def _load_registry() -> Dict[str, Any]:
    if _REGISTRY_FILE.exists():
        try:
            with open(_REGISTRY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_registry(registry: Dict[str, Any]) -> None:
    _REGISTRY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def _register_document(filename: str, summary: Dict[str, Any]) -> None:
    registry = _load_registry()
    registry[filename] = {
        "filename":   filename,
        "pages":      summary.get("pages", 0),
        "chunks":     summary.get("chunks", 0),
        "elapsed":    summary.get("elapsed", 0),
        "indexed_at": time.strftime("%Y-%m-%d %H:%M"),
        "status":     "ready",
    }
    _save_registry(registry)


def _remove_document(filename: str) -> None:
    registry = _load_registry()
    registry.pop(filename, None)
    _save_registry(registry)

    # Remove file from disk
    file_path = UPLOADS_DIR / filename
    if file_path.exists():
        file_path.unlink()


def render_sidebar() -> None:
    """Render the shared sidebar — call this at the top of every page."""
    with st.sidebar:
        st.markdown("## 🎓 StudyMate AI")
        st.markdown("---")

        # ── Model info ────────────────────────────────────────────────────────
        with st.expander("🤖 Model Info", expanded=False):
            st.markdown(f"**LLM:** `{LLM_MODEL_NAME}`")
            st.markdown(f"**Embeddings:** `{EMBEDDING_MODEL_NAME}`")
            st.markdown("*Fully local — no API key needed.*")

        st.markdown("---")

        # ── Document upload ───────────────────────────────────────────────────
        st.markdown("### 📄 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF",
            type=["pdf"],
            help="Upload a PDF to study. Multiple files can be uploaded one at a time.",
            key="sidebar_uploader",
        )

        if uploaded_file is not None:
            # Validate size (max 50 MB)
            size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
            if size_mb > 50:
                st.error(f"❌ File too large ({size_mb:.1f} MB). Maximum is 50 MB.")
            else:
                save_path = UPLOADS_DIR / uploaded_file.name
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                st.caption(f"📁 {uploaded_file.name} ({size_mb:.1f} MB)")
                if st.button("⚙️ Process Document", use_container_width=True, type="primary"):
                    _run_ingestion(save_path)

        st.markdown("---")

        # ── Vector store status ───────────────────────────────────────────────
        store = get_store()
        if not store.is_ready:
            store.load()

        if store.is_ready:
            st.success(f"✅ Index ready  \n`{store.num_chunks}` chunks indexed")
        else:
            st.warning("⚠️ No document indexed yet.")

        # ── Document registry ─────────────────────────────────────────────────
        registry = _load_registry()
        if registry:
            st.markdown("### 📚 Indexed Documents")
            for fname, info in registry.items():
                with st.expander(f"📄 {fname[:30]}", expanded=False):
                    st.caption(
                        f"📃 {info.get('pages', '?')} pages · "
                        f"🔢 {info.get('chunks', '?')} chunks · "
                        f"⏱️ {info.get('indexed_at', '')}"
                    )
                    col_re, col_del = st.columns(2)
                    with col_re:
                        if st.button("🔄 Reprocess", key=f"repr_{fname}", use_container_width=True):
                            fp = UPLOADS_DIR / fname
                            if fp.exists():
                                _run_ingestion(fp)
                            else:
                                st.error("File not found on disk.")
                    with col_del:
                        if st.button("🗑️ Remove", key=f"del_{fname}", use_container_width=True):
                            _remove_document(fname)
                            st.rerun()

        st.markdown("---")
        st.caption("StudyMate AI • 100% Local • No API keys required")


def _run_ingestion(save_path: Path) -> None:
    """Run the ingestion pipeline with a Streamlit progress bar."""
    progress_bar = st.progress(0, text="Starting …")
    status_text  = st.empty()

    def _callback(msg: str, pct: float) -> None:
        progress_bar.progress(pct, text=msg)
        status_text.markdown(f"**{msg}**")

    try:
        summary = ingest_pdf(save_path, progress_callback=_callback)
        progress_bar.progress(1.0, text="Done!")
        _register_document(save_path.name, summary)
        st.success(
            f"✅ Ingested **{summary['source']}**  \n"
            f"Pages: {summary['pages']} | Chunks: {summary['chunks']} | "
            f"Time: {summary['elapsed']}s"
        )
        st.rerun()
    except Exception as exc:
        progress_bar.empty()
        st.error(f"❌ Ingestion failed: {exc}")
