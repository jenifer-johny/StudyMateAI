"""
StudyMate AI — Main Dashboard.

Run with:
    streamlit run main.py
"""
import sys
import os

# ── Silence noisy third-party warnings ───────────────────────────────────────
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StudyMate AI — Your Personal Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .stApp { background: #11111b; color: #cdd6f4; }

    /* ── Hero header ── */
    .hero-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 40px rgba(102,126,234,0.35);
        position: relative; overflow: hidden;
    }
    .hero-header::after {
        content: '🎓';
        position: absolute; right: 2rem; top: 50%;
        transform: translateY(-50%);
        font-size: 4rem; opacity: 0.15;
    }
    .hero-header h1 { margin: 0; font-size: 2rem; font-weight: 800; }
    .hero-header p  { margin: 0.5rem 0 0; opacity: 0.88; font-size: 1.05rem; }

    /* ── Quick action cards ── */
    .quick-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 16px;
        padding: 1.4rem 1.2rem;
        text-align: center;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    .quick-card:hover {
        border-color: #667eea;
        box-shadow: 0 6px 24px rgba(102,126,234,0.2);
        transform: translateY(-2px);
    }
    .quick-card .icon { font-size: 2rem; margin-bottom: 0.5rem; }
    .quick-card .label { font-size: 0.88rem; font-weight: 600; color: #cdd6f4; }
    .quick-card .desc  { font-size: 0.73rem; color: #585b70; margin-top: 0.2rem; }

    /* ── Info section ── */
    .info-row {
        background: #1e1e2e; border: 1px solid #313244;
        border-radius: 14px; padding: 1.2rem 1.5rem; margin: 0.5rem 0;
        display: flex; align-items: flex-start; gap: 1rem;
    }
    .info-icon { font-size: 1.5rem; flex-shrink: 0; }
    .info-text h4 { margin: 0 0 0.2rem; font-size: 0.95rem; color: #cdd6f4; }
    .info-text p  { margin: 0; font-size: 0.82rem; color: #a6adc8; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1e2e 0%, #181825 100%);
    }
    [data-testid="stSidebar"] * { color: #cdd6f4 !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102,126,234,0.4) !important;
    }

    /* ── Metric cards ── */
    [data-testid="metric-container"] {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 12px;
        padding: 1rem;
    }

    .empty-state {
        background: #1e1e2e; border: 2px dashed #313244;
        border-radius: 20px; padding: 3rem 2rem;
        text-align: center; color: #585b70;
    }
    .empty-state .es-icon { font-size: 3rem; margin-bottom: 1rem; }
    .empty-state h3 { color: #a6adc8; margin-bottom: 0.5rem; }
    .empty-state p  { font-size: 0.88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Hero Header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <h1>StudyMate AI</h1>
        <p>Turn your study materials into understanding — Upload a PDF and start learning smarter.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
from ui.components.sidebar import render_sidebar
render_sidebar()

# ── Store status ──────────────────────────────────────────────────────────────
from app.vectorstore.faiss_store import get_store
store = get_store()
if not store.is_ready:
    store.load()

# ── Quick Nav ─────────────────────────────────────────────────────────────────
st.markdown("### 🚀 Study Tools")

QUICK_ACTIONS = [
    ("pages/1_💬_Chat.py",                 "💬", "Ask AI",          "Question answering with citations"),
    ("pages/2_📝_Question_Generator.py",   "📝", "Questions",       "2-mark, 10-mark, MCQ, custom"),
    ("pages/3_🧠_Quiz_Mode.py",            "🧠", "Quiz Mode",       "Test yourself interactively"),
    ("pages/4_📊_Revision.py",             "📊", "Revision",        "Weak topics & targeted notes"),
    ("pages/5_🃏_Flashcards.py",           "🃏", "Flashcards",      "Flip-card study with tracking"),
    ("pages/6_📓_Notes_and_Tools.py",      "📓", "Notes & Tools",   "Notes, compare topics, simplify"),
]

cols = st.columns(len(QUICK_ACTIONS))
for col, (page, icon, label, desc) in zip(cols, QUICK_ACTIONS):
    with col:
        st.page_link(page, label=f"{icon} {label}", use_container_width=True)
        st.markdown(f"<p style='font-size:0.72rem;color:#585b70;text-align:center;margin-top:-0.3rem'>{desc}</p>", unsafe_allow_html=True)

st.markdown("---")

# ── Status / content ──────────────────────────────────────────────────────────
if store.is_ready:
    from ui.components.sidebar import _load_registry
    registry = _load_registry()

    st.success(f"✅ Document index ready — **{store.num_chunks}** chunks available. Select a tool above to begin!")

    if registry:
        st.markdown("### 📚 Indexed Documents")
        metric_cols = st.columns(len(registry))
        for col, (fname, info) in zip(metric_cols, registry.items()):
            col.metric(
                label=fname[:25] + ("…" if len(fname) > 25 else ""),
                value=f"{info.get('pages', '?')} pages",
                delta=f"{info.get('chunks', '?')} chunks",
            )

    st.markdown("### 📖 What can I do?")
    features = [
        ("💬", "Ask Anything",        "Ask factual questions and get answers grounded in your PDF with page citations."),
        ("📝", "Generate Questions",  "Create 2-mark, 10-mark, MCQ, and custom questions for exam preparation."),
        ("🧠", "Interactive Quiz",    "Take timed MCQ quizzes and track your weak topics automatically."),
        ("🃏", "Flashcards",          "Study with flip-card flashcards. Track what you know and what needs review."),
        ("📓", "Notes & Comparison",  "Generate structured notes, revision sheets, and compare concepts."),
        ("💡", "Explain Simply",      "Get any concept explained at beginner, intermediate, or advanced level."),
    ]
    left, right = st.columns(2)
    for i, (icon, title, desc) in enumerate(features):
        target = left if i % 2 == 0 else right
        with target:
            st.markdown(
                f'<div class="info-row">'
                f'<div class="info-icon">{icon}</div>'
                f'<div class="info-text"><h4>{title}</h4><p>{desc}</p></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
else:
    st.markdown(
        """
        <div class="empty-state">
            <div class="es-icon">📄</div>
            <h3>Upload a PDF to get started</h3>
            <p>Use the <strong>sidebar</strong> on the left to upload a PDF document.<br>
            Once processed, all study tools will unlock automatically.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🌟 How it works")
    steps = [
        ("1️⃣", "Upload PDF",      "Drag and drop or browse to upload your textbook, notes, or research paper."),
        ("2️⃣", "Auto-Processing", "The system extracts text, splits it into chunks, and builds a searchable index."),
        ("3️⃣", "Ask Questions",   "Type any question — the AI finds the relevant passage and generates a grounded answer."),
        ("4️⃣", "Study Smarter",   "Generate quizzes, flashcards, notes, and exam answers — all from your document."),
    ]
    scols = st.columns(4)
    for col, (num, title, desc) in zip(scols, steps):
        with col:
            st.markdown(
                f'<div class="quick-card"><div class="icon">{num}</div>'
                f'<div class="label">{title}</div>'
                f'<div class="desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )
