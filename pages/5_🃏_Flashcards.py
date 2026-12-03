"""
Flashcard page — interactive flip-card study tool with shuffle,
navigation, and completion tracking.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import random
import streamlit as st
from ui.components.sidebar import render_sidebar
from app.generation.flashcard_generator import generate_flashcards
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Flashcards | StudyMate AI", page_icon="🃏", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #11111b; color: #cdd6f4; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e1e2e,#181825); }
[data-testid="stSidebar"] * { color: #cdd6f4 !important; }
.stButton > button {
    background: linear-gradient(135deg,#667eea,#764ba2) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { transform: translateY(-2px) !important; }

/* Flashcard */
.flashcard-front {
    background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
    border: 2px solid #667eea;
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-shadow: 0 8px 32px rgba(102,126,234,0.2);
}
.flashcard-back {
    background: linear-gradient(135deg, #1a1a2e, #2e1a3e);
    border: 2px solid #cba6f7;
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    min-height: 220px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-shadow: 0 8px 32px rgba(203,166,247,0.15);
}
.card-label {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; margin-bottom: 1rem; opacity: 0.65;
}
.card-front-label { color: #89b4fa; }
.card-back-label  { color: #cba6f7; }
.card-text {
    font-size: 1.25rem; font-weight: 600; color: #cdd6f4; line-height: 1.5;
}
.card-meta {
    font-size: 0.72rem; color: #585b70; margin-top: 1rem;
}
.progress-track {
    background: #1e1e2e; border-radius: 12px; padding: 1rem 1.5rem;
    border: 1px solid #313244; margin-bottom: 1.5rem;
    display: flex; justify-content: space-between; align-items: center;
}
.known-pill {
    background: #2d4739; color: #a6e3a1; font-size: 0.78rem;
    padding: 0.2rem 0.7rem; border-radius: 12px; font-weight: 600;
}
.unknown-pill {
    background: #3d2d2d; color: #f38ba8; font-size: 0.78rem;
    padding: 0.2rem 0.7rem; border-radius: 12px; font-weight: 600;
}
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 🃏 Flashcard Study")
st.markdown("Generate flip-card flashcards from your document to memorise key concepts.")

store = get_store()
if not store.is_ready:
    store.load()

if not store.is_ready:
    st.warning("⚠️ Please upload and process a PDF first using the sidebar.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "fc_cards" not in st.session_state:
    st.session_state.fc_cards = []
if "fc_index" not in st.session_state:
    st.session_state.fc_index = 0
if "fc_flipped" not in st.session_state:
    st.session_state.fc_flipped = False
if "fc_known" not in st.session_state:
    st.session_state.fc_known = set()
if "fc_unknown" not in st.session_state:
    st.session_state.fc_unknown = set()

# ── Config ────────────────────────────────────────────────────────────────────
if not st.session_state.fc_cards:
    st.markdown("### ⚙️ Generate Flashcards")
    col1, col2, col3 = st.columns(3)

    with col1:
        topic = st.text_input("Topic / Chapter", value="main topics", key="fc_topic")
    with col2:
        card_type = st.selectbox(
            "Card Type",
            ["concept", "definition", "terminology", "formula", "difference"],
            key="fc_type",
        )
    with col3:
        num_cards = st.slider("Number of Cards", 5, 20, 10, key="fc_num")

    if st.button("🃏 Generate Flashcards", use_container_width=False):
        with st.spinner("Creating flashcards from your document…"):
            result = generate_flashcards(
                topic=topic,
                card_type=card_type,
                num_cards=num_cards,
                top_k=num_cards + 2,
            )

        if result.get("error"):
            st.error(result["error"])
        elif not result["cards"]:
            st.warning("No flashcards could be generated. Try a different topic.")
        else:
            st.session_state.fc_cards   = result["cards"]
            st.session_state.fc_index   = 0
            st.session_state.fc_flipped = False
            st.session_state.fc_known   = set()
            st.session_state.fc_unknown = set()
            st.rerun()

    st.stop()

# ── Active flashcard session ──────────────────────────────────────────────────
cards   = st.session_state.fc_cards
idx     = st.session_state.fc_index
total   = len(cards)
flipped = st.session_state.fc_flipped

# Progress header
known_count   = len(st.session_state.fc_known)
unknown_count = len(st.session_state.fc_unknown)

st.markdown(
    f'<div class="progress-track">'
    f'<span>Card <strong>{min(idx+1, total)}</strong> of <strong>{total}</strong></span>'
    f'<span><span class="known-pill">✅ Know: {known_count}</span> &nbsp; '
    f'<span class="unknown-pill">❌ Review: {unknown_count}</span></span>'
    f'</div>',
    unsafe_allow_html=True,
)
st.progress((idx) / total, text=f"Progress: {idx}/{total} cards")

# ── Completion screen ─────────────────────────────────────────────────────────
if idx >= total:
    st.balloons()
    st.markdown("## 🎉 You've completed all flashcards!")
    col1, col2 = st.columns(2)
    col1.metric("✅ Cards Known", known_count)
    col2.metric("❌ Cards to Review", unknown_count)

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    with btn_col1:
        if st.button("🔄 Restart All"):
            st.session_state.fc_index   = 0
            st.session_state.fc_flipped = False
            st.session_state.fc_known   = set()
            st.session_state.fc_unknown = set()
            st.rerun()
    with btn_col2:
        if st.button("🔀 Shuffle & Restart"):
            random.shuffle(st.session_state.fc_cards)
            st.session_state.fc_index   = 0
            st.session_state.fc_flipped = False
            st.session_state.fc_known   = set()
            st.session_state.fc_unknown = set()
            st.rerun()
    with btn_col3:
        if st.button("🆕 New Deck"):
            st.session_state.fc_cards = []
            st.session_state.fc_index = 0
            st.rerun()
    st.stop()

# ── Current card ──────────────────────────────────────────────────────────────
card = cards[idx]

if not flipped:
    st.markdown(
        f'<div class="flashcard-front">'
        f'<div class="card-label card-front-label">❓ QUESTION / TERM</div>'
        f'<div class="card-text">{card["front"]}</div>'
        f'<div class="card-meta">📄 {card.get("source", "")} — Page {card.get("page", "")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")
    if st.button("👁️ Reveal Answer", use_container_width=False, key="reveal_btn"):
        st.session_state.fc_flipped = True
        st.rerun()
else:
    st.markdown(
        f'<div class="flashcard-front">'
        f'<div class="card-label card-front-label">❓ QUESTION / TERM</div>'
        f'<div class="card-text">{card["front"]}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("")
    st.markdown(
        f'<div class="flashcard-back">'
        f'<div class="card-label card-back-label">✅ ANSWER</div>'
        f'<div class="card-text">{card["back"]}</div>'
        f'<div class="card-meta">📄 {card.get("source", "")} — Page {card.get("page", "")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    col_known, col_unknown, col_skip = st.columns([2, 2, 1])
    with col_known:
        if st.button("✅ I Know This", use_container_width=True, key="known_btn"):
            st.session_state.fc_known.add(idx)
            st.session_state.fc_index   += 1
            st.session_state.fc_flipped  = False
            st.rerun()
    with col_unknown:
        if st.button("❌ Need Review", use_container_width=True, key="unknown_btn"):
            st.session_state.fc_unknown.add(idx)
            st.session_state.fc_index   += 1
            st.session_state.fc_flipped  = False
            st.rerun()
    with col_skip:
        if st.button("⏭️", use_container_width=True, key="skip_btn", help="Skip"):
            st.session_state.fc_index   += 1
            st.session_state.fc_flipped  = False
            st.rerun()

# ── Navigation ────────────────────────────────────────────────────────────────
st.markdown("---")
nav1, nav2, nav3 = st.columns([1, 2, 1])
with nav1:
    if idx > 0:
        if st.button("◀️ Previous", key="prev_btn"):
            st.session_state.fc_index  -= 1
            st.session_state.fc_flipped = False
            st.rerun()
with nav3:
    if st.button("🆕 New Deck", key="new_deck_btn"):
        st.session_state.fc_cards = []
        st.session_state.fc_index = 0
        st.rerun()
