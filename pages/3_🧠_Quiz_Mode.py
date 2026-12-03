"""
Quiz Mode page — interactive MCQ quiz with scoring and weak-topic tracking.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from ui.components.sidebar import render_sidebar
from app.quiz.quiz_engine import (
    start_quiz,
    get_current_question,
    submit_answer,
    is_quiz_complete,
    get_results_summary,
    update_weak_topics,
)
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Quiz Mode | Study Assistant", page_icon="🧠", layout="wide")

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
}
.quiz-card {
    background: #1e1e2e; border: 1px solid #313244;
    border-radius: 16px; padding: 2rem; margin: 1rem 0;
}
.q-number {
    color: #89b4fa; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.5rem;
}
.q-text { font-size: 1.2rem; font-weight: 600; margin-bottom: 1.2rem; color: #cdd6f4; }
.score-badge {
    background: linear-gradient(135deg,#a6e3a1,#40a02b);
    color: #1e1e2e; padding: 0.4rem 1rem; border-radius: 20px;
    font-weight: 700; font-size: 1rem; display: inline-block;
}
.score-bad {
    background: linear-gradient(135deg,#f38ba8,#d20f39);
    color: white; padding: 0.4rem 1rem; border-radius: 20px;
    font-weight: 700; font-size: 1rem; display: inline-block;
}
.result-row-correct { color: #a6e3a1; }
.result-row-wrong   { color: #f38ba8; }
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 🧠 Quiz Mode")
st.markdown("Test your knowledge with AI-generated questions from your document.")

store = get_store()
if not store.is_ready:
    store.load()

if not store.is_ready:
    st.warning("⚠️ Please upload and process a PDF first.")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "quiz_session"   not in st.session_state:
    st.session_state.quiz_session   = None
if "quiz_feedback"  not in st.session_state:
    st.session_state.quiz_feedback  = None
if "quiz_complete"  not in st.session_state:
    st.session_state.quiz_complete  = False

# ── Start / Config ────────────────────────────────────────────────────────────
if st.session_state.quiz_session is None or st.session_state.quiz_complete:
    st.markdown("### ⚙️ Start a New Quiz")
    col1, col2 = st.columns(2)
    with col1:
        quiz_topic = st.text_input("Topic / Chapter", value="main topics", key="quiz_topic_input")
    with col2:
        num_q = st.slider("Number of Questions", 3, 10, 5, key="quiz_num_q")

    if st.button("🚀 Start Quiz", use_container_width=False):
        with st.spinner("Generating quiz questions …"):
            session = start_quiz(topic=quiz_topic, num_questions=num_q)
        if "error" in session:
            st.error(session["error"])
        else:
            st.session_state.quiz_session  = session
            st.session_state.quiz_feedback = None
            st.session_state.quiz_complete = False
            st.rerun()
    st.stop()

# ── Active quiz ───────────────────────────────────────────────────────────────
session = st.session_state.quiz_session

if is_quiz_complete(session):
    st.session_state.quiz_complete = True

    # Update weak topics
    update_weak_topics(session)

    # Results
    summary = get_results_summary(session)
    pct     = summary["percent"]

    st.markdown("## 🏆 Quiz Complete!")
    col1, col2, col3 = st.columns(3)
    col1.metric("Score", f"{summary['score']} / {summary['total']}")
    col2.metric("Percentage", f"{pct}%")
    col3.metric("Grade", summary["grade"])

    badge_class = "score-badge" if pct >= 60 else "score-bad"
    st.markdown(
        f'<div class="{badge_class}">{summary["grade"]}</div>', unsafe_allow_html=True
    )

    st.markdown("### 📋 Answer Review")
    for i, resp in enumerate(summary["responses"], 1):
        icon = "✅" if resp["is_correct"] else "❌"
        row_class = "result-row-correct" if resp["is_correct"] else "result-row-wrong"
        st.markdown(
            f'<p class="{row_class}">'
            f'{icon} **Q{i}:** {resp["question"][:120]}…  '
            f'Your: **{resp["chosen"]}** | Correct: **{resp["correct"]}**</p>',
            unsafe_allow_html=True,
        )

    if st.button("🔄 Take Another Quiz"):
        st.session_state.quiz_session  = None
        st.session_state.quiz_complete = False
        st.session_state.quiz_feedback = None
        st.rerun()
    st.stop()

# ── Current question ──────────────────────────────────────────────────────────
current = get_current_question(session)
idx     = session["current_index"]
total   = session["total"]

# Progress bar
st.progress((idx) / total, text=f"Question {idx + 1} of {total}")

st.markdown(
    f'<div class="quiz-card">'
    f'<div class="q-number">Question {idx + 1} of {total}</div>'
    f'<div class="q-text">{current["question"]}</div>'
    f"</div>",
    unsafe_allow_html=True,
)

# Show feedback from previous submission
if st.session_state.quiz_feedback:
    fb = st.session_state.quiz_feedback
    if fb["is_correct"]:
        st.success(f"✅ Correct! {fb['explanation']}")
    else:
        st.error(f"❌ Incorrect. {fb['explanation']}")
    st.session_state.quiz_feedback = None

# Option buttons
options = current.get("options", {})
if options:
    selected = st.radio(
        "Choose your answer:",
        options=[f"{k}. {v}" for k, v in sorted(options.items())],
        key=f"quiz_option_{idx}",
        label_visibility="collapsed",
    )
    chosen_key = selected[0] if selected else ""

    if st.button("Submit Answer ✅", key=f"submit_{idx}"):
        fb = submit_answer(st.session_state.quiz_session, chosen_key)
        st.session_state.quiz_feedback = fb
        st.rerun()
else:
    # Free-text fallback
    answer_text = st.text_input("Your answer:", key=f"text_answer_{idx}")
    if st.button("Submit ✅"):
        fb = submit_answer(st.session_state.quiz_session, answer_text)
        st.session_state.quiz_feedback = fb
        st.rerun()

# Skip button
if st.button("⏭️ Skip Question"):
    submit_answer(st.session_state.quiz_session, "")
    st.session_state.quiz_feedback = None
    st.rerun()
