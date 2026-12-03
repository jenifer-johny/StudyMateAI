"""
Revision & Weak Topics page — show performance analytics and generate
targeted revision notes for weak areas.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from ui.components.sidebar import render_sidebar
from app.quiz.quiz_engine import get_weak_topics, generate_revision_notes
from app.generation.question_generator import generate
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Revision | Study Assistant", page_icon="📊", layout="wide")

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
.weak-card {
    background: #1e1e2e; border-left: 4px solid #f38ba8;
    border-radius: 0 12px 12px 0; padding: 1rem 1.4rem; margin: 0.6rem 0;
}
.ok-card {
    background: #1e1e2e; border-left: 4px solid #a6e3a1;
    border-radius: 0 12px 12px 0; padding: 1rem 1.4rem; margin: 0.6rem 0;
}
.revision-card {
    background: #1e1e2e; border: 1px solid #313244;
    border-radius: 14px; padding: 1.5rem; margin: 1rem 0;
}
.summary-card {
    background: #1e1e2e; border: 1px solid #45475a;
    border-radius: 14px; padding: 1.5rem; margin: 1rem 0;
}
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 📊 Revision & Weak Topics")

store = get_store()
if not store.is_ready:
    store.load()

# ── Tab layout ────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔴 Weak Topics", "📄 Document Summary", "🎯 Targeted Revision"])

# ── Tab 1: Weak Topics ────────────────────────────────────────────────────────
with tab1:
    st.markdown("### 🔴 Your Weak Topics")
    st.markdown("Topics where you answered incorrectly more than 50% of the time.")

    weak = get_weak_topics(threshold=0.5)

    if not weak:
        st.markdown(
            '<div class="ok-card">✅ No weak topics yet! Complete a quiz to start tracking your performance.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Bar chart via st.bar_chart
        chart_data = {t["topic"][:40]: t["ratio"] * 100 for t in weak}
        st.bar_chart(chart_data, color="#f38ba8")

        for t in weak:
            pct = round(t["ratio"] * 100)
            st.markdown(
                f'<div class="weak-card">'
                f'<strong>❌ {t["topic"][:80]}</strong><br>'
                f'Wrong: {t["wrong"]} / {t["attempts"]} attempts ({pct}% error rate)'
                f'</div>',
                unsafe_allow_html=True,
            )

# ── Tab 2: Document Summary ───────────────────────────────────────────────────
with tab2:
    st.markdown("### 📄 Document Summary")

    if not store.is_ready:
        st.warning("⚠️ No document loaded.")
    else:
        topic_for_summary = st.text_input(
            "Summarise section / chapter (leave blank for full doc)",
            value="",
            placeholder="e.g. Chapter 3 – Sorting Algorithms",
            key="summary_topic",
        )
        if st.button("📋 Generate Summary"):
            with st.spinner("Generating summary …"):
                result = generate(
                    "summary",
                    topic=topic_for_summary if topic_for_summary else "all topics",
                    top_k=8,
                )
            st.markdown(
                f'<div class="summary-card">{result["content"].replace(chr(10),"<br>")}</div>',
                unsafe_allow_html=True,
            )
            if result.get("sources"):
                st.markdown("**Sources:** " + "  |  ".join(result["sources"]))

            st.download_button(
                "⬇️ Download Summary",
                data=result["content"],
                file_name="summary.txt",
                mime="text/plain",
            )

# ── Tab 3: Targeted Revision ──────────────────────────────────────────────────
with tab3:
    st.markdown("### 🎯 Targeted Revision Notes")

    if not store.is_ready:
        st.warning("⚠️ No document loaded.")
    else:
        weak_topics = get_weak_topics(threshold=0.4)

        if not weak_topics:
            st.info(
                "✅ Complete some quizzes first, then come back here for personalised "
                "revision notes based on your weak areas."
            )
        else:
            st.markdown(f"Found **{len(weak_topics)}** weak topic(s). Generating revision notes…")
            if st.button("🔄 Generate Revision Notes"):
                with st.spinner("Generating targeted revision notes …"):
                    notes = generate_revision_notes(weak_topics)
                st.markdown(
                    f'<div class="revision-card">{notes.replace(chr(10),"<br>")}</div>',
                    unsafe_allow_html=True,
                )
                st.download_button(
                    "⬇️ Download Revision Notes",
                    data=notes,
                    file_name="revision_notes.txt",
                    mime="text/plain",
                )
