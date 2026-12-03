"""
Notes & Study Tools page — generate structured notes, compare topics,
and explain concepts simply at different levels.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from ui.components.sidebar import render_sidebar
from app.generation.notes_generator import generate_notes, compare_topics, explain_simply
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Notes & Tools | StudyMate AI", page_icon="📓", layout="wide")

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
.notes-card {
    background: #1e1e2e; border: 1px solid #313244;
    border-radius: 14px; padding: 1.5rem; margin: 1rem 0;
    white-space: pre-wrap; line-height: 1.7; font-size: 0.93rem;
}
.section-card {
    background: #181825; border: 1px solid #313244;
    border-left: 4px solid #667eea;
    border-radius: 0 12px 12px 0; padding: 1rem 1.3rem; margin: 0.6rem 0;
}
.section-heading {
    color: #89b4fa; font-size: 0.85rem; font-weight: 700;
    margin-bottom: 0.5rem; text-transform: uppercase; letter-spacing: 0.05em;
}
.explain-card {
    background: #1e1e2e; border: 2px solid #a6e3a1;
    border-radius: 14px; padding: 1.5rem; margin: 1rem 0;
    line-height: 1.7;
}
.compare-card {
    background: #1e1e2e; border: 2px solid #89b4fa;
    border-radius: 14px; padding: 1.5rem; margin: 1rem 0;
    line-height: 1.7;
}
.source-pill {
    background: #181825; color: #89b4fa; font-size: 0.72rem;
    padding: 0.15rem 0.6rem; border-radius: 12px; margin: 0.1rem;
    display: inline-block; border: 1px solid #313244;
}
.level-badge {
    font-size: 0.75rem; font-weight: 700; padding: 0.2rem 0.7rem;
    border-radius: 12px; display: inline-block; margin-bottom: 0.5rem;
}
.level-beginner    { background: #2d4739; color: #a6e3a1; }
.level-intermediate{ background: #2a3d5c; color: #89b4fa; }
.level-advanced    { background: #3d2d2d; color: #f38ba8; }
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 📓 Notes & Study Tools")

store = get_store()
if not store.is_ready:
    store.load()

if not store.is_ready:
    st.warning("⚠️ Please upload and process a PDF first.")
    st.stop()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📝 Generate Notes", "⚖️ Compare Topics", "💡 Explain Simply"])

# ── Tab 1: Generate Notes ─────────────────────────────────────────────────────
with tab1:
    st.markdown("### 📝 Generate Structured Study Notes")

    NOTE_TYPES = {
        "⚡ Quick Notes (bullet points)": "quick_notes",
        "📖 Detailed Notes": "detailed_notes",
        "📚 Key Definitions": "key_definitions",
        "🧮 Formulas & Equations": "formulas",
        "📊 Comparison": "comparison",
        "📋 Full Revision Sheet": "revision_sheet",
        "🗺️ Mind Map Outline": "mind_map_text",
    }

    col1, col2 = st.columns([2, 2])
    with col1:
        note_label = st.selectbox("Note Type", list(NOTE_TYPES.keys()), key="note_type_sel")
        note_type  = NOTE_TYPES[note_label]
    with col2:
        note_topic = st.text_input(
            "Topic / Chapter Focus",
            value="main topics",
            placeholder="e.g. Neural Networks, Chapter 3, Sorting …",
            key="note_topic",
        )

    if st.button("📝 Generate Notes", key="gen_notes_btn"):
        with st.spinner(f"Generating {note_label} from your document…"):
            result = generate_notes(topic=note_topic, note_type=note_type, top_k=8)

        st.markdown(f"#### {note_label}")

        # Show section-by-section if available
        sections = result.get("sections", [])
        if sections and note_type in ("quick_notes", "detailed_notes", "revision_sheet"):
            for sec in sections:
                st.markdown(
                    f'<div class="section-card">'
                    f'<div class="section-heading">📌 {sec["heading"]}</div>'
                    f'{sec["body"]}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                f'<div class="notes-card">{result["content"]}</div>',
                unsafe_allow_html=True,
            )

        if result.get("sources"):
            st.markdown("**📌 Sources:**")
            for s in result["sources"]:
                st.markdown(f'<span class="source-pill">{s}</span>', unsafe_allow_html=True)

        st.download_button(
            "⬇️ Download Notes (.txt)",
            data=result["content"],
            file_name=f"notes_{note_type}_{note_topic[:20]}.txt",
            mime="text/plain",
        )

# ── Tab 2: Compare Topics ─────────────────────────────────────────────────────
with tab2:
    st.markdown("### ⚖️ Compare Two Topics")
    st.markdown(
        "Ask the AI to compare two concepts, methods, or ideas from your document."
    )

    col1, col2 = st.columns(2)
    with col1:
        topic_a = st.text_input("Topic A", placeholder="e.g. CNN", key="compare_a")
    with col2:
        topic_b = st.text_input("Topic B", placeholder="e.g. RNN", key="compare_b")

    examples_text = (
        "**Quick examples:** CNN vs RNN · Supervised vs Unsupervised · "
        "Classification vs Regression · Stack vs Queue"
    )
    st.markdown(f"<small style='color:#585b70'>{examples_text}</small>", unsafe_allow_html=True)

    if st.button("⚖️ Compare", key="compare_btn"):
        if not topic_a.strip() or not topic_b.strip():
            st.warning("Please enter both Topic A and Topic B.")
        else:
            with st.spinner(f"Comparing {topic_a} vs {topic_b}…"):
                result = compare_topics(topic_a.strip(), topic_b.strip())

            st.markdown(f"#### {topic_a} vs {topic_b}")
            st.markdown(
                f'<div class="compare-card">{result["content"]}</div>',
                unsafe_allow_html=True,
            )

            if result.get("sources"):
                st.markdown("**📌 Sources:**")
                for s in result["sources"]:
                    st.markdown(f'<span class="source-pill">{s}</span>', unsafe_allow_html=True)

            st.download_button(
                "⬇️ Download Comparison",
                data=result["content"],
                file_name=f"compare_{topic_a[:15]}_vs_{topic_b[:15]}.txt",
                mime="text/plain",
            )

# ── Tab 3: Explain Simply ─────────────────────────────────────────────────────
with tab3:
    st.markdown("### 💡 Explain Simply")
    st.markdown(
        "Get a concept explained at your chosen level of complexity — "
        "from beginner-friendly to technically detailed."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        explain_topic = st.text_input(
            "Topic to Explain",
            placeholder="e.g. Backpropagation, Gradient Descent, Recursion …",
            key="explain_topic",
        )
    with col2:
        explain_level = st.selectbox(
            "Level",
            ["beginner", "intermediate", "advanced"],
            key="explain_level",
        )

    level_descriptions = {
        "beginner":     "🟢 Beginner — Simple language, everyday analogies",
        "intermediate": "🟡 Intermediate — Moderate technical detail",
        "advanced":     "🔴 Advanced — Full technical depth",
    }
    st.markdown(
        f"<small style='color:#89b4fa'>{level_descriptions[explain_level]}</small>",
        unsafe_allow_html=True,
    )

    if st.button("💡 Explain", key="explain_btn"):
        if not explain_topic.strip():
            st.warning("Please enter a topic.")
        else:
            with st.spinner(f"Explaining '{explain_topic}' at {explain_level} level…"):
                result = explain_simply(explain_topic.strip(), level=explain_level)

            level_badge_class = f"level-{explain_level}"
            level_label = explain_level.capitalize()

            st.markdown(
                f'<span class="level-badge {level_badge_class}">{level_label}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"#### Explanation: {explain_topic}")
            st.markdown(
                f'<div class="explain-card">{result["content"]}</div>',
                unsafe_allow_html=True,
            )

            if result.get("sources"):
                st.markdown("**📌 Sources:**")
                for s in result["sources"]:
                    st.markdown(f'<span class="source-pill">{s}</span>', unsafe_allow_html=True)

            # Offer same topic at other levels
            st.markdown("---")
            st.markdown("**Try a different level:**")
            other_levels = [l for l in ["beginner", "intermediate", "advanced"] if l != explain_level]
            col_a, col_b = st.columns(2)
            for i, lvl in enumerate(other_levels):
                col = col_a if i == 0 else col_b
                with col:
                    if st.button(f"↗️ {lvl.capitalize()}", key=f"lvl_{lvl}"):
                        st.session_state["explain_level"] = lvl
                        st.rerun()
