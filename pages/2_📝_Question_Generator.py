"""
Question Generator page — generate study material from the uploaded document.
Supports: 2-mark, long answer, MCQ, easy/medium/hard, important, summary,
chapter-wise, and custom prompts.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import streamlit as st
from ui.components.sidebar import render_sidebar
from app.generation.question_generator import generate, generate_chapter_wise
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Question Generator | StudyMate AI", page_icon="📝", layout="wide")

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
.gen-card {
    background: #1e1e2e; border: 1px solid #313244;
    border-radius: 14px; padding: 1.5rem; margin-bottom: 1.2rem;
    white-space: pre-wrap; line-height: 1.7; font-size: 0.93rem;
}
.chapter-badge {
    background: linear-gradient(135deg,#667eea,#764ba2);
    color: white; padding: 0.3rem 0.8rem; border-radius: 20px;
    font-size: 0.8rem; font-weight: 600; margin-bottom: 0.8rem;
    display: inline-block;
}
.source-pill {
    background: #181825; color: #89b4fa; font-size: 0.72rem;
    padding: 0.15rem 0.6rem; border-radius: 12px; margin: 0.1rem;
    display: inline-block; border: 1px solid #313244;
}
.type-hint {
    background: #1a1a2e; border: 1px solid #313244;
    border-radius: 10px; padding: 0.7rem 1rem; margin: 0.4rem 0;
    font-size: 0.8rem; color: #a6adc8;
}
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 📝 Question Generator")
st.markdown("Generate comprehensive study material grounded in your uploaded document.")

store = get_store()
if not store.is_ready:
    store.load()

if not store.is_ready:
    st.warning("⚠️ Please upload and process a PDF first using the sidebar.")
    st.stop()

# ── Controls ──────────────────────────────────────────────────────────────────
st.markdown("### ⚙️ Configure Generation")

# Type descriptions for user guidance
TYPE_INFO = {
    "📊 2-Mark Q&A": "Short exam questions with concise 2-mark answers.",
    "📖 Long Answer (10-mark)": "Detailed descriptive questions with comprehensive answers.",
    "🔘 MCQ": "Multiple-choice questions with 4 options and correct answer.",
    "🟢 Easy Questions": "Beginner-friendly recall questions.",
    "🟡 Medium Questions": "Moderate difficulty — requires understanding.",
    "🔴 Hard Questions": "Analytical questions requiring deep reasoning.",
    "⭐ Important Questions": "Likely-to-appear exam questions on key concepts.",
    "📋 Summary": "Summarise the topic or entire document.",
    "📚 Chapter-wise": "Auto-generate questions per detected chapter.",
    "✍️ Custom Prompt": "Write your own instruction to the AI.",
}

col1, col2 = st.columns([2, 2])

with col1:
    qtype_options = {
        "📊 2-Mark Q&A":          "two_mark",
        "📖 Long Answer (10-mark)":"long_answer",
        "🔘 MCQ":                  "mcq",
        "🟢 Easy Questions":       "easy",
        "🟡 Medium Questions":     "medium",
        "🔴 Hard Questions":       "hard",
        "⭐ Important Questions":   "important",
        "📋 Summary":              "summary",
        "📚 Chapter-wise":         "chapter_wise",
        "✍️ Custom Prompt":        "custom",
    }
    selected_label = st.selectbox("Question Type", list(qtype_options.keys()), key="qtype_select")
    qtype = qtype_options[selected_label]
    st.markdown(f'<div class="type-hint">ℹ️ {TYPE_INFO[selected_label]}</div>', unsafe_allow_html=True)

with col2:
    topic = st.text_input(
        "Topic / Chapter Focus",
        value="main topics",
        placeholder="e.g. Data Structures, Chapter 2, Recursion …",
        key="topic_input",
    )

col3, col4 = st.columns([2, 2])
with col3:
    num_questions = st.slider(
        "Number of questions",
        min_value=1, max_value=5, value=3,
        help="Each question is generated individually for best quality",
        key="num_q_slider",
    )
with col4:
    if qtype in ("two_mark", "long_answer", "important"):
        marks_hint = st.selectbox(
            "Target Marks",
            ["2 marks", "5 marks", "10 marks", "15 marks"],
            index=0 if qtype == "two_mark" else 2,
            key="marks_hint",
        )

custom_prompt_text = ""
if qtype == "custom":
    custom_prompt_text = st.text_area(
        "Your Custom Prompt",
        placeholder="e.g. Generate a comparison table between bubble sort and merge sort …",
        height=100,
        key="custom_prompt",
    )

generate_btn = st.button("🚀 Generate", use_container_width=False)

st.markdown("---")

# ── Generation ────────────────────────────────────────────────────────────────
if generate_btn:
    if qtype == "chapter_wise":
        with st.spinner("📚 Generating chapter-wise questions …"):
            results = generate_chapter_wise(question_type="two_mark")
        st.markdown("### 📚 Chapter-wise Questions")
        for r in results:
            chapter_label = r.get("chapter", "Full Document")
            st.markdown(
                f'<div class="chapter-badge">📖 {chapter_label}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="gen-card">{r["content"]}</div>',
                unsafe_allow_html=True,
            )
    else:
        with st.spinner(f"✨ Generating {selected_label} — {num_questions} question(s) …"):
            result = generate(
                question_type=qtype,
                topic=topic,
                custom_prompt=custom_prompt_text if qtype == "custom" else None,
                num_questions=num_questions,
            )

        st.markdown(f"### {selected_label}")
        st.markdown(
            f'<div class="gen-card">{result["content"].replace(chr(10), "<br>")}</div>',
            unsafe_allow_html=True,
        )

        if result.get("sources"):
            st.markdown("**📌 Sources:**")
            for s in result["sources"]:
                st.markdown(f'<span class="source-pill">{s}</span>', unsafe_allow_html=True)

        # ── Download & Copy ──────────────────────────────────────────────────
        dl_col, copy_col = st.columns([1, 1])
        with dl_col:
            st.download_button(
                label="⬇️ Download as .txt",
                data=result["content"],
                file_name=f"{qtype}_{topic[:30]}.txt",
                mime="text/plain",
            )
        with copy_col:
            st.download_button(
                label="📋 Download as .md",
                data=result["content"],
                file_name=f"{qtype}_{topic[:30]}.md",
                mime="text/markdown",
            )
