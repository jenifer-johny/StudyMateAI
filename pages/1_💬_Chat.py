"""
Chat page — conversational Q&A with answer-style control, source citations,
follow-up resolution, and smart intent routing.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import re
import streamlit as st
from ui.components.sidebar import render_sidebar
from app.rag.rag_chain import rag_answer
from app.generation.question_generator import generate
from app.vectorstore.faiss_store import get_store

st.set_page_config(page_title="Chat | StudyMate AI", page_icon="💬", layout="wide")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #11111b; color: #cdd6f4; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#1e1e2e,#181825); }
[data-testid="stSidebar"] * { color: #cdd6f4 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg,#667eea,#764ba2) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    transition: all 0.2s !important;
}
.stButton > button:hover { transform: translateY(-2px) !important; box-shadow: 0 6px 18px rgba(102,126,234,0.35) !important; }

/* Chat bubbles */
.chat-user {
    background: linear-gradient(135deg,#667eea,#764ba2);
    color: white; padding: 0.8rem 1.1rem;
    border-radius: 18px 18px 4px 18px; margin: 0.4rem 0;
    max-width: 78%; margin-left: auto; text-align: right;
    font-size: 0.95rem;
}
.chat-assistant {
    background: #1e1e2e; color: #cdd6f4;
    border: 1px solid #313244; padding: 1rem 1.3rem;
    border-radius: 4px 18px 18px 18px; margin: 0.4rem 0; max-width: 90%;
    white-space: pre-wrap; font-size: 0.95rem; line-height: 1.6;
}
.chat-generated {
    background: #1e1e2e; color: #cdd6f4;
    border: 1px solid #89b4fa; border-left: 4px solid #89b4fa;
    padding: 1rem 1.3rem; border-radius: 4px 18px 18px 4px;
    margin: 0.4rem 0; max-width: 90%; white-space: pre-wrap;
    font-size: 0.95rem; line-height: 1.6;
}
.source-pill {
    background: #181825; color: #89b4fa; font-size: 0.72rem;
    padding: 0.2rem 0.65rem; border-radius: 20px; margin: 0.15rem 0.1rem;
    display: inline-block; border: 1px solid #313244;
}
.style-badge {
    font-size: 0.7rem; font-weight: 600; padding: 0.15rem 0.55rem;
    border-radius: 10px; display: inline-block; margin-bottom: 0.4rem;
}
.badge-short   { background:#2d4739; color:#a6e3a1; }
.badge-medium  { background:#2a3d5c; color:#89b4fa; }
.badge-long    { background:#3d2d5c; color:#cba6f7; }
.badge-exam    { background:#5c2d2d; color:#f38ba8; }
.badge-gen     { background:#3d3a1e; color:#f9e2af; }

.tip-box {
    background: #1a1a2e; border: 1px solid #45475a;
    border-radius: 12px; padding: 0.9rem 1.1rem;
    font-size: 0.83rem; color: #a6adc8; margin-bottom: 1rem;
}
.style-selector-label {
    font-size: 0.8rem; color: #a6adc8; font-weight: 500; margin-bottom: 0.3rem;
}
.action-row { margin-top: 0.4rem; display: flex; gap: 0.4rem; flex-wrap: wrap; }
</style>""", unsafe_allow_html=True)

render_sidebar()

st.markdown("## 💬 Chat with Your Document")

# ── Tip panel ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="tip-box">
💡 <strong>Ask anything</strong> about your PDF — factual questions, explanations, summaries, comparisons.<br>
Use the <strong>Answer Style</strong> selector to control response length. Mark-based requests like
<em>"give me a 10-mark answer"</em> are automatically detected from your question.<br>
<em>Examples: "What is backpropagation?" · "Explain simply" · "Give a 10-mark answer on CNNs" · "Compare CNN vs RNN"</em>
</div>
""", unsafe_allow_html=True)

# ── Store ─────────────────────────────────────────────────────────────────────
store = get_store()
if not store.is_ready:
    store.load()

# ── Answer style selector ─────────────────────────────────────────────────────
STYLE_OPTIONS = {
    "⚡ Short (1–3 sentences)": "short",
    "📝 Medium (2–4 paragraphs)": "medium",
    "📖 Long (detailed with structure)": "long",
    "🎓 Exam Answer": "exam",
}

col_style, col_marks = st.columns([3, 1])
with col_style:
    st.markdown('<div class="style-selector-label">Answer Style</div>', unsafe_allow_html=True)
    selected_style_label = st.selectbox(
        "Answer Style",
        list(STYLE_OPTIONS.keys()),
        index=1,  # default: Medium
        key="answer_style_select",
        label_visibility="collapsed",
    )
    answer_style = STYLE_OPTIONS[selected_style_label]

with col_marks:
    marks = None
    if answer_style == "exam":
        st.markdown('<div class="style-selector-label">Marks</div>', unsafe_allow_html=True)
        marks = st.selectbox(
            "Marks",
            [2, 5, 10, 15],
            index=2,
            key="marks_select",
            label_visibility="collapsed",
        )

# ── Intent detection ──────────────────────────────────────────────────────────
_GEN_VERBS   = r"\b(generate|create|write|give|make|list|produce|show)\b"
_STUDY_NOUNS = r"\b(question|questions|mcq|mcqs|quiz|answer|answers|notes|revision|topic)\b"
_MARK_PATTERN = r"\b(\d+\s*[-–]?\s*mark|two.?mark|short.?answer|long.?answer|essay)\b"


def _detect_intent(text: str):
    t = text.lower()
    has_gen  = bool(re.search(_GEN_VERBS, t))
    has_noun = bool(re.search(_STUDY_NOUNS, t))
    has_mark = bool(re.search(_MARK_PATTERN, t))

    # Always treat summary requests as generation
    if re.search(r"\b(summar|overview)\b", t) and has_gen:
        m = re.search(r"\b(\d+)\b", t)
        return "summary", text, int(m.group(1)) if m else 1

    if not (has_gen or has_noun or has_mark):
        return "rag", text, 1

    if "mcq" in t or "multiple" in t or "choice" in t:
        qtype = "mcq"
    elif re.search(r"\b(10|ten|long|essay|detail)\b", t):
        qtype = "long_answer"
    elif re.search(r"\b(summar|overview|brief)\b", t):
        qtype = "summary"
    elif re.search(r"\b(important|key|main)\b", t):
        qtype = "important"
    else:
        qtype = "two_mark"

    m = re.search(r"\b(\d+)\b", t)
    num = int(m.group(1)) if m else 3
    return qtype, text, num


def _run_generation(qtype: str, topic: str, num: int) -> dict:
    result = generate(question_type=qtype, topic=topic, top_k=5, num_questions=num)
    return {
        "answer":  result.get("content", "⚠️ No content generated."),
        "sources": result.get("sources", []),
        "mode":    qtype,
        "style":   "gen",
    }


# ── Chat history ──────────────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ── Display history ───────────────────────────────────────────────────────────
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-user">🧑 {msg["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        style = msg.get("style", "medium")
        mode  = msg.get("mode", "rag")

        # Build badge
        if mode != "rag":
            badge = f'<span class="style-badge badge-gen">📝 {mode.replace("_"," ").title()}</span>'
            div_class = "chat-generated"
        else:
            badge_map = {
                "short": ('badge-short', '⚡ Short'),
                "medium": ('badge-medium', '📝 Medium'),
                "long":  ('badge-long', '📖 Long'),
                "exam":  ('badge-exam', '🎓 Exam'),
            }
            bcls, blbl = badge_map.get(style, ('badge-medium', '📝'))
            badge = f'<span class="style-badge {bcls}">{blbl}</span>'
            div_class = "chat-assistant"

        sources_html = "".join(
            f'<span class="source-pill">{s}</span>' for s in msg.get("sources", [])
        )
        content_safe = (msg["content"]
                        .replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;"))
        st.markdown(
            f'<div class="{div_class}">'
            f'{badge}<br>'
            f'{content_safe}'
            f'{"<br><br>" + sources_html if sources_html else ""}'
            f'</div>',
            unsafe_allow_html=True,
        )

# ── Quick action buttons ──────────────────────────────────────────────────────
if st.session_state.chat_history:
    last_answer = next(
        (m for m in reversed(st.session_state.chat_history) if m["role"] == "assistant"), None
    )
    if last_answer:
        st.markdown('<div class="action-row">', unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            if st.button("⚡ Make Shorter", key="btn_shorter"):
                st.session_state._quick_action = "Explain the previous answer in 1-2 sentences."
        with c2:
            if st.button("📖 More Detail", key="btn_detail"):
                st.session_state._quick_action = "Explain the previous answer in more detail."
        with c3:
            if st.button("🔁 Example", key="btn_example"):
                st.session_state._quick_action = "Give a practical example for the previous answer."
        with c4:
            if st.button("🧠 Generate Quiz", key="btn_quiz"):
                st.session_state._quick_action = "Generate 3 MCQ questions about the last topic."
        with c5:
            if st.button("🗑️ Clear Chat", key="btn_clear"):
                st.session_state.chat_history = []
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

# ── Input ─────────────────────────────────────────────────────────────────────
st.markdown("---")
col1, col2 = st.columns([5, 1])
with col1:
    # Pre-fill from quick action if triggered
    default_val = st.session_state.pop("_quick_action", "")
    user_input = st.text_input(
        "Your question",
        value=default_val,
        placeholder='"What is backpropagation?" · "Give 10-mark answer on CNNs" · "Summarise Chapter 3"',
        key="chat_input",
        label_visibility="collapsed",
    )
with col2:
    send = st.button("Send 🚀", use_container_width=True)

# ── Process ───────────────────────────────────────────────────────────────────
if send and user_input.strip():
    q = user_input.strip()
    intent, topic, num = _detect_intent(q)

    if intent == "rag":
        spinner_msg = "🔍 Searching document and generating answer…"
    else:
        spinner_msg = f"✨ Generating {intent.replace('_', '-')} content…"

    with st.spinner(spinner_msg):
        if intent == "rag":
            # Pass conversation history for follow-up context
            history_for_rag = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_history[-6:]
            ]
            response = rag_answer(
                question=q,
                answer_style=answer_style,
                marks=marks,
                conversation_history=history_for_rag,
            )
            response["mode"] = "rag"
        else:
            response = _run_generation(intent, topic, num)

    st.session_state.chat_history.append({"role": "user", "content": q})
    st.session_state.chat_history.append({
        "role":    "assistant",
        "content": response["answer"],
        "sources": response.get("sources", []),
        "mode":    response.get("mode", "rag"),
        "style":   response.get("style", answer_style),
    })
    st.rerun()
