"""
app.py
──────
SmartStudy AI — Streamlit Frontend
Entry point: run with `streamlit run app.py`
"""

import os
import streamlit as st

# ── Page config (must be first Streamlit call) ─────────────────
st.set_page_config(
    page_title="SmartStudy AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Internal imports ───────────────────────────────────────────
from config import GROQ_API_KEY
from utils.helpers import (
    ensure_dirs, save_uploaded_file,
    format_sources, grade_emoji, init_session_state, validate_api_key,
    validate_question, truncate,
)
from rag.loader     import load_pdf
from rag.chunker    import chunk_documents
from rag.embeddings import upsert_chunks, list_indexed_documents, get_document_count
from rag.generator  import generate_answer
from quiz.quiz_generator import generate_mcq, generate_short_answer
from quiz.evaluator import evaluate_mcq_batch, evaluate_saq_batch

# ── Global setup ───────────────────────────────────────────────
ensure_dirs()
init_session_state()

# ═══════════════════════════════════════════════════════════════
# CSS
# ═══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Lora:ital,wght@0,400;0,600;1,400&family=Inter:wght@300;400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.5rem !important; max-width: 1100px; }

.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4338ca 100%);
    border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem;
    position: relative; overflow: hidden;
}
.hero-banner::before {
    content: ''; position: absolute; top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(99,102,241,0.3) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'Lora', serif; font-size: 2rem; font-weight: 600;
    color: #e0e7ff; margin: 0 0 0.3rem 0;
}
.hero-sub {
    font-family: 'Inter', sans-serif; font-size: 0.9rem;
    color: #a5b4fc; margin: 0; font-weight: 300;
}

.chat-user {
    background: #ede9fe; border-left: 4px solid #7c3aed;
    border-radius: 0 12px 12px 0; padding: 0.8rem 1rem;
    margin: 0.4rem 0; font-size: 0.92rem; color: #1e1b4b;
}
.chat-assistant {
    background: #f0fdf4; border-left: 4px solid #059669;
    border-radius: 0 12px 12px 0; padding: 0.8rem 1rem;
    margin: 0.4rem 0; font-size: 0.92rem; color: #064e3b;
}

.source-card {
    background: #fafafa; border: 1px solid #e0e0e0;
    border-radius: 10px; padding: 0.9rem 1.1rem;
    margin: 0.4rem 0; font-size: 0.82rem; color: #374151;
}
.source-card .chunk-label {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    color: #6366f1; font-weight: 600; text-transform: uppercase;
    letter-spacing: 0.08em;
}
.source-card .chunk-text {
    background: #f3f4f6; border-radius: 6px;
    padding: 0.5rem 0.7rem; margin-top: 0.4rem;
    font-style: italic; color: #4b5563;
    border-left: 3px solid #c7d2fe; line-height: 1.5;
}

.quiz-card {
    background: white; border: 1px solid #e5e7eb;
    border-radius: 14px; padding: 1.2rem 1.5rem;
    margin: 0.8rem 0; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.quiz-q-num {
    font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
    color: #9ca3af; text-transform: uppercase;
    letter-spacing: 0.1em; margin-bottom: 0.3rem;
}
.quiz-question {
    font-family: 'Lora', serif; font-size: 1rem;
    font-weight: 600; color: #1f2937; margin-bottom: 0.5rem;
}

.result-correct {
    background: #f0fdf4;
    border: 1px solid #86efac;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.4rem 0;
    color: #14532d !important;
}

.result-wrong {
    background: #fff1f2;
    border: 1px solid #fda4af;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.4rem 0;
    color: #881337 !important;
}

.result-partial {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.4rem 0;
    color: #92400e !important;
}

.score-badge {
    background: linear-gradient(135deg, #1e1b4b, #4338ca);
    color: white; border-radius: 16px;
    padding: 1.5rem 2rem; text-align: center; margin: 1rem 0;
}
.score-big {
    font-size: 3rem; font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
}

.info-box {
    background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 10px; padding: 0.8rem 1rem;
    font-size: 0.85rem; color: #1e40af; margin: 0.4rem 0;
}

section[data-testid="stSidebar"] { background: #1e1b4b !important; }
section[data-testid="stSidebar"] * { color: #e0e7ff !important; }

.stButton > button {
    background: #4338ca; color: white; border: none;
    border-radius: 8px; font-weight: 500; transition: all 0.2s;
}
.stButton > button:hover {
    background: #3730a3; transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(67,56,202,0.3);
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# HELPER: render source chunks (Explainable AI panel)
# ═══════════════════════════════════════════════════════════════

def render_sources(chunks):
    """Render retrieved source chunks with explainability info."""
    if not chunks:
        st.caption("No source chunks available.")
        return
    for i, chunk in enumerate(chunks, 1):
        similarity_pct = max(0, min(100, int((1 - chunk["distance"]) * 100)))
        st.markdown(
            f'<div class="source-card">'
            f'<div class="chunk-label">Source {i} &nbsp;·&nbsp; '
            f'{chunk["source"]} &nbsp;·&nbsp; Page {chunk["page"]} '
            f'&nbsp;·&nbsp; Relevance: {similarity_pct}%</div>'
            f'<div class="chunk-text">{truncate(chunk["text"], 380)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🎓 SmartStudy AI")
    st.markdown("---")

    api_ok = validate_api_key(GROQ_API_KEY)
    #if api_ok:
       # st.success("✅ Groq API connected")
    #else:
        #st.error("⚠️ Add your Groq API key to config.py")

    st.markdown("---")
    st.markdown("### 🎛️ Mode")
    mode = st.radio(
        "Select mode:",
        ["📚 Study (Q&A)", "📝 Quiz Generator"],
        key="app_mode",
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### 📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        label_visibility="collapsed",
    )
    if uploaded_files:
        for uf in uploaded_files:
            if uf.name not in st.session_state.indexed_files:
                with st.spinner(f"Processing {uf.name}…"):
                    try:
                        path = save_uploaded_file(uf)
                        pages = load_pdf(path)
                        chunks = chunk_documents(pages)
                        n = upsert_chunks(chunks)

                        st.session_state.indexed_files.append(uf.name)

                        st.success(f"✅ {uf.name} — {n} chunks indexed")

                    except Exception as e:
                        import traceback

                        st.error(f"❌ {str(e)}")

                        st.code(traceback.format_exc())
    st.markdown("---")
    st.markdown("### 📋 Indexed Documents")

    docs = list_indexed_documents()
    count = get_document_count()

    if docs:
        for d in docs:
            st.markdown(f"• {d}")

        st.caption(f"Total chunks: {count}")

        if st.button("🗑️ Clear Database"):
            from rag.embeddings import clear_collection

            clear_collection()

            st.session_state.indexed_files = []

            st.success("Database cleared successfully!")

            st.rerun()

    else:
        st.caption("No documents indexed yet.")

    if st.session_state.chat_history:
        st.markdown("---")

        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []

            st.rerun()

# ═══════════════════════════════════════════════════════════════
# HERO BANNER
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-banner">
    <p class="hero-title">🎓 SmartStudy AI</p>
    <p class="hero-sub">RAG-powered learning assistant · Quiz generation · Explainable AI</p>
</div>
""", unsafe_allow_html=True)

if not api_ok:
    st.markdown("""
    <div class="info-box">
        ⚙️ Open <code>config.py</code> and paste your
        <a href="https://console.groq.com" target="_blank">Groq API key</a>
        into <code>GROQ_API_KEY</code>.
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ═══════════════════════════════════════════════════════════════
# MODE: STUDY (Q&A)
# ═══════════════════════════════════════════════════════════════

if "Study" in mode:
    st.markdown("## 💬 Ask Your Documents")

    if not list_indexed_documents():
        st.markdown("""
        <div class="info-box">
            📂 Upload one or more PDF files using the sidebar to get started.
        </div>
        """, unsafe_allow_html=True)
    else:
        # Render chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">🙋 <strong>You:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant">🤖 <strong>SmartStudy AI:</strong><br>{msg["content"]}</div>',
                    unsafe_allow_html=True,
                )
                if msg.get("sources"):
                    with st.expander("🔍 View Sources & Evidence", expanded=False):
                        render_sources(msg["sources"])

        # Chat input
        user_q = st.chat_input("Ask a question about your documents…")
        if user_q:
            if not validate_question(user_q):
                st.warning("Please enter a valid question (at least 3 characters).")
            else:
                st.session_state.chat_history.append(
                    {"role": "user", "content": user_q}
                )
                with st.spinner("🔍 Retrieving context and generating answer…"):
                    try:
                        history = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.chat_history[:-1]
                        ]
                        answer, chunks = generate_answer(user_q, chat_history=history)
                    except Exception as e:
                        answer = f"⚠️ Error: {e}"
                        chunks = []

                st.session_state.chat_history.append({
                    "role":    "assistant",
                    "content": answer,
                    "sources": chunks,
                })
                st.rerun()


# ═══════════════════════════════════════════════════════════════
# MODE: QUIZ GENERATOR
# ═══════════════════════════════════════════════════════════════

elif "Quiz" in mode:
    st.markdown("## 📝 Quiz Generator")

    if not list_indexed_documents():
        st.markdown("""
        <div class="info-box">
            📂 Upload PDF files first to generate a quiz.
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # ── Quiz config ────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        topic = st.text_input(
            "Quiz topic or keyword",
            placeholder="e.g. machine learning, photosynthesis, World War II…",
            key="quiz_topic",
        )
    with col2:
        quiz_type_sel = st.selectbox(
            "Question type",
            ["Multiple Choice (MCQ)", "Short Answer"],
            key="quiz_type_sel",
        )
    with col3:
        n_questions = st.slider("# Questions", min_value=2, max_value=10, value=5)

    generate_btn = st.button("🚀 Generate Quiz", use_container_width=True)

    if generate_btn:
        if not topic.strip():
            st.warning("Please enter a topic or keyword.")
        else:
            with st.spinner("🤖 Generating quiz from your documents…"):
                try:
                    if "MCQ" in quiz_type_sel:
                        questions = generate_mcq(topic, n=n_questions)
                        q_type = "mcq"
                    else:
                        questions = generate_short_answer(topic, n=n_questions)
                        q_type = "saq"

                    st.session_state.current_quiz  = questions
                    st.session_state.quiz_type     = q_type
                    st.session_state.quiz_answers  = {}
                    st.session_state.quiz_results  = None
                    st.session_state.quiz_submitted = False
                except Exception as e:
                    st.error(f"❌ Quiz generation failed: {e}")

    # ── Render quiz form ───────────────────────────────────────
    if st.session_state.current_quiz and not st.session_state.quiz_submitted:
        questions = st.session_state.current_quiz
        q_type    = st.session_state.quiz_type

        st.markdown("---")
        st.markdown(f"### 📋 Quiz — {len(questions)} Questions")

        with st.form("quiz_form"):
            for i, q in enumerate(questions):
                st.markdown(
                    f'<div class="quiz-card">'
                    f'<div class="quiz-q-num">Question {i+1} of {len(questions)}</div>'
                    f'<div class="quiz-question">{q["question"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if q_type == "mcq":
                    opts = q["options"]
                    option_labels = [f"{k}: {v}" for k, v in opts.items()]
                    chosen = st.radio(
                        f"Answer Q{i+1}:",
                        option_labels,
                        key=f"mcq_{i}",
                        index=None,
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[i] = chosen[0] if chosen else ""
                else:
                    answer = st.text_area(
                        f"Answer Q{i+1}:",
                        key=f"saq_{i}",
                        height=100,
                        placeholder="Type your answer here…",
                        label_visibility="collapsed",
                    )
                    st.session_state.quiz_answers[i] = answer

                st.markdown("---")

            submitted = st.form_submit_button(
                "✅ Submit Quiz for Evaluation", use_container_width=True
            )

        if submitted:
            with st.spinner("🤖 Evaluating your answers…"):
                try:
                    if q_type == "mcq":
                        results = evaluate_mcq_batch(
                            questions, st.session_state.quiz_answers
                        )
                    else:
                        results = evaluate_saq_batch(
                            questions, st.session_state.quiz_answers
                        )
                    st.session_state.quiz_results  = results
                    st.session_state.quiz_submitted = True
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Evaluation failed: {e}")

    # ── Results ────────────────────────────────────────────────
    if st.session_state.quiz_submitted and st.session_state.quiz_results:
        results = st.session_state.quiz_results
        q_type  = st.session_state.quiz_type
        pct     = results["percentage"]
        grade   = results["grade"]
        emoji   = grade_emoji(grade)

        st.markdown(
            f'<div class="score-badge">'
            f'<div class="score-big">{emoji} {grade}</div>'
            f'<div style="font-size:1.4rem;margin-top:0.3rem;">'
            f'{results["total_score"]} / {results["max_score"]}'
            f' &nbsp;·&nbsp; {pct}%</div>'
            f'<div style="font-size:0.85rem;color:#c7d2fe;margin-top:0.3rem;">'
            f'SmartStudy AI Evaluation</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### 📊 Detailed Results")

        for i, res in enumerate(results["results"], 1):
            if q_type == "mcq":
                correct = res.get("is_correct", False)
                css_cls = "result-correct" if correct else "result-wrong"
                icon    = "✅" if correct else "❌"
                correct_text = res.get("correct_text", "")
                st.markdown(
                    f'<div class="{css_cls}">'
                    f'<strong>Q{i}: {res.get("question","")}</strong><br>'
                    f'{icon} Your answer: <strong>{res.get("student_option","—")}</strong>'
                    f' &nbsp;·&nbsp; Correct: <strong>'
                    f'{res.get("correct_option","—")} — {correct_text}</strong><br>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                score   = res.get("score", 0)
                max_s   = res.get("max_score", 10)
                if score >= max_s * 0.8:
                    css_cls = "result-correct"
                elif score >= max_s * 0.5:
                    css_cls = "result-partial"
                else:
                    css_cls = "result-wrong"
                st.markdown(
                    f'<div class="{css_cls}">'
                    f'<strong>Q{i}: {res.get("question","")}</strong><br>'
                    f'Score: <strong>{score}/{max_s}</strong><br>'
                    f'<em>{res.get("feedback","")}</em><br>'
                    f'<strong>Model answer:</strong> {res.get("ideal_answer","")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        if st.button("🔄 Try Another Quiz"):
            st.session_state.current_quiz  = None
            st.session_state.quiz_results  = None
            st.session_state.quiz_submitted = False
            st.session_state.quiz_answers  = {}
            st.rerun()
