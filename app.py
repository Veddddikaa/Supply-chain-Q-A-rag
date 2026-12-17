import html
import time
from pathlib import Path

import streamlit as st

from src.rag import retrieve, stream_answer, LLM_MODEL

st.set_page_config(page_title="Supply Chain Q&A", page_icon="📦", layout="centered")

st.markdown(
    """
    <style>
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #1f3c88 0%, #2a9d8f 100%);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero .title { font-size: 1.9rem; font-weight: 700; color: white; }
    .hero .sub { margin-top: .4rem; opacity: .92; font-size: .95rem; color: white; }
    .src-card {
        border: 1px solid rgba(128,128,128,.25);
        border-left: 4px solid #2a9d8f;
        border-radius: 8px;
        padding: .6rem .8rem;
        margin-bottom: .6rem;
        font-size: .88rem;
    }
    .src-card .meta { font-weight: 600; margin-bottom: .2rem; }
    .src-card .snip { opacity: .8; }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLES = [
    "What percentage of manufacturers are concerned about supply chain disruption over the next 12 months?",
    "According to the Supply Technologies report, what strategies can manufacturers use to build resilience?",
    "According to the Supply Technologies report, why can switching to an alternative supplier take a long time after a disruption?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    k = st.slider("Chunks to retrieve (k)", min_value=3, max_value=8, value=5)
    st.caption(f"Model: `{LLM_MODEL}` (running locally via Ollama)")

    pdf_dir = Path("data/pdfs")
    pdfs = sorted(p.name for p in pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    st.subheader(f"📚 Documents ({len(pdfs)})")
    for name in pdfs:
        st.caption(f"• {name}")

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Header ----------
st.markdown(
    f"""
    <div class="hero">
      <div class="title">📦 Supply Chain Document Q&A</div>
      <div class="sub">Ask questions about your supply chain reports. Every answer cites its source
      document and page. Runs fully local with Ollama ({html.escape(LLM_MODEL)}).</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def show_sources(sources):
    with st.expander(f"📄 Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(
                f'<div class="src-card">'
                f'<div class="meta">[{i}] {html.escape(s["file"])} · p.{s["page"]}</div>'
                f'<div class="snip">{html.escape(s["snippet"])}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def set_pending(q):
    st.session_state.pending = q


# ---------- Example questions (only on an empty chat) ----------
if not st.session_state.messages:
    st.markdown("##### 💡 Try one of these")
    for ex in EXAMPLES:
        st.button(ex, on_click=set_pending, args=(ex,))

# ---------- Chat history ----------
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🧑‍💼" if m["role"] == "user" else "📦"):
        st.markdown(m["content"])
        if m.get("sources"):
            show_sources(m["sources"])
        if m.get("meta"):
            st.caption(m["meta"])

# ---------- New question ----------
question = st.chat_input("Ask a question about the reports...") or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💼"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="📦"):
        try:
            with st.spinner("🔎 Searching documents..."):
                docs = retrieve(question, k=k)
            start = time.time()
            text = st.write_stream(stream_answer(question, docs))
            elapsed = time.time() - start
        except Exception as e:
            st.error(
                "Could not generate an answer. Check that Ollama is running "
                "(`ollama serve`) and the index exists (`python src/ingest.py`)."
            )
            st.caption(f"Details: {e}")
            st.stop()

        sources = [
            {
                "file": d.metadata["source"],
                "page": d.metadata["page"] + 1,
                "snippet": d.page_content[:300].replace("\n", " ") + "...",
            }
            for d in docs
        ]
        show_sources(sources)
        meta = f"⏱️ {elapsed:.1f}s · {LLM_MODEL} · {len(docs)} chunks retrieved"
        st.caption(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources, "meta": meta}
    )