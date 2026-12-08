"""Streamlit UI. Run: streamlit run app.py"""
import uuid

import streamlit as st

from docpilot import agent, ingest, rag_chain
from docpilot.config import UPLOAD_DIR

st.set_page_config(page_title="DocPilot", page_icon="📄", layout="wide")
st.title("📄 DocPilot: chat with your documents")

if "thread" not in st.session_state:
    st.session_state.thread = str(uuid.uuid4())
    st.session_state.history = []

with st.sidebar:
    st.header("1. Add documents")
    files = st.file_uploader("PDF, CSV, TXT or MD", type=["pdf", "csv", "txt", "md"], accept_multiple_files=True)
    if st.button("Index files", disabled=not files):
        for f in files:
            dest = UPLOAD_DIR / f.name
            dest.write_bytes(f.getbuffer())
            with st.spinner(f"Indexing {f.name}..."):
                n = ingest.add_documents(ingest.load_file(dest))
            st.success(f"{f.name}: {n} chunks")
    url = st.text_input("...or a web page URL")
    if st.button("Index URL", disabled=not url):
        with st.spinner("Fetching..."):
            st.success(f"{ingest.add_documents(ingest.load_url(url))} chunks added")

    st.header("2. Indexed")
    for src, n in ingest.list_sources().items():
        st.caption(f"{src}: {n} chunks")
    if st.button("Clear index"):
        ingest.reset_index()
        st.rerun()

    st.header("3. Mode")
    mode = st.radio("Answer with", ["RAG chain", "Agent (LangGraph + tools)"],
                    help="RAG chain: retrieve then answer. Agent: decides which tools to call (search, CSV analysis, calculator) and remembers the conversation.")
    if st.button("New conversation"):
        st.session_state.thread = str(uuid.uuid4())
        st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).markdown(text)

if q := st.chat_input("Ask about your documents"):
    st.chat_message("user").markdown(q)
    st.session_state.history.append(("user", q))
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                if mode.startswith("Agent"):
                    out = agent.chat(q, st.session_state.thread)
                    st.markdown(out["answer"])
                    if out["steps"]:
                        with st.expander("Agent steps"):
                            for s in out["steps"]:
                                st.code(f"{s['tool']}({s['args']})")
                else:
                    out = rag_chain.ask(q)
                    st.markdown(out["answer"])
                    with st.expander("Sources"):
                        for s in out["sources"]:
                            page = f", page {s['page'] + 1}" if isinstance(s["page"], int) else ""
                            st.markdown(f"**[{s['n']}] {s['source']}{page}**: {s['snippet']}...")
            st.session_state.history.append(("assistant", out["answer"]))
        except RuntimeError as e:
            st.error(str(e))
