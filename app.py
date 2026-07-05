"""
app.py
AstraMind AI's Streamlit interface. Wires together:
- Sidebar: document upload + knowledge base stats
- Main area: chat conversation (left) + evidence/citation panel (right)
- Session-scoped ConversationMemory for multi-turn query condensation
"""

import streamlit as st
from pathlib import Path

from rag.pipeline import ingest_files, answer_query
from rag.memory import ConversationMemory
from rag.vectordb import collection_count, reset_collection
from rag.config import UPLOAD_DIR, SUPPORTED_EXTENSIONS
from ui.components import (
    inject_custom_css,
    render_header,
    render_sidebar_stats,
    render_evidence_panel,
    render_chat_empty_state,
    render_supported_formats,
)

st.set_page_config(page_title="AstraMind AI", page_icon="🔷", layout="wide")
inject_custom_css()

if "memory" not in st.session_state:
    st.session_state.memory = ConversationMemory()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "latest_context" not in st.session_state:
    st.session_state.latest_context = []

with st.sidebar:
    st.markdown("### AstraMind AI")
    st.caption("RAG Research Console — ask questions grounded in your own documents.")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    render_supported_formats()

    if uploaded_files:
        if st.button("Index documents", use_container_width=True):
            saved_paths = []
            for uf in uploaded_files:
                dest = Path(UPLOAD_DIR) / uf.name
                dest.write_bytes(uf.getbuffer())
                saved_paths.append(dest)

            with st.spinner("Reading, chunking, and embedding your documents..."):
                num_chunks = ingest_files(saved_paths)

            st.toast(f"✓ Indexed {num_chunks} chunks from {len(saved_paths)} document(s)")

    st.divider()

    num_files = len(list(Path(UPLOAD_DIR).glob("*")))
    render_sidebar_stats(num_files=num_files, num_chunks=collection_count())

    st.divider()
    if st.button("Clear knowledge base", use_container_width=True):
        reset_collection()

        # Also remove the raw uploaded files, not just the vector DB --
        # otherwise the sidebar would show 0 chunks while stale files
        # from a previous session still sit in uploads/, which is
        # confusing and would get silently re-ingested if a user later
        # clicks "Index documents" again without re-uploading.
        for f in Path(UPLOAD_DIR).glob("*"):
            if f.name != ".gitkeep":
                f.unlink()

        st.session_state.memory.clear()
        st.session_state.chat_history = []
        st.session_state.latest_context = []
        st.rerun()

render_header(num_chunks=collection_count())

conversation_col, evidence_col = st.columns([0.65, 0.35])

with conversation_col:
    if not st.session_state.chat_history:
        render_chat_empty_state()

    for turn in st.session_state.chat_history:
        avatar = "🧑" if turn["role"] == "user" else "🔷"
        with st.chat_message(turn["role"], avatar=avatar):
            st.write(turn["content"])

    query = st.chat_input("Ask a question about your uploaded documents...")

    if query:
        if collection_count() == 0:
            st.warning("Upload and ingest at least one document first.")
        else:
            with st.chat_message("user", avatar="🧑"):
                st.write(query)
            st.session_state.chat_history.append({"role": "user", "content": query})

            with st.status("Searching knowledge base...", expanded=True) as status:
                st.write("Embedding query...")
                stream, context_chunks, standalone_question = answer_query(
                    query, memory=st.session_state.memory
                )
                st.write("✓ Semantic search")
                st.write("✓ BM25 keyword search")
                st.write("✓ Hybrid ranking")
                if standalone_question != query:
                    st.caption(f"Searched as: \"{standalone_question}\"")
                status.update(label="Done", state="complete", expanded=False)

            with st.chat_message("assistant", avatar="🔷"):
                full_answer = st.write_stream(stream)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": full_answer}
            )
            st.session_state.memory.add_turn("user", query)
            st.session_state.memory.add_turn("assistant", full_answer)
            st.session_state.latest_context = context_chunks
            st.rerun()

with evidence_col:
    render_evidence_panel(st.session_state.latest_context)