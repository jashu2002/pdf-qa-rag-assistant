"""Streamlit UI: upload a PDF and chat with it.

Run:
    streamlit run app.py
"""
import os
import streamlit as st
from dotenv import load_dotenv

import rag

load_dotenv()

st.set_page_config(
    page_title="PDF Q&A Assistant",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Initialize session state for API key
if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""

# Determine active key (session state overrides environment)
env_key = os.getenv("GEMINI_API_KEY", "").strip()
has_env_key = bool(env_key and env_key not in ("your_key_here", "your_api_key_here"))

# Sidebar: BYOK (Bring Your Own Key) Settings
with st.sidebar:
    st.header("🔑 API Key Settings")
    st.caption("Bring your own Gemini API key to power document answers.")

    if has_env_key and not st.session_state.user_api_key:
        st.success("Default key loaded from server environment (`.env`).")
        key_input_label = "Override with your own Gemini API Key"
        key_placeholder = "Paste your personal key to override"
    else:
        key_input_label = "Your Gemini API Key"
        key_placeholder = "AIzaSy..."

    input_key = st.text_input(
        key_input_label,
        type="password",
        value=st.session_state.user_api_key,
        placeholder=key_placeholder,
        help="Get a free API key at https://aistudio.google.com/apikey",
    )

    if input_key != st.session_state.user_api_key:
        st.session_state.user_api_key = input_key.strip()
        st.rerun()

    active_key = st.session_state.user_api_key or (env_key if has_env_key else "")

    if st.session_state.user_api_key:
        st.success("Personal API key active for this session.")
        if st.button("Remove Key from Session", use_container_width=True):
            st.session_state.user_api_key = ""
            st.rerun()

    st.markdown("---")
    st.markdown(
        "**🔒 Privacy Guarantee**\n\n"
        "Your key is held strictly in memory for this session and sent directly to Google Gemini. "
        "It is never stored on disk, logged, or visible to other users."
    )
    st.markdown(
        "[Get a free Gemini API key →](https://aistudio.google.com/apikey)"
    )

# Main App Header
st.title("📄 PDF Q&A Assistant")
st.caption("Upload a document and ask questions. Answers are extracted strictly from your PDF.")

if not active_key:
    st.info(
        "💡 **No API key configured.** You can still upload PDFs and see the most relevant excerpts. "
        "To get complete AI-generated answers, enter your key in the left sidebar."
    )

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded and st.session_state.get("file_name") != uploaded.name:
    with st.spinner("Reading and indexing the document..."):
        pages = rag.extract_text(uploaded)
        chunks = rag.chunk_pages(pages)
        st.session_state.index = rag.DocumentIndex(chunks)
        st.session_state.file_name = uploaded.name
        st.session_state.history = []
    st.success(f"Indexed {len(pages)} pages into {len(chunks)} chunks.")

if "index" in st.session_state:
    for role, msg in st.session_state.history:
        st.chat_message(role).write(msg)

    question = st.chat_input("Ask something about the document")
    if question:
        st.chat_message("user").write(question)
        with st.spinner("Thinking..."):
            context = st.session_state.index.search(question, k=4)
            reply = rag.answer(question, context, api_key=active_key)
        st.chat_message("assistant").write(reply)
        with st.expander("Sources used"):
            for c in context:
                st.markdown(f"**Page {c['page']}** (similarity {c['score']})")
                st.write(c["text"][:400] + "...")
        st.session_state.history += [("user", question), ("assistant", reply)]
