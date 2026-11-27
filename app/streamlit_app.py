import os
import shutil
import sys
import tempfile
import uuid
import streamlit as st
from dotenv import load_dotenv

# Ensure root directory is in Python path so "from app..." imports work on Streamlit Cloud
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()

# Load OpenAI key from Streamlit Secrets if running on Streamlit Cloud
try:
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass

from app.ingestion import process_pdf_and_create_index
from app.graph import app_graph

st.set_page_config(
    page_title="Agentic Research Paper Assistant",
    page_icon="📑",
    layout="wide",
)

st.title("📑 Agentic Research Paper Assistant")
st.caption(
    "Corrective RAG (CRAG) powered by LangGraph, FAISS & DuckDuckGo"
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "uploaded_doc" not in st.session_state:
    st.session_state.uploaded_doc = None

# --- SIDEBAR: Document Upload & Status ---
with st.sidebar:
    st.header("📄 Ingestion & Settings")
    uploaded_file = st.file_uploader("Upload a Research Paper (PDF)", type=["pdf"])

    if uploaded_file and st.button("Index Document", use_container_width=True):
        with st.spinner("Processing & indexing PDF into FAISS..."):
            temp_dir = tempfile.mkdtemp()
            temp_file_path = os.path.join(temp_dir, uploaded_file.name)
            try:
                with open(temp_file_path, "wb") as buffer:
                    buffer.write(uploaded_file.getvalue())

                process_pdf_and_create_index(temp_file_path)
                st.session_state.uploaded_doc = uploaded_file.name
                st.success(f"Indexed: {st.session_state.uploaded_doc}")
            except Exception as e:
                st.error(f"Error ingesting PDF: {e}")
            finally:
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir)

    st.divider()
    if st.session_state.uploaded_doc:
        st.info(f"**Active Index:** {st.session_state.uploaded_doc}")
    else:
        st.info("**Active Index:** Pre-loaded USSTE Patent Index (FAISS)")

    st.caption(f"**Session Thread ID:** `{st.session_state.thread_id[:8]}...`")
    if st.button("Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

# --- CHAT INTERFACE ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "web_used" in msg and msg["web_used"]:
            st.badge("🌐 Web Search Fallback Used")
        if "sources" in msg and msg["sources"]:
            with st.expander("📚 Sources"):
                for src in msg["sources"]:
                    st.write(f"- `{src}`")

if user_query := st.chat_input("Ask a question about your paper or anything else..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing and reasoning..."):
            try:
                config = {"configurable": {"thread_id": st.session_state.thread_id}}
                initial_state = {
                    "question": user_query,
                    "documents": [],
                    "web_search": False,
                    "generation": "",
                    "sources": [],
                }

                final_state = app_graph.invoke(initial_state, config=config)

                answer = final_state.get("generation", "No response generated.")
                sources = final_state.get("sources", [])
                web_used = final_state.get("web_search", False)

                st.markdown(answer)
                if web_used:
                    st.info("🌐 Document chunks lacked relevance. Web search fallback was used.")
                if sources:
                    with st.expander("📚 Sources"):
                        for src in sources:
                            st.write(f"- `{src}`")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "web_used": web_used,
                })
            except Exception as err:
                st.error(f"Graph execution failed: {err}")