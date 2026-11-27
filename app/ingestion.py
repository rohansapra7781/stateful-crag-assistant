import os
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

INDEX_DIR = "faiss_index"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

def process_pdf_and_create_index(file_path:str):
    """Extracts layout aware markdown from PDF, chunks text and creates a local FAISS index."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found at:{file_path}")

    print(f"[Ingestion] Extracting rich markdown from: {file_path}...")

    loader = PyMuPDF4LLMLoader(file_path=file_path)
    docs = loader.load()

    # Semantic chunking with markdown:
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=180,
    separators=["\n## ","\n### ","\n\n","\n", " "],
    )

    split_docs = text_splitter.split_documents(docs)

    # Create FAISS vector store and save it to the disk:

    vector_store = FAISS.from_documents(split_docs, embedding_model)

    vector_store.save_local(INDEX_DIR)

    print(f"[Ingestion] Success! Local index saved to '{INDEX_DIR}/'.")
    return vector_store

def get_retriever(k: int=4):
    """Loads the persisted local FAISS index and returns a retriever."""
    if not os.path.exists(INDEX_DIR):
        raise FileNotFoundError(
            f"FAISS index folder '{INDEX_DIR}' not found."
        )

    vector_store = FAISS.load_local(
        INDEX_DIR, embedding_model, allow_dangerous_deserialization=True
    )
    return vector_store.as_retriever(search_kwargs={"k":k})

