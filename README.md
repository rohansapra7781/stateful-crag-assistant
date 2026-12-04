# Agentic Research Paper Assistant (Corrective RAG)

An end-to-end **Corrective RAG (CRAG)** system for multi-paper retrieval, relevance grading, and grounded question answering. Built as a stateful **LangGraph** workflow with **FAISS** vector search, **Pydantic** structured outputs, **DuckDuckGo** web search fallback, **SQLite** thread checkpointing, and **LangSmith** observability, served via **FastAPI** and **Streamlit**.

**Live API Docs (Railway):** [stateful-crag-assistant-production.up.railway.app/docs](https://stateful-crag-assistant-production.up.railway.app/docs)

---

## Architecture & Workflow

![CRAG Workflow Architecture](workflow_architecture.png)

Every query executes through a deterministic **LangGraph `StateGraph`** persisted by `thread_id` via `SqliteSaver`:

1. **`retrieve`:** Queries the local **FAISS** vector index for top-k relevant document chunks across ingested research papers.
2. **`grade_documents`:** Uses structured **Pydantic** grading to filter out low-relevance context before generation.
3. **`generate`:** Synthesizes a grounded response from verified chunks and evaluates output faithfulness.
4. **Conditional Routing:**
   - **`useful`:** Returns the final grounded answer directly.
   - **`hallucinated`:** Routes to `hallucination_fallback` to regenerate or constrain unsupported claims.
   - **`not_useful`:** Falls back to `web_search_node` (DuckDuckGo) when local PDFs lack coverage.

---

## Tech Stack

- **Agent Orchestration & Observability:** LangGraph (`StateGraph`, `SqliteSaver`), LangChain, LangSmith
- **Models, Retrieval & Tools:** OpenAI API, FAISS, Pydantic, DuckDuckGo Search
- **Backend & Frontend:** FastAPI, Uvicorn, Streamlit
- **Deployment & Containerization:** Docker (`python:3.11-slim`), Railway

---

## Project Structure

```text
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI application and endpoints
│   ├── graph.py                 # LangGraph StateGraph nodes and conditional edges
│   ├── ingestion.py             # PDF chunking, embedding, and FAISS indexing
│   ├── schemas.py               # Pydantic request, response, and grading schemas
│   ├── tools.py                 # Retriever and DuckDuckGo web search tools
│   ├── streamlit_app.py         # Interactive Streamlit frontend
│   ├── run_evaluation.py        # RAG retrieval and generation evaluation script
│   ├── run_evaluation2.py       # Extended evaluation benchmark script
│   ├── inspect_embeddings.py    # FAISS index inspection utility
│   ├── diagram.py               # Graph visualization helper
│   └── generate_diagrams.py     # Architecture diagram generator
├── data/                        # Source research papers
├── faiss_index/                 # Pre-built FAISS vector store
├── Dockerfile                   # Production container definition
├── .dockerignore                # Excludes local venv, secrets, and SQLite locks
├── requirements.txt             # Python dependencies
├── rag_evaluation_results.csv   # Benchmark evaluation metrics
└── workflow_architecture.png    # Compiled LangGraph state diagram
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Health check confirming service availability |
| `POST` | `/upload` | Ingests a research paper PDF, chunks text, and updates the FAISS index |
| `POST` | `/query` | Executes the stateful CRAG workflow for a user query and `thread_id` |

---

## Environment Variables

Create a `.env` file in the project root (or configure in Railway **Variables**) with:

```env
OPENAI_API_KEY=your_openai_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=[https://api.smith.langchain.com](https://api.smith.langchain.com)
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=stateful-crag-assistant
```

---

## Running Locally

### Option 1: Docker

```bash
# Build the container image
docker build -t crag-api .

# Run with port mapping and runtime environment variables
docker run --rm -p 8000:8000 --env-file .env crag-api
```

Open `http://localhost:8000/docs` to test endpoints via Swagger UI.

### Option 2: Python Virtual Environment

```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# (Optional) Start Streamlit UI in a separate terminal
streamlit run app/streamlit_app.py
```

---

## Deployment Notes

- **Dynamic Port Binding:** The container startup command binds Uvicorn to `0.0.0.0` and reads Railway's injected `${PORT:-8000}` environment variable at runtime.
- **State Persistence:** Uploaded PDFs (`faiss_index/`) and LangGraph conversation checkpoints (`checkpoints.sqlite`) write to local container storage by default; attach a persistent volume when deploying multi-session stateful workloads.

---

## Author

**Rohan Sapra**  
[GitHub](https://github.com/rohansapra7781) · [LinkedIn](https://www.linkedin.com/in/rohan-sapra-7a272228a)