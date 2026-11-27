import base64
import json
import requests

hld_mermaid = """flowchart TB
    subgraph Client_Layer ["Client Presentation Layer"]
        UI["Streamlit Frontend (Chat Interface, File Uploader, Session Management)"]
    end
    subgraph API_Layer ["Backend Application Tier (FastAPI)"]
        API["FastAPI App (Endpoints: /query, /upload)"]
        IngestionEngine["Ingestion Engine (PyMuPDF4LLM & Markdown Splitter)"]
    end
    subgraph Orchestration_Layer ["Agentic Decision Layer (LangGraph)"]
        CRAG["Corrective RAG (CRAG) State Machine"]
    end
    subgraph External_Services ["External Foundation & Web Services"]
        LLM["OpenAI LLM (ChatOpenAI: Generation & Self-Reflection Grading)"]
        EmbedModel["OpenAI Embeddings (text-embedding-3-small)"]
        DDG["DuckDuckGo Search Engine (Web Fallback)"]
    end
    subgraph Storage_Layer ["Persistence & Storage Tier"]
        VectorDB[("FAISS Local Index (index.faiss + index.pkl)")]
        Checkpointer[("SQLite Database (checkpoints.sqlite)")]
    end
    UI <-->|HTTP REST / Streaming| API
    API -->|Raw Document| IngestionEngine
    IngestionEngine -->|Generate Embeddings| EmbedModel
    EmbedModel -->|Dense Vectors| IngestionEngine
    IngestionEngine -->|Save Chunks & Embeddings| VectorDB
    API -->|Invoke with Thread Config| CRAG
    CRAG <-->|Retrieve Top-K Chunks| VectorDB
    CRAG <-->|LLM Invocation & Reflection| LLM
    CRAG <-->|Live Context Augmentation| DDG
    CRAG <-->|State Snapshot / Memory| Checkpointer
"""

lld_mermaid = """flowchart TD
    subgraph Data_Contracts ["Data Contracts & Schemas"]
        direction TB
        StateDef["GraphState (TypedDict): question, documents, generation, sources, web_search"]
        GradeDoc["GradeDocuments: binary_score Literal['yes', 'no']"]
        GradeHallucination["GradeHallucinations: binary_score Literal['yes', 'no']"]
        GradeAnswer["GradeAnswer: binary_score Literal['yes', 'no']"]
    end
    subgraph Graph_Execution ["LangGraph Runtime Pipeline"]
        START(["START"]) --> retrieve["retrieve(state)"]
        retrieve --> grade_documents["grade_documents(state)"]
        grade_documents --> decide_next{"decide_next_node(state)"}
        decide_next -- "web_search is True" --> web_search["web_search_node(state)"]
        decide_next -- "web_search is False" --> generate["generate(state)"]
        web_search --> generate
        generate --> check_eval{"check_hallucination_and_relevance(state)"}
        check_eval -- "useful" --> END(["END"])
        check_eval -- "not_useful" --> web_search
        check_eval -- "hallucinated" --> fallback["hallucination_fallback(state)"]
        fallback --> END
    end
    Data_Contracts -.-> Graph_Execution
"""


def save_mermaid_image(mermaid_code: str, output_path: str):
  # 1. Wrap the diagram string in the expected Mermaid JSON structure
  payload = json.dumps({"code": mermaid_code, "mermaid": {"theme": "default"}})

  # 2. Encode to URL-safe base64
  encoded = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii")
  url = f"https://mermaid.ink/img/pako:{encoded}"

  # Fallback to standard base64 if pako isn't used
  standard_encoded = base64.b64encode(payload.encode("utf-8")).decode("ascii")
  fallback_url = f"https://mermaid.ink/img/{standard_encoded}"

  headers = {"User-Agent": "Mozilla/5.0"}

  # Try fetching rendered image
  response = requests.get(fallback_url, headers=headers)
  if response.status_code == 200:
    with open(output_path, "wb") as f:
      f.write(response.content)
    print(f"Successfully generated: {output_path}")
  else:
    print(
        f"Failed to generate {output_path}. Server returned HTTP"
        f" {response.status_code}: {response.text[:100]}"
    )


if __name__ == "__main__":
  save_mermaid_image(hld_mermaid, "hld_diagram.png")
  save_mermaid_image(lld_mermaid, "lld_diagram.png")