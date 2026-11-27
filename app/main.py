import os
import shutil
import tempfile
import uuid
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import QueryRequest, QueryResponse
from app.ingestion import process_pdf_and_create_index
from app.graph import app_graph

app = FastAPI(
    title="Agentic Research Paper Assistant API",
    description="CRAG workflow with LangGraph, FAISS, and DuckDuckGo fallback.",
    version="1.0.0",
)

# Enable CORS for local frontends (Streamlit/React)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health_check():
    return {"status": "healthy", "service": "Agentic Research Assistant"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Accepts a research paper PDF, saves temporarily, chunks, and indexes it into FAISS."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400, detail="Only PDF files are supported."
        )

    temp_dir = tempfile.mkdtemp()
    temp_file_path = os.path.join(temp_dir, file.filename)

    try:
        # Save incoming uploaded file to temp disk
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Ingest and create FAISS index
        process_pdf_and_create_index(temp_file_path)

        return {
            "message": f"Successfully processed and indexed '{file.filename}'.",
            "filename": file.filename,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error ingesting PDF: {str(e)}"
        )

    finally:
        # Clean up temporary file and directory
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


@app.post("/query", response_model=QueryResponse)
async def query_paper(payload: QueryRequest):
    """Executes the LangGraph CRAG workflow using conversation checkpoints."""
    try:
        # Assign session thread_id if not provided
        thread_id = payload.thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}

        initial_state = {
            "question": payload.question,
            "documents": [],
            "web_search": False,
            "generation": "",
            "sources": [],
        }

        # Invoke the compiled LangGraph workflow
        final_state = app_graph.invoke(initial_state, config=config)

        return QueryResponse(
    question=payload.question,
    answer=final_state.get("generation", "No response generated."),
    sources=final_state.get("sources", []),
    web_fallback_used=final_state.get("web_search", False),  # Check whether your schema uses web_fallback_used or web_search_used
    thread_id=thread_id,
)

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Graph execution failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)