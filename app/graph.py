from typing import TypedDict, List
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from app.schemas import GradeDocuments, GradeAnswer, GradeHallucination
from app.tools import search_web_fallback
from app.ingestion import get_retriever
import sqlite3
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

llm = ChatOpenAI(model="gpt-6-luna")

hallucination_grader = llm.with_structured_output(GradeHallucination)

answer_grader = llm.with_structured_output(GradeAnswer)

class GraphState(TypedDict):
    """Represents the state of our agentic CRAG workflow."""

    question: str
    documents: List[Document]
    web_search: bool
    generation: str
    sources: List[str]
    iterations: int

structured_llm_grader = llm.with_structured_output(GradeDocuments)

def retrieve(state: GraphState):
    print("--Node: Retrieve--")
    question = state["question"]

    retriever = get_retriever(k=4)
    documents = retriever.invoke(question)

    return {"documents":documents, "question":question}


def grade_documents(state: GraphState):
    print("--- NODE: GRADE DOCUMENTS ---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    
    prompt = (
        "You are an evaluator assessing relevance of a retrieved document to a user question.\n"
        "If the document contains keywords or semantic meaning related to the question, grade it as 'yes'.\n"
        "Otherwise, grade it as 'no'."
    )
    
    for doc in documents:
        result = structured_llm_grader.invoke(
            f"{prompt}\n\nDocument: {doc.page_content}\n\nQuestion: {question}"
        )
        grade = result.binary_score
        
        if grade.lower() == "yes":
            print("  => Grade: Relevant")
            filtered_docs.append(doc)
        else:
            print("  => Grade: Not Relevant")
            
    # Trigger web search ONLY if zero documents are relevant
    if len(filtered_docs) == 0:
        print("  => No relevant documents found. Triggering Web Search Fallback.")
        web_search = True
    else:
        print(f"  => Found {len(filtered_docs)} relevant document(s). Proceeding to Generate.")
        web_search = False
        
    return {
        "documents": filtered_docs,
        "question": question,
        "web_search": web_search
    }    


def web_search_node(state: GraphState):
    print("--- NODE: WEB SEARCH FALLBACK ---")
    question = state["question"]
    documents = state.get("documents", [])
    
    # Call the search function directly (not .invoke())
    search_results = search_web_fallback(question)
    
    # Wrap the web search string as a Document object so downstream generation receives it cleanly
    web_doc = Document(
        page_content=search_results,
        metadata={"source": "duckduckgo_search"}
    )
    documents.append(web_doc)
    
    return {
        "documents": documents,
        "question": question,
        "web_search": True
    }

def generate(state: GraphState):
    print("--- NODE: GENERATE ---")
    question = state["question"]
    documents = state.get("documents", [])
    web_search = state.get("web_search", False)
    
    # Format context and track sources
    context_text = "\n\n---\n\n".join([doc.page_content for doc in documents])
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in documents]))
    
    prompt = f"""You are a helpful research assistant. 
Answer the question accurately based on the provided context. If the context contains web search results, use them to provide a complete answer.

Context:
{context_text}

Question: {question}

Answer:"""
    
    response = llm.invoke(prompt)
    
    return {
        "documents": documents,
        "question": question,
        "generation": response.content,
        "sources": sources,
        "web_search": web_search
    }


def decide_next_node(state: GraphState):
    if state.get("web_search",False):
        return "web_search_node"
    return "generate"


def check_hallucination_and_relevance(state: GraphState):
  """Assesses whether generation is grounded in facts and answers the prompt."""
  print("--- CHECK: HALLUCINATION & GROUNDEDNESS ---")
  question = state["question"]
  documents = state.get("documents", [])
  generation = state.get("generation", "")

  context = "\n\n".join([doc.page_content for doc in documents])

  # Check Hallucination (Groundedness against context)
  hallucination_prompt = f"""You are a strict evaluator. Assess whether the answer is grounded in and supported by the context.
Context:
{context}

Answer:
{generation}

Return 'yes' if the answer is strictly factual and grounded in the context. Return 'no' if it contains hallucinations or ungrounded claims."""

  h_grade = hallucination_grader.invoke(hallucination_prompt)
  is_grounded = h_grade.binary_score.lower() == "yes"

  if is_grounded:
    print("=> Grade: Generation is GROUNDED (No Hallucination).")

    # Check Answer Relevance (Does it actually answer the query?)
    relevance_prompt = f"""You are an evaluator assessing if an answer resolves a question.
Question: {question}
Answer: {generation}

Return 'yes' if the answer resolves the question. Return 'no' if it is off-topic."""
    ans_grade = answer_grader.invoke(relevance_prompt)
    is_useful = ans_grade.binary_score.lower() == "yes"

    if is_useful:
      print("=> Grade: Answer is USEFUL and answers the prompt.")
      return "useful"
    else:
      print("=> Grade: Answer NOT USEFUL. Triggering Web Search Fallback.")
      return "not_useful"
  else:
    print("=> Grade: Answer is NOT GROUNDED. Hallucination detected.")
    return "hallucinated"


def hallucination_fallback(state: GraphState):
    """Appends an explicit hallucination disclaimer while preserving the generated response."""
    print("--- NODE: HALLUCINATION FALLBACK ---")
    generation = state.get("generation", "")
    
    warning_prefix = "⚠️ [Might contain hallucination - unverified against retrieved documents]\n\n"
    disclaimed_generation = f"{warning_prefix}{generation}"
    
    return {"generation": disclaimed_generation}  
  

# Instantiate the graph with GraphState schema:
workflow = StateGraph(GraphState)

# Add all the nodes:
workflow.add_node("retrieve",retrieve)
workflow.add_node("grade_documents",grade_documents)
workflow.add_node("web_search_node",web_search_node)
workflow.add_node("generate",generate)
workflow.add_node("hallucination_fallback", hallucination_fallback)

# Define the edges and conditional branching:
workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_next_node,
    {
        "web_search_node": "web_search_node",
        "generate": "generate",
    },
)
workflow.add_edge("web_search_node", "generate")
workflow.add_conditional_edges(
    "generate",
    check_hallucination_and_relevance,
    {
        "useful": END,
        "not_useful": "hallucination_fallback",
        "hallucinated": "hallucination_fallback",
    },
)

workflow.add_edge("hallucination_fallback", END)

# Creating SQLite connection for conversation checkpointing:
conn = sqlite3.connect("checkpoints.sqlite", check_same_thread=False)
memory = SqliteSaver(conn)

# Compile the final runnable graph:
app_graph = workflow.compile(checkpointer=memory)