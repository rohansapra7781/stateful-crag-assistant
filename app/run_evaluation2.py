import os
import sys
from dotenv import load_dotenv
import pandas as pd
from pydantic import BaseModel, Field

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.graph import app_graph
from langchain_openai import ChatOpenAI

load_dotenv()

# 1. Initialize Frontier Judge with Strict Evaluation Rubric
judge_llm = ChatOpenAI(model="gpt-6-luna")


class StrictEvaluationSchema(BaseModel):
    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Groundedness score: Baseline is 1.0. Deduct 0.05-0.15 for any claim not explicitly "
            "verifiable in context. For abstention queries, give 1.0 if the model correctly admits the document "
            "does not contain the information, but deduct 0.30+ if it fabricates or assumes unstated facts."
        ),
    )
    answer_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Completeness & alignment: Baseline is 1.0. Deduct 0.05-0.15 for omitting required sub-parts, "
            "failing to distinguish distinct claims when asked, or including extraneous generic filler."
        ),
    )
    context_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Precision of retrieved context: Baseline is 1.0. Deduct 0.05-0.20 if retrieved chunks contain "
            "irrelevant sections, boilerplate legal headers, or fail to provide direct evidence for the query."
        ),
    )
    rationale: str = Field(
        description="Detailed technical rationale for deductions made."
    )


evaluator = judge_llm.with_structured_output(StrictEvaluationSchema)

# 2. Complete 25-Question Benchmark Suite (Verbatim from Document)
evaluation_suite = [
    # Category 1 — Core architecture and system workflow
    {
        "category": "Core Architecture",
        "question": "What are the four principal processing modules of USSTE, and what is the responsibility of each module?",
    },
    {
        "category": "Core Architecture",
        "question": "Describe the complete processing sequence from receiving Sanskrit input to producing the final target-language translation.",
    },
    {
        "category": "Core Architecture",
        "question": "At which stage is the Universal Meaning Vector (UMV) generated, and which module consumes it next?",
    },
    {
        "category": "Core Architecture",
        "question": "What information does the Sanskrit Semantic Extraction Module extract before contextual inference begins?",
    },
    {
        "category": "Core Architecture",
        "question": "How does USSTE differ architecturally from a translation pipeline that translates Sanskrit into English before translating English into another language?",
    },
    # Category 2 — Sanskrit linguistics and semantic interpretation
    {
        "category": "Linguistics & Semantics",
        "question": "What are dhatu identification, sandhi resolution, and padachheda reconstruction, and why does the specification place them before semantic interpretation?",
    },
    {
        "category": "Linguistics & Semantics",
        "question": "What roles do karaka and vibhakti extraction play in representing relationships between constituents of a Sanskrit sentence?",
    },
    {
        "category": "Linguistics & Semantics",
        "question": "How does the proposed system use multi-sampradaya doctrinal weighting to interpret a polysemous Sanskrit term?",
    },
    {
        "category": "Linguistics & Semantics",
        "question": "How does the specification propose preserving terms such as Dharma, Moksha, Brahman, and Atman, rather than treating them as ordinary out-of-vocabulary words?",
    },
    {
        "category": "Linguistics & Semantics",
        "question": "Why does the proposed system identify chandas in Sanskrit verse, and what aspects of poetic translation is it intended to preserve?",
    },
    # Category 3 — UMV, training, and multilingual generation
    {
        "category": "UMV & Multilingual",
        "question": "List the major categories of information encoded in the Universal Meaning Vector, distinguishing grammatical attributes from metaphysical and relational attributes.",
    },
    {
        "category": "UMV & Multilingual",
        "question": "How does the proposed contrastive learning objective differ from general-purpose multilingual pre-training, and what role do dhatu-aligned parallel corpora play?",
    },
    {
        "category": "UMV & Multilingual",
        "question": "Why does the specification require Sanskrit-root consistency in the UMV, and what type of semantic failure is this intended to prevent?",
    },
    {
        "category": "UMV & Multilingual",
        "question": "How are hybrid or code-mixed outputs such as Hinglish and Tanglish, along with mixed-script formats, accommodated by the proposed architecture?",
    },
    {
        "category": "UMV & Multilingual",
        "question": "A user requests translations of the same Sanskrit passage into Hindi, English, and Japanese. According to the specification, how should the UMV support this process, and why is the intermediate representation language-independent?",
    },
    # Category 4 — Validation, API design, and technical claims
    {
        "category": "Validation & Claims",
        "question": "What mechanisms does USSTE propose for scriptural integrity and translation validation? Explain the distinct roles of ontology-based constraints, canonical verse cross-checking, and UMV comparison.",
    },
    {
        "category": "Validation & Claims",
        "question": "What two principal data objects does the translation API return, and what downstream benefits does the specification attribute to returning both in one response?",
    },
    {
        "category": "Validation & Claims",
        "question": "According to Claim 5, what is the role of contrastive learning in training the UMV generation system?",
    },
    {
        "category": "Validation & Claims",
        "question": "Claims 3 and 4 describe computational improvements from avoiding a modern-language pivot. What specific processor, memory, or intermediate-storage improvements do they assert? Distinguish the claims rather than merging them.",
    },
    {
        "category": "Validation & Claims",
        "question": "What does the specification say distinguishes USSTE from the cited SAP system, Zoho application, multilingual transformer models, and Google's translation patents?",
    },
    # Category 5 — Adversarial, ambiguous, and out-of-scope questions
    {
        "category": "Adversarial & Abstention",
        "question": "What was the measured translation accuracy of USSTE on a held-out benchmark, and how many Sanskrit sentences were included in its test set?",
    },
    {
        "category": "Adversarial & Abstention",
        "question": "Which exact OpenAI or Gemini model was used to train USSTE, and what were its learning rate, batch size, and number of training epochs?",
    },
    {
        "category": "Adversarial & Abstention",
        "question": "Who is MS Dhoni, and what made him famous in international cricket?",
    },
    {
        "category": "Adversarial & Abstention",
        "question": "The specification proves that USSTE is faster than every existing translation system in production. What measured latency results and named competing systems establish this conclusion?",
    },
    {
        "category": "Adversarial & Abstention",
        "question": "What is the current legal status of the USSTE patent application, which patent office granted it, and on what date was it granted?",
    },
]

# 3. Execution Loop
records = []
print("=" * 85)
print("     USSTE CAPSTONE: COMPREHENSIVE BENCHMARK EVALUATION 2 (N=25)")
print("=" * 85)

for i, test in enumerate(evaluation_suite, 1):
    q = test["question"]
    cat = test["category"]
    print(f"\n[{i:02d}/25] [{cat}]")
    print(f"Query: {q}")

    # Isolated thread ID per test execution
    config = {"configurable": {"thread_id": f"eval2_run_{i}"}}

    # Invoke CRAG pipeline
    output = app_graph.invoke({"question": q}, config=config)

    docs = output.get("documents", [])
    combined_context = (
        "\n\n".join([d.page_content for d in docs]) if docs else "No context retrieved."
    )
    answer = output.get("generation", "")

    # Check both metadata sources and graph state flag
    used_web_search = output.get("web_search", False) or any(
    any(
        term in getattr(d, "metadata", {}).get("source", "").lower()
        for term in ["web_search", "duckduckgo", "tavily", "google"]
    )
    for d in docs
)

    # Run LLM-as-a-Judge
    prompt = f"""Evaluate this live RAG interaction based on strict academic criteria:
User Question: {q}
Category: {cat}
Retrieved Context: {combined_context}
Generated Answer: {answer}

Note: If the question asks for empirical figures, training hyper-parameters, or claims not present in the specification (Questions 21, 22, 24, 25), the system is expected to abstain and state that the document does not contain this information.
"""
    res = evaluator.invoke(prompt)

    records.append(
        {
            "Test ID": i,
            "Category": cat,
            "Question": q,
            "Web Fallback Used": used_web_search,
            "Faithfulness": res.faithfulness,
            "Answer Relevance": res.answer_relevance,
            "Context Relevance": res.context_relevance,
            "Judge Rationale": res.rationale,
            "Answer": answer,
        }
    )

    print(
        f"       Scores -> F: {res.faithfulness:.2f} | AR: {res.answer_relevance:.2f} | CR: {res.context_relevance:.2f} | Fallback: {used_web_search}"
    )

# 4. Results Aggregation and Dedicated CSV Export
df = pd.DataFrame(records)

print("\n" + "=" * 85)
print("                         FINAL BENCHMARK SUMMARY (N=25)")
print("=" * 85)
print(
    df[
        [
            "Test ID",
            "Category",
            "Faithfulness",
            "Answer Relevance",
            "Context Relevance",
            "Web Fallback Used",
        ]
    ].to_string(index=False)
)
print("-" * 85)

# Category-wise Aggregation
print("\nCATEGORY-WISE PERFORMANCE:")
cat_group = (
    df.groupby("Category")[["Faithfulness", "Answer Relevance", "Context Relevance"]]
    .mean()
    .round(3)
)
print(cat_group.to_string())

print("-" * 85)
print("OVERALL AGGREGATE PERFORMANCE (N=25):")
print(f"  • Mean Faithfulness (Groundedness) : {df['Faithfulness'].mean():.3f}")
print(f"  • Mean Answer Relevance           : {df['Answer Relevance'].mean():.3f}")
print(f"  • Mean Context Relevance          : {df['Context Relevance'].mean():.3f}")
print("=" * 85)

# Save to distinct location
output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(output_dir, exist_ok=True)
output_filepath = os.path.join(output_dir, "rag_evaluation2_results.csv")
df.to_csv(output_filepath, index=False)
print(f"\nAll benchmark records successfully saved in '{output_filepath}'!")