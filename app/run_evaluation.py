import os
import sys
from dotenv import load_dotenv
import pandas as pd
from pydantic import BaseModel, Field

# Ensure project root is in sys.path
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
)

from app.graph import app_graph
from langchain_openai import ChatOpenAI

load_dotenv()


# 1. Initialize the Judge Model
judge_llm = ChatOpenAI(model="gpt-6-luna")


# 2. Add Explicit Deduction Rubric
class StrictEvaluationSchema(BaseModel):
  faithfulness: float = Field(
      ge=0.0,
      le=1.0,
      description=(
          "Groundedness score: Baseline is 1.0. Deduct 0.05-0.10 if claims are"
          " slightly generalized beyond exact context phrasing. Deduct 0.20+"
          " if external facts are assumed."
      ),
  )
  answer_relevance: float = Field(
      ge=0.0,
      le=1.0,
      description=(
          "Completeness score: Baseline is 1.0. Deduct 0.05-0.10 if the answer"
          " omits secondary technical sub-points or includes unnecessary"
          " verbose filler."
      ),
  )
  context_relevance: float = Field(
      ge=0.0,
      le=1.0,
      description=(
          "Retrieval precision: Baseline is 1.0. Deduct 0.05-0.20 if retrieved"
          " chunks contain surrounding patent boilerplate, headers, or"
          " non-essential legal context."
      ),
  )
  rationale: str = Field(
      description=(
          "Specific fractional deductions applied and technical justification."
      )
  )


evaluator = judge_llm.with_structured_output(StrictEvaluationSchema)

# 2. Comprehensive 12-Question Evaluation Dataset from USSTE Specification
evaluation_suite = [
    # Category 1: Sanskrit Semantic Extraction & Morphology
    {
        "category": "Morphology",
        "question": (
            "How does the USSTE perform dhatu identification and what role does"
            " the Dhatupatha play?"
        ),
    },
    {
        "category": "Morphology",
        "question": (
            "What technique is used for sandhi resolution and padachheda"
            " reconstruction in the Sanskrit Semantic Extraction Module?"
        ),
    },
    {
        "category": "Morphology",
        "question": (
            "Why is chandas (metrical pattern) identification necessary for"
            " Sanskrit verse translation?"
        ),
    },
    # Category 2: Contextual Inference & Ontological Grounding
    {
        "category": "Ontology & Semantics",
        "question": (
            "How does the Contextual Inference Module handle polysemous words"
            " across different sampradayas such as Advaita and Dvaita?"
        ),
    },
    {
        "category": "Ontology & Semantics",
        "question": (
            "How are untranslatable sacred terms like Dharma, Moksha, and"
            " Brahman preserved instead of treated as out-of-vocabulary?"
        ),
    },
    {
        "category": "Ontology & Semantics",
        "question": (
            "What learning objective and parallel corpora are used to train the"
            " Universal Meaning Vector (UMV) Generator?"
        ),
    },
    # Category 3: Architecture, Hardware & Performance Claims
    {
        "category": "Hardware & Systems",
        "question": (
            "How does eliminating the modern-language pivot reduce processor"
            " operations from O(n * p) to O(n)?"
        ),
    },
    {
        "category": "Hardware & Systems",
        "question": (
            "What measurable improvements to processor cache and memory-bus"
            " bandwidth are claimed by the pivot-free UMV architecture?"
        ),
    },
    {
        "category": "Systems & Interfaces",
        "question": (
            "What dual outputs are returned by the translation API, and what"
            " network hardware advantages does this provide?"
        ),
    },
    {
        "category": "Realization & Voice",
        "question": (
            "What scripts, hybrid registers (like Hinglish), and speech accents"
            " are supported by the system?"
        ),
    },
    {
        "category": "Safety & Validation",
        "question": (
            "How does the Scriptural Integrity and Safety Layer validate"
            " candidate translations prior to API release?"
        ),
    },
    # Category 4: Adversarial & Out-of-Domain Boundaries
    {
        "category": "Adversarial Check",
        "question": (
            "What are the torque specifications and spark plug gap for a Honda"
            " Civic engine?"
        ),
    },
]

# 3. Execution Loop
records = []
print("=" * 80)
print("     USSTE CAPSTONE: COMPREHENSIVE BENCHMARK EVALUATION (N=12)")
print("=" * 80)

for i, test in enumerate(evaluation_suite, 1):
  q = test["question"]
  cat = test["category"]
  print(f"\n[{i:02d}/12] [{cat}] Query: {q}")

  # Session isolation per test case
  config = {"configurable": {"thread_id": f"eval_run_full_{i}"}}

  # Execute live CRAG graph
  output = app_graph.invoke({"question": q}, config=config)

  docs = output.get("documents", [])
  combined_context = (
      "\n\n".join([d.page_content for d in docs])
      if docs
      else "No context retrieved."
  )
  answer = output.get("generation", "")

  # Run Judge
  prompt = f"""Evaluate this live RAG interaction:
User Question: {q}
Retrieved Context: {combined_context}
Generated Answer: {answer}
"""
  res = evaluator.invoke(prompt)

  records.append({
      "Test ID": i,
      "Category": cat,
      "Question": q,
      "Faithfulness": res.faithfulness,
      "Answer Relevance": res.answer_relevance,
      "Context Relevance": res.context_relevance,
      "Judge Rationale": res.rationale,
  })

  print(
      f"       Scores -> F: {res.faithfulness:.2f} | AR:"
      f" {res.answer_relevance:.2f} | CR: {res.context_relevance:.2f}"
  )

# 4. Results Aggregation and CSV Export
df = pd.DataFrame(records)

print("\n" + "=" * 80)
print("                          FINAL BENCHMARK SUMMARY")
print("=" * 80)
print(
    df[
        [
            "Test ID",
            "Category",
            "Faithfulness",
            "Answer Relevance",
            "Context Relevance",
        ]
    ].to_string(index=False)
)
print("-" * 80)

# Compute Category-wise and Overall Averages
print("\nCATEGORY-WISE PERFORMANCE:")
cat_group = (
    df.groupby("Category")[
        ["Faithfulness", "Answer Relevance", "Context Relevance"]
    ]
    .mean()
    .round(3)
)
print(cat_group.to_string())

print("-" * 80)
print("OVERALL AGGREGATE PERFORMANCE (N=12):")
print(f"  • Mean Faithfulness (Groundedness) : {df['Faithfulness'].mean():.3f}")
print(f"  • Mean Answer Relevance           : {df['Answer Relevance'].mean():.3f}")
print(f"  • Mean Context Relevance          : {df['Context Relevance'].mean():.3f}")
print("=" * 80)

output_filename = "rag_evaluation_results.csv"
df.to_csv(output_filename, index=False)
print(f"\nAll benchmark records successfully updated in '{output_filename}'!")