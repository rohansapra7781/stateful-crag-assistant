from pydantic import BaseModel, Field
from typing import Literal, Annotated, List, Optional

# 1. API request schema:
class QueryRequest(BaseModel):
    question: str = Field(...,description='Question to be asked from the research paper.')
    thread_id: Optional[str] = Field(default="default_session",description="Session thread ID for memory persistance.")


# 2. API response schema:
class QueryResponse(BaseModel):
    question: str
    answer:str
    thread_id:str
    sources: List[str] = Field(default=[],description='Retrieved chunks or External citations')
    web_fallback_used: bool = Field(default=False, description='Indicates whether web search was used or not.')


# 3. CRAG Grading schema used by LLM to grade retrieved chunks:
class GradeDocuments(BaseModel):
    """Binary score for relevance check on the retrieved documents."""    

    binary_score: Literal["yes","no"] = Field(description='Checks whether the retrieved documents are relevant or not.')


# 4. Schema made for checking hallucination in the final output:
class GradeHallucination(BaseModel):
  """Binary score for hallucination evaluation on generation."""

  binary_score: Literal["yes", "no"] = Field(
      description=(
          "Answer is grounded in the facts, 'yes' or 'no'. 'yes' means no"
          " hallucinations."
      )
  )


# Schema made for checking whether the final output answers the user's query completely or not:
class GradeAnswer(BaseModel):
  """Binary score to assess whether the answer resolves the question."""

  binary_score: Literal["yes", "no"] = Field(
      description=(
          "Answer addresses the user question, 'yes' or 'no'. 'yes' means"
          " useful."
      )
  )