"""Session 2 - Example 4: output parsers and structured output.

Run:  python -m course.s2.ex04_structured_output
"""
from typing import Literal

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from course.core.llm import get_chat_model

model = get_chat_model()
review = "The Cascade 2P tent survived a night of 40 mph wind, but the zip on the second door jammed twice."

# --- Option A: ask for JSON in the prompt and parse it (works with ANY model) ----
parser = JsonOutputParser()
json_prompt = ChatPromptTemplate.from_template(
    "Analyse this review. Return JSON with keys 'sentiment' and 'issues' (a list).\n"
    "Return ONLY the JSON, no other text.\nReview: {review}"
)
json_chain = json_prompt | model | parser
print("A)", json_chain.invoke({"review": review}))


# --- Option B: with_structured_output + a Pydantic class (recommended) --------
class ReviewAnalysis(BaseModel):
    """Structured analysis of a product review."""

    sentiment: Literal["positive", "negative", "mixed"] = Field(description="Overall feeling of the review")
    product: str = Field(description="Product name mentioned in the review")
    issues: list[str] = Field(description="Concrete problems mentioned; empty list if none")
    needs_follow_up: bool = Field(description="True if support should contact the customer")


structured_model = model.with_structured_output(ReviewAnalysis)
analysis = structured_model.invoke(f"Analyse this review: {review}")
print("B)", type(analysis).__name__, analysis.model_dump())
print("   sentiment is", analysis.sentiment, "- follow up?", analysis.needs_follow_up)

# It is still a Runnable, so it fits into a chain:
analyse_chain = ChatPromptTemplate.from_template("Analyse this review: {review}") | structured_model
batch_results = analyse_chain.batch([{"review": "Love these boots!"}, {"review": "Headlamp died after a week."}])
for r in batch_results:
    print("  ->", r.sentiment, r.issues)

# include_raw=True also gives you the raw AIMessage (handy for debugging).
raw = model.with_structured_output(ReviewAnalysis, include_raw=True).invoke(f"Analyse: {review}")
print("C) keys:", list(raw.keys()), "| parsing error:", raw["parsing_error"])
