"""Session 4 - Example 12: tracing with LangSmith.

Needs in .env:  LANGSMITH_TRACING=true, LANGSMITH_API_KEY=..., LANGSMITH_PROJECT=agentic-course
Run:  python -m course.s4.ex12_langsmith_tracing   then open https://smith.langchain.com
"""
import os

from langsmith import traceable

from course.core.rag import build_rag_chain

if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
    print("Tip: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env to see traces in LangSmith.\n")

rag = build_rag_chain()


# @traceable turns ANY Python function into a traced step (a "run") with inputs and outputs.
@traceable(name="clean_question", run_type="tool")
def clean_question(text: str) -> str:
    return " ".join(text.strip().split())


@traceable(name="support_pipeline", tags=["course", "session-4"])
def answer_customer(raw_question: str, customer_tier: str) -> str:
    question = clean_question(raw_question)
    # Runnables accept tags/metadata in their config - you can filter traces by them later.
    result = rag.invoke(question, config={"tags": ["rag"], "metadata": {"customer_tier": customer_tier}})
    return result["answer"]


print(answer_customer("   How long   is the return window   for Trail Club members? ", customer_tier="gold"))
print("\nDone. In LangSmith, open the project and click the 'support_pipeline' run to see every step,")
print("its inputs/outputs, token counts, cost and latency.")
