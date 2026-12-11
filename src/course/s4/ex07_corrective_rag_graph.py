"""Session 4 - Example 7: corrective RAG as a graph (retrieve -> grade -> rewrite loop -> answer).

Also shows a RetryPolicy on a node and a subgraph used as a node.
Run:  python -m course.s4.ex07_corrective_rag_graph
"""
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field

from course.core.ingest import get_vector_store
from course.core.llm import get_chat_model, get_fast_model
from course.core.rag import format_docs


class RagState(TypedDict, total=False):
    question: str
    search_query: str
    docs: list[Document]
    attempts: int
    answer: str


class Grade(BaseModel):
    relevant: bool = Field(description="True if the text helps answer the question")


def retrieve(state: RagState) -> dict:
    query = state.get("search_query") or state["question"]
    return {"docs": get_vector_store().similarity_search(query, k=4), "attempts": state.get("attempts", 0) + 1}


def grade_documents(state: RagState) -> dict:
    grader = get_fast_model().with_structured_output(Grade)
    grades = grader.batch(
        [f"Question: {state['question']}\nText: {d.page_content}\nIs the text relevant?" for d in state["docs"]]
    )
    kept = [d for d, g in zip(state["docs"], grades) if g.relevant]
    print(f"   grade: kept {len(kept)} of {len(state['docs'])} chunks (attempt {state['attempts']})")
    return {"docs": kept}


def decide(state: RagState) -> Literal["generate", "rewrite_query"]:
    if state["docs"] or state["attempts"] >= 3:
        return "generate"
    return "rewrite_query"


def rewrite_query(state: RagState) -> dict:
    better = get_fast_model().invoke(
        f"Rewrite this customer question as a short keyword search query for a policy knowledge base: {state['question']}"
    ).text
    print(f"   rewrite: {better!r}")
    return {"search_query": better}


def generate(state: RagState) -> dict:
    if not state["docs"]:
        return {"answer": "I couldn't find that in our documents. Please contact support@northwind.example."}
    prompt = (
        f"Answer using only these sources and cite them like [1].\n\n{format_docs(state['docs'])}\n\n"
        f"Question: {state['question']}"
    )
    return {"answer": get_chat_model().invoke(prompt).text}


builder = StateGraph(RagState)
builder.add_node("retrieve", retrieve)
# Model calls can fail with temporary errors: retry this node up to 3 times.
builder.add_node("grade_documents", grade_documents, retry_policy=RetryPolicy(max_attempts=3))
builder.add_node("rewrite_query", rewrite_query)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade_documents")
builder.add_conditional_edges("grade_documents", decide)
builder.add_edge("rewrite_query", "retrieve")      # loop back
builder.add_edge("generate", END)
corrective_rag = builder.compile()


# ---- Using the compiled graph as ONE node inside a bigger graph (a subgraph) ----
class OuterState(TypedDict, total=False):
    question: str
    answer: str
    polite_answer: str


def add_greeting(state: OuterState) -> dict:
    return {"polite_answer": f"Thanks for contacting Northwind! {state['answer']}"}


outer = StateGraph(OuterState)
outer.add_node("rag", corrective_rag)   # shares the keys 'question' and 'answer'
outer.add_node("add_greeting", add_greeting)
outer.add_edge(START, "rag")
outer.add_edge("rag", "add_greeting")
outer.add_edge("add_greeting", END)
app = outer.compile()

for q in ["How long is the warranty on hiking boots?", "Can I bring my dog to the Seattle store?"]:
    print(f"\nQ: {q}")
    print("A:", app.invoke({"question": q})["polite_answer"])
