"""Retrieval-Augmented Generation helpers (Session 3)."""
from __future__ import annotations

from langchain.tools import tool
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from pydantic import BaseModel, Field

from course.core.ingest import get_retriever, get_vector_store
from course.core.llm import get_chat_model, get_fast_model


def format_docs(docs: list[Document]) -> str:
    """Number each chunk and show where it came from, so the model can cite it."""
    blocks = []
    for i, d in enumerate(docs, start=1):
        where = d.metadata.get("source", "unknown")
        if "page" in d.metadata:
            where += f", page {d.metadata['page']}"
        blocks.append(f"[{i}] (source: {where})\n{d.page_content}")
    return "\n\n".join(blocks)


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions for Northwind Outdoor Gear using ONLY the context below.\n"
            "If the context does not contain the answer, say you don't know and suggest contacting "
            "support@northwind.example. Cite sources like [1] or [2] after each fact.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def build_rag_chain(k: int = 4):
    """question (str) -> {"question", "docs", "answer"}"""
    retriever = get_retriever(k=k)
    answer_chain = (
        RunnablePassthrough.assign(context=lambda d: format_docs(d["docs"]))
        | RAG_PROMPT
        | get_chat_model()
        | StrOutputParser()
    )
    return RunnableParallel(question=RunnablePassthrough(), docs=retriever).assign(answer=answer_chain)


# ---------- Query expansion ("multi-query") ---------------------------------
class SearchQueries(BaseModel):
    queries: list[str] = Field(description="3 different search queries that together cover the question")


_MULTI_QUERY_PROMPT = ChatPromptTemplate.from_template(
    "A customer asked: {question}\n"
    "Write 3 short search queries for our policy/product knowledge base that would find the facts "
    "needed to answer. Use different wording in each."
)


def multi_query_retrieve(question: str, k_per_query: int = 3) -> list[Document]:
    """Ask the model for several phrasings, search with each, merge without duplicates."""
    queries = (_MULTI_QUERY_PROMPT | get_fast_model().with_structured_output(SearchQueries)).invoke(
        {"question": question}
    ).queries
    store = get_vector_store()
    seen: dict[str, Document] = {}
    for q in [question, *queries]:
        for doc in store.similarity_search(q, k=k_per_query):
            seen.setdefault(doc.page_content, doc)  # the page text is the de-duplication key
    return list(seen.values())


multi_query_retriever = RunnableLambda(multi_query_retrieve)


# ---------- The knowledge base as a TOOL, for agents ------------------------
@tool
def search_knowledge_base(query: str) -> str:
    """Search Northwind's policies (returns, shipping, warranty, Trail Club), FAQ,
    product catalogue and hiking guide. Use it for ANY question about rules, prices or facts."""
    docs = get_vector_store().similarity_search(query, k=4)
    return format_docs(docs) if docs else "Nothing relevant found."
