"""The ingestion pipeline: load -> split -> embed -> store (Session 2).

Session 3 (RAG) and Session 4 (agents, deployment) all call get_vector_store().
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from course.core.config import DATA_DIR, INDEX_DIR
from course.core.llm import get_embeddings
from course.core.loaders import DirectoryLoader

KNOWLEDGE_BASE = DATA_DIR / "northwind"
INDEX_FILE = INDEX_DIR / "northwind.json"


def load_documents() -> list[Document]:
    return DirectoryLoader(KNOWLEDGE_BASE).load()


def split_documents(docs: list[Document], chunk_size: int = 500, chunk_overlap: int = 80) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i  # handy for citations
    return chunks


def build_vector_store() -> InMemoryVectorStore:
    """Run the full pipeline and save the result to data/.index/northwind.json."""
    chunks = split_documents(load_documents())
    store = InMemoryVectorStore(embedding=get_embeddings())
    store.add_documents(chunks)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.dump(str(INDEX_FILE))
    return store


_cached_store: InMemoryVectorStore | None = None


def get_vector_store(rebuild: bool = False) -> InMemoryVectorStore:
    """Load the saved index if it exists, otherwise build it (once per process)."""
    global _cached_store
    if _cached_store is not None and not rebuild:
        return _cached_store
    if INDEX_FILE.exists() and not rebuild:
        _cached_store = InMemoryVectorStore.load(str(INDEX_FILE), embedding=get_embeddings())
    else:
        _cached_store = build_vector_store()
    return _cached_store


def get_retriever(k: int = 4):
    return get_vector_store().as_retriever(search_kwargs={"k": k})
