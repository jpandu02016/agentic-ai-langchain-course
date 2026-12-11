"""Session 2 - Example 18 / Lab: build the Northwind knowledge-base index.

Run:  python -m course.s2.ex18_ingest_pipeline
"""
from course.core.ingest import INDEX_FILE, get_vector_store, load_documents, split_documents

docs = load_documents()
chunks = split_documents(docs)
print(f"Loaded {len(docs)} documents -> {len(chunks)} chunks")

store = get_vector_store(rebuild=True)
print(f"Index saved to {INDEX_FILE}")

for question in ["Can I return boots after 45 days if I'm in the Trail Club?", "How far from a lake should I camp?"]:
    print(f"\nQ: {question}")
    for doc in store.similarity_search(question, k=2):
        print(f"   [{doc.metadata['source']}] {doc.page_content[:90].replace(chr(10), ' ')}...")
