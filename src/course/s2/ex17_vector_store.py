"""Session 2 - Example 17: a vector store and a retriever.

Run:  python -m course.s2.ex17_vector_store
"""
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from course.core.llm import get_embeddings

docs = [
    Document("Unused items can be returned within 30 days of delivery.", metadata={"topic": "returns"}),
    Document("Trail Club members get a 60-day return window.", metadata={"topic": "returns"}),
    Document("Standard shipping is free for orders over $75.", metadata={"topic": "shipping"}),
    Document("Overnight shipping costs $29.95.", metadata={"topic": "shipping"}),
    Document("Backpacks have a lifetime warranty against defects.", metadata={"topic": "warranty"}),
    Document("Tents have a 2-year warranty covering poles, zips and seams.", metadata={"topic": "warranty"}),
]

store = InMemoryVectorStore(embedding=get_embeddings())
ids = store.add_documents(docs)   # embeds every document and keeps the vectors in memory
print(f"Stored {len(ids)} documents.\n")

query = "my tent pole broke, am I covered?"

print("similarity_search:")
for d in store.similarity_search(query, k=2):
    print("  ", d.page_content)

print("\nwith scores (higher = more similar):")
for d, score in store.similarity_search_with_score(query, k=3):
    print(f"   {score:.3f}  {d.page_content}")

print("\nfiltered to topic == 'shipping':")
for d in store.similarity_search("how much does delivery cost", k=2, filter=lambda doc: doc.metadata["topic"] == "shipping"):
    print("  ", d.page_content)

print("\nMMR (relevant AND varied):")
for d in store.max_marginal_relevance_search("returns", k=2, fetch_k=6):
    print("  ", d.page_content)

# A retriever is the Runnable face of a vector store: str in -> list[Document] out.
retriever = store.as_retriever(search_kwargs={"k": 2})
print("\nretriever.invoke:", [d.page_content for d in retriever.invoke("free delivery")])

# Save to disk and load again - no need to pay for embeddings twice.
store.dump("demo_store.json")
reloaded = InMemoryVectorStore.load("demo_store.json", embedding=get_embeddings())
print("\nReloaded store answers:", reloaded.similarity_search("lifetime", k=1)[0].page_content)
