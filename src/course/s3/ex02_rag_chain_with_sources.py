"""Session 3 - Example 2: a reusable RAG chain that returns its sources.

Run:  python -m course.s3.ex02_rag_chain_with_sources
"""
from course.core.rag import build_rag_chain

rag = build_rag_chain(k=4)

questions = [
    "How much does express shipping cost, and is it ever free?",
    "What's covered by the tent warranty?",
    "Do you sell kayaks?",  # not in the knowledge base -> should say it doesn't know
]
for q in questions:
    result = rag.invoke(q)
    print(f"Q: {q}\nA: {result['answer']}")
    print("   sources:", sorted({d.metadata["source"] for d in result["docs"]}), "\n")

# Streaming works too: we only stream the 'answer' key.
print("Streaming: ", end="")
for chunk in rag.stream("How do I make a warranty claim?"):
    if "answer" in chunk:
        print(chunk["answer"], end="", flush=True)
print()
