"""Session 2 - Example 16: embeddings - turning meaning into numbers.

Run:  python -m course.s2.ex16_embeddings
"""
import math

from course.core.llm import get_embeddings

embeddings = get_embeddings()

vector = embeddings.embed_query("waterproof hiking boots")
print(f"One embedding has {len(vector)} numbers. First five: {[round(float(x), 4) for x in vector[:5]]}")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """1.0 = same direction (same meaning), around 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


query = "How long do I have to send something back?"
sentences = [
    "You can return unused items within 30 days of delivery.",
    "Refunds are paid to the original payment method.",
    "The Cascade tent has two doors and two vestibules.",
    "Our Portland store opens at 9am.",
]
query_vec = embeddings.embed_query(query)          # for the question
doc_vecs = embeddings.embed_documents(sentences)   # for the stored texts (batched)

print(f"\nQuery: {query}")
for sentence, vec in sorted(zip(sentences, doc_vecs), key=lambda p: -cosine_similarity(query_vec, p[1])):
    print(f"  {cosine_similarity(query_vec, vec):.3f}  {sentence}")
