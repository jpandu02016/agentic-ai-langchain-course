"""Session 3 - Example 3: improving retrieval - multi-query, filters, MMR, LLM re-ranking.

Run:  python -m course.s3.ex03_better_retrieval
"""
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from course.core.ingest import get_vector_store
from course.core.llm import get_fast_model
from course.core.rag import multi_query_retrieve

store = get_vector_store()
question = "My order was $60 - what will delivery cost me, and could I get it faster?"

# 1) Plain search.
plain = store.similarity_search(question, k=3)
print("PLAIN      :", [d.metadata["source"] for d in plain])

# 2) Multi-query: several phrasings -> more complete results.
expanded = multi_query_retrieve(question, k_per_query=3)
print("MULTI-QUERY:", [d.metadata["source"] for d in expanded], f"({len(expanded)} unique chunks)")

# 3) Metadata filter: only search the policy files.
policies_only = store.similarity_search(question, k=3, filter=lambda d: d.metadata["source"].endswith(".md"))
print("FILTERED   :", [d.metadata["source"] for d in policies_only])

# 4) MMR: avoid 3 near-identical chunks.
diverse = store.max_marginal_relevance_search(question, k=3, fetch_k=10)
print("MMR        :", [d.metadata["source"] for d in diverse])


# 5) Re-ranking: ask a small model to score each chunk, keep the best ones.
class Relevance(BaseModel):
    score: int = Field(ge=0, le=10, description="0 = useless, 10 = directly answers the question")


grader = ChatPromptTemplate.from_template(
    "Question: {question}\n\nText: {text}\n\nHow useful is the text for answering the question?"
) | get_fast_model().with_structured_output(Relevance)

scores = grader.batch([{"question": question, "text": d.page_content} for d in expanded])
reranked = sorted(zip(expanded, scores), key=lambda pair: -pair[1].score)
print("\nRE-RANKED (top 3):")
for doc, s in reranked[:3]:
    print(f"   {s.score:>2}/10  {doc.metadata['source']}: {doc.page_content[:60].replace(chr(10), ' ')}...")
