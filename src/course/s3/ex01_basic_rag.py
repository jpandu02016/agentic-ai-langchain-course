"""Session 3 - Example 1: RAG from first principles (retrieve -> stuff -> generate).

Run:  python -m course.s3.ex01_basic_rag
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from course.core.ingest import get_vector_store
from course.core.llm import get_chat_model

store = get_vector_store()          # built in Session 2 (built now if missing)
model = get_chat_model()

question = "I'm a Trail Club member. Can I still return my boots 45 days after delivery?"

# Step 1 - RETRIEVE the most relevant chunks.
docs = store.similarity_search(question, k=4)
print("Retrieved chunks:")
for d in docs:
    print(f"  - {d.metadata['source']}: {d.page_content[:70].replace(chr(10), ' ')}...")

# Step 2 - AUGMENT: put the chunks into the prompt.
context = "\n\n".join(d.page_content for d in docs)
prompt = ChatPromptTemplate.from_template(
    "Answer using only this context. If it is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

# Step 3 - GENERATE the answer.
answer = (prompt | model | StrOutputParser()).invoke({"context": context, "question": question})
print("\nAnswer:", answer)

# Compare: the same question WITHOUT retrieval (the model has to guess).
print("\nWithout RAG:", model.invoke(question).text[:300])
