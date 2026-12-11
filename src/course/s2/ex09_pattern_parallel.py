"""Session 2 - Chain pattern 2: PARALLEL (fan-out, then combine).

Three independent analyses of one review run at the same time, then a final
step combines them into a reply.
Run:  python -m course.s2.ex09_pattern_parallel
"""
import time
from operator import itemgetter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

from course.core.llm import get_chat_model, get_fast_model

fast = get_fast_model()
to_text = StrOutputParser()


def mini_chain(instruction: str):
    return ChatPromptTemplate.from_template(instruction + "\nReview: {review}") | fast | to_text


analyses = RunnableParallel(
    sentiment=mini_chain("In one word, is this review positive, negative or mixed?"),
    product=mini_chain("Which product is this review about? Answer with the product name only."),
    problems=mini_chain("List any problems mentioned, as short bullet points. Say 'none' if there are none."),
    review=itemgetter("review"),  # pass the original text through unchanged
)

compose_reply = ChatPromptTemplate.from_template(
    "You are Northwind customer support. Write a short, warm reply (max 4 sentences) to this review.\n"
    "Review: {review}\nSentiment: {sentiment}\nProduct: {product}\nProblems: {problems}"
) | get_chat_model() | to_text

pipeline = analyses | RunnablePassthrough.assign(reply=compose_reply)

review = "My Talus boots are super comfy and kept my feet dry, but the left lace hook snapped after a month."
start = time.perf_counter()
out = pipeline.invoke({"review": review})
print(f"(took {time.perf_counter() - start:.1f}s - the three analyses ran in parallel)\n")
for key in ("sentiment", "product", "problems", "reply"):
    print(f"{key.upper()}: {out[key]}\n")
