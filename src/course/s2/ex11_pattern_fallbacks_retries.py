"""Session 2 - Chain pattern 4: RELIABILITY (retries and fallbacks).

Run:  python -m course.s2.ex11_pattern_fallbacks_retries
"""
import random

from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from course.core.llm import get_chat_model, get_fast_model

# --- 1. with_retry: try again when a step fails with a temporary error -------
attempts = {"n": 0}


def flaky_lookup(sku: str) -> str:
    """Pretend network call that fails 2 times out of 3."""
    attempts["n"] += 1
    if random.random() < 0.66:
        raise ConnectionError("warehouse API timed out")
    return f"{sku}: 12 in stock"


reliable_lookup = RunnableLambda(flaky_lookup).with_retry(
    retry_if_exception_type=(ConnectionError,),
    stop_after_attempt=6,
    wait_exponential_jitter=False,  # keep the demo fast
)
try:
    print("retry    :", reliable_lookup.invoke("TN-300"), f"(after {attempts['n']} attempt(s))")
except ConnectionError:
    print("retry    : still failing after 6 attempts - give up gracefully")

# --- 2. with_fallbacks: if the main model fails, use another one --------------
broken_model = init_chat_model("anthropic:this-model-does-not-exist", max_retries=0)
safe_model = broken_model.with_fallbacks([get_fast_model(), get_chat_model()])

chain = ChatPromptTemplate.from_template("Say hello to {name} in five words.") | safe_model | StrOutputParser()
print("fallback :", chain.invoke({"name": "Priya"}))

# --- 3. Fallback to a whole different chain (e.g. a canned answer) -------------
canned = RunnableLambda(lambda _: "Sorry, our assistant is unavailable. Please email support@northwind.example.")
always_answers = (ChatPromptTemplate.from_template("{q}") | broken_model | StrOutputParser()).with_fallbacks([canned])
print("canned   :", always_answers.invoke({"q": "Hi"}))
