"""Session 2 - Chain pattern 3: ROUTING (classify, then send to a specialist).

Run:  python -m course.s2.ex10_pattern_routing
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

from course.core.chains import build_router
from course.core.llm import get_chat_model

model = get_chat_model()


def specialist(role: str):
    return ChatPromptTemplate.from_messages(
        [("system", f"You are Northwind's {role}. Answer in at most 3 sentences."), ("human", "{question}")]
    ) | model | StrOutputParser()


specialists = {
    "orders": specialist("order-tracking specialist. If you need an order ID, ask for it"),
    "products": specialist("gear expert who recommends products"),
    "policies": specialist("policy expert for returns, shipping and warranty"),
    "other": specialist("general assistant"),
}

router = build_router()

# --- Option A: a plain Python function picks the next Runnable (most flexible) ---
def pick_specialist(data: dict):
    return specialists[data["route"].topic]  # returning a Runnable makes LangChain run it


chain_a = RunnablePassthrough.assign(route=router) | RunnableLambda(pick_specialist)

# --- Option B: RunnableBranch with (condition, runnable) pairs + a default -----
chain_b = RunnablePassthrough.assign(route=router) | RunnableBranch(
    (lambda d: d["route"].topic == "orders", specialists["orders"]),
    (lambda d: d["route"].topic == "products", specialists["products"]),
    (lambda d: d["route"].topic == "policies", specialists["policies"]),
    specialists["other"],  # default
)

questions = [
    "Where is my package? I ordered last Tuesday.",
    "Which tent is best for solo trips?",
    "Can I return boots I wore once?",
]
for q in questions:
    route = router.invoke({"question": q})
    print(f"Q: {q}\n   route -> {route.topic} ({route.reason})")
    print("   A:", chain_a.invoke({"question": q}), "\n")

print("Option B gives the same kind of result:", chain_b.invoke({"question": questions[1]})[:100], "...")
