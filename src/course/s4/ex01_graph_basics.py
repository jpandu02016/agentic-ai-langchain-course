"""Session 4 - Example 1: a LangGraph graph with NO language model.

State, nodes, edges, reducers, conditional edges - the whole mental model.
Run:  python -m course.s4.ex01_graph_basics
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


# 1) STATE: the shared "whiteboard" every node reads from and writes to.
class OrderState(TypedDict):
    order_total: float
    is_member: bool
    discount: float
    shipping: float
    # A REDUCER (operator.add) says: when a node returns 'log', APPEND it instead of overwriting.
    log: Annotated[list[str], operator.add]


# 2) NODES: plain functions. They get the state and return ONLY the keys they change.
def apply_discount(state: OrderState) -> dict:
    discount = round(state["order_total"] * 0.10, 2) if state["is_member"] else 0.0
    return {"discount": discount, "log": [f"discount = {discount}"]}


def free_shipping(state: OrderState) -> dict:
    return {"shipping": 0.0, "log": ["free shipping (over $75)"]}


def paid_shipping(state: OrderState) -> dict:
    return {"shipping": 6.95, "log": ["standard shipping $6.95"]}


# 3) A ROUTING function for a conditional edge: returns the NAME of the next node.
def choose_shipping(state: OrderState) -> str:
    return "free_shipping" if state["order_total"] - state["discount"] > 75 else "paid_shipping"


# 4) Build the graph: add nodes, then connect them with edges.
builder = StateGraph(OrderState)
builder.add_node("apply_discount", apply_discount)
builder.add_node("free_shipping", free_shipping)
builder.add_node("paid_shipping", paid_shipping)

builder.add_edge(START, "apply_discount")
builder.add_conditional_edges("apply_discount", choose_shipping, ["free_shipping", "paid_shipping"])
builder.add_edge("free_shipping", END)
builder.add_edge("paid_shipping", END)

graph = builder.compile()  # checks the structure and returns a Runnable

print(graph.get_graph().draw_mermaid())  # paste into https://mermaid.live

for total, member in [(80.0, True), (80.0, False), (40.0, True)]:
    final = graph.invoke({"order_total": total, "is_member": member, "log": []})
    print(f"total={total:>5} member={member!s:<5} -> discount={final['discount']}, shipping={final['shipping']}, log={final['log']}")

# stream_mode="updates" shows what each node changed, in order.
print("\nStep by step:")
for update in graph.stream({"order_total": 100.0, "is_member": True, "log": []}, stream_mode="updates"):
    print("  ", update)
