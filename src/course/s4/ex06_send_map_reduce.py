"""Session 4 - Example 6: dynamic parallel work with Send (map-reduce in a graph).

Research each product in parallel, then write a comparison.
Run:  python -m course.s4.ex06_send_map_reduce
"""
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from course.core.llm import get_chat_model, get_fast_model
from course.core.store_data import load_products


class State(TypedDict):
    need: str
    skus: list[str]
    notes: Annotated[list[str], operator.add]   # results from the parallel workers are added up
    recommendation: str


class WorkerInput(TypedDict):
    need: str
    sku: str


def pick_candidates(state: State) -> dict:
    # For the demo: every product in the Tents and Backpacks categories.
    skus = [p["sku"] for p in load_products() if p["category"] in ("Tents", "Backpacks")]
    return {"skus": skus}


def fan_out(state: State) -> list[Send]:
    # One Send per product = one parallel run of "assess_product" with its OWN input.
    return [Send("assess_product", {"need": state["need"], "sku": sku}) for sku in state["skus"]]


def assess_product(item: WorkerInput) -> dict:
    product = next(p for p in load_products() if p["sku"] == item["sku"])
    verdict = get_fast_model().invoke(
        f"Customer need: {item['need']}\nProduct: {product}\nIn one sentence: how well does it fit the need?"
    ).text
    return {"notes": [f"{product['name']} (${product['price_usd']:.0f}): {verdict}"]}


def recommend(state: State) -> dict:
    notes = "\n".join(state["notes"])
    text = get_chat_model().invoke(f"Need: {state['need']}\nAssessments:\n{notes}\n\nRecommend the best 1-2 products and say why.").text
    return {"recommendation": text}


builder = StateGraph(State)
builder.add_node("pick_candidates", pick_candidates)
builder.add_node("assess_product", assess_product)
builder.add_node("recommend", recommend)
builder.add_edge(START, "pick_candidates")
builder.add_conditional_edges("pick_candidates", fan_out, ["assess_product"])
builder.add_edge("assess_product", "recommend")   # waits for ALL parallel workers
builder.add_edge("recommend", END)
graph = builder.compile()

result = graph.invoke({"need": "a solo 3-day trip in wet weather, as light as possible", "notes": []})
print("\n".join(result["notes"]))
print("\nRECOMMENDATION:\n", result["recommendation"])
