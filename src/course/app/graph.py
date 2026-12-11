"""The deployable Northwind multi-agent system (Session 4).

A router picks the specialist; the specialist answers; guardrails redact
personal data. `graph` (at the bottom) is what `langgraph dev` and the FastAPI
server load.
"""
from __future__ import annotations

from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, PIIMiddleware
from langchain.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command

from course.core.chains import build_router
from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.rag import search_knowledge_base
from course.core.tools import calculate_shipping, get_order_status, search_products


class SupportState(MessagesState):
    topic: str


def _guarded_agent(name: str, tools: list, extra_instructions: str):
    return create_agent(
        get_chat_model(),
        tools=tools,
        system_prompt=f"{SUPPORT_SYSTEM}\n{extra_instructions}",
        middleware=[
            PIIMiddleware("credit_card", strategy="redact", apply_to_input=True),   # never send card numbers to the model
            PIIMiddleware("email", strategy="mask", apply_to_output=True),          # hide emails in replies
            ModelCallLimitMiddleware(run_limit=8),
        ],
        name=name,
    )


def build_graph(checkpointer=None, store=None):
    router = build_router()
    specialists = {
        "orders": _guarded_agent("orders_agent", [get_order_status, calculate_shipping],
                                 "You handle orders: status, tracking, shipping costs."),
        "products": _guarded_agent("products_agent", [search_products],
                                   "You recommend products from the catalogue only."),
        "policies": _guarded_agent("policies_agent", [search_knowledge_base],
                                   "You answer policy questions. Always search the knowledge base and cite the source."),
        "other": _guarded_agent("general_agent", [search_knowledge_base],
                                "You handle general questions about Northwind. Search the knowledge base when useful."),
    }

    def route(state: SupportState) -> Command[Literal["orders", "products", "policies", "other"]]:
        question = state["messages"][-1].text
        decision = router.invoke({"question": question})
        return Command(goto=decision.topic, update={"topic": decision.topic})

    def make_node(key: str):
        agent = specialists[key]

        def node(state: SupportState) -> dict:
            result = agent.invoke({"messages": state["messages"]})
            return {"messages": [AIMessage(result["messages"][-1].text, name=f"{key}_agent")]}

        return node

    builder = StateGraph(SupportState)
    builder.add_node("route", route)
    for key in specialists:
        builder.add_node(key, make_node(key))
        builder.add_edge(key, END)
    builder.add_edge(START, "route")
    return builder.compile(checkpointer=checkpointer, store=store, name="northwind_support")


# The LangGraph server adds its own persistence, so we export the graph WITHOUT a checkpointer.
graph = build_graph()
