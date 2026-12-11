"""Specialist agents shared by the multi-agent examples and the deployed app (Session 4)."""
from __future__ import annotations

from langchain.agents import create_agent

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.rag import search_knowledge_base
from course.core.tools import calculate_shipping, get_order_status, search_products


def build_orders_agent():
    return create_agent(
        get_chat_model(),
        tools=[get_order_status, calculate_shipping],
        system_prompt=SUPPORT_SYSTEM + "\nYou are the ORDERS specialist: order status, delivery and shipping costs.",
        name="orders_agent",
    )


def build_products_agent():
    return create_agent(
        get_chat_model(),
        tools=[search_products],
        system_prompt=SUPPORT_SYSTEM + "\nYou are the PRODUCTS specialist: recommend gear from the catalogue only.",
        name="products_agent",
    )


def build_policies_agent():
    return create_agent(
        get_chat_model(),
        tools=[search_knowledge_base],
        system_prompt=SUPPORT_SYSTEM
        + "\nYou are the POLICIES specialist: returns, shipping rules, warranty, Trail Club. "
        "Always search the knowledge base and cite the source file.",
        name="policies_agent",
    )
