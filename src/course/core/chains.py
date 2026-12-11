"""Reusable chains (Session 2). The router built here is reused by the
multi-agent system in Session 4."""
from __future__ import annotations

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from course.core.llm import get_fast_model

Topic = Literal["orders", "products", "policies", "other"]


class Route(BaseModel):
    """Which team should handle the customer's message."""

    topic: Topic = Field(
        description=(
            "orders = questions about a specific existing order; "
            "products = product features, recommendations, stock or prices; "
            "policies = returns, shipping, warranty, Trail Club rules; "
            "other = anything else"
        )
    )
    reason: str = Field(description="One short sentence explaining the choice")


ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You route customer messages for Northwind Outdoor Gear to the right team."),
        ("human", "{question}"),
    ]
)


def build_router():
    """question (dict with 'question') -> Route"""
    return ROUTER_PROMPT | get_fast_model().with_structured_output(Route)
