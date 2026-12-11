"""The Northwind support assistant, assembled from everything so far (Session 3 lab)."""
from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver

from course.core.llm import get_chat_model, get_fast_model
from course.core.memory import MEMORY_TOOLS, UserContext, make_memory_store, prompt_with_memories
from course.core.rag import search_knowledge_base
from course.core.tools import SUPPORT_TOOLS


def build_support_agent(checkpointer=None, store=None):
    return create_agent(
        model=get_chat_model(),
        tools=[search_knowledge_base, *SUPPORT_TOOLS, *MEMORY_TOOLS],
        middleware=[
            prompt_with_memories,
            SummarizationMiddleware(model=get_fast_model(), trigger=("messages", 30), keep=("messages", 10)),
            ModelCallLimitMiddleware(run_limit=10),
        ],
        context_schema=UserContext,
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        store=store if store is not None else make_memory_store(),
    )
