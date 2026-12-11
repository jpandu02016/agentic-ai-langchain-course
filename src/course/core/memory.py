"""Long-term memory: facts about a user that survive across conversations (Session 3)."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain.tools import ToolRuntime, tool
from langgraph.store.memory import InMemoryStore

from course.core.llm import get_embeddings


@dataclass
class UserContext:
    """Information about the caller, passed in with every run (not chosen by the model)."""

    user_id: str


def make_memory_store() -> InMemoryStore:
    """A key-value store with semantic search over the 'text' field of each item."""
    embeddings = get_embeddings()
    dims = len(embeddings.embed_query("dimension probe"))
    return InMemoryStore(index={"embed": embeddings, "dims": dims, "fields": ["text"]})


@tool
def save_memory(fact: str, runtime: ToolRuntime[UserContext]) -> str:
    """Save a lasting fact about the customer (preferences, sizes, trips, membership).
    Use it whenever the customer tells you something worth remembering next time."""
    namespace = ("memories", runtime.context.user_id)
    runtime.store.put(namespace, str(uuid.uuid4()), {"text": fact})
    return f"Saved: {fact}"


@tool
def recall_memories(query: str, runtime: ToolRuntime[UserContext]) -> str:
    """Search what we remember about this customer from earlier conversations."""
    items = runtime.store.search(("memories", runtime.context.user_id), query=query, limit=5)
    return "\n".join(f"- {item.value['text']}" for item in items) or "No memories yet."


MEMORY_TOOLS = [save_memory, recall_memories]


@dynamic_prompt
def prompt_with_memories(request: ModelRequest) -> str:
    """Builds the system prompt on every model call and adds the user's memories to it."""
    from course.core.prompts import SUPPORT_SYSTEM  # local import avoids a circular import

    user_id = request.runtime.context.user_id
    last_user_text = next((m.text for m in reversed(request.messages) if m.type == "human"), "")
    items = request.runtime.store.search(("memories", user_id), query=last_user_text, limit=5)
    remembered = "\n".join(f"- {i.value['text']}" for i in items) or "- (nothing yet)"
    return f"{SUPPORT_SYSTEM}\n\nWhat you remember about this customer:\n{remembered}"
