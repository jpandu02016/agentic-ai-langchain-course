"""Session 3 - Example 7: long-term memory across threads with a Store.

Run:  python -m course.s3.ex07_long_term_memory
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from course.core.llm import get_chat_model
from course.core.memory import MEMORY_TOOLS, UserContext, make_memory_store, prompt_with_memories

store = make_memory_store()

agent = create_agent(
    model=get_chat_model(),
    tools=MEMORY_TOOLS,
    middleware=[prompt_with_memories],   # injects remembered facts into the system prompt
    context_schema=UserContext,
    checkpointer=InMemorySaver(),        # short-term memory (per thread)
    store=store,                         # long-term memory (per user, across threads)
)


def chat(user_id: str, thread_id: str, text: str) -> None:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config={"configurable": {"thread_id": thread_id}},
        context=UserContext(user_id=user_id),
    )
    print(f"[{user_id}/{thread_id}] You: {text}\n   AI: {result['messages'][-1].text}\n")


# Monday: Priya tells us about herself.
chat("priya", "monday", "Hi! I wear size 7 boots and I'm a Trail Club member. I mostly hike in the rain.")
# Friday: a brand-new conversation (new thread) - but the same user.
chat("priya", "friday", "Can you recommend some footwear for me?")
# Tom has his own, separate memories.
chat("tom", "friday", "What do you remember about me?")

print("Raw memories stored for priya:")
for item in store.search(("memories", "priya")):
    print("  -", item.value["text"])
