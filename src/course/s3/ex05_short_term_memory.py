"""Session 3 - Example 5: short-term memory with a checkpointer and thread IDs.

Run:  python -m course.s3.ex05_short_term_memory
"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.tools import SUPPORT_TOOLS

agent = create_agent(
    model=get_chat_model(),
    tools=SUPPORT_TOOLS,
    system_prompt=SUPPORT_SYSTEM,
    checkpointer=InMemorySaver(),   # <- saves the conversation after every step
)


def chat(thread_id: str, text: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}  # which conversation?
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"[{thread_id}] You: {text}\n[{thread_id}] AI : {result['messages'][-1].text}\n")


chat("priya-1", "Hi, I'm Priya. My order number is NW-1001.")
chat("priya-1", "What's the status of my order?")       # remembers the order number
chat("tom-1", "What's the status of my order?")         # new thread: knows nothing

# The saved state can be inspected at any time.
state = agent.get_state({"configurable": {"thread_id": "priya-1"}})
print(f"Thread priya-1 holds {len(state.values['messages'])} messages.")
