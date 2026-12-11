"""Session 4 - Example 5: the streaming modes of a graph.

Run:  python -m course.s4.ex05_streaming_modes
"""
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from course.core.llm import get_chat_model

model = get_chat_model()


class State(TypedDict, total=False):
    topic: str
    outline: str
    post: str


def make_outline(state: State) -> dict:
    writer = get_stream_writer()
    writer({"progress": "writing outline..."})        # custom progress events
    return {"outline": model.invoke(f"Give a 3-point outline for a short blog post about {state['topic']}.").text}


def write_post(state: State) -> dict:
    get_stream_writer()({"progress": "writing post..."})
    return {"post": model.invoke(f"Write a 120-word blog post from this outline:\n{state['outline']}").text}


builder = StateGraph(State)
builder.add_node("make_outline", make_outline)
builder.add_node("write_post", write_post)
builder.add_edge(START, "make_outline")
builder.add_edge("make_outline", "write_post")
builder.add_edge("write_post", END)
graph = builder.compile()
inputs = {"topic": "choosing your first tent"}

print("== values (the whole state after each step) ==")
for state in graph.stream(inputs, stream_mode="values"):
    print("  keys now:", list(state.keys()))

print("\n== updates (only what each node changed) ==")
for update in graph.stream(inputs, stream_mode="updates"):
    print("  ", {node: list(change.keys()) for node, change in update.items()})

print("\n== messages (LLM tokens as they are generated) ==")
for token, meta in graph.stream(inputs, stream_mode="messages"):
    if meta["langgraph_node"] == "write_post":
        print(token.text, end="", flush=True)
print()

print("\n== several modes at once: (mode, data) pairs ==")
for mode, data in graph.stream(inputs, stream_mode=["custom", "updates"]):
    print(f"  {mode:<8}", data if mode == "custom" else list(data.keys()))
