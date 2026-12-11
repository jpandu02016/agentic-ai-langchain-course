"""Session 4 - Example 11: run the deployable multi-agent app locally before deploying it.

Run:  python -m course.s4.ex11_run_app_graph
"""
from langgraph.checkpoint.memory import InMemorySaver

from course.app.graph import build_graph

app = build_graph(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "local-test"}}

for text in [
    "Where is my order NW-1002?",
    "My card is 4111 1111 1111 1111 - can you check I'm in the Trail Club? What are the benefits?",
    "Which headlamp do you sell?",
]:
    result = app.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"You: {text}\n[{result['topic']}] {result['messages'][-1].text}\n")
