"""Session 4 - Example 3: build the agent loop yourself (what create_agent does inside).

Run:  python -m course.s4.ex03_react_agent_from_scratch
"""
from langchain.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.rag import search_knowledge_base
from course.core.tools import SUPPORT_TOOLS

tools = [search_knowledge_base, *SUPPORT_TOOLS]
model_with_tools = get_chat_model().bind_tools(tools)


def call_model(state: MessagesState) -> dict:
    response = model_with_tools.invoke([SystemMessage(SUPPORT_SYSTEM), *state["messages"]])
    return {"messages": [response]}


builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))   # runs every tool call in the last AI message

builder.add_edge(START, "agent")
# tools_condition: if the last AI message has tool calls -> "tools", otherwise -> END
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")           # <- the LOOP: after tools, think again
graph = builder.compile()

print(graph.get_graph().draw_mermaid())

question = "Is order NW-1002 shipped? And what's the warranty on the tent in it?"
for update in graph.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
    for node, data in update.items():
        msg = data["messages"][-1]
        summary = [c["name"] for c in msg.tool_calls] if getattr(msg, "tool_calls", None) else msg.text[:100].replace("\n", " ")
        print(f"[{node}] {summary}")
