"""Session 4 - Example 2: a chatbot as a graph (MessagesState + one LLM node).

Run:  python -m course.s4.ex02_chatbot_graph
"""
from langchain.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM

model = get_chat_model()


def chatbot(state: MessagesState) -> dict:
    # MessagesState has one key, 'messages', with a reducer that APPENDS new messages.
    reply = model.invoke([SystemMessage(SUPPORT_SYSTEM), *state["messages"]])
    return {"messages": [reply]}


builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "demo"}}
for text in ["Hi, I'm Lee. Do you have stores in Idaho?", "What are the opening hours? And what's my name?"]:
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"You: {text}\nAI : {result['messages'][-1].text}\n")
