"""Session 3 - Example 4: agentic RAG - the agent decides when (and what) to search.

Run:  python -m course.s3.ex04_agentic_rag
"""
from langchain.agents import create_agent

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.rag import search_knowledge_base
from course.core.tools import SUPPORT_TOOLS

agent = create_agent(
    model=get_chat_model(),
    tools=[search_knowledge_base, *SUPPORT_TOOLS],
    system_prompt=SUPPORT_SYSTEM + " Always search the knowledge base before answering policy questions, and cite the source file.",
)

question = "Order NW-1001 was delivered on 10 September. Is it too late to return it today (27 September)?"
for step in agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
    for node, update in step.items():
        msg = update["messages"][-1]
        if msg.type == "ai" and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"-> {call['name']}({call['args']})")
        elif msg.type == "tool":
            print(f"<- {msg.name}: {str(msg.content)[:70].replace(chr(10), ' ')}...")
        else:
            print("\nANSWER:", msg.text)
