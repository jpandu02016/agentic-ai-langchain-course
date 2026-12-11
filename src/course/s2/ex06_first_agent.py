"""Session 2 - Example 6: the same thing with create_agent (the loop is automatic).

Run:  python -m course.s2.ex06_first_agent
"""
from langchain.agents import create_agent

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.tools import SUPPORT_TOOLS

agent = create_agent(
    model=get_chat_model(),
    tools=SUPPORT_TOOLS,
    system_prompt=SUPPORT_SYSTEM,
)

question = "Hi, is order NW-1002 on its way? Also, do you sell a tent under $300?"

# invoke: run the whole loop and get the final state back.
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
print("FINAL ANSWER:\n", result["messages"][-1].text)

# stream with stream_mode="updates": see every step of the loop as it happens.
print("\nSTEP BY STEP:")
for step in agent.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
    for node_name, update in step.items():
        last = update["messages"][-1]
        if last.type == "ai" and last.tool_calls:
            print(f"[{node_name}] wants tools: {[c['name'] for c in last.tool_calls]}")
        elif last.type == "tool":
            print(f"[{node_name}] {last.name} returned: {str(last.content)[:80]}...")
        else:
            print(f"[{node_name}] answer: {last.text[:120]}")
