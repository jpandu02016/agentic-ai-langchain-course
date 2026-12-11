"""Session 4 - Multi-agent 1: specialists wrapped as TOOLS of a supervisor agent.

The supervisor keeps control of the conversation; specialists do focused work
with their own tools and a clean context.
Run:  python -m course.s4.ex08_subagents_as_tools
"""
from langchain.agents import create_agent
from langchain.tools import tool

from course.core.llm import get_chat_model
from course.core.specialists import build_orders_agent, build_policies_agent, build_products_agent

orders_agent = build_orders_agent()
products_agent = build_products_agent()
policies_agent = build_policies_agent()


def ask(agent, request: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    return result["messages"][-1].text


@tool
def ask_orders_specialist(request: str) -> str:
    """Ask the orders specialist about a specific order (status, tracking) or shipping costs.
    Include the order ID and all details in the request - the specialist cannot see this chat."""
    return ask(orders_agent, request)


@tool
def ask_products_specialist(request: str) -> str:
    """Ask the products specialist for gear recommendations, prices and product details."""
    return ask(products_agent, request)


@tool
def ask_policies_specialist(request: str) -> str:
    """Ask the policies specialist about returns, refunds, warranty, shipping rules or the Trail Club."""
    return ask(policies_agent, request)


supervisor = create_agent(
    get_chat_model(),
    tools=[ask_orders_specialist, ask_products_specialist, ask_policies_specialist],
    system_prompt=(
        "You are the lead Northwind support agent. Break the customer's message into parts, "
        "ask the right specialist(s), then combine their answers into ONE short, friendly reply."
    ),
)

question = (
    "Hi! My order NW-1002 has a Cascade tent in it. Is it shipped yet? "
    "What does the tent warranty cover? And can you suggest a light daypack under $100?"
)
for step in supervisor.stream({"messages": [{"role": "user", "content": question}]}, stream_mode="updates"):
    for node, update in step.items():
        msg = update["messages"][-1]
        if msg.type == "ai" and msg.tool_calls:
            for c in msg.tool_calls:
                print(f"supervisor -> {c['name']}: {c['args']['request'][:80]}")
        elif msg.type == "tool":
            print(f"   {msg.name} replied: {msg.text[:80].replace(chr(10), ' ')}...")
        else:
            print("\nFINAL REPLY:\n", msg.text)
