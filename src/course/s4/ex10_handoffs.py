"""Session 4 - Multi-agent 3: HANDOFFS - agents pass the conversation to each other.

No central boss: the triage agent hands the customer to sales or support,
and they can hand back. The graph remembers who is active between turns.
Run:  python -m course.s4.ex10_handoffs
"""
from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command

from course.core.llm import get_chat_model
from course.core.rag import search_knowledge_base
from course.core.tools import get_order_status, search_products


class SwarmState(MessagesState):
    active_agent: str


def make_handoff_tool(agent_name: str, description: str):
    @tool(f"transfer_to_{agent_name}", description=description)
    def handoff(runtime: ToolRuntime) -> Command:
        confirmation = ToolMessage(
            content=f"Transferred to {agent_name}.", tool_call_id=runtime.tool_call_id, name=f"transfer_to_{agent_name}"
        )
        return Command(
            goto=agent_name,                    # the node to run next...
            graph=Command.PARENT,               # ...in the PARENT graph, not inside this agent
            update={"messages": [*runtime.state["messages"], confirmation], "active_agent": agent_name},
        )

    return handoff


to_sales = make_handoff_tool("sales_agent", "Hand over to sales for product questions and recommendations.")
to_support = make_handoff_tool("support_agent", "Hand over to support for orders, returns, warranty and shipping.")

model = get_chat_model()
triage_agent = create_agent(model, [to_sales, to_support], name="triage_agent",
                            system_prompt="You greet Northwind customers and immediately transfer them to the right team. Never answer questions yourself.")
sales_agent = create_agent(model, [search_products, to_support], name="sales_agent",
                           system_prompt="You are Northwind sales. Recommend products. Transfer order/policy questions to support.")
support_agent = create_agent(model, [get_order_status, search_knowledge_base, to_sales], name="support_agent",
                             system_prompt="You are Northwind support. Handle orders and policies. Transfer product shopping to sales.")


def route_to_active(state: SwarmState) -> str:
    return state.get("active_agent", "triage_agent")


builder = StateGraph(SwarmState)
builder.add_node("triage_agent", triage_agent, destinations=("sales_agent", "support_agent"))
builder.add_node("sales_agent", sales_agent, destinations=("support_agent",))
builder.add_node("support_agent", support_agent, destinations=("sales_agent",))
builder.add_conditional_edges(START, route_to_active, ["triage_agent", "sales_agent", "support_agent"])
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "swarm-1"}}
for text in ["I'm looking for a light tent for solo trips.", "Great. Also, where is my order NW-1003?"]:
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"You: {text}\n[{result['active_agent'] if 'active_agent' in result else 'triage_agent'}] {result['messages'][-1].text}\n")
