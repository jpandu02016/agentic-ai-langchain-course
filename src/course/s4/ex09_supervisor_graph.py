"""Session 4 - Multi-agent 2: a SUPERVISOR graph that routes between agent nodes.

supervisor -> (orders | products | policies) -> supervisor -> ... -> finish
Run:  python -m course.s4.ex09_supervisor_graph
"""
from typing import Literal

from langchain.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from course.core.llm import get_chat_model, get_fast_model
from course.core.specialists import build_orders_agent, build_policies_agent, build_products_agent

MAX_WORKER_TURNS = 4  # safety net: never call more than 4 specialists for one message


class Decision(BaseModel):
    next: Literal["orders", "products", "policies", "FINISH"] = Field(
        description="The specialist who should act next, or FINISH when every part of the customer's message is answered"
    )


SUPERVISOR_PROMPT = (
    "You manage three Northwind specialists: orders (order status, shipping cost), "
    "products (recommendations), policies (returns, warranty, Trail Club).\n"
    "Look at the conversation so far. Choose who should act next. Each specialist's answer "
    "appears as an AI message named after them. Choose FINISH once every question is answered."
)
router = get_fast_model().with_structured_output(Decision)


def nudge(text: str) -> dict:
    """Some providers (e.g. Anthropic) expect the conversation to END with a user turn,
    so we add a short instruction after the specialists' AI messages."""
    return {"role": "user", "content": f"(Instruction from the system: {text})"}


def supervisor(state: MessagesState) -> Command[Literal["orders", "products", "policies", "finish"]]:
    worker_turns = sum(1 for m in state["messages"] if m.type == "ai" and m.name in ("orders", "products", "policies"))
    if worker_turns >= MAX_WORKER_TURNS:
        print("supervisor -> finish (turn limit reached)")
        return Command(goto="finish")
    decision = router.invoke(
        [{"role": "system", "content": SUPERVISOR_PROMPT}, *state["messages"], nudge("who should act next?")]
    )
    print(f"supervisor -> {decision.next}")
    # Command = "go to this node next" (it can also carry a state update) in one return value.
    return Command(goto="finish" if decision.next == "FINISH" else decision.next)


def make_worker(name: str, agent):
    def worker(state: MessagesState) -> Command[Literal["supervisor"]]:
        result = agent.invoke({"messages": [*state["messages"], nudge(f"you are the {name} specialist; handle your part.")]})
        answer = result["messages"][-1].text
        # Only the final answer goes back into the shared history - not the worker's tool chatter.
        return Command(goto="supervisor", update={"messages": [AIMessage(answer, name=name)]})

    return worker


def finish(state: MessagesState) -> dict:
    """Merge the specialists' answers into one reply for the customer."""
    reply = get_chat_model().invoke(
        [
            {"role": "system", "content": "Combine the specialists' answers into one short, friendly reply to the customer."},
            *state["messages"],
            nudge("write the final reply to the customer now."),
        ]
    )
    return {"messages": [AIMessage(reply.text, name="supervisor")]}


builder = StateGraph(MessagesState)
builder.add_node("supervisor", supervisor)
builder.add_node("finish", finish)
builder.add_edge("finish", END)
builder.add_node("orders", make_worker("orders", build_orders_agent()))
builder.add_node("products", make_worker("products", build_products_agent()))
builder.add_node("policies", make_worker("policies", build_policies_agent()))
builder.add_edge(START, "supervisor")
graph = builder.compile()

print(graph.get_graph().draw_mermaid())

result = graph.invoke(
    {"messages": [{"role": "user", "content": "Is NW-1002 shipped? And can I return an opened fuel canister?"}]},
    config={"recursion_limit": 25},   # LangGraph's own hard stop on the number of steps
)
print("\nConversation:")
for m in result["messages"]:
    print(f"  [{m.name or m.type}] {m.text[:150]}")
