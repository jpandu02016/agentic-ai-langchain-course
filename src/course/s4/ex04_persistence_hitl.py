"""Session 4 - Example 4: persistence, human-in-the-loop and time travel.

A refund needs a human's approval before it is issued.
Run:  python -m course.s4.ex04_persistence_hitl
"""
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class RefundState(TypedDict, total=False):
    order_id: str
    amount: float
    decision: str
    result: str


def prepare(state: RefundState) -> dict:
    print(f"   prepare: refund of ${state['amount']:.2f} for {state['order_id']}")
    return {}


def human_approval(state: RefundState) -> dict:
    # interrupt() PAUSES the graph here and hands this payload to whoever is running it.
    # When they resume with Command(resume=...), that value is returned by interrupt().
    answer = interrupt({"question": f"Approve refund of ${state['amount']:.2f} for {state['order_id']}?"})
    return {"decision": answer}


def issue_refund(state: RefundState) -> dict:
    if state["decision"] == "approve":
        return {"result": f"Refund of ${state['amount']:.2f} issued."}
    return {"result": "Refund rejected by a human reviewer."}


builder = StateGraph(RefundState)
builder.add_node("prepare", prepare)
builder.add_node("human_approval", human_approval)
builder.add_node("issue_refund", issue_refund)
builder.add_edge(START, "prepare")
builder.add_edge("prepare", "human_approval")
builder.add_edge("human_approval", "issue_refund")
builder.add_edge("issue_refund", END)

# A checkpointer is REQUIRED for interrupts: the paused state has to be saved somewhere.
graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "refund-42"}}

print("1) Start the run:")
result = graph.invoke({"order_id": "NW-1001", "amount": 189.0}, config)
print("   paused with:", result["__interrupt__"][0].value)

snapshot = graph.get_state(config)
print("   next node to run:", snapshot.next)

print("\n2) A human decides later (could be hours later, in another process):")
result = graph.invoke(Command(resume="approve"), config)
print("   result:", result["result"])

print("\n3) Time travel - list the saved checkpoints of this thread (newest first):")
history = list(graph.get_state_history(config))
for snap in history:
    print(f"   next={snap.next!s:<22} values={ {k: v for k, v in snap.values.items() if k != 'order_id'} }")

# Re-run from the checkpoint where the graph was waiting for approval, but decide differently.
waiting = next(s for s in history if s.next == ("human_approval",))
fork_config = graph.update_state(waiting.config, {"amount": 50.0})  # edit the past...
graph.invoke(None, fork_config)                                   # ...run until the interrupt again
print("\n4) Forked run, rejected this time:", graph.invoke(Command(resume="reject"), fork_config)["result"])
