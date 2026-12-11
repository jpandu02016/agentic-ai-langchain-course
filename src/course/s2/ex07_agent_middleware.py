"""Session 2 - Example 7: shaping agent behaviour - structured replies and middleware.

Run:  python -m course.s2.ex07_agent_middleware
"""
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, ModelCallLimitMiddleware, before_model, wrap_tool_call
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_SYSTEM
from course.core.tools import SUPPORT_TOOLS


# 1) A structured final answer: the agent must fill this form when it finishes.
class SupportReply(BaseModel):
    answer: str = Field(description="The reply to show the customer")
    category: Literal["order", "product", "shipping", "other"]
    escalate_to_human: bool = Field(description="True if a human should take over")


# 2) Middleware = small hooks that run around the model and tool calls.
@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> None:
    print(f"   (about to call the model with {len(state['messages'])} messages)")
    return None  # returning None means "change nothing"


@wrap_tool_call
def log_tool_calls(request, handler):
    print(f"   (running tool {request.tool_call['name']} with {request.tool_call['args']})")
    return handler(request)  # call the real tool


agent = create_agent(
    model=get_chat_model(),
    tools=SUPPORT_TOOLS,
    system_prompt=SUPPORT_SYSTEM,
    response_format=SupportReply,
    middleware=[
        log_before_model,
        log_tool_calls,
        ModelCallLimitMiddleware(run_limit=6),  # safety net against endless loops
    ],
)

result = agent.invoke({"messages": [{"role": "user", "content": "What's the status of NW-1003?"}]})
reply: SupportReply | None = result.get("structured_response")
if reply is None:  # e.g. the call limit stopped the agent before it finished
    print("\nNo structured reply. Last message:", result["messages"][-1].text)
else:
    print("\nanswer   :", reply.answer)
    print("category :", reply.category)
    print("escalate :", reply.escalate_to_human)
