"""Agent and graph tests with a scripted fake model: fast, free and deterministic."""
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from course.core.chains import Route
from course.core.tools import SUPPORT_TOOLS
from tests.fakes import ScriptedChatModel, tool_call


def test_agent_calls_tool_then_answers():
    fake = ScriptedChatModel(responses=[
        tool_call("get_order_status", {"order_id": "NW-1002"}),
        AIMessage("Your order NW-1002 has shipped."),
    ])
    agent = create_agent(fake, tools=SUPPORT_TOOLS)
    result = agent.invoke({"messages": [{"role": "user", "content": "Where is NW-1002?"}]})

    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert len(tool_messages) == 1 and "shipped" in tool_messages[0].content
    assert result["messages"][-1].text == "Your order NW-1002 has shipped."


def test_app_graph_routes_and_redacts_card_numbers(monkeypatch):
    import course.app.graph as app_module

    fake = ScriptedChatModel(responses=[AIMessage("You're in the Trail Club.")])
    monkeypatch.setattr(app_module, "get_chat_model", lambda **kw: fake)
    monkeypatch.setattr(app_module, "build_router",
                        lambda: RunnableLambda(lambda _: Route(topic="policies", reason="test")))

    graph = app_module.build_graph(checkpointer=InMemorySaver())
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "My card is 4111 1111 1111 1111, am I a member?"}]},
        {"configurable": {"thread_id": "t1"}},
    )
    assert result["topic"] == "policies"
    assert result["messages"][-1].text == "You're in the Trail Club."
    seen_by_model = " ".join(str(m.content) for m in fake.received[-1])
    assert "4111 1111 1111 1111" not in seen_by_model  # the guardrail worked
