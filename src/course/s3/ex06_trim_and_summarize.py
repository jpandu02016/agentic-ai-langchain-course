"""Session 3 - Example 6: keeping long conversations inside the context window.

Run:  python -m course.s3.ex06_trim_and_summarize
"""
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langgraph.checkpoint.memory import InMemorySaver

from course.core.llm import get_chat_model, get_fast_model

# --- 1) trim_messages: keep only the most recent messages that fit a budget ---
history = [SystemMessage("You are a helpful assistant.")]
for i in range(1, 11):
    history += [HumanMessage(f"Question number {i} about tents?"), AIMessage(f"Answer number {i} about tents.")]

trimmed = trim_messages(
    history,
    strategy="last",                 # keep the END of the conversation
    token_counter=count_tokens_approximately,
    max_tokens=60,
    include_system=True,             # never drop the system message
    start_on="human",                # the kept part must start with a human turn
)
print(f"trim_messages: {len(history)} messages -> {len(trimmed)} messages")
for m in trimmed:
    print(f"   [{m.type}] {m.content}")

# --- 2) SummarizationMiddleware: replace old turns with a summary, automatically ---
agent = create_agent(
    model=get_chat_model(),
    tools=[],
    system_prompt="You are a friendly hiking assistant. Keep answers to one sentence.",
    middleware=[
        SummarizationMiddleware(
            model=get_fast_model(),
            trigger=("messages", 8),   # when the history reaches 8 messages...
            keep=("messages", 4),      # ...summarise everything except the last 4
        )
    ],
    checkpointer=InMemorySaver(),
)
config = {"configurable": {"thread_id": "long-chat"}}
for text in [
    "My name is Sam and I'm planning a 3-day hike in the Cascades.",
    "I'll be carrying the Ridgeline 45L pack.",
    "Should I bring a stove?",
    "What about water treatment?",
    "Is 3 litres of water enough?",
    "Remind me: what's my name and which pack am I carrying?",
]:
    result = agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    print(f"\nYou: {text}\nAI : {result['messages'][-1].text}   ({len(result['messages'])} messages in state)")
