"""Session 2 - Example 3: streaming through a whole chain.

Run:  python -m course.s2.ex03_streaming_events
"""
import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from course.core.llm import get_chat_model

chain = (
    ChatPromptTemplate.from_template("Give three short tips for {activity}, as a numbered list.")
    | get_chat_model().with_config(run_name="tips_model")
    | StrOutputParser()
)

# 1) .stream() on a chain streams the FINAL output as it is produced.
for piece in chain.stream({"activity": "camping in the rain"}):
    print(piece, end="", flush=True)
print("\n")


# 2) .astream_events() shows what happens INSIDE the chain, step by step.
async def show_events() -> None:
    async for event in chain.astream_events({"activity": "hiking at night"}, version="v2"):
        kind = event["event"]
        if kind in ("on_chain_start", "on_chat_model_start", "on_chat_model_end", "on_chain_end"):
            print(f"{kind:<22} name={event['name']}")
        elif kind == "on_chat_model_stream":
            print(event["data"]["chunk"].text, end="", flush=True)


asyncio.run(show_events())
