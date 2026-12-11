"""Session 4 - Talk to the LangGraph Agent Server (from `langgraph dev`) with the Python SDK.

Start the server first (from the project root):   langgraph dev
Then run:                                          python deploy/sdk_client.py
"""
import asyncio

from langgraph_sdk import get_client


def text_of(message: dict) -> str:
    """Message content arrives as JSON: either a string or a list of content blocks."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


async def main() -> None:
    client = get_client(url="http://localhost:2024")      # langgraph dev's default address

    assistants = await client.assistants.search()
    print("Deployed graphs:", [a["graph_id"] for a in assistants])

    thread = await client.threads.create()                  # the server stores the conversation
    for question in ["Is order NW-1002 shipped?", "And what's the warranty on the tent in it?"]:
        print(f"\nYou: {question}\nAI : ", end="")
        async for chunk in client.runs.stream(
            thread["thread_id"],
            "northwind",                                    # the graph id from langgraph.json
            input={"messages": [{"role": "user", "content": question}]},
            stream_mode="messages-tuple",
            stream_subgraphs=True,                           # include tokens from the specialist agents
        ):
            # with subgraphs the event name looks like "messages|orders:<id>"
            if chunk.event.startswith("messages") and isinstance(chunk.data, list):
                message, metadata = chunk.data
                if metadata.get("langgraph_node") == "model" and message.get("type") == "AIMessageChunk":
                    print(text_of(message), end="", flush=True)
        print()

    state = await client.threads.get_state(thread["thread_id"])
    print(f"\nThe server holds {len(state['values']['messages'])} messages for this thread.")


asyncio.run(main())
