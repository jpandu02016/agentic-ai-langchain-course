"""Session 3 - Lab: the Northwind assistant with RAG + tools + short- and long-term memory.

Run:  python -m course.s3.ex08_support_assistant_cli
Commands: '/new' starts a new conversation (same user), '/user NAME' switches user, 'quit' exits.
"""
import uuid

from course.core.assistant import build_support_agent
from course.core.memory import UserContext


def main() -> None:
    agent = build_support_agent()
    user_id, thread_id = "guest", str(uuid.uuid4())
    print("Northwind assistant. Commands: /new, /user NAME, quit")
    while True:
        text = input(f"\n{user_id}> ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if text == "/new":
            thread_id = str(uuid.uuid4())
            print("(new conversation started)")
            continue
        if text.startswith("/user "):
            user_id, thread_id = text.split(maxsplit=1)[1], str(uuid.uuid4())
            print(f"(now talking as {user_id})")
            continue
        for token, metadata in agent.stream(
            {"messages": [{"role": "user", "content": text}]},
            config={"configurable": {"thread_id": thread_id}},
            context=UserContext(user_id=user_id),
            stream_mode="messages",   # token-by-token streaming
        ):
            if metadata["langgraph_node"] == "model" and token.text:
                print(token.text, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
