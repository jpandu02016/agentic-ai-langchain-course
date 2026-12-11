"""Session 1 - Lab solution: a small command-line chat app.

Uses the refactored helpers in course.core.prompts and course.core.llm.
Run:  python -m course.s1.ex07_chat_cli      (type 'quit' to exit)
"""
from langchain.messages import HumanMessage

from course.core.llm import get_chat_model
from course.core.prompts import SUPPORT_CHAT_PROMPT


def main() -> None:
    model = get_chat_model(temperature=0.3)
    history = []
    print("Northwind assistant - type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        prompt_value = SUPPORT_CHAT_PROMPT.invoke({"history": history, "question": question})
        print("AI: ", end="")
        full = None
        for chunk in model.stream(prompt_value):
            print(chunk.text, end="", flush=True)
            full = chunk if full is None else full + chunk  # chunks can be added together
        print()
        history.extend([HumanMessage(question), full])


if __name__ == "__main__":
    main()
