"""Session 1 - Example 4: invoke vs stream vs batch vs async.

Run:  python -m course.s1.ex04_stream_batch_async
"""
import asyncio
import time

from course.core.llm import get_chat_model

model = get_chat_model()

# --- stream: print pieces ("chunks") as soon as they arrive ----------------
print("STREAM:")
for chunk in model.stream("Write a four-line poem about a mountain sunrise."):
    print(chunk.text, end="", flush=True)
print("\n")

# --- batch: many independent inputs, sent in parallel ----------------------
questions = [
    "Capital of Canada? One word.",
    "Capital of Japan? One word.",
    "Capital of Kenya? One word.",
]
start = time.perf_counter()
answers = model.batch(questions, config={"max_concurrency": 3})
print("BATCH:", [a.text for a in answers], f"({time.perf_counter() - start:.1f}s)\n")


# --- async: the same API with an "a" in front -------------------------------
async def main() -> None:
    results = await asyncio.gather(
        model.ainvoke("Say 'hello' in French. One word."),
        model.ainvoke("Say 'hello' in Spanish. One word."),
    )
    print("ASYNC:", [r.text for r in results])


asyncio.run(main())
