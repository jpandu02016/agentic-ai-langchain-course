"""Session 1 - Example 2: one line to switch between providers.

Run:  python -m course.s1.ex02_init_chat_model
"""
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

question = "Name three things a travel-booking agent would need to do. Keep it short."

candidates = ["anthropic:claude-sonnet-4-6", "openai:gpt-5-mini"]
for model_id in candidates:
    provider = model_id.split(":")[0]
    key_name = f"{provider.upper()}_API_KEY"
    if not os.getenv(key_name):
        print(f"--- {model_id}: skipped ({key_name} not set) ---\n")
        continue
    model = init_chat_model(model_id)
    answer = model.invoke(question)
    print(f"--- {model_id} ---\n{answer.text}\n")
