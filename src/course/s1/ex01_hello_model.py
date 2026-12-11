"""Session 1 - Example 1: talk to a chat model directly.

Run:  python -m course.s1.ex01_hello_model
"""
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

# 1. Create the model object. Nothing is sent over the network yet.
model = ChatAnthropic(model="claude-sonnet-4-6", temperature=0)

# 2. "invoke" sends one request and waits for the full answer.
response = model.invoke("In one sentence, what is an AI agent?")

# 3. The answer is an AIMessage object, not a plain string.
print("Type of response :", type(response).__name__)
print("Answer           :", response.content)
print("Token usage      :", response.usage_metadata)
