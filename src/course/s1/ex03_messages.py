"""Session 1 - Example 3: messages and conversation history.

Run:  python -m course.s1.ex03_messages
"""
from langchain.messages import AIMessage, HumanMessage, SystemMessage

from course.core.llm import get_chat_model  # our refactored factory

model = get_chat_model()

# A conversation is just a list of messages. The model has no memory:
# we send the WHOLE list every time.
conversation = [
    SystemMessage("You are a friendly assistant for Northwind Outdoor Gear. Answer in at most two sentences."),
    HumanMessage("Hi! My name is Priya and I'm planning my first overnight hike."),
]

reply = model.invoke(conversation)
print("AI:", reply.text)

# Add the AI's reply and the next user question to the history.
conversation.append(reply)
conversation.append(HumanMessage("What was my name again, and what am I planning?"))

reply = model.invoke(conversation)
print("AI:", reply.text)

# The same thing using the short "tuple" format that LangChain also accepts.
short_form = [
    ("system", "You reply only with a single emoji."),
    ("human", "How do I feel after a 20 mile hike?"),
]
print("AI:", model.invoke(short_form).text)

# You can also build an AIMessage yourself - useful for examples and tests.
fake_turn = AIMessage("This message was written by us, not by the model.")
print("Hand-made message type:", fake_turn.type)
