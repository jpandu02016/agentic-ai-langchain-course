"""Session 1 - Example 5: prompt templates.

Run:  python -m course.s1.ex05_prompt_templates
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain.messages import AIMessage, HumanMessage

from course.core.llm import get_chat_model

# 1) A plain text template: a string with {placeholders}.
text_template = PromptTemplate.from_template("Suggest a name for a {adjective} hiking backpack.")
print(text_template.invoke({"adjective": "waterproof"}).to_string())

# 2) A chat template: a list of message templates.
support_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a support agent for {company}. Reply in a {tone} tone, in at most 3 sentences."),
        ("human", "{question}"),
    ]
)
prompt_value = support_prompt.invoke(
    {"company": "Northwind Outdoor Gear", "tone": "cheerful", "question": "Do you ship to Canada?"}
)
print("\nFilled-in messages:")
for m in prompt_value.to_messages():
    print(f"  [{m.type}] {m.content}")

model = get_chat_model()
print("\nAI:", model.invoke(prompt_value).text)

# 3) MessagesPlaceholder: a slot where a whole list of messages goes (chat history!).
chat_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)
history = [HumanMessage("I love the colour green."), AIMessage("Noted - green it is!")]
filled = chat_prompt.invoke({"history": history, "question": "What colour tent should I buy?"})
print("\nAI:", model.invoke(filled).text)

# 4) partial(): fix some variables now, fill the rest later.
cheerful_support = support_prompt.partial(company="Northwind Outdoor Gear", tone="cheerful")
print("\nStill needed:", cheerful_support.input_variables)
