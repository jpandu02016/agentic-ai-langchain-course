"""Session 1 - Example 6: few-shot prompting (teaching by example).

Run:  python -m course.s1.ex06_few_shot
"""
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate

from course.core.llm import get_chat_model

examples = [
    {"review": "The tent kept me dry in a storm. Love it!", "label": "POSITIVE"},
    {"review": "Zip broke on day two. Not happy.", "label": "NEGATIVE"},
    {"review": "It is a backpack. It holds things.", "label": "NEUTRAL"},
]

# How ONE example is turned into messages.
example_prompt = ChatPromptTemplate.from_messages([("human", "{review}"), ("ai", "{label}")])

few_shot = FewShotChatMessagePromptTemplate(examples=examples, example_prompt=example_prompt)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the sentiment of product reviews. Reply with one word only."),
        few_shot,  # the examples are inserted here as fake conversation turns
        ("human", "{review}"),
    ]
)

model = get_chat_model()
for review in ["Best boots I have ever owned.", "Arrived late and the box was crushed.", "Blue colour."]:
    answer = model.invoke(prompt.invoke({"review": review}))
    print(f"{answer.text:>9}  <-  {review}")
