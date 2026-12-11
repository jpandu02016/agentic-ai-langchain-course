"""Session 2 - Chain pattern 1: SEQUENTIAL (a pipeline of steps).

product facts -> marketing copy -> shortened social post -> quality check
Run:  python -m course.s2.ex08_pattern_sequential
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from course.core.llm import get_chat_model

model = get_chat_model(temperature=0.7)
to_text = StrOutputParser()

write_copy = ChatPromptTemplate.from_template(
    "Write a 3-sentence marketing description for this product:\n{facts}"
) | model | to_text

shorten = ChatPromptTemplate.from_template(
    "Turn this into a social media post under 200 characters, with one hashtag:\n{copy}"
) | model | to_text

check = ChatPromptTemplate.from_template(
    "Does this post make any claim that is NOT supported by the facts? Answer YES or NO, then one sentence why.\n"
    "Facts: {facts}\nPost: {post}"
) | get_chat_model() | to_text

# Each .assign adds one new key, so every later step can see every earlier result.
pipeline = (
    RunnablePassthrough.assign(copy=write_copy)
    .assign(post=shorten)
    .assign(check=check)
)

facts = "Beacon 400 Headlamp: 400 lumens, rechargeable, red night mode, 40 hours on low, weighs 90 g, $49."
result = pipeline.invoke({"facts": facts})
for step in ("copy", "post", "check"):
    print(f"--- {step.upper()} ---\n{result[step]}\n")
