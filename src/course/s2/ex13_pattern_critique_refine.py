"""Session 2 - Chain pattern 6: GENERATE -> CRITIQUE -> REFINE (a fixed loop).

Run:  python -m course.s2.ex13_pattern_critique_refine
"""
from pydantic import BaseModel, Field
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from course.core.llm import get_chat_model


class Critique(BaseModel):
    score: int = Field(ge=1, le=10, description="Quality score from 1 (bad) to 10 (perfect)")
    problems: list[str] = Field(description="Concrete problems to fix")


model = get_chat_model()
draft_chain = ChatPromptTemplate.from_template(
    "Write a reply to this customer email. Be polite and accurate.\nEmail: {email}\nFacts you may use: {facts}"
) | model | StrOutputParser()

critique_chain = ChatPromptTemplate.from_template(
    "You are a strict support team lead. Critique the reply.\n"
    "Check: accuracy against the facts, tone, length (max 120 words), clear next step.\n"
    "Email: {email}\nFacts: {facts}\nReply: {draft}"
) | model.with_structured_output(Critique)

refine_chain = ChatPromptTemplate.from_template(
    "Improve the reply by fixing these problems: {problems}\nEmail: {email}\nFacts: {facts}\nReply: {draft}\n"
    "Return only the improved reply."
) | model | StrOutputParser()

email = "My tent pole snapped on the first night!!! I bought it 14 months ago. I want my money back NOW."
facts = "Tents have a 2-year warranty covering poles. Claims: email warranty@northwind.example with order number and photos. Approved claims are repaired first, else replaced. Returns window is 30 days."

inputs = {"email": email, "facts": facts}
draft = draft_chain.invoke(inputs)
for round_no in range(1, 4):  # at most 3 rounds - a loop in plain Python
    critique = critique_chain.invoke({**inputs, "draft": draft})
    print(f"Round {round_no}: score {critique.score}/10, problems: {critique.problems}")
    if critique.score >= 8:
        break
    draft = refine_chain.invoke({**inputs, "draft": draft, "problems": "; ".join(critique.problems)})

print("\nFINAL REPLY:\n", draft)
