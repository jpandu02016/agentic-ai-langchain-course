"""Session 2 - Example 2: LCEL - prompt | model | parser.

Run:  python -m course.s2.ex02_lcel_chain
"""
from operator import itemgetter

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from course.core.llm import get_chat_model

model = get_chat_model()

# --- 1. The classic three-step chain ----------------------------------------
prompt = ChatPromptTemplate.from_template("Write a one-sentence product tagline for: {product}")
tagline_chain = prompt | model | StrOutputParser()   # StrOutputParser: AIMessage -> plain str

print(tagline_chain.invoke({"product": "an ultralight 1-person tent"}))

# --- 2. Feeding one chain's output into another -----------------------------
translate_prompt = ChatPromptTemplate.from_template("Translate into {language}. Return only the translation:\n{text}")
translate_chain = translate_prompt | model | StrOutputParser()

# Build the dict the second prompt needs: 'text' comes from the first chain,
# 'language' is picked from the original input with itemgetter.
full_chain = {
    "text": tagline_chain,
    "language": itemgetter("language"),
} | translate_chain

print(full_chain.invoke({"product": "a waterproof hiking boot", "language": "German"}))

# --- 3. Keep intermediate results with RunnablePassthrough.assign -----------
keep_both = RunnablePassthrough.assign(tagline=tagline_chain).assign(
    translation=lambda d: translate_chain.invoke({"text": d["tagline"], "language": d["language"]})
)
result = keep_both.invoke({"product": "a 400-lumen headlamp", "language": "Spanish"})
for key, value in result.items():
    print(f"{key:>12}: {value}")

# --- 4. Config: name your runs, add tags (shows up in LangSmith later) -----
print(tagline_chain.invoke({"product": "a trail runner"}, config={"run_name": "tagline", "tags": ["demo"]}))
