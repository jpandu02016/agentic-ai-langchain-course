"""Session 2 - Chain pattern 5: MAP-REDUCE (summarise many texts, then combine).

Run:  python -m course.s2.ex12_pattern_map_reduce
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from course.core.config import DATA_DIR
from course.core.llm import get_chat_model, get_fast_model

policy_files = sorted((DATA_DIR / "northwind" / "policies").glob("*.md"))
texts = [p.read_text(encoding="utf-8") for p in policy_files]

# MAP: the same small chain applied to every document, in parallel via .batch
map_chain = (
    ChatPromptTemplate.from_template("Summarise this policy in 2 bullet points with the key numbers:\n\n{text}")
    | get_fast_model()
    | StrOutputParser()
)
summaries = map_chain.batch([{"text": t} for t in texts], config={"max_concurrency": 4})

for path, summary in zip(policy_files, summaries):
    print(f"## {path.name}\n{summary}\n")

# REDUCE: one call that combines all the partial results
reduce_chain = (
    ChatPromptTemplate.from_template(
        "Here are summaries of all our customer policies:\n\n{summaries}\n\n"
        "Write a 'Top 5 things every support agent must know' list."
    )
    | get_chat_model()
    | StrOutputParser()
)
print("=== REDUCED ===")
print(reduce_chain.invoke({"summaries": "\n\n".join(summaries)}))
