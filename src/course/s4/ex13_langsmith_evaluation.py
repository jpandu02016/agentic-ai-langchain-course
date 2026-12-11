"""Session 4 - Example 13: offline evaluation with a LangSmith dataset.

Needs LANGSMITH_API_KEY in .env.
Run:  python -m course.s4.ex13_langsmith_evaluation
"""
from langsmith import Client
from pydantic import BaseModel, Field

from course.core.llm import get_fast_model
from course.core.rag import build_rag_chain

client = Client()
DATASET = "northwind-policy-qa"

# 1) A small "golden" dataset: questions with the answers we expect.
EXAMPLES = [
    ("How many days do normal customers have to return an item?", "30 days from delivery."),
    ("How many days do Trail Club members have to return an item?", "60 days."),
    ("Above what order value is standard shipping free?", "Orders over $75."),
    ("How long is the warranty on tents?", "2 years, covering poles, zips and seams."),
    ("How much does Trail Club membership cost?", "$49 per year."),
    ("Can I return a gift card?", "No, gift cards cannot be returned."),
]
if not client.has_dataset(dataset_name=DATASET):
    dataset = client.create_dataset(DATASET, description="Policy questions for the Northwind assistant")
    client.create_examples(
        dataset_id=dataset.id,
        examples=[{"inputs": {"question": q}, "outputs": {"answer": a}} for q, a in EXAMPLES],
    )
    print(f"Created dataset '{DATASET}' with {len(EXAMPLES)} examples.")

# 2) The TARGET: the thing we are testing. inputs dict -> outputs dict.
rag = build_rag_chain()


def target(inputs: dict) -> dict:
    return {"answer": rag.invoke(inputs["question"])["answer"]}


# 3) EVALUATORS: functions that score one result. Here an "LLM as judge".
class Verdict(BaseModel):
    correct: bool = Field(description="True if the answer contains the same facts as the reference")
    reason: str


judge = get_fast_model().with_structured_output(Verdict)


def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    verdict = judge.invoke(
        f"Question: {inputs['question']}\nReference answer: {reference_outputs['answer']}\n"
        f"Answer to grade: {outputs['answer']}\nIs the answer factually consistent with the reference?"
    )
    return {"key": "correctness", "score": int(verdict.correct), "comment": verdict.reason}


def cites_a_source(outputs: dict) -> bool:
    """A plain code check - no LLM needed."""
    return "[" in outputs["answer"] and "]" in outputs["answer"]


# 4) Run the experiment. Results appear in LangSmith under Datasets & Experiments.
results = client.evaluate(
    target,
    data=DATASET,
    evaluators=[correctness, cites_a_source],
    experiment_prefix="rag-k4",
    max_concurrency=4,
)
for row in results:
    scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
    print(f"{scores}  {row['example'].inputs['question']}")
