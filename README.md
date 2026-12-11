# Agentic AI with the LangChain Ecosystem — course project

The running project for the 4-session course: **the Northwind Outdoor Gear support assistant**.
It grows from a single model call (Session 1) into a deployed multi-agent system (Session 4).

## Setup (IntelliJ IDEA + Python plugin, or PyCharm)

1. Install Python 3.11 or newer.
2. Open this folder in IntelliJ: **File → Open…** → select the folder.
3. Create the interpreter: **File → Project Structure → SDKs → + → Add Python SDK → Virtualenv Environment → New**,
   location `<project>/.venv`. Then **Project → SDK** = that interpreter.
4. Mark `src` as **Sources Root** (right-click `src` → *Mark Directory as* → *Sources Root*).
5. In IntelliJ's terminal (the venv is active):
   ```bash
   pip install -e ".[serve,dev]"
   ```
6. Copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`.

## Running the examples

Right-click any file under `src/course/sN/` → **Run**, or from the terminal:

```bash
python -m course.s1.ex01_hello_model
python -m course.s2.ex18_ingest_pipeline     # builds the vector index used from Session 3 on
python -m pytest                             # tests use fake models: no API keys, no cost
uvicorn deploy.fastapi_server:app --reload   # Session 4, deployment option A
langgraph dev                                # Session 4, deployment option B (Agent Server)
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/course/core/` | Reusable building blocks, refactored as the course grows (config, models, prompts, tools, loaders, ingestion, RAG, memory, specialist agents) |
| `src/course/s1` … `s4` | One runnable example per lecture topic |
| `src/course/app/graph.py` | The final multi-agent graph that gets deployed |
| `deploy/` | FastAPI server, legacy LangServe server, LangGraph SDK client |
| `tests/` | Pytest tests with a scripted fake model |
| `data/northwind/` | The knowledge base: policies (Markdown), FAQ (text), products (CSV), hiking guide (PDF) |

If you change `EMBEDDING_MODEL`, delete `data/.index/` so the index is rebuilt with the new model.

## Video course

Watch the full course on YouTube: [Agentic AI with LangChain & LangGraph – Full Course in Python](https://www.youtube.com/playlist?list=PLIGbRACoW5U4)
