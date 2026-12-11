"""Session 4 - Deployment option B (LEGACY): LangServe.

LangServe has been deprecated since November 2024 and gets no new features.
You will still meet it in existing projects, so we show how it works - but
choose option A (FastAPI) or option C (LangGraph Agent Server) for new work.

Install extras first:   pip install -e ".[serve]"
Run:                    uvicorn deploy.langserve_server:app --port 8001
Try:                    http://localhost:8001/rag/playground/
"""
from fastapi import FastAPI
from langserve import add_routes

from course.core.rag import build_rag_chain

app = FastAPI(title="Northwind RAG (LangServe)")

# add_routes creates /rag/invoke, /rag/batch, /rag/stream, /rag/input_schema ... and a playground.
rag_answer_only = build_rag_chain() | (lambda result: result["answer"])
add_routes(app, rag_answer_only.with_types(input_type=str, output_type=str), path="/rag")
