"""Model factory functions.

Introduced in Session 1 (refactoring ex01/ex02) so that no other file has to
know which provider we use. Swap providers by editing .env only.
"""
from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from course.core.config import settings


def get_chat_model(temperature: float = 0.0, **kwargs) -> BaseChatModel:
    """The main (smart) chat model, e.g. Claude Sonnet."""
    return init_chat_model(settings.chat_model, temperature=temperature, **kwargs)


def get_fast_model(temperature: float = 0.0, **kwargs) -> BaseChatModel:
    """A small, cheap model for simple jobs: routing, grading, summarising."""
    return init_chat_model(settings.fast_model, temperature=temperature, **kwargs)


def get_embeddings() -> Embeddings:
    """The embedding model that turns text into vectors (Session 2)."""
    return init_embeddings(settings.embedding_model)
