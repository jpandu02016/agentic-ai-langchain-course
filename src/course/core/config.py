"""Central configuration for the course project.

Every script imports its settings from here, so there is exactly ONE place
that reads the .env file and ONE place to change a model name.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# PROJECT_ROOT is the folder that holds pyproject.toml.
# This file lives in <root>/src/course/core/config.py, so we go up 3 levels.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / ".index"

# Load variables from <root>/.env into os.environ.
# override=False means real environment variables win over the file.
load_dotenv(PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    chat_model: str = os.getenv("CHAT_MODEL", "anthropic:claude-sonnet-4-6")
    fast_model: str = os.getenv("FAST_MODEL", "anthropic:claude-haiku-4-5")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "openai:text-embedding-3-small")


settings = Settings()
