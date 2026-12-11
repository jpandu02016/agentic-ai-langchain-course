import os

# Model classes check that a key exists when they are created. Tests never call the
# real APIs, so dummy values are enough.
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ["LANGSMITH_TRACING"] = "false"
