# Container for deployment option A (the FastAPI server).
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Install dependencies first so Docker can cache this layer.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[serve]"

COPY data ./data
COPY deploy ./deploy

# Build the vector index at image build time? No - it needs an API key.
# It is built on the first request instead (see course.core.ingest.get_vector_store).

EXPOSE 8000
CMD ["uvicorn", "deploy.fastapi_server:app", "--host", "0.0.0.0", "--port", "8000"]
