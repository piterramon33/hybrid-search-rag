# syntax=docker/dockerfile:1

# ---- Build stage: install locked dependencies and the project into /app/.venv ----
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dependencies first, in their own layer, so code changes don't reinstall them.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable


# ---- Runtime stage: slim image, no uv, no build tools, non-root user ----
FROM python:3.12-slim

RUN groupadd --system app && useradd --system --gid app --home-dir /app --no-create-home app

WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
# Sample corpus; mount your own docs over /app/data/docs.
COPY --chown=app:app data/docs ./data/docs
RUN mkdir -p /data && chown app:app /data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DOCS_DIR=/app/data/docs \
    CHUNK_STORE_PATH=/data/chunks.jsonl

# The chunk store (BM25's source of truth) lives here; mount a volume to keep it.
VOLUME ["/data"]

USER app
EXPOSE 8000

# The app refuses to start without RAG_API_KEY (clients send it as X-API-Key), because this
# image listens on every interface. With it set, /health returns 503 until the Cohere,
# Pinecone and Anthropic keys are set, so the container reports unhealthy without them.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "hybrid_search_rag.api:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
