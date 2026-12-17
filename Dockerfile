# syntax=docker/dockerfile:1

# Python 3.12 Linux runtime
FROM python:3.12-slim-trixie

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /uvx /bin/

# Runtime configuration
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/opt/huggingface \
    HF_HUB_CACHE=/opt/huggingface/hub \
    HF_HUB_OFFLINE=1

# Linux runtime dependencies for machine learning
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install locked Python dependencies
COPY pyproject.toml uv.lock .python-version README.md ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Use the isolated environment
ENV PATH="/app/.venv/bin:$PATH"

# Copy application source code
COPY . .

# Prepare Hugging Face cache directory
RUN mkdir -p /opt/huggingface/hub

# Backend and frontend ports
EXPOSE 8000 8501

# Default: start FastAPI
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
