FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    GRADIO_ANALYTICS_ENABLED=False \
    LANGSMITH_TRACING=false \
    LANGCHAIN_TRACING_V2=false \
    MPLBACKEND=Agg \
    HOME=/home/appuser \
    TAU2_DATA_DIR=/opt/tau2-bench/data \
    DEMO_HOST=0.0.0.0 \
    DEMO_PORT=7860 \
    DEMO_LIVE_ENABLED=0 \
    DEMO_MAX_REQUESTS=12 \
    QUBRID_MODEL=openai/gpt-oss-120b \
    QUBRID_BASE_URL=https://api.qubrid.com/api/v1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.3

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

RUN git init /opt/tau2-bench \
    && git -C /opt/tau2-bench remote add origin https://github.com/amazon-agi/tau2-bench-verified.git \
    && git -C /opt/tau2-bench fetch --depth=1 origin 864350a8971a8f8ee9e7b8472e2edc380a806b0c \
    && git -C /opt/tau2-bench checkout --detach FETCH_HEAD

COPY agents/ ./agents/
COPY demo/ ./demo/
COPY app.py ./
COPY results/heldout/summary.json ./results/heldout/summary.json

RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/runtime \
    && chown appuser:appuser /app/runtime

USER appuser

EXPOSE 7860

CMD ["/app/.venv/bin/python", "app.py"]
