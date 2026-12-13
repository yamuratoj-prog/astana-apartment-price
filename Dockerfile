# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1: build a virtualenv and TRAIN the model on the bundled sample data.
# Design choice: model artifacts are BAKED INTO the image, so the container is
# self-contained and starts instantly. For real data, either rebuild the image
# with your CSV, or mount trained artifacts instead:
#   docker run -v $(pwd)/models:/app/models:ro -p 8000:8000 astana-price-estimator
# (the mounted directory replaces the baked-in one).
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY data/sample ./data/sample
ENV PYTHONPATH=/app/src
RUN python -m astana_price.train \
        --data data/sample/apartments_synthetic.csv \
        --models-dir /app/models \
        --reports-dir /tmp/reports \
        --no-plots

# ---------------------------------------------------------------------------
# Stage 2: slim runtime image, non-root user, no build tooling.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PATH="/opt/venv/bin:$PATH" \
    APS_MODELS_DIR=/app/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/models ./models
COPY src ./src
RUN chown -R app:app /app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "astana_price.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
