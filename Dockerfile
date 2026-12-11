# ---- Build stage: install deps and train the model from the versioned data ----
FROM python:3.12-slim AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*  # OpenMP runtime required by LightGBM
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install ".[api]"
RUN pip install ".[api]"
COPY configs ./configs
COPY data ./data
RUN python -m churn.train --no-mlflow

# ---- Runtime stage: small image, non-root user ----
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*  # OpenMP runtime required by LightGBM
ENV PYTHONUNBUFFERED=1 MODEL_DIR=/app/models PREDICTION_LOG_DIR=/app/logs
COPY --from=builder /install /usr/local
COPY --from=builder /app/models ./models
COPY api ./api
RUN useradd --create-home appuser && mkdir -p logs && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
