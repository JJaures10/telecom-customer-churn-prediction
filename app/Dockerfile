# Streamlit demo. Works standalone (Hugging Face Spaces) or with the API (docker compose).
FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*  # OpenMP runtime required by LightGBM
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PORT=8501
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[app]"
COPY configs ./configs
COPY data ./data
# Train inside the image so the standalone demo has a model (and its reports)
RUN python -m churn.train --no-mlflow
COPY app ./app
COPY .streamlit ./.streamlit
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
EXPOSE 8501
CMD ["sh", "-c", "streamlit run app/streamlit_app.py --server.port ${PORT} --server.address 0.0.0.0 --server.headless true"]
