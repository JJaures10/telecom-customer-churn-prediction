.PHONY: install train test lint format serve app drift mlflow docker-build docker-up clean

install:  ## Install the project with all extras (dev, api, app, tracking)
	pip install -e ".[api,app,tracking,dev]"
	pre-commit install || true

train:  ## Train, compare models, save artefacts + reports
	python -m churn.train --config configs/train.yaml

test:  ## Run the test suite
	pytest -q

lint:  ## Lint and check formatting
	ruff check . && ruff format --check .

format:
	ruff check . --fix && ruff format .

serve:  ## Run the API locally (http://localhost:8000/docs)
	uvicorn api.main:app --reload

app:  ## Run the Streamlit demo (uses the API if API_URL is set)
	streamlit run app/streamlit_app.py

drift:  ## Build the drift report from logged predictions
	python -m monitoring.drift_report

mlflow:  ## Open the MLflow UI (http://localhost:5000)
	mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-build:
	docker build -t churn-api .

docker-up:  ## API + demo with docker compose
	docker compose up --build

clean:
	rm -rf models logs mlruns mlflow.db .pytest_cache .ruff_cache
