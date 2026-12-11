# 📉 Churn Radar — Telecom customer churn prediction, from notebook to production

[![CI](https://github.com/JJaures10/telecom-customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/JJaures10/telecom-customer-churn-prediction/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://churn-radar-jj.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)
![MLflow](https://img.shields.io/badge/tracking-MLflow-0194E2)

**A telecom operator loses ~26% of its customers. This service tells the retention team _who_ is about to leave, _why_, and _what to offer_ — through an API and a web dashboard.**

🔗 **[Live demo → churn-radar-jj.streamlit.app](https://churn-radar-jj.streamlit.app/)** _(free hosting: the app may take ~30 s to wake up)_ · 📘 **API docs:** `http://localhost:8000/docs` once running

![Demo — customer list](docs/images/demo_batch.png)

---

## Why this project

The [first version](notebooks/01_exploration.ipynb) of this project was a Jupyter notebook: good analysis, but nothing a business could actually use.
Version 2 turns it into a **production ML service**: reproducible training, model selection driven by a business cost, an explainable API, tests, CI/CD, containers and drift monitoring.

## Results (test set, 1,409 customers never seen during training)

| | v1 — notebook (Random Forest, threshold 0.5) | **v2 — this pipeline** |
|---|---|---|
| ROC-AUC | 0.828 | **0.842** |
| Churners detected (recall) | 52% (193 / 374) | **78% (291 / 374)** |
| Precision | **64%** | 51% |
| Net value of a retention campaign* | $19,640 | **$23,930 (+22%)** |

\* Simulated with the assumptions in [`configs/train.yaml`](configs/train.yaml): offer cost $50, customer value $600, 30% of contacted churners retained. Contacting everyone would *lose* $3,130.

**What changed, and why it matters:**
- **The decision threshold is chosen for profit, not by default.** Missing a churner costs far more than an unnecessary offer, so the model accepts lower precision to find 98 more leaving customers.
- **The simplest model won.** Logistic regression, Random Forest and LightGBM are within 0.005 PR-AUC on 5-fold cross-validation. The pipeline keeps the simplest model within that margin: same performance, faster, more stable, easier to explain.
- **No data leakage.** All preprocessing lives in one `sklearn` Pipeline fitted on the training folds only; the threshold is chosen on cross-validation, never on the test set.
- **Targeting the 20% riskiest customers finds 50% of all churners** (2.5× better than random).

<p align="center">
<img src="reports/figures/cumulative_gains.png" width="45%"> <img src="reports/figures/confusion_matrix.png" width="38%">
</p>

## What the API returns

Each prediction comes with its **top 3 reasons (SHAP)** and a **suggested retention action**:

```json
{
  "churn_probability": 0.88,
  "at_risk": true,
  "risk_level": "high",
  "top_reasons": [
    {"feature": "tenure", "value": 2, "impact": 1.43},
    {"feature": "InternetService", "value": "Fiber optic", "impact": 0.63},
    {"feature": "Contract", "value": "Month-to-month", "impact": 0.48}
  ],
  "suggested_action": "New customer: strengthen onboarding (welcome call, first-month check-in)"
}
```

![Demo — one customer](docs/images/demo_one.png)

## Architecture

```mermaid
flowchart LR
    D[(Telco CSV)] --> T[churn.train<br/>clean · validate · CV<br/>model selection · threshold]
    T -->|params, metrics, figures| M[(MLflow)]
    T --> A[models/<br/>pipeline + metadata]
    A --> API[FastAPI<br/>/predict · /predict/batch<br/>SHAP reasons]
    API --> UI[Streamlit dashboard]
    API -->|predictions.jsonl| L[(Prediction logs)]
    L --> DR[Drift report<br/>PSI per feature]
    DR -.->|drift > 0.25| T
```

## Quick start

**With Docker (one command):**
```bash
git clone https://github.com/JJaures10/telecom-customer-churn-prediction.git
cd telecom-customer-churn-prediction
docker compose up --build
# API → http://localhost:8000/docs   ·   Dashboard → http://localhost:8501
```

**Locally:**
```bash
python -m venv .venv && source .venv/bin/activate
make install     # project + API, app, MLflow and dev tools
make train       # trains, compares 3 models, saves model + reports
make test        # 27 tests
make serve       # API on :8000
make app         # dashboard on :8501
make mlflow      # experiment tracking UI on :5000
```

**Call the API:**
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d @tests/sample_customer.json
```

## Monitoring

Every prediction is logged. `make drift` compares recent traffic with the training data using the **Population Stability Index** (PSI < 0.1 stable, 0.1–0.25 watch, > 0.25 retrain) and writes an HTML report.
`python -m monitoring.drift_report --simulate` shows it on a simulated scenario (a promotion bringing many new fiber customers): `tenure` is flagged as drifting, monthly charges and internet service as "watch".

## Quality

- **27 tests** (`pytest`): data cleaning and schema, preprocessing, business metrics, API contract and error cases, drift detection, plus **behavioural tests** (a month-to-month customer must be riskier than a two-year one) and a **quality floor** (ROC-AUC > 0.80) so a refactor can't silently degrade the model.
- **Input validation**: invalid categories or negative values are rejected with a clear `422` error.
- **CI (GitHub Actions)**: lint (ruff) → tests → Docker build → smoke test of the running container.
- **Docker**: multi-stage image, non-root user, health check; the model is trained at build time from versioned data, so the image is fully reproducible.

## Project structure

```
├── api/                 FastAPI app (schemas, endpoints, prediction logging)
├── app/                 Streamlit dashboard (+ its Dockerfile)
├── configs/train.yaml   all training & business parameters
├── data/                raw Kaggle dataset + 200-customer sample
├── monitoring/          PSI drift report
├── notebooks/           original exploratory analysis (v1)
├── reports/             metrics.json + figures (generated by training)
├── src/churn/           data · features · train · evaluate · predict
├── tests/               pytest suite
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml
```

## Key insights from the data

- **New customers are the most fragile**: churn is concentrated in the first months → onboarding matters.
- **Month-to-month contracts** and **fiber optic** customers churn the most → contract-upgrade offers, service quality checks.
- **Electronic check** payers churn more than automatic payers → incentivise autopay.

## Limitations & next steps

- Public, static dataset (IBM Telco sample): there is no time dimension, so drift is demonstrated on simulated traffic.
- Business assumptions (offer cost, retention rate) are placeholders to be replaced with real campaign data; the threshold updates automatically.
- Next: uplift modelling (who will *respond* to an offer, not only who will leave), scheduled retraining triggered by the drift report, model registry promotion in MLflow.

## Data

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 19 features.

---
**Author:** Jean-Jaurès Kedji — MSc Big Data, Tomsk Polytechnic University · [GitHub](https://github.com/JJaures10)
