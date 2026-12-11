"""Churn prediction API.

Run locally:  uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from api.schemas import BatchRequest, BatchResponse, Customer, Health, Prediction
from churn.predict import ChurnModel

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
LOG_DIR = Path(os.getenv("PREDICTION_LOG_DIR", "logs"))
log = logging.getLogger("churn.api")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = ChurnModel(MODEL_DIR)
    _ = state["model"]._explainer  # warm up SHAP so the first request is fast
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    yield
    state.clear()


app = FastAPI(
    title="Telco Churn Prediction API",
    description="Scores customers' churn risk and explains the main reasons (SHAP).",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - start) * 1000:.1f}"
    return response


def _score(customers: list[Customer]) -> list[Prediction]:
    df = pd.DataFrame([c.model_dump() for c in customers])
    try:
        results = state["model"].predict(df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    _log_predictions(df, results)
    return [
        Prediction(customerID=c.customerID, **r) for c, r in zip(customers, results, strict=True)
    ]


def _log_predictions(df: pd.DataFrame, results: list[dict]) -> None:
    """Append inputs + outputs to a JSONL file: the raw material for drift monitoring."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with open(LOG_DIR / "predictions.jsonl", "a", encoding="utf-8") as f:
            for row, res in zip(df.to_dict(orient="records"), results, strict=True):
                record = {"ts": ts, **row, "churn_probability": res["churn_probability"]}
                f.write(json.dumps(record) + "\n")
    except OSError as e:  # logging must never break a prediction
        log.warning("Could not write prediction log: %s", e)


@app.get("/health", response_model=Health)
def health() -> Health:
    meta = state["model"].metadata
    return Health(
        status="ok",
        model=meta["model"],
        model_version=meta["version"],
        trained_at=meta["trained_at"],
        threshold=meta["threshold"],
    )


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> BatchResponse:
    preds = _score(req.customers)
    return BatchResponse(
        n_customers=len(preds), n_at_risk=sum(p.at_risk for p in preds), predictions=preds
    )
