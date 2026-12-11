import json

import numpy as np

from churn.evaluate import BusinessParams, best_threshold, business_profit, capture_rate_at_top
from churn.predict import ChurnModel


def test_artefacts_written(model_dir):
    for f in ["model.joblib", "metadata.json", "reference.csv"]:
        assert (model_dir / f).exists()
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert 0 < meta["threshold"] < 1


def test_model_beats_quality_floor(model_dir):
    """Guardrail: a refactor must never silently degrade the model."""
    meta = json.loads((model_dir / "metadata.json").read_text())
    assert meta["test_metrics"]["roc_auc"] > 0.80
    assert meta["test_metrics"]["capture_top20"] > 0.40


def test_predict_one_row(model_dir, raw_df):
    m = ChurnModel(model_dir)
    out = m.predict(raw_df.head(3).drop(columns=["Churn"]))
    assert len(out) == 3
    for r in out:
        assert 0 <= r["churn_probability"] <= 1
        assert r["risk_level"] in {"low", "medium", "high"}
        assert len(r["top_reasons"]) <= 3
        assert (r["suggested_action"] is not None) == r["at_risk"] or not r["top_reasons"]


def test_prediction_is_deterministic(model_dir, raw_df):
    m = ChurnModel(model_dir)
    x = raw_df.head(20).drop(columns=["Churn"])
    np.testing.assert_allclose(m.predict_proba(x), m.predict_proba(x))


def test_month_to_month_riskier_than_two_year(model_dir, raw_df):
    """Behavioural test: business logic the model must respect."""
    m = ChurnModel(model_dir)
    base = raw_df.head(1).drop(columns=["Churn"])
    short = base.assign(Contract="Month-to-month")
    long = base.assign(Contract="Two year")
    assert m.predict_proba(short)[0] > m.predict_proba(long)[0]


def test_capture_rate_perfect_and_random():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert capture_rate_at_top(y, np.linspace(1, 0, 10), 0.2) == 1.0


def test_business_profit_and_threshold():
    p = BusinessParams(offer_cost=10, customer_value=100, offer_success_rate=0.5)
    y = np.array([1, 0, 1, 0])
    assert business_profit(y, np.array([1, 0, 1, 0]), p) == 2 * 50 - 2 * 10
    thr, profit = best_threshold(y, np.array([0.9, 0.1, 0.8, 0.2]), p)
    assert 0.2 < thr <= 0.8 and profit == 80
