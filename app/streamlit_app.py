"""Retention dashboard — who is about to leave, why, and what to do.

Two modes:
- API_URL set  -> calls the FastAPI service (docker compose)
- API_URL unset -> loads the model directly (Streamlit Community Cloud, local demo).
  If no trained model exists yet (fresh clone, cloud deploy), it is trained on first start.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.getenv("API_URL", "").rstrip("/")
MODEL_DIR = Path(os.getenv("MODEL_DIR", ROOT / "models"))
SAMPLE = ROOT / "data" / "sample_customers.csv"

# Make `churn` importable without `pip install -e .` (Streamlit Community Cloud)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Churn Radar", page_icon="📉", layout="wide")


# ---------- scoring backend ----------
@st.cache_resource
def _local_model():
    from churn.predict import ChurnModel

    if not (MODEL_DIR / "model.joblib").exists():
        from churn.train import load_config, train

        with st.spinner("First start: training the model (≈30 s)…"):
            cfg = load_config(ROOT / "configs" / "train.yaml")
            cfg["data"]["raw_path"] = str(ROOT / cfg["data"]["raw_path"])
            cfg["mlflow"]["enabled"] = False
            cfg["output"] = {"model_dir": str(MODEL_DIR), "reports_dir": str(ROOT / "reports")}
            train(cfg)
    return ChurnModel(MODEL_DIR)


def score(df: pd.DataFrame) -> list[dict]:
    if API_URL:
        import requests

        df = df.drop(columns=["Churn"], errors="ignore").copy()
        # raw Telco files store TotalCharges as text with blanks (new customers)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
        payload = {"customers": json.loads(df.to_json(orient="records"))}
        r = requests.post(f"{API_URL}/predict/batch", json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["predictions"]
    return _local_model().predict(df)


def metadata() -> dict:
    if API_URL:
        import requests

        return requests.get(f"{API_URL}/health", timeout=10).json()
    m = _local_model().metadata
    return {"model": m["model"], "threshold": m["threshold"], "trained_at": m["trained_at"]}


def fmt_reasons(reasons: list[dict]) -> str:
    return " · ".join(f"{r['feature']}={r['value']}" for r in reasons)


# ---------- UI ----------
st.title("📉 Churn Radar")
st.caption(
    "Scores telecom customers' risk of leaving, explains the main reasons (SHAP) "
    "and suggests a retention action."
)

try:
    meta = metadata()
except Exception as e:  # noqa: BLE001
    st.error(f"Model unavailable: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Model")
    st.write(f"**{meta['model']}** — decision threshold **{meta['threshold']:.2f}**")
    st.caption(f"Trained {meta['trained_at']} · backend: {'API' if API_URL else 'local'}")
    metrics_path = ROOT / "reports" / "metrics.json"
    if metrics_path.exists():
        t = json.loads(metrics_path.read_text())["test"]
        st.metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}")
        st.metric("Churners found in top 20% riskiest", f"{t['capture_top20']:.0%}")

tab_batch, tab_one = st.tabs(["📋 Customer list", "👤 One customer"])

with tab_batch:
    up = st.file_uploader("Upload a CSV with the Telco columns", type="csv")
    use_sample = st.button("Or try with 200 sample customers")
    if up is not None or use_sample or "batch_df" in st.session_state:
        if up is not None:
            st.session_state["batch_df"] = pd.read_csv(up)
        elif use_sample:
            st.session_state["batch_df"] = pd.read_csv(SAMPLE)
        df = st.session_state["batch_df"]
        with st.spinner("Scoring customers…"):
            try:
                preds = score(df)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not score this file: {e}")
                st.stop()
        res = pd.DataFrame(
            {
                "customerID": df.get("customerID", pd.Series(range(len(df)))).values,
                "churn_probability": [p["churn_probability"] for p in preds],
                "risk": [p["risk_level"] for p in preds],
                "main_reasons": [fmt_reasons(p["top_reasons"]) for p in preds],
                "suggested_action": [p["suggested_action"] or "—" for p in preds],
                "MonthlyCharges": df["MonthlyCharges"].values,
            }
        ).sort_values("churn_probability", ascending=False)

        at_risk = res[res["risk"] != "low"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Customers scored", len(res))
        c2.metric("At risk", f"{len(at_risk)} ({len(at_risk) / len(res):.0%})")
        c3.metric("Monthly revenue at risk", f"${at_risk['MonthlyCharges'].sum():,.0f}")

        only_risk = st.toggle("Show only at-risk customers", value=True)
        view = at_risk if only_risk else res
        st.dataframe(
            view,
            use_container_width=True,
            hide_index=True,
            column_config={
                "churn_probability": st.column_config.ProgressColumn(
                    "Churn risk", format="percent", min_value=0, max_value=1
                ),
                "MonthlyCharges": st.column_config.NumberColumn("Monthly $", format="$%.0f"),
            },
        )
        st.download_button(
            "⬇️ Download the call list (CSV)",
            at_risk.to_csv(index=False).encode(),
            "retention_call_list.csv",
            "text/csv",
        )

with tab_one:
    with st.form("one"):
        a, b, c = st.columns(3)
        tenure = a.slider("Tenure (months)", 0, 72, 3)
        monthly = b.number_input("Monthly charges ($)", 0.0, 200.0, 85.0)
        contract = c.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = a.selectbox("Internet", ["Fiber optic", "DSL", "No"])
        payment = b.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        tech = c.selectbox("Tech support", ["No", "Yes"])
        security = a.selectbox("Online security", ["No", "Yes"])
        paperless = b.selectbox("Paperless billing", ["Yes", "No"])
        senior = c.selectbox("Senior citizen", ["No", "Yes"])
        submitted = st.form_submit_button("Predict")
    if submitted:
        no_net = internet == "No"
        svc = "No internet service" if no_net else None
        customer = {
            "gender": "Female", "SeniorCitizen": int(senior == "Yes"), "Partner": "No",
            "Dependents": "No", "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": internet, "OnlineSecurity": svc or security,
            "OnlineBackup": svc or "No", "DeviceProtection": svc or "No",
            "TechSupport": svc or tech, "StreamingTV": svc or "No",
            "StreamingMovies": svc or "No", "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": round(monthly * tenure, 2),
        }  # fmt: skip
        p = score(pd.DataFrame([customer]))[0]
        color = {"high": "🔴", "medium": "🟠", "low": "🟢"}[p["risk_level"]]
        st.subheader(f"{color} Churn risk: {p['churn_probability']:.0%} ({p['risk_level']})")
        if p["top_reasons"]:
            st.write("**What pushes the risk up:**")
            st.bar_chart(
                pd.DataFrame(p["top_reasons"]).set_index("feature")["impact"],
                horizontal=True,
            )
        if p["suggested_action"]:
            st.success(f"Suggested action: {p['suggested_action']}")
