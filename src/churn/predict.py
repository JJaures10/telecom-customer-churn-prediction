"""Inference: load the trained pipeline, score customers and explain each score."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.data import FEATURES, clean, validate
from churn.features import original_feature

DEFAULT_MODEL_DIR = Path("models")

# Plain-language retention action for the main churn driver
ACTIONS = {
    "Contract": "Offer a discount to switch to a 1- or 2-year contract",
    "tenure": "New customer: strengthen onboarding (welcome call, first-month check-in)",
    "PaymentMethod": "Encourage automatic payment (card / bank transfer) with a small bonus",
    "InternetService": "Check fiber service quality; offer a technical check-up",
    "MonthlyCharges": "Review the plan: propose a cheaper or better-fitting bundle",
    "TotalCharges": "Review the plan: propose a cheaper or better-fitting bundle",
    "TechSupport": "Offer free tech support for 3 months",
    "OnlineSecurity": "Offer the online security option for free for 3 months",
    "PaperlessBilling": "Check billing clarity; send a clear monthly summary",
}
DEFAULT_ACTION = "Personal call from the retention team"


class ChurnModel:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR):
        self.model_dir = model_dir = Path(model_dir)
        model_path = model_dir / "model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"{model_path} not found. Train first: `make train`.")
        self.pipeline = joblib.load(model_path)
        self.metadata = json.loads((model_dir / "metadata.json").read_text())
        self.threshold = float(self.metadata["threshold"])

    @property
    def _prep(self):
        return self.pipeline.named_steps["prep"]

    @property
    def _clf(self):
        return self.pipeline.named_steps["model"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = clean(df)
        validate(df)
        return df[FEATURES]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(self.prepare(df))[:, 1]

    @cached_property
    def _explainer(self):
        import shap

        background = self._prep.transform(
            self.prepare(pd.read_csv(self._reference_path()).sample(100, random_state=0))
        )
        if hasattr(self._clf, "coef_"):
            return shap.LinearExplainer(self._clf, background)
        return shap.TreeExplainer(self._clf, background, model_output="probability")

    def _reference_path(self) -> Path:
        return self.model_dir / "reference.csv"

    def explain(self, df: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        """Top-k reasons per customer: features that push the churn risk UP the most."""
        X = self._prep.transform(self.prepare(df))
        sv = self._explainer.shap_values(X)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        if sv.ndim == 3:  # (n, features, classes)
            sv = sv[..., 1]
        names = [original_feature(n) for n in self._prep.get_feature_names_out()]
        contrib = pd.DataFrame(sv, columns=names).T.groupby(level=0).sum().T  # per source feature
        raw = clean(df).reset_index(drop=True)
        out = []
        for i, row in contrib.iterrows():
            top = row[row > 0].sort_values(ascending=False).head(top_k)
            out.append(
                [
                    {"feature": f, "value": _py(raw.loc[i, f]), "impact": round(float(v), 4)}
                    for f, v in top.items()
                ]
            )
        return out

    def predict(self, df: pd.DataFrame, explain: bool = True) -> list[dict]:
        proba = self.predict_proba(df)
        reasons = self.explain(df) if explain else [[] for _ in proba]
        results = []
        for p, r in zip(proba, reasons, strict=True):
            at_risk = bool(p >= self.threshold)
            results.append(
                {
                    "churn_probability": round(float(p), 4),
                    "at_risk": at_risk,
                    "risk_level": "high"
                    if p >= 0.7
                    else "medium"
                    if p >= self.threshold
                    else "low",
                    "top_reasons": r,
                    "suggested_action": (
                        ACTIONS.get(r[0]["feature"], DEFAULT_ACTION) if at_risk and r else None
                    ),
                }
            )
        return results


def _py(v):
    return v.item() if hasattr(v, "item") else v
