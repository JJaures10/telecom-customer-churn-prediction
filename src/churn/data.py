"""Loading, cleaning and validating the Telco churn data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns where "No internet service" / "No phone service" simply means "No"
_NO_SERVICE_COLS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


class DataValidationError(ValueError):
    """Raised when input data does not match the expected schema."""


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}. Run `make data` first.")
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning as the original notebook, made reusable for training AND inference.

    - TotalCharges is stored as text with blank values -> numeric.
      Blank values are new customers (tenure = 0), so 0 is the correct fill
      (no need for a median, which would leak information from the data).
    - "No internet service" / "No phone service" -> "No".
    - SeniorCitizen 0/1 -> "No"/"Yes" so it is treated as a category.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    for col in _NO_SERVICE_COLS:
        if col in df:
            df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    if "SeniorCitizen" in df:
        df["SeniorCitizen"] = df["SeniorCitizen"].map(
            {0: "No", 1: "Yes", "0": "No", "1": "Yes", "No": "No", "Yes": "Yes"}
        )
    return df


def validate(df: pd.DataFrame, require_target: bool = False) -> None:
    """Light schema check: required columns present, numeric columns numeric, no negatives."""
    required = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    for col in NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column {col} must be numeric")
        if (df[col] < 0).any():
            raise DataValidationError(f"Column {col} contains negative values")
    if df[CATEGORICAL_FEATURES].isna().any().any():
        bad = df[CATEGORICAL_FEATURES].columns[df[CATEGORICAL_FEATURES].isna().any()].tolist()
        raise DataValidationError(f"Missing values in categorical columns: {bad}")
    if require_target and not set(df[TARGET].unique()) <= {"Yes", "No"}:
        raise DataValidationError("Churn must contain only 'Yes'/'No'")


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load, clean and validate. Returns (X, y) with y in {0, 1}."""
    df = clean(load_raw(path))
    validate(df, require_target=True)
    y = (df[TARGET] == "Yes").astype(int)
    return df[FEATURES], y
