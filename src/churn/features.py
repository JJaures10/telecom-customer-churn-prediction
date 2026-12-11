"""Preprocessing pipeline — one object used for training and inference (no leakage)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def original_feature(transformed_name: str) -> str:
    """Map a one-hot column (e.g. 'Contract_Two year') back to its source feature."""
    for col in sorted(NUMERIC_FEATURES + CATEGORICAL_FEATURES, key=len, reverse=True):
        if transformed_name == col or transformed_name.startswith(col + "_"):
            return col
    return transformed_name
