import pandas as pd
import pytest

from churn.data import FEATURES, DataValidationError, clean, load_dataset, validate
from churn.features import build_preprocessor, original_feature
from tests.conftest import DATA


def test_load_dataset_shapes_and_target():
    X, y = load_dataset(DATA)
    assert list(X.columns) == FEATURES
    assert len(X) == len(y) == 7043
    assert set(y.unique()) == {0, 1}
    assert 0.2 < y.mean() < 0.3  # ~26.5% churners


def test_clean_total_charges_blank_becomes_zero(raw_df):
    df = clean(raw_df)
    assert df["TotalCharges"].dtype.kind == "f"
    assert df["TotalCharges"].isna().sum() == 0
    # blanks are brand-new customers
    assert (df.loc[raw_df["TotalCharges"].str.strip() == "", "tenure"] == 0).all()


def test_clean_merges_no_service_values(raw_df):
    df = clean(raw_df)
    assert "No internet service" not in set(df["OnlineSecurity"])
    assert "No phone service" not in set(df["MultipleLines"])
    assert set(df["SeniorCitizen"]) == {"Yes", "No"}


def test_validate_rejects_missing_column(raw_df):
    df = clean(raw_df).drop(columns=["Contract"])
    with pytest.raises(DataValidationError, match="Contract"):
        validate(df)


def test_validate_rejects_negative_values(raw_df):
    df = clean(raw_df.head(5))
    df.loc[0, "tenure"] = -1
    with pytest.raises(DataValidationError, match="negative"):
        validate(df)


def test_preprocessor_handles_unseen_category(raw_df):
    df = clean(raw_df)[FEATURES]
    prep = build_preprocessor().fit(df)
    new = df.head(1).copy()
    new["PaymentMethod"] = "Crypto"
    assert prep.transform(new).shape[1] == prep.transform(df.head(1)).shape[1]


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Contract_Two year", "Contract"),
        ("tenure", "tenure"),
        ("PaymentMethod_Electronic check", "PaymentMethod"),
        ("StreamingTV_Yes", "StreamingTV"),
    ],
)
def test_original_feature(name, expected):
    assert original_feature(name) == expected


def test_no_customer_id_in_features():
    assert "customerID" not in FEATURES
    assert pd.Series(FEATURES).is_unique
