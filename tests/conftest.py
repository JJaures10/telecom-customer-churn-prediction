from pathlib import Path

import pandas as pd
import pytest

from churn.train import load_config, train

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    """Train a fast version of the pipeline once for the whole test session."""
    out = tmp_path_factory.mktemp("artefacts")
    cfg = load_config(ROOT / "configs" / "train.yaml")
    cfg["data"]["raw_path"] = str(DATA)
    cfg["models"] = ["logistic_regression"]
    cfg["cv_folds"] = 3
    cfg["mlflow"]["enabled"] = False
    cfg["output"] = {"model_dir": str(out / "models"), "reports_dir": str(out / "reports")}
    train(cfg)
    return out / "models"


@pytest.fixture
def customer() -> dict:
    from api.schemas import Customer

    return dict(Customer.model_config["json_schema_extra"]["example"])
