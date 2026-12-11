"""Train, compare and save the churn model.

Usage:
    python -m churn.train --config configs/train.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from churn import __version__
from churn.data import FEATURES, load_dataset
from churn.evaluate import BusinessParams, best_threshold, compute_metrics, save_figures
from churn.features import build_preprocessor

log = logging.getLogger("churn.train")

MODEL_FACTORY = {
    "logistic_regression": lambda seed: LogisticRegression(
        max_iter=2000, class_weight="balanced", C=0.5
    ),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    ),
    "lightgbm": lambda seed: LGBMClassifier(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        verbose=-1,
    ),
}


def build_pipeline(model_name: str, seed: int) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", MODEL_FACTORY[model_name](seed))])


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _mlflow(cfg: dict):
    if not cfg.get("mlflow", {}).get("enabled", False):
        return None
    os.environ.setdefault("DO_NOT_TRACK", "true")
    try:
        import mlflow
    except ImportError:
        log.warning("mlflow not installed — tracking disabled")
        return None
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    return mlflow


def train(cfg: dict) -> dict:
    seed = cfg["data"]["random_state"]
    biz = BusinessParams(**cfg["business"])
    X, y = load_dataset(cfg["data"]["raw_path"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=seed, stratify=y
    )
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    mlflow = _mlflow(cfg)

    # 1) Compare candidates with out-of-fold predictions on the TRAIN set only
    comparison = {}
    for name in cfg["models"]:
        oof = cross_val_predict(
            build_pipeline(name, seed), X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        thr, _ = best_threshold(y_train, oof, biz)
        comparison[name] = {
            "oof_proba": oof,
            "threshold": thr,
            "cv": compute_metrics(y_train, oof, thr, biz),
        }
        m = comparison[name]["cv"]
        log.info("%-20s CV ROC-AUC=%.3f PR-AUC=%.3f", name, m["roc_auc"], m["pr_auc"])
        if mlflow:
            with mlflow.start_run(run_name=f"cv-{name}"):
                mlflow.log_params({"model": name, "cv_folds": cfg["cv_folds"], "stage": "cv"})
                mlflow.log_metrics({f"cv_{k}": v for k, v in m.items()})

    # Models are listed from simplest to most complex. Keep the simplest one whose
    # CV score is within `selection_tolerance` of the best: equal performance,
    # but faster, more stable and easier to explain.
    metric = cfg["selection_metric"]
    tol = cfg.get("selection_tolerance", 0.0)
    top_score = max(c["cv"][metric] for c in comparison.values())
    best = next(n for n in cfg["models"] if comparison[n]["cv"][metric] >= top_score - tol)
    threshold = comparison[best]["threshold"]  # chosen on CV, never on the test set
    log.info(
        "Best model: %s (CV %s=%.3f), threshold=%.2f",
        best,
        metric,
        comparison[best]["cv"][metric],
        threshold,
    )

    # 2) Refit the best model on the full train set, evaluate once on the test set
    pipe = build_pipeline(best, seed).fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_proba, threshold, biz)

    # 3) Save artefacts
    model_dir = Path(cfg["output"]["model_dir"])
    reports_dir = Path(cfg["output"]["reports_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": best,
        "threshold": threshold,
        "features": FEATURES,
        "business": cfg["business"],
        "test_metrics": test_metrics,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    joblib.dump(pipe, model_dir / "model.joblib")
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    # Reference data for drift monitoring
    X_train.to_csv(model_dir / "reference.csv", index=False)

    report = {
        "best_model": best,
        "selection_metric": metric,
        "cv_comparison": {n: c["cv"] for n, c in comparison.items()},
        "test": test_metrics,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    figures = save_figures(y_test, test_proba, threshold, reports_dir / "figures")

    if mlflow:
        with mlflow.start_run(run_name=f"final-{best}"):
            mlflow.log_params(
                {
                    "model": best,
                    "threshold": threshold,
                    "stage": "final",
                    **{f"biz_{k}": v for k, v in cfg["business"].items()},
                }
            )
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            for f in figures:
                mlflow.log_artifact(str(f))
            mlflow.log_artifact(str(model_dir / "model.joblib"))
            mlflow.log_artifact(str(model_dir / "metadata.json"))

    log.info(
        "Test: ROC-AUC=%.3f PR-AUC=%.3f recall=%.2f precision=%.2f top20=%.0f%%",
        test_metrics["roc_auc"],
        test_metrics["pr_auc"],
        test_metrics["recall"],
        test_metrics["precision"],
        100 * test_metrics["capture_top20"],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the churn model")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.no_mlflow:
        cfg.setdefault("mlflow", {})["enabled"] = False
    report = train(cfg)
    print(
        pd.DataFrame(report["cv_comparison"])
        .T[["roc_auc", "pr_auc", "recall", "precision", "capture_top20"]]
        .round(3)
    )


if __name__ == "__main__":
    main()
