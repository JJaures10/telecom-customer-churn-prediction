"""Metrics, business threshold and evaluation figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class BusinessParams:
    offer_cost: float
    customer_value: float
    offer_success_rate: float


def capture_rate_at_top(y_true, y_proba, top_share: float = 0.2) -> float:
    """Share of all churners found when targeting the `top_share` riskiest customers."""
    y_true = np.asarray(y_true)
    n_top = max(1, int(round(len(y_true) * top_share)))
    top_idx = np.argsort(-np.asarray(y_proba))[:n_top]
    return float(y_true[top_idx].sum() / max(1, y_true.sum()))


def business_profit(y_true, y_pred, p: BusinessParams) -> float:
    """Net gain of a retention campaign that targets every predicted churner."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    n_offers = int(y_pred.sum())
    return tp * p.offer_success_rate * p.customer_value - n_offers * p.offer_cost


def best_threshold(y_true, y_proba, p: BusinessParams) -> tuple[float, float]:
    """Threshold that maximises campaign profit. Returns (threshold, profit)."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    profits = [business_profit(y_true, (y_proba >= t).astype(int), p) for t in grid]
    i = int(np.argmax(profits))
    return float(grid[i]), float(profits[i])


def compute_metrics(y_true, y_proba, threshold: float, p: BusinessParams) -> dict:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    profit = business_profit(y_true, y_pred, p)
    profit_all = business_profit(y_true, np.ones_like(y_pred), p)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "capture_top20": capture_rate_at_top(y_true, y_proba, 0.2),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "campaign_profit": float(profit),
        "campaign_profit_target_everyone": float(profit_all),
    }


def save_figures(y_true, y_proba, threshold: float, out_dir: str | Path) -> list[Path]:
    """Confusion matrix + cumulative gains curve (PNG)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_proba = np.asarray(y_true), np.asarray(y_proba)
    paths = []

    # Cumulative gains
    order = np.argsort(-y_proba)
    gains = np.cumsum(y_true[order]) / y_true.sum()
    share = np.arange(1, len(y_true) + 1) / len(y_true)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(share, gains, color="#1f6feb", lw=2, label="Model")
    ax.plot([0, 1], [0, 1], color="#999", ls="--", label="Random targeting")
    top20 = capture_rate_at_top(y_true, y_proba, 0.2)
    ax.scatter([0.2], [top20], color="#d1242f", zorder=3)
    ax.annotate(
        f"Top 20% → {top20:.0%} of churners",
        (0.2, top20),
        xytext=(0.3, top20 - 0.12),
        arrowprops={"arrowstyle": "->", "color": "#555"},
    )
    ax.set_xlabel("Share of customers contacted (riskiest first)")
    ax.set_ylabel("Share of churners found")
    ax.set_title("Cumulative gains — test set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p = out_dir / "cumulative_gains.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    # Confusion matrix
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            color="white" if v > cm.max() / 2 else "black",
            fontsize=13,
        )
    ax.set_xticks([0, 1], ["Stays", "Churns"])
    ax.set_yticks([0, 1], ["Stays", "Churns"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix (threshold {threshold:.2f})")
    fig.tight_layout()
    p = out_dir / "confusion_matrix.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)
    return paths
