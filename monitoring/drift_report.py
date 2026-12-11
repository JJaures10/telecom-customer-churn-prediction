"""Data drift report: compares recent API traffic to the training data.

Uses the Population Stability Index (PSI), the standard drift measure in credit
and telecom scoring:  PSI < 0.1 stable · 0.1–0.25 watch · > 0.25 drift (retrain).

Usage:
    python -m monitoring.drift_report                 # uses logs/predictions.jsonl
    python -m monitoring.drift_report --simulate      # demo: fake drifted traffic
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from churn.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, clean
from churn.predict import ChurnModel

EPS = 1e-4
WATCH, DRIFT = 0.10, 0.25


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).values
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).values
    return _psi(r, c)


def _psi(r: np.ndarray, c: np.ndarray) -> float:
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(psi: float) -> str:
    return "drift" if psi > DRIFT else "watch" if psi > WATCH else "stable"


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    ref, cur = clean(reference), clean(current)
    rows = []
    for col in NUMERIC_FEATURES:
        rows.append(
            (
                "numeric",
                col,
                psi_numeric(ref[col], cur[col]),
                f"{ref[col].mean():.1f}",
                f"{cur[col].mean():.1f}",
            )
        )
    for col in CATEGORICAL_FEATURES:
        top = ref[col].mode()[0]
        rows.append(
            (
                "categorical",
                col,
                psi_categorical(ref[col], cur[col]),
                f"{(ref[col] == top).mean():.0%} {top}",
                f"{(cur[col] == top).mean():.0%} {top}",
            )
        )
    out = pd.DataFrame(rows, columns=["type", "feature", "psi", "reference", "current"])
    out["status"] = out["psi"].map(status)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def simulate_traffic(reference: pd.DataFrame, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Fake 'next quarter' traffic: a promo brought many new month-to-month fiber clients."""
    rng = np.random.default_rng(seed)
    cur = reference.sample(n, replace=True, random_state=seed).reset_index(drop=True)
    idx = rng.random(n) < 0.35
    cur.loc[idx, "Contract"] = "Month-to-month"
    cur.loc[idx, "InternetService"] = "Fiber optic"
    cur.loc[idx, "tenure"] = rng.integers(0, 6, idx.sum())
    cur.loc[idx, "MonthlyCharges"] = rng.uniform(75, 110, idx.sum()).round(2)
    cur["TotalCharges"] = (cur["tenure"] * cur["MonthlyCharges"]).round(2)
    return cur


def render_html(
    report: pd.DataFrame, n_ref: int, n_cur: int, pred_ref: float | None, pred_cur: float | None
) -> str:
    colors = {"stable": "#1a7f37", "watch": "#bf8700", "drift": "#cf222e"}
    n_drift = int((report["status"] == "drift").sum())
    verdict = (
        "Retraining recommended"
        if n_drift
        else "Keep watching"
        if (report["status"] == "watch").any()
        else "All stable"
    )
    rows = "".join(
        f"<tr><td>{html.escape(r.feature)}</td><td>{r.type}</td><td>{r.psi:.3f}</td>"
        f"<td>{html.escape(r.reference)}</td><td>{html.escape(r.current)}</td>"
        f"<td style='color:{colors[r.status]};font-weight:600'>{r.status}</td></tr>"
        for r in report.itertuples()
    )
    pred = ""
    if pred_cur is not None:
        pred = (
            f"<p>Mean predicted churn risk: <b>{pred_ref:.1%}</b> (training) → "
            f"<b>{pred_cur:.1%}</b> (recent traffic)</p>"
        )
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Drift report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;color:#1f2328}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #ddd;
text-align:left}}th{{background:#f6f8fa}}.v{{font-size:1.3em;font-weight:600}}</style></head>
<body><h1>Data drift report</h1><p>{ts} · reference: {n_ref} training rows ·
current: {n_cur} scored customers</p><p class="v">{verdict}
({n_drift} feature(s) drifting)</p>{pred}
<p>PSI &lt; {WATCH} stable · {WATCH}–{DRIFT} watch · &gt; {DRIFT} drift</p>
<table><tr><th>Feature</th><th>Type</th><th>PSI</th><th>Reference</th><th>Current</th>
<th>Status</th></tr>{rows}</table></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models")
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--out", default="reports/drift_report.html")
    ap.add_argument("--simulate", action="store_true", help="Use simulated drifted traffic")
    args = ap.parse_args()

    reference = pd.read_csv(Path(args.model_dir) / "reference.csv")
    pred_cur = None
    if args.simulate:
        current = simulate_traffic(reference)
    else:
        log_path = Path(args.log)
        if not log_path.exists():
            raise SystemExit(
                f"No prediction log at {log_path}. Call the API first, or run with --simulate."
            )
        current = pd.read_json(log_path, lines=True)
        if "churn_probability" in current:
            pred_cur = float(current["churn_probability"].mean())

    model = ChurnModel(args.model_dir)
    pred_ref = float(model.predict_proba(reference).mean())
    if pred_cur is None:
        pred_cur = float(model.predict_proba(current).mean())

    report = compute_drift(reference, current)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(report, len(reference), len(current), pred_ref, pred_cur))
    summary = report[["feature", "psi", "status"]].head(8)
    print(summary.to_string(index=False))
    print(json.dumps({"report": str(out), "n_drift": int((report.status == "drift").sum())}))


if __name__ == "__main__":
    main()
