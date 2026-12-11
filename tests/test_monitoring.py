import pandas as pd

from monitoring.drift_report import compute_drift, psi_categorical, psi_numeric, simulate_traffic


def test_psi_zero_on_identical_data():
    s = pd.Series(range(1000), dtype=float)
    assert psi_numeric(s, s) < 1e-6
    c = pd.Series(["a", "b"] * 500)
    assert psi_categorical(c, c) < 1e-6


def test_psi_detects_shift():
    ref = pd.Series(range(1000), dtype=float)
    assert psi_numeric(ref, ref + 500) > 0.25


def test_simulated_traffic_is_flagged(model_dir):
    reference = pd.read_csv(model_dir / "reference.csv")
    report = compute_drift(reference, simulate_traffic(reference))
    flagged = set(report.loc[report.status != "stable", "feature"])
    assert {"tenure", "InternetService", "MonthlyCharges"} <= flagged
    stable = compute_drift(reference, reference.sample(1000, random_state=1))
    assert (stable.status == "stable").all()
