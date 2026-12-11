import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(model_dir, tmp_path, monkeypatch):
    import api.main as main

    monkeypatch.setattr(main, "MODEL_DIR", model_dir)
    monkeypatch.setattr(main, "LOG_DIR", tmp_path / "logs")
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_ok(client, customer):
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["at_risk"] is True  # example = new fiber customer on month-to-month
    assert body["suggested_action"]
    assert "X-Process-Time-ms" in r.headers


def test_predict_rejects_bad_category(client, customer):
    customer["Contract"] = "Weekly"
    assert client.post("/predict", json=customer).status_code == 422


def test_predict_rejects_negative_tenure(client, customer):
    customer["tenure"] = -3
    assert client.post("/predict", json=customer).status_code == 422


def test_batch_and_logging(client, customer, tmp_path):
    loyal = dict(
        customer,
        tenure=70,
        Contract="Two year",
        customerID="loyal-1",
        PaymentMethod="Credit card (automatic)",
        TotalCharges=5000,
    )
    r = client.post("/predict/batch", json={"customers": [customer, loyal]})
    assert r.status_code == 200
    body = r.json()
    assert body["n_customers"] == 2
    assert body["predictions"][1]["customerID"] == "loyal-1"
    assert body["predictions"][0]["churn_probability"] > body["predictions"][1]["churn_probability"]
    log_file = tmp_path / "logs" / "predictions.jsonl"
    assert log_file.exists() and len(log_file.read_text().splitlines()) == 2


def test_batch_rejects_empty(client):
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
