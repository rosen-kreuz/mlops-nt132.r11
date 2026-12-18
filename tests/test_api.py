import pytest
from fastapi.testclient import TestClient
from scripts.smoke_test import CUSTOMER

from churn.api import main
from churn.api.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_logs(monkeypatch, tmp_path):
    for name in ("production_logs", "prediction_logs", "feedback_logs"):
        monkeypatch.setattr(main, name, tmp_path / f"{name}.csv")

def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_prediction():
    payload={

        "Age":35,
        "Tenure":24,
        "Usage_Frequency":20,
        "Support_Calls":2,
        "Payment_Delay":0,
        "Total_Spend":5000,
        "Last_Interaction":5,

        "Subscription_Type": "Basic",
        "Contract_Length":"Monthly",
    }

    response = client.post("/predict", json = payload)

    assert response.status_code == 200

    result = response.json()
    assert "prediction" in result
    assert "probability" in result


@pytest.mark.parametrize("field,value", [
    ("Age", -1), ("Age", 121), ("Tenure", -1), ("Usage_Frequency", -1),
    ("Support_Calls", -1), ("Payment_Delay", -1), ("Total_Spend", -1),
    ("Last_Interaction", -1), ("Age", "NaN"), ("Total_Spend", "Infinity"),
])
def test_invalid_inputs_never_reach_drift_logs(field, value):
    response = client.post("/predict", json={**CUSTOMER, field: value})
    assert response.status_code == 422
    assert not main.production_logs.exists()
    assert not main.prediction_logs.exists()


@pytest.mark.parametrize("age", [0, 120])
def test_numeric_limits_are_inclusive(age):
    row = {key: 0 if isinstance(value, (int, float)) else value for key, value in CUSTOMER.items()}
    assert client.post("/predict", json={**row, "Age": age}).status_code == 200


def test_failed_inference_does_not_log_a_drift_sample(monkeypatch):
    def fail(*args):
        raise ValueError("scaler failed")

    monkeypatch.setattr(main.artifacts["scaler"], "transform", fail)
    assert client.post("/predict", json=CUSTOMER).status_code == 500
    assert not main.production_logs.exists()
    assert not main.prediction_logs.exists()
