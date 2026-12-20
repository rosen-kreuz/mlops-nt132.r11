from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn import admin
from churn.api import main as api
from churn.monitoring import main as monitor
from churn.training import status
from scripts.generate_traffic import prepare_customers, to_payload
from scripts.smoke_test import CUSTOMER


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(admin, "artifact_dir", tmp_path)
    monkeypatch.setattr(status, "training_status", tmp_path / "status.json")
    for name in ("production_logs", "prediction_logs", "feedback_logs"):
        monkeypatch.setattr(api, name, tmp_path / f"{name}.csv")


@pytest.mark.parametrize("service,route", [
    (api, "reload-production"), (api, "rollback_and_load"), (monitor, "reload-production"),
])
def test_admin_auth(service, route):
    client = TestClient(service.app)
    url = f"/admin/{route}"
    for headers in [{}, {"Authorization": "Bearer invalid"}]:
        assert client.post(url, headers=headers).status_code == 401
    assert admin.admin_headers() == admin.admin_headers()


def test_rollback_obeys_decision_lock():
    with status.decision_lock():
        response = TestClient(api.app).post("/admin/rollback_and_load", headers=admin.admin_headers())
    assert response.status_code == 409
    assert "in progress" in response.json()["detail"]


def test_api_recovers_without_restart(monkeypatch):
    monkeypatch.setattr(api, "artifacts", None)
    monkeypatch.setattr(api, "_retry_at", 0)
    monkeypatch.setattr(api, "load_production", lambda: {"version": "17"})
    assert TestClient(api.app).get("/health").json()["version"] == "17"


@pytest.mark.parametrize("offline", [True, False])
def test_scrape_distinguishes_missing_model_from_offline_registry(monkeypatch, offline):
    attempts = []

    def get_version():
        attempts.append("version")
        if offline:
            raise ConnectionError("MLflow unavailable")
        return None

    def get_waiting():
        attempts.append("waiting")
        return []

    monkeypatch.setattr(monitor, "production_version", get_version)
    monkeypatch.setattr(monitor, "waiting_versions", get_waiting)
    monkeypatch.setattr(monitor, "artifacts", None)
    response = TestClient(monitor.app).get("/metrics")
    assert response.status_code == 200
    assert attempts == (["version"] if offline else ["version", "waiting"])
    assert "models_waiting_approval " + ("NaN" if offline else "0.0") in response.text


def test_csv_index_follows_append_and_replacement(tmp_path):
    path = tmp_path / "ids.csv"
    path.write_text("prediction_id,version\na,1\n")
    index = api.PredictionIndex()
    assert index.contains(path, "a")
    with path.open("a") as stream:
        stream.write("b,1\n")
    assert index.contains(path, "b") and index.contains(path, "a")
    assert index.offset == path.stat().st_size
    other = tmp_path / "other.csv"
    other.write_text("prediction_id,version\nc,1\n")
    other.replace(path)
    assert not index.contains(path, "a")
    assert index.contains(path, "c")


def test_concurrent_first_requests(monkeypatch):
    # Keep this test independent of the real production registry.
    monkeypatch.setattr(api, "artifacts", {
        "version": "1", "feature_names": ["Age"],
        "scaler": SimpleNamespace(transform=lambda x: x),
        "model": SimpleNamespace(predict=lambda x: [1], predict_proba=lambda x: [[0.1, 0.9]]),
    })

    def send(i):
        with TestClient(api.app) as client:
            response = client.post("/predict", json=CUSTOMER)
            pid = response.json()["prediction_id"]
            feedback = client.post("/feedback", json={"prediction_id": pid, "actual": i % 2})
            assert feedback.status_code == 200
            return pid

    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(send, range(18)))
    assert len(set(ids)) == 18
    assert len(pd.read_csv(api.production_logs)) == 18
    for path in (api.prediction_logs, api.feedback_logs):
        assert sorted(pd.read_csv(path)["prediction_id"]) == sorted(ids)


def test_replay_uses_csv_labels_without_training(tmp_path):
    rows = [{**{k.replace("_", " "): v for k, v in CUSTOMER.items()},
             "Gender": "Female", "Churn": label, "Age": 20 + label} for label in [0, 1]]
    path = tmp_path / "validation.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    customers = prepare_customers(SimpleNamespace(test=path, n=2, source="validation", seed=17))
    assert (customers["actual"] == customers["Age"] - 20).all()
    assert set(to_payload(customers.iloc[0])) == set(CUSTOMER)
