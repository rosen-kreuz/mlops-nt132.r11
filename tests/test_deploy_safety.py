import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from churn.registry import production, promote
from churn.training import compare_models as cm


class IdentityScaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class ThresholdModel:
    def predict(self, X):
        return (X[:, 0] > 0.5).astype(int)

    def predict_proba(self, X):
        p = np.clip(X[:, 0], 0, 1)
        return np.column_stack([1 - p, p])


def make_client(registered=None, error=None):
    class FakeClient:
        def get_registered_model(self, name):
            if error is not None:
                raise error
            return registered

    return FakeClient


class Registered:
    def __init__(self, aliases):
        self.aliases = aliases


class FakeRegistry:
    def __init__(self, aliases, fail_on=None, fail_delete=None):
        self.aliases = dict(aliases)
        self.fail_on = fail_on
        self.fail_delete = fail_delete

    def client(self):
        registry = self

        class FakeClient:
            def get_registered_model(self, name):
                return Registered(dict(registry.aliases))

            def set_registered_model_alias(self, name, alias, version):
                if (alias, str(version)) == registry.fail_on:
                    raise MlflowException("API request to http://mlflow:5000 failed with exception ConnectionError")
                registry.aliases[alias] = str(version)

            def delete_registered_model_alias(self, name, alias):
                if alias == registry.fail_delete:
                    raise MlflowException("API request to http://mlflow:5000 failed with exception ConnectionError")
                registry.aliases.pop(alias, None)

        return FakeClient


def use_registry(monkeypatch, registry):
    monkeypatch.setattr(production, "load_version", lambda version: {"version": version})
    monkeypatch.setattr(production, "MlflowClient", registry.client())
    monkeypatch.setattr(promote, "MlflowClient", registry.client())


@pytest.fixture
def inputs():
    validation = pd.DataFrame({"CustomerID": range(4), "x": [0.1, 0.9, 0.2, 0.8], "Churn": [0, 1, 0, 1]})
    training_results = {"scaler": IdentityScaler(), "best_model": ThresholdModel()}
    return training_results, validation, validation[["x"]], validation["Churn"]


def test_connection_error_stops_deploy(monkeypatch, inputs):
    error = MlflowException("API request to http://mlflow:5000 failed with exception ConnectionError")
    monkeypatch.setattr(production, "MlflowClient", make_client(error=error))

    result = cm.compare_models(*inputs)

    assert result["deploy"] is False


def test_missing_model_is_first_deployment(monkeypatch, inputs):
    error = MlflowException("Registered Model not found", error_code=RESOURCE_DOES_NOT_EXIST)
    monkeypatch.setattr(production, "MlflowClient", make_client(error=error))

    result = cm.compare_models(*inputs)

    assert result["deploy"] is True
    assert result["reason"] == "First deployment"


def test_rollback_reports_mlflow_error(monkeypatch):
    error = MlflowException("API request to http://mlflow:5000 failed with exception ConnectionError")
    monkeypatch.setattr(production, "MlflowClient", make_client(error=error))

    with pytest.raises(MlflowException):
        production.rollback()


def test_rollback_without_archived_version(monkeypatch):
    monkeypatch.setattr(production, "MlflowClient", make_client(registered=Registered({"production": "2"})))

    with pytest.raises(RuntimeError):
        production.rollback()


def test_missing_production_alias_is_first_deployment(monkeypatch, inputs):
    monkeypatch.setattr(production, "MlflowClient", make_client(registered=Registered({"archived": "1"})))

    result = cm.compare_models(*inputs)

    assert result["deploy"] is True
    assert result["reason"] == "First deployment"


def test_promote_moves_aliases(monkeypatch):
    registry = FakeRegistry({"production": "1", "candidate": "2"})
    use_registry(monkeypatch, registry)

    promote.promote_model("2")

    assert registry.aliases == {"production": "2", "archived": "1"}


def test_promote_failure_keeps_previous_production(monkeypatch):
    registry = FakeRegistry({"production": "1", "candidate": "2"}, fail_on=("production", "2"))
    use_registry(monkeypatch, registry)

    with pytest.raises(MlflowException):
        promote.promote_model("2")

    assert registry.aliases["production"] == "1"
    assert production.production_version() == "1"


def test_rollback_moves_aliases(monkeypatch):
    registry = FakeRegistry({"production": "2", "archived": "1"})
    use_registry(monkeypatch, registry)

    assert production.rollback() == ("1", None)
    assert registry.aliases == {"production": "1", "archived": "2"}


def test_rollback_preserves_aliases_if_archived_scaler_is_missing(monkeypatch):
    aliases = {"production": "2", "archived": "1"}
    registry = FakeRegistry(aliases)
    use_registry(monkeypatch, registry)

    def missing(version):
        assert version == "1"
        raise FileNotFoundError("scaler.pkl")

    monkeypatch.setattr(production, "load_version", missing)
    with pytest.raises(RuntimeError, match="scaler.pkl"):
        production.rollback()
    assert registry.aliases == aliases


def test_rollback_failure_keeps_aliases(monkeypatch):
    registry = FakeRegistry({"production": "2", "archived": "1"}, fail_on=("production", "1"))
    use_registry(monkeypatch, registry)

    with pytest.raises(MlflowException):
        production.rollback()

    assert registry.aliases == {"production": "2", "archived": "1"}


def test_promote_candidate_cleanup_failure_keeps_new_production(monkeypatch):
    registry = FakeRegistry({"production": "1", "candidate": "2"}, fail_delete="candidate")
    use_registry(monkeypatch, registry)

    promote.promote_model("2")

    assert registry.aliases == {"production": "2", "archived": "1", "candidate": "2"}


def test_rollback_archived_failure_still_rolls_back(monkeypatch):
    registry = FakeRegistry({"production": "2", "archived": "1"}, fail_on=("archived", "2"))
    use_registry(monkeypatch, registry)

    version, warning = production.rollback()

    assert version == "1"
    assert "archived" in warning
    assert registry.aliases == {"production": "1", "archived": "1"}

    with pytest.raises(RuntimeError):
        production.rollback()
    assert registry.aliases == {"production": "1", "archived": "1"}


def test_rollback_api_reports_warning_then_conflict(monkeypatch):
    from fastapi.testclient import TestClient
    from churn.api import main

    registry = FakeRegistry({"production": "2", "archived": "1"}, fail_on=("archived", "2"))
    use_registry(monkeypatch, registry)
    monkeypatch.setattr(main, "reload_production_artifacts", lambda: True)
    client = TestClient(main.app)

    first = client.post("/admin/rollback_and_load")
    assert first.status_code == 200
    assert first.json()["current version"] == "1"
    assert "warning" in first.json()

    second = client.post("/admin/rollback_and_load")
    assert second.status_code == 409
