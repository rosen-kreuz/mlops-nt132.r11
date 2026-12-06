import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from churn.registry import production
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


@pytest.fixture
def inputs():
    validation = pd.DataFrame({"CustomerID": range(4), "x": [0.1, 0.9, 0.2, 0.8], "Churn": [0, 1, 0, 1]})
    training_results = {"scaler": IdentityScaler(), "best_model": ThresholdModel()}
    return training_results, validation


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
