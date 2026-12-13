import numpy as np
import pandas as pd
import pytest

from churn.training import compare_models as cm


class IdentityScaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class ColumnModel:
    def __init__(self, column):
        self.column = column

    def predict(self, X):
        return X[:, self.column].astype(int)

    def predict_proba(self, X):
        p = X[:, self.column]
        return np.column_stack([1 - p, p])


OLD, NEW = 0, 1


def make_split(old_errors, new_errors):
    y = np.array([0, 1] * 500)
    old, new = y.copy(), y.copy()
    old[:old_errors] = 1 - old[:old_errors]
    new[:new_errors] = 1 - new[:new_errors]
    return pd.DataFrame({"old": old, "new": new}), pd.Series(y)


def run_gate(monkeypatch, tmp_path, valid_errors, test_errors=(0, 0), production="1"):
    X, y = make_split(*valid_errors)
    X_test, y_test = make_split(*test_errors)
    validation = X.assign(CustomerID=range(len(X)), Churn=y)

    def load(path):
        return ColumnModel(OLD) if path.name == "churn_model.pkl" else IdentityScaler()

    monkeypatch.setattr(cm, "production_version", lambda: production)
    monkeypatch.setattr(cm, "artifact_dir", tmp_path)
    monkeypatch.setattr(cm.joblib, "load", load)

    training_results = {"scaler": IdentityScaler(), "best_model": ColumnModel(NEW)}
    return cm.compare_models(training_results, validation, X_test, y_test)["deploy"]


@pytest.mark.parametrize("new_errors, deploy", [(0, True), (500, False), (1000, False)])
def test_first_deployment_must_beat_baseline(monkeypatch, tmp_path, new_errors, deploy):
    assert run_gate(monkeypatch, tmp_path, (0, new_errors), production=None) is deploy


@pytest.mark.parametrize("new_errors, deploy", [(90, True), (98, False), (100, False), (110, False)])
def test_retrain_needs_minimum_improvement(monkeypatch, tmp_path, new_errors, deploy):
    assert run_gate(monkeypatch, tmp_path, (100, new_errors)) is deploy


@pytest.mark.parametrize("new_errors, deploy", [(0, True), (10, True), (30, False), (1000, False)])
def test_retrain_must_not_drop_on_test_split(monkeypatch, tmp_path, new_errors, deploy):
    assert run_gate(monkeypatch, tmp_path, (100, 0), (0, new_errors)) is deploy


@pytest.mark.parametrize("baseline", [0.643, 0.6, 0.6667])
def test_first_deployment_at_threshold_passes(baseline):
    assert cm.first_deploy_gate(round(baseline + 0.05, 4), baseline)[0] is True
    assert cm.first_deploy_gate(round(baseline + 0.0499, 4), baseline)[0] is False


@pytest.mark.parametrize("old", [0.56, 0.6, 0.7, 0.71])
def test_improvement_at_threshold_passes(old):
    assert cm.retrain_gate(old, round(old + 0.005, 4), 0.8, 0.8)[0] is True
    assert cm.retrain_gate(old, round(old + 0.0049, 4), 0.8, 0.8)[0] is False


@pytest.mark.parametrize("old_test", [0.7, 0.72, 0.8])
def test_test_split_drop_at_threshold_passes(old_test):
    assert cm.retrain_gate(0.7, 0.71, old_test, round(old_test - 0.02, 4))[0] is True
    assert cm.retrain_gate(0.7, 0.71, old_test, round(old_test - 0.0201, 4))[0] is False
