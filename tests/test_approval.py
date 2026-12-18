import math

import numpy as np
import pandas as pd
import pytest
import requests
from prometheus_client import REGISTRY
from mlflow.exceptions import MlflowException

from churn.registry import approve, production, promote
from churn.training import pipeline, status


class FakeRegistry:
    def __init__(self, aliases):
        self.aliases = dict(aliases)
        self.tags = {}

    def __call__(self):
        return self

    def get_registered_model(self, name):
        return type("Registered", (), {"aliases": dict(self.aliases)})

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(str(version), key)] = value


@pytest.fixture(autouse=True)
def status_file(monkeypatch, tmp_path):
    monkeypatch.setattr(status, "training_status", tmp_path / "training_status.json")


@pytest.fixture
def use(monkeypatch):
    def setup(aliases, reload_error=None):
        registry = FakeRegistry(aliases)
        registry.reloaded = []
        monkeypatch.setattr(production, "load_version", lambda version: {"version": version})
        for module in (production, promote, approve):
            monkeypatch.setattr(module, "MlflowClient", registry)

        def post(url, timeout):
            if reload_error:
                raise reload_error
            registry.reloaded.append(url)
            response = requests.Response()
            response.status_code = 200
            response._content = b'{"version": "2"}'
            return response

        monkeypatch.setattr(approve.requests, "post", post)
        return registry
    return setup


def test_approve_deploys_candidate_and_reloads(use):
    registry = use({"production": "1", "candidate": "2"})
    status.write_status("waiting", version="2", reason="F1 improved")

    assert approve.main(["--version", "2"]) == 0

    assert registry.aliases == {"production": "2", "archived": "1"}
    assert registry.tags == {("2", "approval"): "approved"}
    assert len(registry.reloaded) == 2
    assert status.read_status()["status"] == "approved"
    assert status.read_status()["reason"] == "F1 improved"


def test_reject_keeps_production(use):
    registry = use({"production": "1", "candidate": "2"})
    status.write_status("waiting", version="2")

    assert approve.main(["--reject", "--version", "2"]) == 0

    assert registry.aliases == {"production": "1"}
    assert registry.tags == {("2", "approval"): "rejected"}
    assert registry.reloaded == []
    assert status.read_status()["status"] == "rejected"


@pytest.mark.parametrize("aliases", [{}, {"production": "1"}, {"production": "2", "candidate": "2"}])
@pytest.mark.parametrize("reject", [True, False])
def test_nothing_to_decide(use, aliases, reject):
    registry = use(aliases)

    assert approve.decide("2", reject=reject) == 1
    assert registry.aliases == aliases


@pytest.mark.parametrize("args", [[], ["--reject"], ["--version", "abc"]])
def test_version_is_required(args):
    with pytest.raises(SystemExit) as exc:
        approve.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("reject", [True, False])
def test_changed_candidate_is_never_decided(use, reject):
    aliases = {"production": "1", "candidate": "3"}
    registry = use(aliases)
    status.write_status("waiting", version="3")
    assert approve.decide("2", reject=reject) == 1
    assert registry.aliases == aliases
    assert registry.reloaded == [] and registry.tags == {}
    assert status.read_status()["status"] == "waiting"


@pytest.mark.parametrize("reject", [True, False])
def test_decision_is_blocked_while_training_or_another_decision_holds_lock(use, reject):
    registry = use({"candidate": "2"})
    status.write_status("waiting", version="2")
    with status.decision_lock():
        assert approve.decide("2", reject=reject) == 1
    assert registry.aliases == {"candidate": "2"}
    assert registry.reloaded == []


@pytest.mark.parametrize("failure", ["tag", "status"])
def test_recording_error_does_not_skip_reload(use, monkeypatch, failure, capsys):
    registry = use({"production": "1", "candidate": "2"})
    status.write_status("waiting", version="2")

    def fail(*args):
        raise MlflowException("write failed")

    if failure == "tag":
        monkeypatch.setattr(registry, "set_model_version_tag", fail)
    else:
        monkeypatch.setattr(approve, "update_status", fail)
    assert approve.decide(2) == 1
    assert registry.aliases == {"production": "2", "archived": "1"}
    assert len(registry.reloaded) == 2
    assert "recording the decision failed" in capsys.readouterr().out
    if failure == "tag":
        assert status.read_status()["status"] == "approved"
    else:
        assert registry.tags[("2", "approval")] == "approved"


def test_reload_failure_is_reported(use):
    registry = use({"candidate": "1"}, reload_error=requests.ConnectionError("down"))
    status.write_status("waiting", version="1")

    assert approve.decide("1") == 1
    assert registry.aliases == {"production": "1"}


def test_missing_model_preserves_all_aliases_and_pending_review(use, monkeypatch):
    aliases = {"production": "2", "candidate": "3", "archived": "1"}
    registry = use(aliases)
    status.write_status("waiting", version="3")

    def missing(version):
        assert version == "3"
        raise FileNotFoundError("churn_model.pkl")

    monkeypatch.setattr(production, "load_version", missing)
    assert approve.decide(3) == 1
    assert registry.aliases == aliases and not registry.reloaded and not registry.tags
    assert status.read_status()["status"] == "waiting"


def test_reload_of_unexpected_version_is_reported(use):
    registry = use({"candidate": "3"})  # The two services still report v2
    status.write_status("waiting", version="3")
    assert approve.decide("3") == 1
    assert len(registry.reloaded) == 2


@pytest.mark.parametrize("state", ["running", "kept", "failed", "waiting"])
def test_stale_approval_does_not_overwrite_newer_training(use, state):
    registry = use({"production": "1", "candidate": "2"})
    status.write_status(state, version="3")
    assert approve.decide("2") == 1
    assert registry.aliases == {"production": "1", "candidate": "2"}
    assert status.read_status()["status"] == state
    assert not registry.reloaded


@pytest.fixture
def fake_training(monkeypatch):
    def setup(deploy):
        calls = []
        frame = pd.DataFrame({
            "CustomerID": range(10), "Age": 30, "Tenure": range(10),
            "Usage Frequency": 20, "Support Calls": 1, "Payment Delay": 0,
            "Subscription Type": "Basic", "Contract Length": "Monthly",
            "Total Spend": 500, "Last Interaction": 5, "Churn": [0, 1] * 5,
        })
        result = {
            "results_df": pd.DataFrame({"F1 Score": [0.9]}, index=["XGBoost"]),
            "best_model_name": "XGBoost", "best_model_uri": "uri", "best_model": None,
            "best_model_run_id": "run", "best_y_prob": np.array([0.5]),
        }
        comparison = {"deploy": deploy, "reason": "why", "old_metrics": {"F1": 0.8}, "new_metrics": {"F1": 0.85}, "old_test_f1": 0.88}
        for name, value in {
            "load_data": {"train_data": frame, "valid_data": frame},
            "feature_engineering": frame,
            "preprocessing": dict.fromkeys(["X_test", "y_test", "scaler", "feature_names", "X_train"]),
            "train_models": result,
            "compare_models": comparison,
        }.items():
            monkeypatch.setattr(pipeline, name, lambda *a, value=value: value)
        monkeypatch.setattr(pipeline, "model_registry", lambda *a: calls.append("register") or 2)
        monkeypatch.setattr(pipeline, "save_artifacts", lambda *a: calls.append("save"))
        monkeypatch.setattr(pipeline, "set_candidate", lambda version: calls.append("candidate"))
        return calls
    return setup


def test_passing_model_waits_for_approval(fake_training):
    calls = fake_training(deploy=True)

    pipeline.run()

    assert calls == ["register", "save", "candidate"]
    record = status.read_status()
    assert (record["status"], record["version"]) == ("waiting", "2")
    assert record["f1"] == {"old_valid": 0.8, "new_valid": 0.85, "old_test": 0.88, "new_test": 0.9}


def test_rejected_by_gate_is_not_registered(fake_training):
    calls = fake_training(deploy=False)

    pipeline.run()

    assert calls == []
    assert status.read_status()["status"] == "kept"


def test_training_error_is_reported(fake_training, monkeypatch):
    fake_training(deploy=True)

    def fail(*args):
        raise ValueError("bad data")

    monkeypatch.setattr(pipeline, "train_models", fail)

    with pytest.raises(ValueError):
        pipeline.run()

    assert status.read_status()["status"] == "failed"
    assert "bad data" in status.read_status()["reason"]


def test_monitor_exports_training_status(monkeypatch):
    from churn.monitoring import main as monitor

    monkeypatch.setattr(monitor, "candidate_version", lambda: "2")
    monitor.update_training_status()
    assert math.isnan(REGISTRY.get_sample_value("training_state"))

    status.write_status("waiting", version="2", algorithm="XGBoost", reason="First deployment", f1={"old_valid": None, "new_valid": 0.85})
    monitor.update_training_status()

    assert REGISTRY.get_sample_value("training_state") == 1
    assert REGISTRY.get_sample_value("model_waiting_approval_version") == 2
    assert REGISTRY.get_sample_value("training_f1", {"model": "old", "dataset": "valid"}) is None
    assert REGISTRY.get_sample_value("training_f1", {"model": "new", "dataset": "valid"}) == 0.85
    assert REGISTRY.get_sample_value("training_info", {"version": "2", "algorithm": "XGBoost", "reason": "First deployment"}) == 1

    status.write_status("kept", f1={"new_valid": 0.71})
    monitor.update_training_status()
    assert REGISTRY.get_sample_value("model_waiting_approval_version") == 0
    assert REGISTRY.get_sample_value("training_state") == 3
