import subprocess

import pytest

from churn.scheduler import main as scheduler
from churn.training import status


@pytest.fixture(autouse=True)
def status_file(monkeypatch, tmp_path):
    monkeypatch.setattr(status, "training_status", tmp_path / "training_status.json")


def fake_run(returncode, reported):
    def run(command, **kwargs):
        status.write_status(reported)
        return subprocess.CompletedProcess(command, returncode)
    return run


def test_successful_training_keeps_reported_status(monkeypatch):
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run(0, "waiting"))

    scheduler.retraining_job()

    assert status.read_status()["status"] == "waiting"


@pytest.mark.parametrize("reported", ["running", "failed"])
def test_failed_training_is_reported(monkeypatch, reported):
    monkeypatch.setattr(scheduler.subprocess, "run", fake_run(137, reported))

    with pytest.raises(RuntimeError):
        scheduler.retraining_job()

    assert status.read_status()["status"] == "failed"
