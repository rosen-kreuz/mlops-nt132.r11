import pytest

from churn.scheduler import main as scheduler


@pytest.mark.parametrize("before, after, reloaded", [
    (None, None, False),
    (None, "1", True),
    ("1", "1", False),
    ("1", "2", True),
])
def test_reload_only_after_promote(monkeypatch, before, after, reloaded):
    versions = iter([before, after])
    calls = []
    monkeypatch.setattr(scheduler, "production_version", lambda: next(versions))
    monkeypatch.setattr(scheduler.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(scheduler, "reload_services", lambda: calls.append(True))

    scheduler.retraining_job()

    assert bool(calls) is reloaded
