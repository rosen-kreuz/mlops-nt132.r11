import pytest

from churn.config import source_tags


@pytest.mark.parametrize("revision", ["a1" * 20, "2b" * 32])
def test_build_revision_is_recorded(monkeypatch, revision):
    monkeypatch.setenv("CHURN_GIT_COMMIT", revision)
    assert source_tags() == {"mlflow.source.git.commit": revision}


@pytest.mark.parametrize("revision", [None, "", "965f0cc", "z" * 40, "1" * 41])
def test_unknown_revision_is_not_attributed(monkeypatch, revision):
    if revision is None:
        monkeypatch.delenv("CHURN_GIT_COMMIT", raising=False)
    else:
        monkeypatch.setenv("CHURN_GIT_COMMIT", revision)
    assert source_tags() == {}
